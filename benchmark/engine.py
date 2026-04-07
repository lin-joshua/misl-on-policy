from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time

import jax
import numpy as np
import tqdm

from agents import agents as agent_classes
from benchmark.registry import ENV_SPECS, build_agent_config, get_collection_round_steps
from envs.online_env_utils import make_online_env
from utils.datasets import ReplayBuffer
from utils.evaluation import evaluate, flatten_scalars
from utils.log_utils import CompositeLogger, CsvLogger, WandbLogger
from utils.pretraining_metrics import compute_pretraining_metrics
from utils.state_normalizer import load_normalizer_preset, should_normalize_observations


@dataclass
class RunConfig:
    agent_id: str
    env_id: str
    seed: int
    run_dir: str
    train_steps: int
    seed_steps: int
    eval_interval: int
    eval_episodes: int
    log_interval: int = 10_000
    train_interval: int = 1
    num_epochs: int = 1
    coord_rounding_decimals: int = 2
    eval_temperature: float = 0.0
    wandb_enabled: bool = False
    wandb_project: str | None = None
    wandb_entity: str | None = None
    wandb_group: str | None = None
    wandb_name: str | None = None
    wandb_tags: tuple[str, ...] = ()
    wandb_mode: str = 'online'


def _json_ready(value):
    if hasattr(value, 'to_dict'):
        return {k: _json_ready(v) for k, v in value.to_dict().items()}
    if isinstance(value, dict):
        return {k: _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def _finalize_agent_config(env_id, config, env):
    if 'ob_dims' in config:
        config['ob_dims'] = tuple(env.observation_space.shape)
    if 'action_dim' in config:
        config['action_dim'] = int(env.action_space.shape[-1])
    if 'encoder' in config and config['encoder'] is None and len(env.observation_space.shape) == 3:
        config['encoder'] = ENV_SPECS[env_id].encoder
    return config


def _normalize_observation(observation_normalizer, observation):
    observation = np.asarray(observation)
    if observation_normalizer is None:
        return observation
    return observation_normalizer.normalize(observation)


def _maybe_load_observation_normalizer(env_id, env, run_dir: Path):
    if not should_normalize_observations(env.observation_space.shape):
        return None

    preset = load_normalizer_preset(env_id)
    if preset is None:
        raise FileNotFoundError(
            f'Missing state normalizer preset for vector environment `{env_id}`. '
            'Run `uv run python utils/precompute_state_normalizer_presets.py --envs='
            f'{env_id}` first.'
        )

    preset_shape = preset['stats'].observation_shape
    env_shape = tuple(env.observation_space.shape)
    if preset_shape != env_shape:
        raise ValueError(
            f'State normalizer preset for `{env_id}` has shape {preset_shape}, '
            f'but the environment produces observations with shape {env_shape}.'
        )

    metadata = preset['stats'].to_dict()
    metadata['preset_path'] = str(preset['path'])
    (run_dir / 'observation_normalizer.json').write_text(json.dumps(_json_ready(metadata), indent=2))
    return preset['normalizer']


def _resolve_training_schedule(run_config: RunConfig, env_spec):
    if run_config.train_interval != 1 or run_config.num_epochs != 1:
        return run_config.train_interval, run_config.num_epochs
    return get_collection_round_steps(env_spec.env_id), env_spec.gradient_updates_per_round


def run_single_experiment(run_config: RunConfig):
    run_dir = Path(run_config.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    random.seed(run_config.seed)
    np.random.seed(run_config.seed)

    env_spec = ENV_SPECS[run_config.env_id]
    frame_stack = env_spec.frame_stack

    env = make_online_env(
        run_config.env_id,
        frame_stack=frame_stack,
        coord_rounding_decimals=run_config.coord_rounding_decimals,
        seed=run_config.seed,
    )
    eval_env = make_online_env(
        run_config.env_id,
        frame_stack=frame_stack,
        coord_rounding_decimals=run_config.coord_rounding_decimals,
        seed=run_config.seed + 1,
    )

    config = build_agent_config(run_config.agent_id, run_config.env_id)
    agent_class = agent_classes[run_config.agent_id]
    config = _finalize_agent_config(run_config.env_id, config, env)
    observation_normalizer = _maybe_load_observation_normalizer(run_config.env_id, env, run_dir)
    train_interval, num_epochs = _resolve_training_schedule(run_config, env_spec)

    initial_observation, _ = env.reset(seed=run_config.seed)
    observation = _normalize_observation(observation_normalizer, initial_observation)
    example_transition = dict(
        observations=observation,
        actions=env.action_space.sample(),
        rewards=0.0,
        masks=1.0,
        next_observations=observation,
    )
    if agent_class.uses_latents:
        example_transition['latents'] = np.zeros(config['latent_dim'], dtype=np.float32)

    replay_buffer = ReplayBuffer.create(example_transition, size=env_spec.buffer_size)
    replay_buffer.return_next_actions = agent_class.needs_next_actions

    example_batch = jax.tree_util.tree_map(lambda value: np.asarray(value)[None], example_transition)
    agent = agent_class.create(run_config.seed, example_batch, config)

    (run_dir / 'run_config.json').write_text(json.dumps(_json_ready(asdict(run_config)), indent=2))
    (run_dir / 'agent_config.json').write_text(json.dumps(_json_ready(config), indent=2))

    wandb_logger = WandbLogger(
        enabled=run_config.wandb_enabled,
        project=run_config.wandb_project,
        entity=run_config.wandb_entity,
        group=run_config.wandb_group,
        name=run_config.wandb_name,
        tags=list(run_config.wandb_tags),
        mode=run_config.wandb_mode,
        run_dir=run_dir,
        config={
            'run': _json_ready(asdict(run_config)),
            'agent': _json_ready(config),
        },
    )
    train_logger = CompositeLogger(CsvLogger(run_dir / 'train.csv'), wandb_logger)
    eval_logger = CompositeLogger(CsvLogger(run_dir / 'eval.csv'), wandb_logger)

    first_time = time.time()
    last_time = time.time()
    expl_rng = jax.random.PRNGKey(run_config.seed)
    expl_metrics = {}
    update_info = None

    def sample_episode_latent():
        nonlocal expl_rng
        if not agent.uses_latents:
            return None
        expl_rng, latent_rng = jax.random.split(expl_rng)
        return np.array(agent.sample_latents(1, seed=latent_rng).squeeze(0))

    latent = sample_episode_latent()
    random_action_warmup = bool(config.get('random_action_warmup', not agent_class.uses_latents))

    for step in tqdm.tqdm(range(1, run_config.train_steps + 1), smoothing=0.1, dynamic_ncols=True):
        if step < run_config.seed_steps and random_action_warmup:
            action = env.action_space.sample()
        else:
            expl_rng, action_rng = jax.random.split(expl_rng)
            action = agent.sample_actions(observations=observation, latents=latent, seed=action_rng)
        action = np.array(action)

        next_raw_observation, reward, terminated, truncated, info = env.step(action)
        next_observation = _normalize_observation(observation_normalizer, next_raw_observation)
        transition = dict(
            observations=observation,
            actions=action,
            rewards=reward,
            masks=float(not terminated),
            next_observations=next_observation,
        )
        if agent.uses_latents:
            transition['latents'] = latent
        replay_buffer.add_transition(transition)
        observation = next_observation

        if terminated or truncated:
            expl_metrics = {f'exploration/{key}': value for key, value in flatten_scalars(info).items()}
            reset_observation, _ = env.reset()
            observation = _normalize_observation(observation_normalizer, reset_observation)
            latent = sample_episode_latent()

        training_steps_since_seed = step - run_config.seed_steps
        should_update = (
            replay_buffer.size >= max(run_config.seed_steps, config['batch_size'])
            and training_steps_since_seed > 0
            and training_steps_since_seed % train_interval == 0
        )
        if should_update:
            for _ in range(num_epochs):
                batch = replay_buffer.sample(config['batch_size'])
                agent, update_info = agent.update(batch)

        if step % run_config.log_interval == 0 and update_info is not None:
            train_metrics = {f'training/{key}': float(np.asarray(value)) for key, value in update_info.items()}
            train_metrics['time/epoch_time'] = (time.time() - last_time) / run_config.log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            train_metrics.update(expl_metrics)
            train_logger.log(train_metrics, step=step)
            last_time = time.time()

        should_eval = step % run_config.eval_interval == 0 or step == run_config.train_steps
        if should_eval:
            eval_metrics = {}
            eval_info, trajs, _ = evaluate(
                agent=agent,
                env=eval_env,
                render_env=None,
                num_eval_episodes=run_config.eval_episodes,
                num_video_episodes=0,
                eval_temperature=run_config.eval_temperature,
                observation_normalizer=observation_normalizer,
            )
            eval_metrics.update({f'evaluation/{key}': value for key, value in eval_info.items()})
            eval_metrics.update(
                {
                    f'evaluation/{key}': value
                    for key, value in compute_pretraining_metrics(
                        trajs,
                        env_name=run_config.env_id,
                        coord_rounding_decimals=run_config.coord_rounding_decimals,
                    ).items()
                }
            )
            eval_logger.log(eval_metrics, step=step)

    train_logger.close()
    eval_logger.close()
    env.close()
    eval_env.close()
