from __future__ import annotations

from dataclasses import asdict, dataclass
from functools import partial
import json
from pathlib import Path
import random
import time

import gymnasium
import jax
import numpy as np
import tqdm

from agents import agents as agent_classes
from benchmark.registry import ENV_SPECS, build_agent_config, get_updates_per_env_step
from benchmark.trajectory_plotting import save_skill_trajectory_plot
from envs.online_env_utils import make_online_env
from utils.aux_replay import AuxiliaryReplayBuffer, quantize_coverage_bin
from utils.datasets import ReplayBuffer
from utils.evaluation import evaluate, flatten_scalars
from utils.log_utils import CompositeLogger, CsvLogger, WandbLogger
from utils.pretraining_metrics import compute_pretraining_metrics
from utils.state_normalizer import (
    OnlineObservationNormalizer,
    OnlineRewardNormalizer,
    load_normalizer_preset,
    should_normalize_observations,
)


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
    agent_config_overrides: dict[str, Any] | None = None


@dataclass(frozen=True)
class UpdateSchedule:
    updates_per_step: float | None = None
    train_interval: int | None = None
    num_epochs: int = 1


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


def _normalize_observation(observation_normalizer, observation, *, update: bool = False):
    observation = np.asarray(observation)
    if observation_normalizer is None:
        return observation
    if isinstance(observation_normalizer, OnlineObservationNormalizer):
        return observation_normalizer.normalize(observation, update=update)
    return observation_normalizer.normalize(observation)


def _mutable_array(value):
    array = np.array(value, copy=True)
    if not array.flags.writeable:
        array = array.copy()
    return array


def _mean_dict(dict_of_lists):
    result = {}
    for key, values in dict_of_lists.items():
        if values:
            result[key] = float(np.mean(np.asarray(values)))
    return result


def _unbatch_vector_info(info, worker_idx):
    if not isinstance(info, dict):
        return info[worker_idx] if isinstance(info, np.ndarray) and info.shape[:1] else info

    unbatched = {}
    for key, value in info.items():
        if key.startswith('_'):
            continue
        mask = info.get(f'_{key}')
        if mask is not None and not bool(np.asarray(mask)[worker_idx]):
            continue
        if isinstance(value, dict):
            unbatched[key] = _unbatch_vector_info(value, worker_idx)
        else:
            value_array = np.asarray(value)
            if value_array.shape[:1] and len(value_array) > worker_idx:
                unbatched[key] = value[worker_idx]
            else:
                unbatched[key] = value
    return unbatched


def _get_vector_info_value(infos, key, worker_idx):
    value = infos.get(key)
    if value is None:
        return None
    mask = infos.get(f'_{key}')
    if mask is not None and not bool(np.asarray(mask)[worker_idx]):
        return None
    if isinstance(value, dict):
        return _unbatch_vector_info(value, worker_idx)
    return value[worker_idx]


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


def _resolve_observation_normalizer_mode(run_config: RunConfig, config):
    if not bool(config.get('normalize_observations', True)):
        return 'none'
    mode = config.get('observation_normalizer_mode')
    if mode is not None:
        return mode
    if run_config.agent_id == 'ppo' and run_config.env_id == 'ant':
        return 'online'
    return 'preset'


def _maybe_create_online_observation_normalizer(run_config: RunConfig, env, config, run_dir: Path):
    use_online_normalizer = (
        _resolve_observation_normalizer_mode(run_config, config) == 'online'
        and should_normalize_observations(env.observation_space.shape)
    )
    if not use_online_normalizer:
        return None

    normalizer = OnlineObservationNormalizer(
        shape=tuple(env.observation_space.shape),
        clip_value=float(config.get('clip_observations', 10.0)),
    )
    metadata = {
        'type': 'online',
        'agent_id': run_config.agent_id,
        'env_id': run_config.env_id,
        'observation_shape': list(env.observation_space.shape),
        'mode': 'online',
    }
    _persist_online_observation_normalizer(run_dir, normalizer, metadata)
    return normalizer


def _persist_online_observation_normalizer(run_dir: Path, normalizer, metadata: dict):
    if not isinstance(normalizer, OnlineObservationNormalizer):
        return
    payload = dict(metadata)
    payload.update(normalizer.to_dict())
    (run_dir / 'observation_normalizer.json').write_text(json.dumps(_json_ready(payload), indent=2))


def _resolve_training_schedule(run_config: RunConfig, env_spec):
    if run_config.train_interval != 1 or run_config.num_epochs != 1:
        return UpdateSchedule(train_interval=run_config.train_interval, num_epochs=run_config.num_epochs)
    return UpdateSchedule(updates_per_step=get_updates_per_env_step(env_spec.env_id))


def _use_episode_skill_treatment_for_on_policy_latents(config) -> bool:
    return bool(config.get('use_csf_skill_treatment', False))


def _use_csf_ppo_aux_replay(run_config: RunConfig, config) -> bool:
    return run_config.agent_id == 'csf_ppo' and config.get('aux_replay_mode', 'none') != 'none'


def _make_csf_ppo_aux_replay_example_transition(env_id: str, observation, action, latent_dim: int):
    coverage_coords = np.zeros(2 if env_id == 'ant' else 1, dtype=np.float32)
    return {
        'observations': np.asarray(observation, dtype=np.float32),
        'next_observations': np.asarray(observation, dtype=np.float32),
        'actions': np.asarray(action, dtype=np.float32),
        'critic_actions': np.asarray(action, dtype=np.float32),
        'masks': np.array(1.0, dtype=np.float32),
        'latents': np.zeros(latent_dim, dtype=np.float32),
        'coverage_coords': coverage_coords,
        'coverage_bin': quantize_coverage_bin(env_id, coverage_coords),
    }


def _make_env_factory(env_id, frame_stack, coord_rounding_decimals, seed, agent_id=None, env_options=None):
    return partial(
        make_online_env,
        env_name=env_id,
        frame_stack=frame_stack,
        coord_rounding_decimals=coord_rounding_decimals,
        seed=seed,
        agent_id=agent_id,
        env_options=env_options,
    )


def _make_vector_env(
    env_id,
    *,
    frame_stack,
    coord_rounding_decimals,
    base_seed,
    num_workers,
    vectorization_mode,
    agent_id=None,
    env_options=None,
):
    env_fns = [
        _make_env_factory(
            env_id,
            frame_stack=frame_stack,
            coord_rounding_decimals=coord_rounding_decimals,
            seed=base_seed + worker_idx,
            agent_id=agent_id,
            env_options=env_options,
        )
        for worker_idx in range(num_workers)
    ]

    vector_kwargs = {
        'copy': False,
        'autoreset_mode': gymnasium.vector.AutoresetMode.SAME_STEP,
    }
    if vectorization_mode == 'async':
        return gymnasium.vector.AsyncVectorEnv(env_fns, shared_memory=True, context='spawn', **vector_kwargs)
    if vectorization_mode == 'sync':
        return gymnasium.vector.SyncVectorEnv(env_fns, **vector_kwargs)
    raise ValueError(f'Unsupported vectorization mode `{vectorization_mode}`.')


def _resolve_on_policy_num_envs(requested_num_envs: int, train_steps: int) -> int:
    max_num_envs = max(1, min(int(requested_num_envs), int(train_steps)))
    for candidate in range(max_num_envs, 0, -1):
        if train_steps % candidate == 0:
            return candidate
    return 1


def _estimate_total_minibatch_updates(train_steps: int, config) -> int:
    steps_per_rollout = max(1, int(config['num_envs']) * int(config['rollout_steps']))
    total_rollouts = max(1, int(np.ceil(train_steps / steps_per_rollout)))
    return total_rollouts * int(config['update_epochs']) * int(config['num_minibatches'])


def _estimate_total_latent_on_policy_updates(train_steps: int, config) -> int:
    steps_per_rollout = max(1, int(config['num_skill_rollouts']) * int(config['rollout_horizon']))
    total_rollouts = max(1, int(np.ceil(train_steps / steps_per_rollout)))
    return total_rollouts * int(config['update_epochs']) * int(config['num_minibatches'])


def _resolve_env_options(config):
    options = {}
    if 'rollout_horizon' in config:
        options['rollout_horizon'] = int(config['rollout_horizon'])
    if 'ant_legacy_reward_override' in config:
        options['ant_legacy_reward_override'] = bool(config['ant_legacy_reward_override'])
    if 'reset_position_noise_base_scale' in config:
        options['reset_position_noise_base_scale'] = float(config['reset_position_noise_base_scale'])
    if 'reset_position_noise_target_scale' in config:
        options['reset_position_noise_target_scale'] = float(config['reset_position_noise_target_scale'])
    if 'reset_position_noise_target_step' in config:
        options['reset_position_noise_target_step'] = float(config['reset_position_noise_target_step'])
    return options or None


def _set_reset_noise_step(env, step: int | float):
    step_value = float(step)
    env_call = getattr(env, 'call', None)
    if callable(env_call):
        try:
            env_call('set_reset_noise_step', step_value)
            return
        except (AttributeError, TypeError, ValueError, NotImplementedError):
            pass
    setter = getattr(env, 'set_reset_noise_step', None)
    if callable(setter):
        setter(step_value)


def _log_eval_metrics(
    run_config: RunConfig,
    agent,
    eval_env,
    eval_logger,
    observation_normalizer,
    step: int,
    env_options=None,
):
    _set_reset_noise_step(eval_env, step)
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
    # Keep the benchmark eval logs focused on the canonical aggregate coverage
    # metrics. The env wrapper's per-episode `state_coverage` uses different
    # semantics and is easy to confuse with `pretraining.num_unique_states`.
    eval_info = {
        key: value
        for key, value in eval_info.items()
        if key != 'episode.state_coverage'
    }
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
    if getattr(agent, 'uses_latents', False):
        save_skill_trajectory_plot(
            run_dir=run_config.run_dir,
            env_id=run_config.env_id,
            agent_id=run_config.agent_id,
            trajs=trajs,
            step=step,
            env_options=env_options,
            coord_rounding_decimals=run_config.coord_rounding_decimals,
        )


def _run_on_policy_experiment(
    *,
    run_config: RunConfig,
    env_spec,
    env,
    eval_env,
    agent,
    config,
    observation_normalizer,
    train_logger,
    rollout_logger,
    eval_logger,
    env_options,
    eval_env_options=None,
):
    use_latent_on_policy = bool(agent.uses_latents)
    if use_latent_on_policy:
        num_envs = int(config['num_skill_rollouts'])
        rollout_steps = int(config['rollout_horizon'])
    else:
        num_envs = int(config['num_envs'])
        rollout_steps = int(config['rollout_steps'])
    use_aux_replay = use_latent_on_policy and _use_csf_ppo_aux_replay(run_config, config)

    reward_normalizer = None
    if config.get('normalize_rewards', True):
        reward_normalizer = OnlineRewardNormalizer(
            num_envs=num_envs,
            gamma=float(config['discount']),
            clip_value=float(config.get('clip_rewards', 10.0)),
        )

    collection_env = _make_vector_env(
        run_config.env_id,
        frame_stack=env_spec.frame_stack,
        coord_rounding_decimals=run_config.coord_rounding_decimals,
        base_seed=run_config.seed,
        num_workers=num_envs,
        vectorization_mode=env_spec.vectorization_mode,
        agent_id=run_config.agent_id,
        env_options=env_options,
    )
    action_space = getattr(collection_env, 'single_action_space', env.action_space)
    raw_observations, _ = collection_env.reset(seed=[run_config.seed + worker_idx for worker_idx in range(num_envs)])
    observations = _normalize_observation(observation_normalizer, raw_observations, update=True)
    next_dones = np.zeros(num_envs, dtype=np.float32)
    aux_replay_buffer = None
    if use_aux_replay:
        aux_example_transition = _make_csf_ppo_aux_replay_example_transition(
            run_config.env_id,
            observations[0],
            np.zeros(action_space.shape[-1], dtype=np.float32),
            int(config['latent_dim']),
        )
        aux_replay_buffer = AuxiliaryReplayBuffer.create(
            aux_example_transition,
            size=int(config['aux_replay_size']),
            env_id=run_config.env_id,
            mode=config['aux_replay_mode'],
            priority_alpha=float(config['aux_replay_priority_alpha']),
            priority_epsilon=float(config['aux_replay_priority_epsilon']),
        )
    warm_start_target_steps = min(run_config.train_steps, int(config.get('warm_start_steps', 0))) if use_aux_replay else 0
    if warm_start_target_steps > 0 and config.get('warm_start_policy', 'random') != 'random':
        raise ValueError(
            f"Unsupported csf_ppo warm-start policy `{config.get('warm_start_policy')}`. "
            "Only `random` is implemented."
        )

    progress_bar = tqdm.tqdm(total=run_config.train_steps, smoothing=0.1, dynamic_ncols=True)
    expl_rng = jax.random.PRNGKey(run_config.seed)
    first_time = time.time()
    last_time = time.time()
    expl_metrics_acc = {}
    global_step = 0
    completed_ppo_updates = 0
    next_log_step = run_config.log_interval
    next_eval_step = run_config.eval_interval
    total_rollouts = max(1, int(np.ceil(run_config.train_steps / max(1, num_envs * rollout_steps))))
    use_episode_skill_treatment = use_latent_on_policy and _use_episode_skill_treatment_for_on_policy_latents(config)
    latents = None
    if use_episode_skill_treatment:
        expl_rng, latent_rng = jax.random.split(expl_rng)
        latents = _mutable_array(agent.sample_latents(num_envs, seed=latent_rng))

    def add_exploration_metrics(info):
        for key, value in flatten_scalars(info).items():
            expl_metrics_acc.setdefault(f'exploration/{key}', []).append(value)

    def sample_aux_batches(num_updates: int):
        if aux_replay_buffer is None:
            return []
        if num_updates <= 0 or aux_replay_buffer.size < int(config['aux_replay_min_size']):
            return []
        return [aux_replay_buffer.sample(int(config['aux_replay_batch_size'])) for _ in range(num_updates)]

    try:
        while global_step < run_config.train_steps:
            is_warm_start_phase = warm_start_target_steps > global_step
            if is_warm_start_phase and warm_start_target_steps - global_step < num_envs:
                warm_start_target_steps = global_step
                is_warm_start_phase = False

            phase_limit = warm_start_target_steps if is_warm_start_phase else run_config.train_steps
            remaining_steps = phase_limit - global_step
            current_rollout_steps = min(rollout_steps, remaining_steps // num_envs)
            if current_rollout_steps <= 0:
                break
            run_ppo = not is_warm_start_phase
            need_rollout_update_batch = (not use_aux_replay) or run_ppo

            obs_buffer = np.zeros((current_rollout_steps, num_envs, *observations.shape[1:]), dtype=np.float32)
            next_obs_buffer = np.zeros_like(obs_buffer)
            actions_buffer = np.zeros((current_rollout_steps, num_envs, action_space.shape[-1]), dtype=np.float32)
            critic_actions_buffer = np.zeros_like(actions_buffer) if use_latent_on_policy else None
            dones_buffer = np.zeros((current_rollout_steps, num_envs), dtype=np.float32)
            rollout_dones_buffer = np.zeros((current_rollout_steps, num_envs), dtype=np.float32)
            masks_buffer = np.zeros((current_rollout_steps, num_envs), dtype=np.float32)
            log_probs_buffer = None
            values_buffer = None
            intrinsic_rewards_buffer = None
            if need_rollout_update_batch:
                log_probs_buffer = np.zeros((current_rollout_steps, num_envs), dtype=np.float32)
                values_buffer = np.zeros((current_rollout_steps, num_envs), dtype=np.float32)
                intrinsic_rewards_buffer = np.zeros((current_rollout_steps, num_envs), dtype=np.float32)
            if use_latent_on_policy:
                if not use_episode_skill_treatment:
                    expl_rng, latent_rng = jax.random.split(expl_rng)
                    latents = np.asarray(agent.sample_latents(num_envs, seed=latent_rng), dtype=np.float32)
                latents_buffer = np.zeros((current_rollout_steps, num_envs, latents.shape[-1]), dtype=np.float32)

            for rollout_step in range(current_rollout_steps):
                obs_buffer[rollout_step] = observations
                dones_buffer[rollout_step] = next_dones

                _set_reset_noise_step(collection_env, global_step + num_envs)
                if is_warm_start_phase:
                    raw_actions = np.asarray(collection_env.action_space.sample(), dtype=np.float32)
                    log_probs = None
                    values = None
                else:
                    expl_rng, action_rng = jax.random.split(expl_rng)
                    if use_latent_on_policy:
                        latents_buffer[rollout_step] = latents
                        actions, log_probs, values = agent.sample_actions_and_values(observations, latents, seed=action_rng)
                    else:
                        actions, log_probs, values = agent.sample_actions_and_values(observations, seed=action_rng)
                    raw_actions = np.asarray(actions, dtype=np.float32)
                if use_latent_on_policy and is_warm_start_phase:
                    latents_buffer[rollout_step] = latents
                env_actions = np.clip(raw_actions, action_space.low, action_space.high)

                actions_buffer[rollout_step] = raw_actions
                if critic_actions_buffer is not None:
                    critic_actions_buffer[rollout_step] = env_actions
                if need_rollout_update_batch:
                    log_probs_buffer[rollout_step] = np.asarray(log_probs, dtype=np.float32)
                    values_buffer[rollout_step] = np.asarray(values, dtype=np.float32)

                next_raw_observations, rewards, terminated, truncated, infos = collection_env.step(env_actions)
                next_dones = np.logical_or(terminated, truncated).astype(np.float32)
                rollout_dones_buffer[rollout_step] = next_dones
                masks_buffer[rollout_step] = 1.0 - next_dones

                if use_latent_on_policy:
                    for worker_idx in range(num_envs):
                        final_observation = _get_vector_info_value(infos, 'final_observation', worker_idx)
                        if final_observation is None:
                            final_observation = _get_vector_info_value(infos, 'final_obs', worker_idx)
                        if next_dones[worker_idx] and final_observation is not None:
                            next_obs_buffer[rollout_step, worker_idx] = _normalize_observation(
                                observation_normalizer,
                                final_observation,
                            )
                        else:
                            next_obs_buffer[rollout_step, worker_idx] = _normalize_observation(
                                observation_normalizer,
                                next_raw_observations[worker_idx],
                            )
                else:
                    rewards = np.asarray(rewards, dtype=np.float32)
                    if reward_normalizer is not None:
                        rewards = reward_normalizer.normalize(rewards, next_dones)
                    intrinsic_rewards_buffer[rollout_step] = rewards

                if use_aux_replay:
                    for worker_idx in range(num_envs):
                        coverage_coords = _get_vector_info_value(infos, 'coverage_coords', worker_idx)
                        if coverage_coords is None:
                            final_info = _get_vector_info_value(infos, 'final_info', worker_idx)
                            if isinstance(final_info, dict):
                                coverage_coords = final_info.get('coverage_coords')
                        if coverage_coords is None:
                            raise ValueError(
                                f'Missing `coverage_coords` during csf_ppo replay collection for `{run_config.env_id}`.'
                            )
                        aux_replay_buffer.add_transition(
                            {
                                'observations': obs_buffer[rollout_step, worker_idx],
                                'next_observations': next_obs_buffer[rollout_step, worker_idx],
                                'actions': actions_buffer[rollout_step, worker_idx],
                                'critic_actions': critic_actions_buffer[rollout_step, worker_idx],
                                'masks': np.asarray(masks_buffer[rollout_step, worker_idx], dtype=np.float32),
                                'latents': latents_buffer[rollout_step, worker_idx],
                                'coverage_coords': np.asarray(coverage_coords, dtype=np.float32),
                                'coverage_bin': quantize_coverage_bin(run_config.env_id, coverage_coords),
                            }
                        )

                for worker_idx in range(num_envs):
                    if not next_dones[worker_idx]:
                        continue
                    final_info = _get_vector_info_value(infos, 'final_info', worker_idx)
                    episode_info = final_info if final_info is not None else _unbatch_vector_info(infos, worker_idx)
                    add_exploration_metrics(episode_info)
                    episode_metrics = episode_info.get('episode')
                    if episode_metrics is not None:
                        rollout_logger.log(
                            {
                                'charts/episodic_return': float(np.asarray(episode_metrics.get('return', 0.0))),
                                'charts/episodic_length': float(np.asarray(episode_metrics.get('length', 0.0))),
                            },
                            step=global_step + num_envs,
                        )

                if use_episode_skill_treatment:
                    done_indices = np.flatnonzero(next_dones)
                    has_future_collection_step = (
                        rollout_step + 1 < current_rollout_steps
                        or global_step + num_envs < run_config.train_steps
                    )
                    if done_indices.size > 0 and has_future_collection_step:
                        expl_rng, latent_rng = jax.random.split(expl_rng)
                        next_episode_latents = _mutable_array(agent.sample_latents(len(done_indices), seed=latent_rng))
                        latents[done_indices] = next_episode_latents

                observations = _normalize_observation(observation_normalizer, next_raw_observations, update=True)
                global_step += num_envs
                progress_bar.update(num_envs)

            batch = None
            if use_latent_on_policy and need_rollout_update_batch:
                intrinsic_rewards = np.asarray(
                    agent.compute_intrinsic_rewards(
                        obs_buffer.reshape((-1, *obs_buffer.shape[2:])),
                        next_obs_buffer.reshape((-1, *next_obs_buffer.shape[2:])),
                        latents_buffer.reshape((-1, latents_buffer.shape[-1])),
                    ),
                    dtype=np.float32,
                )
                intrinsic_rewards_buffer = intrinsic_rewards.reshape((current_rollout_steps, num_envs))
                if reward_normalizer is not None:
                    normalized_rewards = np.zeros_like(intrinsic_rewards_buffer)
                    for rollout_step in range(current_rollout_steps):
                        normalized_rewards[rollout_step] = reward_normalizer.normalize(
                            intrinsic_rewards_buffer[rollout_step],
                            rollout_dones_buffer[rollout_step],
                        )
                    intrinsic_rewards_buffer = normalized_rewards
                expl_rng, value_rng = jax.random.split(expl_rng)
                next_values = np.asarray(agent.get_values(observations, latents, seed=value_rng), dtype=np.float32)
            elif not use_latent_on_policy:
                next_values = np.asarray(agent.get_values(observations), dtype=np.float32)

            if need_rollout_update_batch:
                advantages = np.zeros_like(intrinsic_rewards_buffer, dtype=np.float32)
                last_gae_lam = np.zeros(num_envs, dtype=np.float32)
                for rollout_step in reversed(range(current_rollout_steps)):
                    if rollout_step == current_rollout_steps - 1:
                        next_non_terminal = 1.0 - next_dones
                        next_value = next_values
                    else:
                        next_non_terminal = 1.0 - dones_buffer[rollout_step + 1]
                        next_value = values_buffer[rollout_step + 1]

                    delta = (
                        intrinsic_rewards_buffer[rollout_step]
                        + float(config['discount']) * next_value * next_non_terminal
                        - values_buffer[rollout_step]
                    )
                    last_gae_lam = (
                        delta
                        + float(config['discount'])
                        * float(config['gae_lambda'])
                        * next_non_terminal
                        * last_gae_lam
                    )
                    advantages[rollout_step] = last_gae_lam

                returns = advantages + values_buffer
                batch = {
                    'observations': obs_buffer.reshape((-1, *obs_buffer.shape[2:])),
                    'next_observations': next_obs_buffer.reshape((-1, *next_obs_buffer.shape[2:]))
                    if use_latent_on_policy
                    else obs_buffer.reshape((-1, *obs_buffer.shape[2:])),
                    'actions': actions_buffer.reshape((-1, actions_buffer.shape[-1])),
                    'log_probs': log_probs_buffer.reshape(-1),
                    'advantages': advantages.reshape(-1),
                    'returns': returns.reshape(-1),
                    'values': values_buffer.reshape(-1),
                    'intrinsic_rewards': intrinsic_rewards_buffer.reshape(-1),
                    'masks': masks_buffer.reshape(-1),
                }
                if use_latent_on_policy:
                    batch['latents'] = latents_buffer.reshape((-1, latents_buffer.shape[-1]))
                    batch['critic_actions'] = critic_actions_buffer.reshape((-1, critic_actions_buffer.shape[-1]))

            if use_aux_replay:
                repr_batches = sample_aux_batches(int(config.get('aux_repr_updates_per_rollout', 0)))
                sf_batches = sample_aux_batches(int(config.get('aux_sf_updates_per_rollout', 0)))
                agent, update_info = agent.update(
                    batch if run_ppo else None,
                    repr_batches=repr_batches,
                    sf_batches=sf_batches,
                    run_ppo=run_ppo,
                    replay_size=aux_replay_buffer.size,
                    replay_unique_bin_count=aux_replay_buffer.unique_bin_count,
                    warm_start_steps_completed=min(global_step, warm_start_target_steps),
                )
                if run_ppo:
                    completed_ppo_updates += 1
            else:
                agent, update_info = agent.update(batch)
                completed_ppo_updates += 1

            if global_step >= next_log_step:
                learning_rate = float(config['lr'])
                if config.get('anneal_lr', True):
                    if use_latent_on_policy:
                        if completed_ppo_updates > 0:
                            total_updates = max(int(config.get('total_minibatch_updates', 0)), 1)
                            completed_gradient_updates = (
                                completed_ppo_updates
                                * int(config['update_epochs'])
                                * int(config['num_minibatches'])
                            )
                            frac = 1.0 - ((completed_gradient_updates - 1) / total_updates)
                        else:
                            frac = 1.0
                    else:
                        frac = 1.0 - ((completed_ppo_updates - 1) / max(total_rollouts, 1))
                    learning_rate = max(0.0, learning_rate * frac)

                train_metrics = {f'training/{key}': float(np.asarray(value)) for key, value in update_info.items()}
                train_metrics.update(
                    {
                        'losses/value_loss': float(np.asarray(update_info.get('value_loss', 0.0))),
                        'losses/policy_loss': float(
                            np.asarray(update_info.get('policy_loss', update_info.get('actor/policy_loss', 0.0)))
                        ),
                        'losses/entropy': float(
                            np.asarray(update_info.get('entropy', update_info.get('actor/entropy', 0.0)))
                        ),
                        'losses/old_approx_kl': float(
                            np.asarray(update_info.get('old_approx_kl', update_info.get('actor/old_approx_kl', 0.0)))
                        ),
                        'losses/approx_kl': float(
                            np.asarray(update_info.get('approx_kl', update_info.get('actor/approx_kl', 0.0)))
                        ),
                        'losses/clipfrac': float(
                            np.asarray(update_info.get('clipfrac', update_info.get('actor/clipfrac', 0.0)))
                        ),
                        'losses/explained_variance': float(np.asarray(update_info.get('explained_variance', 0.0))),
                        'losses/intrinsic_reward_mean': float(np.asarray(update_info.get('intrinsic_reward_mean', 0.0))),
                    }
                )
                train_metrics['training/learning_rate'] = learning_rate
                train_metrics['charts/learning_rate'] = learning_rate
                train_metrics['time/epoch_time'] = (time.time() - last_time) / max(1, global_step - (next_log_step - run_config.log_interval))
                train_metrics['time/total_time'] = time.time() - first_time
                train_metrics['charts/SPS'] = int(global_step / max(time.time() - first_time, 1e-6))
                train_metrics.update(_mean_dict(expl_metrics_acc))
                expl_metrics_acc.clear()
                train_logger.log(train_metrics, step=global_step)
                last_time = time.time()
                while next_log_step <= global_step:
                    next_log_step += run_config.log_interval

            if global_step >= next_eval_step or global_step == run_config.train_steps:
                _log_eval_metrics(
                    run_config=run_config,
                    agent=agent,
                    eval_env=eval_env,
                    eval_logger=eval_logger,
                    observation_normalizer=observation_normalizer,
                    step=global_step,
                    env_options=eval_env_options if eval_env_options is not None else env_options,
                )
                while next_eval_step <= global_step:
                    next_eval_step += run_config.eval_interval
    finally:
        progress_bar.close()
        collection_env.close()


def run_single_experiment(run_config: RunConfig):
    run_dir = Path(run_config.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    random.seed(run_config.seed)
    np.random.seed(run_config.seed)

    env_spec = ENV_SPECS[run_config.env_id]
    frame_stack = env_spec.frame_stack
    agent_class = agent_classes[run_config.agent_id]
    config = build_agent_config(run_config.agent_id, run_config.env_id, overrides=run_config.agent_config_overrides)
    env_options = _resolve_env_options(config)
    eval_env_options = env_options

    env = make_online_env(
        run_config.env_id,
        frame_stack=frame_stack,
        coord_rounding_decimals=run_config.coord_rounding_decimals,
        seed=run_config.seed,
        agent_id=run_config.agent_id,
        env_options=env_options,
    )

    config = _finalize_agent_config(run_config.env_id, config, env)
    observation_normalizer_metadata = None
    if (
        _resolve_observation_normalizer_mode(run_config, config) == 'online'
        and should_normalize_observations(env.observation_space.shape)
    ):
        observation_normalizer_metadata = {
            'type': 'online',
            'agent_id': run_config.agent_id,
            'env_id': run_config.env_id,
            'observation_shape': list(env.observation_space.shape),
            'mode': 'online',
        }

    observation_normalizer = _maybe_create_online_observation_normalizer(run_config, env, config, run_dir)
    if observation_normalizer is None and _resolve_observation_normalizer_mode(run_config, config) == 'preset':
        observation_normalizer = _maybe_load_observation_normalizer(run_config.env_id, env, run_dir)
    if getattr(agent_class, 'is_on_policy', False):
        config = dict(config)
        if agent_class.uses_latents:
            config['num_skill_rollouts'] = _resolve_on_policy_num_envs(config['num_skill_rollouts'], run_config.train_steps)
            latent_train_steps = run_config.train_steps
            if _use_csf_ppo_aux_replay(run_config, config):
                latent_train_steps = max(0, latent_train_steps - int(config.get('warm_start_steps', 0)))
            config['total_minibatch_updates'] = (
                _estimate_total_latent_on_policy_updates(latent_train_steps, config)
                if latent_train_steps > 0
                else 0
            )
        else:
            config['num_envs'] = _resolve_on_policy_num_envs(config['num_envs'], run_config.train_steps)
            config['total_minibatch_updates'] = _estimate_total_minibatch_updates(run_config.train_steps, config)
    update_schedule = _resolve_training_schedule(run_config, env_spec)

    initial_observation, _ = env.reset(seed=run_config.seed)
    observation = _normalize_observation(observation_normalizer, initial_observation, update=True)
    example_transition = dict(
        observations=observation,
        actions=env.action_space.sample(),
        rewards=0.0,
        masks=1.0,
        next_observations=observation,
    )
    if agent_class.uses_latents:
        example_transition['latents'] = np.zeros(config['latent_dim'], dtype=np.float32)

    replay_buffer = None
    if not getattr(agent_class, 'is_on_policy', False):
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
    rollout_logger = CompositeLogger(CsvLogger(run_dir / 'rollout.csv'), wandb_logger)
    eval_logger = CompositeLogger(CsvLogger(run_dir / 'eval.csv'), wandb_logger)

    random_action_warmup = bool(config.get('random_action_warmup', not agent_class.uses_latents))

    num_workers = max(1, int(env_spec.parallel_workers))
    vectorization_mode = env_spec.vectorization_mode
    use_vector_env = num_workers > 1 and run_config.train_steps >= num_workers
    eval_workers = min(run_config.eval_episodes, num_workers)
    use_vector_eval = eval_workers > 1
    if use_vector_eval:
        eval_env = _make_vector_env(
            run_config.env_id,
            frame_stack=frame_stack,
            coord_rounding_decimals=run_config.coord_rounding_decimals,
            base_seed=run_config.seed + 1,
            num_workers=eval_workers,
            vectorization_mode=vectorization_mode,
            agent_id=run_config.agent_id,
            env_options=eval_env_options,
        )
    else:
        eval_env = make_online_env(
            run_config.env_id,
            frame_stack=frame_stack,
            coord_rounding_decimals=run_config.coord_rounding_decimals,
            seed=run_config.seed + 1,
            agent_id=run_config.agent_id,
            env_options=eval_env_options,
        )

    if getattr(agent_class, 'is_on_policy', False):
        try:
            _run_on_policy_experiment(
                run_config=run_config,
                env_spec=env_spec,
                env=env,
                eval_env=eval_env,
                agent=agent,
                config=config,
                observation_normalizer=observation_normalizer,
                train_logger=train_logger,
                rollout_logger=rollout_logger,
                eval_logger=eval_logger,
                env_options=env_options,
                eval_env_options=eval_env_options,
            )
        finally:
            _persist_online_observation_normalizer(run_dir, observation_normalizer, observation_normalizer_metadata or {})
            train_logger.close()
            rollout_logger.close()
            eval_logger.close()
            env.close()
            eval_env.close()
        return

    first_time = time.time()
    last_time = time.time()
    expl_rng = jax.random.PRNGKey(run_config.seed)
    expl_metrics_acc = {}
    update_info = None
    update_budget = 0.0

    def sample_episode_latents(batch_size):
        nonlocal expl_rng
        if not agent.uses_latents:
            return None
        expl_rng, latent_rng = jax.random.split(expl_rng)
        return _mutable_array(agent.sample_latents(batch_size, seed=latent_rng))

    def sample_actions(observations, latents, step):
        nonlocal expl_rng
        if step < run_config.seed_steps and random_action_warmup:
            if use_vector_env:
                return np.asarray(collection_env.action_space.sample())
            return np.asarray([collection_env.action_space.sample()])
        expl_rng, action_rng = jax.random.split(expl_rng)
        return np.asarray(agent.sample_actions(observations=observations, latents=latents, seed=action_rng))

    def add_exploration_metrics(info):
        for key, value in flatten_scalars(info).items():
            expl_metrics_acc.setdefault(f'exploration/{key}', []).append(value)

    def maybe_update_log_eval(step):
        nonlocal agent, update_info, last_time, update_budget
        training_steps_since_seed = step - run_config.seed_steps
        can_update = (
            replay_buffer.size >= max(run_config.seed_steps, config['batch_size'])
            and training_steps_since_seed > 0
        )
        num_updates = 0
        if can_update:
            if update_schedule.updates_per_step is not None:
                update_budget += update_schedule.updates_per_step
                num_updates = int(update_budget)
                update_budget -= num_updates
            elif training_steps_since_seed % update_schedule.train_interval == 0:
                num_updates = update_schedule.num_epochs

        for _ in range(num_updates):
            batch = replay_buffer.sample(config['batch_size'])
            agent, update_info = agent.update(batch)

        if step % run_config.log_interval == 0 and update_info is not None:
            train_metrics = {f'training/{key}': float(np.asarray(value)) for key, value in update_info.items()}
            train_metrics['time/epoch_time'] = (time.time() - last_time) / run_config.log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            train_metrics.update(_mean_dict(expl_metrics_acc))
            expl_metrics_acc.clear()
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
            if getattr(agent, 'uses_latents', False):
                save_skill_trajectory_plot(
                    run_dir=run_config.run_dir,
                    env_id=run_config.env_id,
                    agent_id=run_config.agent_id,
                    trajs=trajs,
                    step=step,
                    env_options=env_options,
                    coord_rounding_decimals=run_config.coord_rounding_decimals,
                )

    if use_vector_env:
        collection_env = _make_vector_env(
            run_config.env_id,
            frame_stack=frame_stack,
            coord_rounding_decimals=run_config.coord_rounding_decimals,
            base_seed=run_config.seed,
            num_workers=num_workers,
            vectorization_mode=vectorization_mode,
            agent_id=run_config.agent_id,
            env_options=env_options,
        )
        raw_observations, _ = collection_env.reset(seed=[run_config.seed + worker_idx for worker_idx in range(num_workers)])
        observations = _normalize_observation(observation_normalizer, raw_observations, update=True)
        latents = sample_episode_latents(num_workers)
        serial_observations = np.asarray(observation)[None]
        serial_latents = None
    else:
        collection_env = env
        observations = np.asarray(observation)[None]
        latents = sample_episode_latents(1)
        serial_observations = None
        serial_latents = None

    step = 0
    progress_bar = tqdm.tqdm(total=run_config.train_steps, smoothing=0.1, dynamic_ncols=True)
    while step < run_config.train_steps:
        if use_vector_env and run_config.train_steps - step >= num_workers:
            vector_batch_start_step = step
            _set_reset_noise_step(collection_env, step + num_workers)
            actions = sample_actions(observations, latents, step + 1)
            next_raw_observations, rewards, terminated, truncated, infos = collection_env.step(actions)
            next_observations = _normalize_observation(observation_normalizer, next_raw_observations)
            dones = np.logical_or(terminated, truncated)

            for worker_idx in range(num_workers):
                if step >= run_config.train_steps:
                    break

                final_observation = _get_vector_info_value(infos, 'final_observation', worker_idx)
                if final_observation is None:
                    final_observation = _get_vector_info_value(infos, 'final_obs', worker_idx)
                if dones[worker_idx] and final_observation is not None:
                    next_observation = _normalize_observation(observation_normalizer, final_observation)
                else:
                    next_observation = next_observations[worker_idx]

                transition = dict(
                    observations=observations[worker_idx],
                    actions=np.asarray(actions[worker_idx]),
                    rewards=float(np.asarray(rewards[worker_idx])),
                    masks=float(not bool(terminated[worker_idx])),
                    next_observations=next_observation,
                )
                if agent.uses_latents:
                    transition['latents'] = np.asarray(latents[worker_idx])
                replay_buffer.add_transition(transition)

                if dones[worker_idx]:
                    final_info = _get_vector_info_value(infos, 'final_info', worker_idx)
                    add_exploration_metrics(final_info if final_info is not None else _unbatch_vector_info(infos, worker_idx))
                    vector_steps_remaining = run_config.train_steps - (vector_batch_start_step + num_workers)
                    if agent.uses_latents and vector_steps_remaining >= num_workers:
                        latents[worker_idx] = sample_episode_latents(1).squeeze(0)

                step += 1
                progress_bar.update(1)
                maybe_update_log_eval(step)

            observations = next_observations
        else:
            if use_vector_env and serial_latents is None:
                serial_latents = sample_episode_latents(1)
            active_env = env if use_vector_env else collection_env
            active_observations = serial_observations if use_vector_env else observations
            active_latents = serial_latents if use_vector_env else latents
            _set_reset_noise_step(active_env, step + 1)
            actions = sample_actions(active_observations, active_latents, step + 1)
            action = np.asarray(actions[0])
            next_raw_observation, reward, terminated, truncated, info = active_env.step(action)
            next_observation = _normalize_observation(observation_normalizer, next_raw_observation)
            transition = dict(
                observations=active_observations[0],
                actions=action,
                rewards=reward,
                masks=float(not terminated),
                next_observations=next_observation,
            )
            if agent.uses_latents:
                transition['latents'] = np.asarray(active_latents[0])
            replay_buffer.add_transition(transition)

            if terminated or truncated:
                add_exploration_metrics(info)
                reset_observation, _ = active_env.reset()
                next_active_observations = _normalize_observation(observation_normalizer, reset_observation)[None]
                next_active_latents = sample_episode_latents(1)
            else:
                next_active_observations = next_observation[None]
                next_active_latents = active_latents

            if use_vector_env:
                serial_observations = next_active_observations
                serial_latents = next_active_latents
            else:
                observations = next_active_observations
                latents = next_active_latents

            step += 1
            progress_bar.update(1)
            maybe_update_log_eval(step)

    progress_bar.close()
    _persist_online_observation_normalizer(run_dir, observation_normalizer, observation_normalizer_metadata or {})
    train_logger.close()
    rollout_logger.close()
    eval_logger.close()
    if collection_env is not env:
        collection_env.close()
    env.close()
    eval_env.close()
