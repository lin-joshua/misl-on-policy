import json
import math
import os
import random
import glob
import time
from collections import defaultdict
from functools import partial

import gymnasium
import jax
import numpy as np
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.online_env_utils import make_online_env
from utils.datasets import ReplayBuffer
from utils.flax_utils import restore_agent, save_agent
from utils.log_utils import (
    CsvLogger,
    get_coverage_fig,
    get_exp_name,
    get_flag_dict,
    get_wandb_video,
    setup_wandb,
)
from utils.state_normalizer import RunningMeanStd

FLAGS = flags.FLAGS

flags.DEFINE_integer('enable_wandb', 1, 'Whether to use wandb.')
flags.DEFINE_string('wandb_run_group', 'MISL', 'Run group.')
flags.DEFINE_string('wandb_mode', 'offline', 'Wandb mode.')
flags.DEFINE_string('wandb_run_id', None, 'W&B run id to resume into (optional).')
flags.DEFINE_string('wandb_resume', 'allow', 'W&B resume mode when wandb_run_id is set.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string(
    'env_name',
    'online-ant-v0',
    'Environment name. (online-ant-v0, online-humanoid-v0, cube-single, visual-cube-single, etc.)',
)
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')

# Protocol: collect trajectories in parallel workers, then run fixed updates per round.
flags.DEFINE_integer('seed_steps', 10000, 'Number of seed steps before using policy actions.')
flags.DEFINE_integer('train_steps', 1000000, 'Total number of environment steps.')
flags.DEFINE_integer('num_workers', 8, 'Number of concurrent environment workers on one machine.')
flags.DEFINE_integer('collection_horizon', 200, 'Per-trajectory horizon used during collection rounds.')
flags.DEFINE_integer('trajectories_per_round', 8, 'Number of trajectories collected per round.')
flags.DEFINE_integer(
    'updates_per_round',
    -1,
    'Gradient updates per collection round. -1 selects env-specific defaults: 50 (ant), 200 (humanoid).',
)

flags.DEFINE_integer('buffer_size', 10000000, 'Replay buffer size.')
flags.DEFINE_integer('coord_rounding_decimals', 2, 'Rounding decimals for state coverage metrics.')
flags.DEFINE_integer('log_interval', 10000, 'Logging interval in environment steps.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval in environment steps.')
flags.DEFINE_integer('save_interval', 100000, 'Checkpoint interval in environment steps.')

flags.DEFINE_integer('eval_episodes', 48, 'Number of eval episodes (policy coverage uses union over these).')
flags.DEFINE_float('eval_temperature', 0, 'Actor temperature for evaluation (0 = deterministic).')
flags.DEFINE_integer('video_episodes', 0, 'Number of video episodes.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')
flags.DEFINE_integer('visualize_coverage', 1, 'Whether to visualize coverage trajectories.')

flags.DEFINE_float('p_aug', None, 'Probability of applying image augmentation.')
flags.DEFINE_integer('frame_stack', None, 'Number of frames to stack.')
flags.DEFINE_bool('use_async_vector_env', True, 'Use AsyncVectorEnv (False uses SyncVectorEnv).')

config_flags.DEFINE_config_file('agent', 'agents/csf.py', lock_config=False)


def _default_updates_per_round(env_name: str) -> int:
    if 'humanoid' in env_name:
        return 200
    if 'ant' in env_name:
        return 50
    return 50


def _next_interval_step(current_step: int, interval: int) -> int:
    if interval <= 0:
        return current_step + 1
    return ((current_step // interval) + 1) * interval


def _infer_wandb_run_id_from_restore_path(restore_path: str):
    """Infer previous W&B run id from a restore directory."""
    if not restore_path:
        return None
    candidates = glob.glob(restore_path)
    if len(candidates) != 1:
        return None
    wandb_dir = os.path.join(candidates[0], 'wandb')
    if not os.path.isdir(wandb_dir):
        return None
    run_dirs = []
    for name in os.listdir(wandb_dir):
        path = os.path.join(wandb_dir, name)
        if not os.path.isdir(path):
            continue
        if name.startswith('offline-run-') or name.startswith('run-'):
            run_dirs.append(path)
    if not run_dirs:
        return None
    latest = max(run_dirs, key=os.path.getmtime)
    run_name = os.path.basename(latest)
    if '-' not in run_name:
        return None
    return run_name.rsplit('-', 1)[-1]


def _compute_policy_state_coverage(trajs, env_name: str) -> float:
    """Compute METRA-style policy coverage from union of binned trajectory coordinates."""
    coords_list = []
    for traj in trajs:
        coords = np.asarray(traj.get('coord', []))
        if coords.size == 0:
            continue
        coords_list.append(coords)

    if not coords_list:
        return 0.0

    coords = np.concatenate(coords_list, axis=0)

    # METRA-style binning choice for locomotion tasks.
    if 'halfcheetah' in env_name:
        coords = coords[:, :1]
    else:
        coords = coords[:, :2]

    bins = np.floor(coords).astype(np.int32)
    unique_bins = np.unique(bins, axis=0)
    return float(len(unique_bins))


def _mean_dict(dict_of_lists):
    result = {}
    for key, values in dict_of_lists.items():
        if len(values) == 0:
            continue
        result[key] = float(np.mean(np.asarray(values)))
    return result


def flatten(d, parent_key='', sep='.'):
    """Flatten a nested dictionary."""
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if hasattr(v, 'items'):
            items.extend(flatten(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def _make_single_env_worker(
    env_name,
    frame_stack,
    coord_rounding_decimals,
    collection_horizon,
    height=None,
    width=None,
):
    return make_online_env(
    env_name,
    frame_stack=frame_stack,
    coord_rounding_decimals=coord_rounding_decimals,
    height=height,
    width=width,
    max_episode_steps=collection_horizon,
    )


def main(_):
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    config = FLAGS.agent
    if config['agent_name'] != 'csf':
        raise ValueError('main_online_csf_parallel.py is CSF-specific. Use --agent=agents/csf.py.')

    exp_name = get_exp_name(FLAGS.seed)
    FLAGS.save_dir = os.path.join(FLAGS.save_dir, FLAGS.wandb_run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    if FLAGS.enable_wandb:
        wandb_run_id = FLAGS.wandb_run_id
        if wandb_run_id is None and FLAGS.restore_path is not None:
            wandb_run_id = _infer_wandb_run_id_from_restore_path(FLAGS.restore_path)
            if wandb_run_id is not None:
                print(f'Inferred wandb_run_id={wandb_run_id} from restore_path.')
        setup_wandb(
            wandb_output_dir=FLAGS.save_dir,
            project='misl',
            group=FLAGS.wandb_run_group,
            name=exp_name,
            mode=FLAGS.wandb_mode,
            run_id=wandb_run_id,
            resume=FLAGS.wandb_resume if wandb_run_id is not None else None,
        )

    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    env_fn = partial(
        _make_single_env_worker,
        FLAGS.env_name,
        FLAGS.frame_stack,
        FLAGS.coord_rounding_decimals,
        FLAGS.collection_horizon,
        height=None,
        width=None,
    )
    env_fns = [env_fn for _ in range(FLAGS.num_workers)]
    if FLAGS.use_async_vector_env:
        # Avoid fork-related deadlocks with multithreaded JAX runtimes.
        env = gymnasium.vector.AsyncVectorEnv(env_fns, context='spawn')
    else:
        env = gymnasium.vector.SyncVectorEnv(env_fns)

    eval_env = _make_single_env_worker(
        FLAGS.env_name,
        FLAGS.frame_stack,
        FLAGS.coord_rounding_decimals,
        FLAGS.collection_horizon,
        height=None,
        width=None,
    )
    render_env = _make_single_env_worker(
        FLAGS.env_name,
        FLAGS.frame_stack,
        FLAGS.coord_rounding_decimals,
        FLAGS.collection_horizon,
        height=200,
        width=200,
    )

    ob, _ = env.reset(seed=FLAGS.seed)

    use_state_normalizer = ('ant' in FLAGS.env_name or 'humanoid' in FLAGS.env_name) and FLAGS.frame_stack is None
    obs_rms = RunningMeanStd(shape=np.asarray(ob[0]).shape) if use_state_normalizer else None
    if obs_rms is not None:
        obs_rms.update(ob)
        ob_policy = obs_rms.normalize(ob)
    else:
        ob_policy = ob

    example_transition = dict(
        observations=np.asarray(ob_policy[0]),
        actions=np.asarray(env.single_action_space.sample()),
        rewards=0.0,
        masks=1.0,
        next_observations=np.asarray(ob_policy[0]),
        latents=np.zeros(config['latent_dim']),
    )
    replay_buffer = ReplayBuffer.create(example_transition, size=FLAGS.buffer_size)
    replay_buffer.p_aug = FLAGS.p_aug

    example_batch = jax.tree_util.tree_map(lambda x: np.asarray(x)[None], example_transition)
    agent_class = agents[config['agent_name']]
    agent = agent_class.create(FLAGS.seed, example_batch, config)

    if FLAGS.restore_path is not None:
        if FLAGS.restore_epoch is None:
            raise ValueError('--restore_epoch is required when --restore_path is set.')
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)

    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    first_time = time.time()
    last_time = time.time()

    updates_per_round = FLAGS.updates_per_round
    if updates_per_round <= 0:
        updates_per_round = _default_updates_per_round(FLAGS.env_name)

    round_env_steps = FLAGS.trajectories_per_round * FLAGS.collection_horizon

    expl_rng = jax.random.PRNGKey(FLAGS.seed)
    expl_rng, latent_rng = jax.random.split(expl_rng)
    latents = agent.sample_latents(FLAGS.num_workers, seed=latent_rng)
    latents = np.asarray(latents).copy()

    ob = np.asarray(ob)

    global_step = 0
    step_offset = int(FLAGS.restore_epoch) if FLAGS.restore_epoch is not None else 0
    next_log_step = _next_interval_step(step_offset, FLAGS.log_interval)
    next_eval_step = _next_interval_step(step_offset, FLAGS.eval_interval)
    next_save_step = _next_interval_step(step_offset, FLAGS.save_interval)
    update_info = None
    expl_metrics_acc = defaultdict(list)

    progress_bar = tqdm.tqdm(total=FLAGS.train_steps, smoothing=0.1, dynamic_ncols=True)
    evaluate_fn = None

    while global_step < FLAGS.train_steps:
        # ----- Collection round -----
        collected_steps = 0
        target_vector_steps = int(math.ceil(round_env_steps / FLAGS.num_workers))

        for _ in range(target_vector_steps):
            if global_step >= FLAGS.train_steps:
                break

            if global_step < FLAGS.seed_steps:
                actions = env.action_space.sample()
            else:
                expl_rng, action_rng = jax.random.split(expl_rng)
                actions = agent.sample_actions(observations=ob_policy, latents=latents, seed=action_rng)

            actions = np.asarray(actions)
            next_ob, rewards, terminated, truncated, infos = env.step(actions)

            next_ob = np.asarray(next_ob)
            if obs_rms is not None:
                obs_rms.update(next_ob)
                next_ob_policy = obs_rms.normalize(next_ob)
            else:
                next_ob_policy = next_ob
            rewards = np.asarray(rewards)
            terminated = np.asarray(terminated)
            truncated = np.asarray(truncated)
            done = np.logical_or(terminated, truncated)

            final_obs = infos.get('final_observation', None)
            final_obs_mask = infos.get('_final_observation', None)

            for idx in range(FLAGS.num_workers):
                if global_step >= FLAGS.train_steps:
                    break

                next_ob_i = next_ob[idx]
                if done[idx] and final_obs is not None and final_obs_mask is not None and bool(final_obs_mask[idx]):
                    next_ob_i = final_obs[idx]

                replay_buffer.add_transition(
                    dict(
                        observations=np.asarray(ob_policy[idx]),
                        actions=np.asarray(actions[idx]),
                        rewards=float(rewards[idx]),
                        masks=float(not bool(terminated[idx])),
                        next_observations=np.asarray(next_ob_policy[idx] if next_ob_i is next_ob[idx] else obs_rms.normalize(np.asarray(next_ob_i)) if obs_rms is not None else np.asarray(next_ob_i)),
                        latents=np.asarray(latents[idx]),
                    )
                )

                global_step += 1
                collected_steps += 1
                progress_bar.update(1)

            if done.any():
                final_infos = infos.get('final_info', None)
                final_info_mask = infos.get('_final_info', None)

                for idx in np.where(done)[0]:
                    if (
                        final_infos is not None
                        and final_info_mask is not None
                        and bool(final_info_mask[idx])
                        and final_infos[idx] is not None
                    ):
                        for key, val in flatten(final_infos[idx]).items():
                            expl_metrics_acc[f'exploration/{key}'].append(val)

                    expl_rng, latent_rng = jax.random.split(expl_rng)
                    latents[idx] = np.asarray(agent.sample_latents(1, seed=latent_rng).squeeze(0))

            ob = next_ob
            ob_policy = next_ob_policy

            if collected_steps >= round_env_steps:
                break

        if replay_buffer.size < max(FLAGS.seed_steps, config['batch_size']):
            continue

        # ----- Fixed updates per round -----
        for _ in range(updates_per_round):
            batch = replay_buffer.sample(config['batch_size'])
            agent, update_info = agent.update(batch)

        # ----- Logging -----
        current_step = step_offset + global_step
        if current_step >= next_log_step and update_info is not None:
            train_metrics = {f'training/{k}': v for k, v in update_info.items()}
            train_metrics['training/updates_per_round'] = updates_per_round
            train_metrics['training/round_collected_steps'] = collected_steps
            train_metrics['time/epoch_time'] = (
                time.time() - last_time
            ) / max(1, current_step - (next_log_step - FLAGS.log_interval))
            train_metrics['time/total_time'] = time.time() - first_time
            train_metrics.update(_mean_dict(expl_metrics_acc))
            expl_metrics_acc.clear()

            last_time = time.time()
            if FLAGS.enable_wandb:
                wandb.log(train_metrics, step=current_step)
            train_logger.log(train_metrics, step=current_step)

            while next_log_step <= current_step:
                next_log_step += FLAGS.log_interval

        # ----- Evaluation -----
        if current_step >= next_eval_step:
            if evaluate_fn is None:
                from utils.evaluation import evaluate as evaluate_fn

            eval_metrics = {}
            eval_info, trajs, renders = evaluate_fn(
                agent=agent,
                env=eval_env,
                render_env=render_env,
                config=config,
                num_eval_episodes=FLAGS.eval_episodes,
                num_video_episodes=FLAGS.video_episodes,
                video_frame_skip=FLAGS.video_frame_skip,
                eval_temperature=FLAGS.eval_temperature,
                obs_normalizer=obs_rms,
            )
            eval_metrics.update({f'evaluation/{k}': v for k, v in eval_info.items()})
            eval_metrics['evaluation/policy_state_coverage'] = _compute_policy_state_coverage(trajs, FLAGS.env_name)

            if FLAGS.video_episodes > 0:
                video = get_wandb_video(renders=renders)
                eval_metrics['video'] = video

            if FLAGS.visualize_coverage:
                coverage_fig = get_coverage_fig(trajs)
                eval_metrics['coverage'] = coverage_fig

            if FLAGS.enable_wandb:
                wandb.log(eval_metrics, step=current_step)
            eval_logger.log(eval_metrics, step=current_step)

            while next_eval_step <= current_step:
                next_eval_step += FLAGS.eval_interval

        # ----- Checkpoint -----
        if current_step >= next_save_step:
            save_agent(agent, FLAGS.save_dir, current_step)
            while next_save_step <= current_step:
                next_save_step += FLAGS.save_interval

    progress_bar.close()
    train_logger.close()
    eval_logger.close()
    env.close()
    eval_env.close()
    render_env.close()


if __name__ == '__main__':
    app.run(main)
