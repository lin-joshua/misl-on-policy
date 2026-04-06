import json
import os
import random
import time
from collections import defaultdict

import jax
import numpy as np
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.online_env_utils import make_online_env
from utils.evaluation import evaluate, flatten
from utils.flax_utils import restore_agent, save_agent
from utils.log_utils import (
    CsvLogger,
    get_coverage_fig,
    get_exp_name,
    get_flag_dict,
    get_wandb_video,
    setup_wandb,
)
from utils.ppo_datasets import PPORolloutBuffer, explained_variance

FLAGS = flags.FLAGS

flags.DEFINE_integer('enable_wandb', 1, 'Whether to use wandb.')
flags.DEFINE_string('wandb_run_group', 'MISL', 'Run group.')
flags.DEFINE_string('wandb_mode', 'offline', 'Wandb mode.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string(
    'env_name',
    'ant-public-repo',
    'Environment name. (ant-public-repo, online-humanoid-v0, cube-single, visual-cube-single, etc.)',
)
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')

flags.DEFINE_integer('train_steps', 1000000, 'Number of environment steps.')
flags.DEFINE_integer('rollout_steps', 2048, 'Number of on-policy environment steps per PPO update.')
flags.DEFINE_integer('num_epochs', 10, 'Number of PPO epochs per rollout.')
flags.DEFINE_integer('coord_rounding_decimals', 2, 'Rounding decimals for state coverage metrics.')
flags.DEFINE_integer('log_interval', 10000, 'Logging interval measured in environment steps.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval measured in environment steps.')
flags.DEFINE_integer('save_interval', 10000, 'Saving interval measured in environment steps.')

flags.DEFINE_integer('eval_episodes', 50, 'Number of episodes for each task.')
flags.DEFINE_float('eval_temperature', 0, 'Actor temperature for evaluation.')
flags.DEFINE_integer('video_episodes', 6, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')
flags.DEFINE_integer('visualize_coverage', 1, 'Whether to visualize coverage (xy).')

flags.DEFINE_integer('frame_stack', None, 'Number of frames to stack.')

config_flags.DEFINE_config_file('agent', 'agents/ppo.py', lock_config=False)


def _mean_dict(dict_of_lists):
    result = {}
    for key, values in dict_of_lists.items():
        result[key] = float(np.mean(np.asarray(values)))
    return result


def main(_):
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    exp_name = get_exp_name(FLAGS.seed)
    FLAGS.save_dir = os.path.join(FLAGS.save_dir, FLAGS.wandb_run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    if FLAGS.enable_wandb:
        setup_wandb(
            wandb_output_dir=FLAGS.save_dir,
            project='misl',
            group=FLAGS.wandb_run_group,
            name=exp_name,
            mode=FLAGS.wandb_mode,
        )
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    config = FLAGS.agent

    env = make_online_env(
        FLAGS.env_name,
        frame_stack=FLAGS.frame_stack,
        coord_rounding_decimals=FLAGS.coord_rounding_decimals,
    )
    eval_env = make_online_env(
        FLAGS.env_name,
        frame_stack=FLAGS.frame_stack,
        coord_rounding_decimals=FLAGS.coord_rounding_decimals,
    )
    render_env = make_online_env(
        FLAGS.env_name,
        height=200,
        width=200,
        coord_rounding_decimals=FLAGS.coord_rounding_decimals,
    )

    example_batch = dict(
        observations=env.observation_space.sample(),
        actions=env.action_space.sample(),
    )
    example_batch = jax.tree_util.tree_map(lambda x: np.asarray(x)[None], example_batch)

    agent_class = agents[config['agent_name']]
    agent = agent_class.create(
        FLAGS.seed,
        example_batch,
        config,
    )

    if FLAGS.restore_path is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)

    rollout_transition = dict(
        observations=env.observation_space.sample(),
        actions=env.action_space.sample(),
        rewards=np.float32(0.0),
        masks=np.float32(1.0),
        next_observations=env.observation_space.sample(),
        log_probs=np.float32(0.0),
        values=np.float32(0.0),
        advantages=np.float32(0.0),
        returns=np.float32(0.0),
    )
    rollout_buffer = PPORolloutBuffer.create(rollout_transition, size=FLAGS.rollout_steps)

    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    first_time = time.time()
    last_time = time.time()

    global_step = 0
    expl_rng = jax.random.PRNGKey(FLAGS.seed)
    update_metrics = None
    next_log_step = FLAGS.log_interval
    next_eval_step = FLAGS.eval_interval
    next_save_step = FLAGS.save_interval

    ob, _ = env.reset()

    progress_bar = tqdm.tqdm(total=FLAGS.train_steps, smoothing=0.1, dynamic_ncols=True)
    while global_step < FLAGS.train_steps:
        rollout_buffer.clear()
        rollout_episode_metrics = defaultdict(list)

        steps_this_rollout = min(FLAGS.rollout_steps, FLAGS.train_steps - global_step)
        last_next_ob = None
        last_mask = 1.0

        for _ in range(steps_this_rollout):
            expl_rng, action_rng = jax.random.split(expl_rng)
            action, log_prob, value = agent.sample_actions_log_probs_and_values(
                observations=ob,
                seed=action_rng,
            )

            action = np.asarray(action)
            log_prob = np.asarray(log_prob, dtype=np.float32)
            value = np.asarray(value, dtype=np.float32)

            next_ob, reward, terminated, truncated, info = env.step(action)
            mask = float(not terminated)

            rollout_buffer.add_transition(
                dict(
                    observations=ob,
                    actions=action,
                    rewards=np.float32(reward),
                    masks=np.float32(mask),
                    next_observations=next_ob,
                    log_probs=np.float32(log_prob),
                    values=np.float32(value),
                    advantages=np.float32(0.0),
                    returns=np.float32(0.0),
                )
            )

            global_step += 1
            progress_bar.update(1)
            last_next_ob = next_ob
            last_mask = mask
            ob = next_ob

            if terminated or truncated:
                for key, val in flatten(info).items():
                    rollout_episode_metrics[f'exploration/{key}'].append(val)
                ob, _ = env.reset()

        if rollout_buffer.size == 0:
            break

        if last_mask > 0.0:
            last_value = np.asarray(agent.get_values(last_next_ob), dtype=np.float32)
        else:
            last_value = np.float32(0.0)

        rollout_buffer.compute_returns_and_advantages(
            last_value=last_value,
            discount=config['discount'],
            gae_lambda=config['gae_lambda'],
        )
        ppo_dataset = rollout_buffer.as_dataset(normalize_advantages=config['normalize_advantages'])

        value_predictions = rollout_buffer._dict['values'][: rollout_buffer.size]
        update_stats = defaultdict(list)
        early_stop = False

        for epoch in range(FLAGS.num_epochs):
            for minibatch in ppo_dataset.iterate(config['batch_size'], shuffle=True, drop_last=True):
                agent, info = agent.update(minibatch)
                for key, val in info.items():
                    update_stats[key].append(np.asarray(val))

            if config['target_kl'] is not None and update_stats['actor/approx_kl']:
                mean_kl = float(np.mean(np.asarray(update_stats['actor/approx_kl'])))
                if mean_kl > config['target_kl']:
                    update_stats['training/early_stop_epoch'].append(epoch + 1)
                    early_stop = True
                    break

        returns = rollout_buffer._dict['returns'][: rollout_buffer.size]
        update_metrics = _mean_dict(update_stats)
        update_metrics['training/explained_variance'] = explained_variance(value_predictions, returns)
        update_metrics['training/rollout_steps'] = rollout_buffer.size
        update_metrics['training/num_epochs_ran'] = epoch + 1
        update_metrics['training/early_stopped'] = float(early_stop)

        if rollout_episode_metrics:
            update_metrics.update(_mean_dict(rollout_episode_metrics))

        if global_step >= next_log_step:
            train_metrics = {f'training/{k}': v for k, v in update_metrics.items() if not k.startswith('training/')}
            train_metrics.update({k: v for k, v in update_metrics.items() if k.startswith('training/')})
            train_metrics['time/epoch_time'] = (time.time() - last_time) / max(global_step - (next_log_step - FLAGS.log_interval), 1)
            train_metrics['time/total_time'] = time.time() - first_time
            last_time = time.time()
            if FLAGS.enable_wandb:
                wandb.log(train_metrics, step=global_step)
            train_logger.log(train_metrics, step=global_step)
            while next_log_step <= global_step:
                next_log_step += FLAGS.log_interval

        if global_step >= next_eval_step:
            eval_metrics = {}
            eval_info, trajs, renders = evaluate(
                agent=agent,
                env=eval_env,
                render_env=render_env,
                config=config,
                num_eval_episodes=FLAGS.eval_episodes,
                num_video_episodes=FLAGS.video_episodes,
                video_frame_skip=FLAGS.video_frame_skip,
                eval_temperature=FLAGS.eval_temperature,
            )
            eval_metrics.update({f'evaluation/{k}': v for k, v in eval_info.items()})

            if FLAGS.video_episodes > 0:
                video = get_wandb_video(renders=renders)
                eval_metrics['video'] = video

            if FLAGS.visualize_coverage:
                coverage_fig = get_coverage_fig(trajs)
                eval_metrics['coverage'] = coverage_fig

            if FLAGS.enable_wandb:
                wandb.log(eval_metrics, step=global_step)
            eval_logger.log(eval_metrics, step=global_step)
            while next_eval_step <= global_step:
                next_eval_step += FLAGS.eval_interval

        if global_step >= next_save_step:
            save_agent(agent, FLAGS.save_dir, global_step)
            while next_save_step <= global_step:
                next_save_step += FLAGS.save_interval

    progress_bar.close()
    train_logger.close()
    eval_logger.close()


if __name__ == '__main__':
    app.run(main)
