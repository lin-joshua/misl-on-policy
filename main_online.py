import os


import json
import random
import time

import jax
import numpy as np
import tqdm
import wandb
from absl import app, flags
from ml_collections import config_flags

from agents import agents
from envs.online_env_utils import make_online_env
from utils.datasets import ReplayBuffer
from utils.evaluation import evaluate, flatten
from utils.flax_utils import restore_agent, save_agent
from utils.log_utils import (
    CsvLogger, 
    get_exp_name, get_flag_dict, 
    get_wandb_video,
    setup_wandb
)
from utils.pretraining_metrics import compute_pretraining_metrics, get_pretraining_coverage_fig

FLAGS = flags.FLAGS

flags.DEFINE_integer('enable_wandb', 1, 'Whether to use wandb.')
flags.DEFINE_string('wandb_run_group', 'MISL', 'Run group.')
flags.DEFINE_string('wandb_mode', 'offline', 'Wandb mode.')
flags.DEFINE_integer('seed', 0, 'Random seed.')
flags.DEFINE_string('env_name', 'online-ant-v0', 
                    'Environment name. (online-ant-v0, online-humanoid-v0, cube-single, visual-cube-single, etc.)')
flags.DEFINE_string('save_dir', 'exp/', 'Save directory.')
flags.DEFINE_string('restore_path', None, 'Restore path.')
flags.DEFINE_integer('restore_epoch', None, 'Restore epoch.')

flags.DEFINE_integer('seed_steps', 10000, 'Number of seed steps.')
flags.DEFINE_integer('train_steps', 1000000, 'Number of training steps.')
flags.DEFINE_integer('train_interval', 1, 'Train interval.')
flags.DEFINE_integer('num_epochs', 1, 'Number of updates per train interval.')
flags.DEFINE_integer('buffer_size', 10000000, 'Replay buffer size.')
flags.DEFINE_integer('coord_rounding_decimals', 2, 'Batch size.')
flags.DEFINE_integer('log_interval', 10000, 'Logging interval.')
flags.DEFINE_integer('eval_interval', 100000, 'Evaluation interval.')
flags.DEFINE_integer('save_interval', 10000, 'Saving interval.')

flags.DEFINE_integer('eval_episodes', 50, 'Number of episodes for each task.')
flags.DEFINE_float('eval_temperature', 0, 'Actor temperature for evaluation.')
flags.DEFINE_integer('video_episodes', 6, 'Number of video episodes for each task.')
flags.DEFINE_integer('video_frame_skip', 3, 'Frame skip for videos.')
flags.DEFINE_integer('visualize_coverage', 1, 'Whether to visualize coverage (xy).')

flags.DEFINE_float('p_aug', None, 'Probability of applying image augmentation.')
flags.DEFINE_integer('frame_stack', None, 'Number of frames to stack.')

config_flags.DEFINE_config_file('agent', 'agents/csf.py', lock_config=False)

def main(_):
    # Set random seeds early to ensure reproducibility
    random.seed(FLAGS.seed)
    np.random.seed(FLAGS.seed)

    # Set up logger.
    exp_name = get_exp_name(FLAGS.seed)
    FLAGS.save_dir = os.path.join(FLAGS.save_dir, FLAGS.wandb_run_group, exp_name)
    os.makedirs(FLAGS.save_dir, exist_ok=True)
    if FLAGS.enable_wandb:
        setup_wandb(
            wandb_output_dir=FLAGS.save_dir,
            project='misl', group=FLAGS.wandb_run_group, name=exp_name,
            mode=FLAGS.wandb_mode
        )
    flag_dict = get_flag_dict()
    with open(os.path.join(FLAGS.save_dir, 'flags.json'), 'w') as f:
        json.dump(flag_dict, f)

    config = FLAGS.agent
    agent_class = agents[config['agent_name']]

    # Set up environments and replay buffer.
    env = make_online_env(
        FLAGS.env_name,
        frame_stack=FLAGS.frame_stack,
        coord_rounding_decimals=FLAGS.coord_rounding_decimals,
        seed=FLAGS.seed,
    )
    eval_env = make_online_env(
        FLAGS.env_name,
        frame_stack=FLAGS.frame_stack,
        coord_rounding_decimals=FLAGS.coord_rounding_decimals,
        seed=FLAGS.seed,
    )
    render_env = make_online_env(
        FLAGS.env_name,
        height=200, width=200,
        coord_rounding_decimals=FLAGS.coord_rounding_decimals,
        seed=FLAGS.seed,
    )

    example_transition = dict(
        observations=env.observation_space.sample(),
        actions=env.action_space.sample(),
        rewards=0.0,
        masks=1.0,
        next_observations=env.observation_space.sample(),
    )
    if agent_class.uses_latents:
        example_transition['latents'] = np.zeros(config['latent_dim'], dtype=np.float32)

    replay_buffer = ReplayBuffer.create(example_transition, size=FLAGS.buffer_size)
    replay_buffer.p_aug = FLAGS.p_aug
    replay_buffer.return_next_actions = agent_class.needs_next_actions

    # Create agent.
    example_batch = jax.tree_util.tree_map(lambda x: np.asarray(x)[None], example_transition)
    agent = agent_class.create(
        FLAGS.seed,
        example_batch,
        config,
    )

    # Restore agent.
    if FLAGS.restore_path is not None:
        agent = restore_agent(agent, FLAGS.restore_path, FLAGS.restore_epoch)

    # Train agent.
    train_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'train.csv'))
    eval_logger = CsvLogger(os.path.join(FLAGS.save_dir, 'eval.csv'))
    first_time = time.time()
    last_time = time.time()

    expl_metrics = dict()
    expl_rng = jax.random.PRNGKey(FLAGS.seed)
    update_info = None

    def sample_episode_latent():
        nonlocal expl_rng
        if not agent.uses_latents:
            return None
        expl_rng, latent_rng = jax.random.split(expl_rng)
        latent = agent.sample_latents(1, seed=latent_rng).squeeze(0)
        return np.array(latent)

    ob, _ = env.reset()
    latent = sample_episode_latent()
    for i in tqdm.tqdm(range(1, FLAGS.train_steps + 1), smoothing=0.1, dynamic_ncols=True):
        # Sample transition.
        if i < FLAGS.seed_steps:
            action = env.action_space.sample()
        else:
            expl_rng, action_rng = jax.random.split(expl_rng)
            action = agent.sample_actions(observations=ob, latents=latent, seed=action_rng)

        action = np.array(action)
        next_ob, reward, terminated, truncated, info = env.step(action)

        transition = dict(
            observations=ob,
            actions=action,
            rewards=reward,
            masks=float(not terminated),
            next_observations=next_ob,
        )
        if agent.uses_latents:
            transition['latents'] = latent
        replay_buffer.add_transition(transition)
        ob = next_ob

        if terminated or truncated:
            expl_metrics = {f'exploration/{k}': np.mean(v) for k, v in flatten(info).items()}
            ob, _ = env.reset()
            latent = sample_episode_latent()

        if replay_buffer.size < FLAGS.seed_steps:
            continue

        # Update agent.
        if i % FLAGS.train_interval == 0:
            for _ in range(FLAGS.num_epochs):
                batch = replay_buffer.sample(config['batch_size'])
                agent, update_info = agent.update(batch)

        # Log metrics.
        if i % FLAGS.log_interval == 0 and update_info is not None:
            train_metrics = {f'training/{k}': v for k, v in update_info.items()}
            train_metrics['time/epoch_time'] = (time.time() - last_time) / FLAGS.log_interval
            train_metrics['time/total_time'] = time.time() - first_time
            train_metrics.update(expl_metrics)
            last_time = time.time()
            if FLAGS.enable_wandb:
                wandb.log(train_metrics, step=i)
            train_logger.log(train_metrics, step=i)

        # Evaluate agent.
        if i % FLAGS.eval_interval == 0:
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
            eval_metrics.update(
                {
                    f'evaluation/{k}': v
                    for k, v in compute_pretraining_metrics(
                        trajs,
                        env_name=FLAGS.env_name,
                        coord_rounding_decimals=FLAGS.coord_rounding_decimals,
                    ).items()
                }
            )

            if FLAGS.video_episodes > 0:
                video = get_wandb_video(renders=renders)
                eval_metrics['video'] = video

            if FLAGS.visualize_coverage:
                coverage_fig = get_pretraining_coverage_fig(trajs, env_name=FLAGS.env_name)
                eval_metrics['coverage'] = coverage_fig

            if FLAGS.enable_wandb:
                wandb.log(eval_metrics, step=i)
            eval_logger.log(eval_metrics, step=i)

        # Save agent.
        if i % FLAGS.save_interval == 0:
            save_agent(agent, FLAGS.save_dir, i)

    train_logger.close()
    eval_logger.close()


if __name__ == '__main__':
    app.run(main)
