from collections import defaultdict

import jax
import numpy as np
from tqdm import trange


def supply_rng(f, rng=jax.random.PRNGKey(0)):
    """Helper function to split the random number generator key before each call to the function."""

    def wrapped(*args, **kwargs):
        nonlocal rng
        rng, key = jax.random.split(rng)
        return f(*args, seed=key, **kwargs)

    return wrapped


def flatten(d, parent_key='', sep='.'):
    """Flatten a dictionary."""
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if hasattr(v, 'items'):
            items.extend(flatten(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def add_to(dict_of_lists, single_dict):
    """Append values to the corresponding lists in the dictionary."""
    for k, v in single_dict.items():
        dict_of_lists[k].append(v)


def evaluate(
    agent,
    env,
    render_env,
    config=None,
    num_eval_episodes=50,
    num_video_episodes=0,
    video_frame_skip=3,
    eval_temperature=0,
    obs_normalizer=None,
):
    """Evaluate the agent in the environment.

    Args:
        agent: Agent.
        env: Environment.
        render_env: Environment for rendering image.
        config: Configuration dictionary.
        num_eval_episodes: Number of episodes to evaluate the agent.
        num_video_episodes: Number of episodes to render. These episodes are not included in the statistics.
        video_frame_skip: Number of frames to skip between renders.
        eval_temperature: Action sampling temperature.

    Returns:
        A tuple containing the statistics, trajectories, and rendered videos.
    """
    actor_fn = supply_rng(agent.sample_actions, rng=jax.random.PRNGKey(np.random.randint(0, 2**32)))
    if config['agent_name'] in ['csf', 'metra']:
        sample_latent_fn = supply_rng(agent.sample_latents, rng=jax.random.PRNGKey(np.random.randint(0, 2**32)))
    else:
        sample_latent_fn = None
    trajs = []
    stats = defaultdict(list)

    renders = []
    for i in trange(num_eval_episodes + num_video_episodes):
        traj = defaultdict(list)
        should_render = i >= num_eval_episodes

        observation, info = env.reset()
        if obs_normalizer is not None:
            observation_policy = obs_normalizer.normalize(observation)
        else:
            observation_policy = observation
        render_env.reset()
        done = False
        step = 0
        if config['agent_name'] in ['csf', 'metra']:
            latent = sample_latent_fn(1).squeeze(0)
            latent = np.array(latent)
        else:
            latent = None
        render = []
        while not done:
            if config['agent_name'] in ['csf', 'metra']:
                action = actor_fn(observations=observation_policy, latents=latent, temperature=eval_temperature)
            else:
                action = actor_fn(observations=observation, temperature=eval_temperature)
            action = np.array(action)
            action = np.clip(action, -1, 1)

            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            step += 1
            if obs_normalizer is not None:
                next_observation_policy = obs_normalizer.normalize(next_observation)
            else:
                next_observation_policy = next_observation

            if should_render and (step % video_frame_skip == 0 or done):
                if 'qpos' in info and 'qvel' in info:
                    render_env.set_state(info['qpos'], info['qvel'])
                frame = render_env.render().copy()
                render.append(frame)

            transition = dict(
                observation=observation,
                next_observation=next_observation,
                latent=latent,
                action=action,
                reward=reward,
                coord=info.get('coverage_coords', np.zeros(2)),
                done=done,
                info=info,
            )
            add_to(traj, transition)
            observation = next_observation
            observation_policy = next_observation_policy

        traj['env_infos'] = {
            'coordinates': np.asarray([step_info.get('coordinates', np.zeros(2)) for step_info in traj['info']]),
            'next_coordinates': np.asarray(
                [step_info.get('next_coordinates', np.zeros(2)) for step_info in traj['info']]
            ),
        }
        if i < num_eval_episodes:
            add_to(stats, flatten(info))
            trajs.append(traj)
        else:
            renders.append(np.array(render))

    for k, v in stats.items():
        stats[k] = np.mean(v)

    return stats, trajs, renders
