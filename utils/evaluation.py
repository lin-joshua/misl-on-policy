from collections import defaultdict

import jax
import numpy as np
from tqdm import trange


def supply_rng(f, rng=jax.random.PRNGKey(0)):
    """Split the RNG key before every call."""

    def wrapped(*args, **kwargs):
        nonlocal rng
        rng, key = jax.random.split(rng)
        return f(*args, seed=key, **kwargs)

    return wrapped


def flatten(d, parent_key='', sep='.'):
    """Flatten a dictionary."""
    items = []
    for key, value in d.items():
        new_key = parent_key + sep + key if parent_key else key
        if hasattr(value, 'items'):
            items.extend(flatten(value, new_key, sep=sep).items())
        else:
            items.append((new_key, value))
    return dict(items)


def flatten_scalars(d):
    """Return only scalar values from a nested dictionary."""
    scalars = {}
    for key, value in flatten(d).items():
        array = np.asarray(value)
        if array.ndim == 0:
            scalars[key] = float(array)
    return scalars


def add_to(dict_of_lists, single_dict):
    """Append values to the corresponding lists in the dictionary."""
    for key, value in single_dict.items():
        dict_of_lists[key].append(value)


def evaluate(
    agent,
    env,
    render_env=None,
    config=None,
    num_eval_episodes=50,
    num_video_episodes=0,
    video_frame_skip=3,
    eval_temperature=0,
    observation_normalizer=None,
):
    """Evaluate the agent and collect trajectory info histories."""
    del config

    actor_fn = supply_rng(agent.sample_actions, rng=jax.random.PRNGKey(np.random.randint(0, 2**32)))
    if agent.uses_latents:
        sample_latent_fn = supply_rng(agent.sample_latents, rng=jax.random.PRNGKey(np.random.randint(0, 2**32)))
    else:
        sample_latent_fn = None

    trajs = []
    stats = defaultdict(list)
    renders = []

    for episode_idx in trange(num_eval_episodes + num_video_episodes):
        traj = defaultdict(list)
        should_render = render_env is not None and episode_idx >= num_eval_episodes

        observation, _ = env.reset()
        policy_observation = observation_normalizer.normalize(observation) if observation_normalizer is not None else observation
        if should_render:
            render_env.reset()
        done = False
        step = 0

        if agent.uses_latents:
            latent = np.array(sample_latent_fn(1).squeeze(0))
        else:
            latent = None

        render = []
        while not done:
            action = actor_fn(observations=policy_observation, latents=latent, temperature=eval_temperature)
            action = np.clip(np.array(action), -1, 1)

            next_observation, reward, terminated, truncated, info = env.step(action)
            next_policy_observation = (
                observation_normalizer.normalize(next_observation)
                if observation_normalizer is not None
                else next_observation
            )
            done = terminated or truncated
            step += 1

            if should_render and (step % video_frame_skip == 0 or done):
                if 'qpos' in info and 'qvel' in info and hasattr(render_env, 'set_state'):
                    render_env.set_state(info['qpos'], info['qvel'])
                frame = render_env.render()
                render.append(np.array(frame).copy())

            transition = dict(
                observation=observation,
                next_observation=next_observation,
                latent=latent,
                action=action,
                reward=reward,
                coord=info.get('coverage_coords', np.zeros(2)),
                coordinates=info.get('coordinates'),
                next_coordinates=info.get('next_coordinates'),
                done=done,
                info=info,
            )
            add_to(traj, transition)
            observation = next_observation
            policy_observation = next_policy_observation

        if episode_idx < num_eval_episodes:
            add_to(stats, flatten_scalars(info))
            trajs.append(traj)
        elif should_render:
            renders.append(np.array(render))

    stats = {key: float(np.mean(values)) for key, values in stats.items()}
    return stats, trajs, renders
