from collections import defaultdict

import gymnasium
import jax
import numpy as np
from tqdm import trange


def supply_rng(f, rng=None):
    """Split the RNG key before every call."""

    if rng is None:
        rng = jax.random.PRNGKey(0)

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


def _normalize_observation(observation_normalizer, observation):
    if observation_normalizer is None:
        return np.asarray(observation)
    return observation_normalizer.normalize(observation)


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


def _evaluate_serial(
    *,
    actor_fn,
    sample_latent_fn,
    agent,
    env,
    render_env,
    num_eval_episodes,
    num_video_episodes,
    video_frame_skip,
    eval_temperature,
    observation_normalizer,
):
    trajs = []
    stats = defaultdict(list)
    renders = []

    for episode_idx in trange(num_eval_episodes + num_video_episodes):
        traj = defaultdict(list)
        should_render = render_env is not None and episode_idx >= num_eval_episodes

        observation, _ = env.reset()
        policy_observation = _normalize_observation(observation_normalizer, observation)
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
            next_policy_observation = _normalize_observation(observation_normalizer, next_observation)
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

    return stats, trajs, renders


def _evaluate_vector(
    *,
    actor_fn,
    sample_latent_fn,
    agent,
    env,
    num_eval_episodes,
    eval_temperature,
    observation_normalizer,
):
    trajs = []
    stats = defaultdict(list)
    worker_trajs = [defaultdict(list) for _ in range(env.num_envs)]
    launched_episodes = min(env.num_envs, num_eval_episodes)
    active_workers = np.zeros(env.num_envs, dtype=bool)
    active_workers[:launched_episodes] = True

    observations, _ = env.reset()
    policy_observations = _normalize_observation(observation_normalizer, observations)

    if agent.uses_latents:
        latents = np.array(sample_latent_fn(env.num_envs))
    else:
        latents = None

    idle_action = np.zeros_like(np.asarray(env.single_action_space.sample()))
    completed_episodes = 0
    while completed_episodes < num_eval_episodes:
        actions = actor_fn(observations=policy_observations, latents=latents, temperature=eval_temperature)
        actions = np.clip(np.asarray(actions), -1, 1)
        if not np.all(active_workers):
            actions = np.array(actions, copy=True)
            actions[~active_workers] = idle_action

        next_observations, rewards, terminated, truncated, infos = env.step(actions)
        next_policy_observations = _normalize_observation(observation_normalizer, next_observations)
        dones = np.logical_or(terminated, truncated)

        for worker_idx in np.flatnonzero(active_workers):
            final_info = _get_vector_info_value(infos, 'final_info', worker_idx)
            step_info = final_info if dones[worker_idx] and final_info is not None else _unbatch_vector_info(infos, worker_idx)

            final_observation = _get_vector_info_value(infos, 'final_observation', worker_idx)
            if final_observation is None:
                final_observation = _get_vector_info_value(infos, 'final_obs', worker_idx)
            if dones[worker_idx] and final_observation is not None:
                next_observation = np.array(final_observation, copy=True)
            else:
                next_observation = np.array(next_observations[worker_idx], copy=True)

            transition = dict(
                observation=np.array(observations[worker_idx], copy=True),
                next_observation=next_observation,
                latent=None if latents is None else np.array(latents[worker_idx], copy=True),
                action=np.array(actions[worker_idx], copy=True),
                reward=float(np.asarray(rewards[worker_idx])),
                coord=step_info.get('coverage_coords', np.zeros(2)),
                coordinates=step_info.get('coordinates'),
                next_coordinates=step_info.get('next_coordinates'),
                done=bool(dones[worker_idx]),
                info=step_info,
            )
            add_to(worker_trajs[worker_idx], transition)

            if dones[worker_idx]:
                add_to(stats, flatten_scalars(step_info))
                trajs.append(worker_trajs[worker_idx])
                worker_trajs[worker_idx] = defaultdict(list)
                completed_episodes += 1

                if launched_episodes < num_eval_episodes:
                    launched_episodes += 1
                    if latents is not None:
                        latents[worker_idx] = np.array(sample_latent_fn(1).squeeze(0))
                else:
                    active_workers[worker_idx] = False

        observations = next_observations
        policy_observations = next_policy_observations

    return stats, trajs, []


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

    if (
        isinstance(env, gymnasium.vector.VectorEnv)
        and render_env is None
        and num_video_episodes == 0
        and num_eval_episodes > 0
    ):
        stats, trajs, renders = _evaluate_vector(
            actor_fn=actor_fn,
            sample_latent_fn=sample_latent_fn,
            agent=agent,
            env=env,
            num_eval_episodes=num_eval_episodes,
            eval_temperature=eval_temperature,
            observation_normalizer=observation_normalizer,
        )
    else:
        stats, trajs, renders = _evaluate_serial(
            actor_fn=actor_fn,
            sample_latent_fn=sample_latent_fn,
            agent=agent,
            env=env,
            render_env=render_env,
            num_eval_episodes=num_eval_episodes,
            num_video_episodes=num_video_episodes,
            video_frame_skip=video_frame_skip,
            eval_temperature=eval_temperature,
            observation_normalizer=observation_normalizer,
        )

    stats = {key: float(np.mean(values)) for key, values in stats.items()}
    return stats, trajs, renders
