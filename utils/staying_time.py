from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np


SUPPORTED_STAYING_TIME_AGENTS = frozenset({'csf', 'csf_ppo', 'metra'})
SUPPORTED_STAYING_TIME_ENVS = frozenset({'ant', 'half_cheetah'})


def supports_staying_time_eval(agent_id: str, env_id: str, agent) -> bool:
    return (
        agent_id in SUPPORTED_STAYING_TIME_AGENTS
        and env_id in SUPPORTED_STAYING_TIME_ENVS
        and getattr(agent, 'uses_latents', False)
        and hasattr(agent, 'repr_state')
    )


def _normalize_observation(observation_normalizer, observation):
    if observation_normalizer is None:
        return np.asarray(observation)
    return observation_normalizer.normalize(observation)


def _unit_normalize(array, eps: float = 1e-6):
    norm = np.linalg.norm(array, axis=-1, keepdims=True)
    return array / np.maximum(norm, eps)


def _encode_observations(agent, observations):
    observations = np.asarray(observations)
    reprs = np.asarray(agent.repr_state(observations))
    if bool(agent.config.get('normalize_repr', False)):
        reprs = _unit_normalize(reprs)
    return reprs


def _goal_latent(agent, observation, goal_observation):
    reprs = _encode_observations(agent, np.stack([observation, goal_observation]))
    diff = reprs[1] - reprs[0]
    if bool(agent.config.get('discrete_latents', False)):
        latent_dim = int(agent.config['latent_dim'])
        return np.asarray(jax.nn.one_hot(int(np.argmax(diff)), latent_dim, dtype=jnp.float32))
    return _unit_normalize(diff[None])[0].astype(np.float32)


def _set_goal_state(env, env_id: str, goal_loc):
    unwrapped = env.unwrapped
    state = unwrapped._get_obs().copy()
    if env_id == 'half_cheetah':
        state[:1] = goal_loc
        unwrapped.set_state(state[:9], state[9:])
    else:
        state[:2] = goal_loc
        unwrapped.set_state(state[:15], state[15:])


def _sample_goal(env, env_id: str, goal_range: float, rng: np.random.Generator):
    env.reset()
    if env_id == 'half_cheetah':
        goal_loc = rng.uniform(-goal_range, goal_range, size=1).astype(np.float32)
    else:
        goal_loc = rng.uniform(-goal_range, goal_range, size=2).astype(np.float32)
    _set_goal_state(env, env_id, goal_loc)

    observation = None
    zero_action = np.zeros_like(np.asarray(env.action_space.sample()))
    for _ in range(5):
        observation, _, terminated, truncated, _ = env.step(zero_action)
        if terminated or truncated:
            break
    if observation is None:
        observation = env.unwrapped._get_obs()
    return np.asarray(observation), goal_loc


def evaluate_staying_time(
    *,
    agent,
    env_id: str,
    make_env_fn: Callable[[], object],
    observation_normalizer=None,
    num_goals: int = 50,
    goal_range: float | None = None,
    eval_temperature: float = 0.0,
    seed: int = 0,
):
    """Evaluate how long goal-conditioned skills stay near random locomotion goals."""
    if env_id not in SUPPORTED_STAYING_TIME_ENVS or num_goals <= 0:
        return {}

    goal_range = float(goal_range if goal_range is not None else (100.0 if env_id == 'half_cheetah' else 50.0))
    rng = np.random.default_rng(seed)
    action_rng = jax.random.PRNGKey(seed)
    env = make_env_fn()
    try:
        staying_counts = {1: [], 3: []}
        hit_success = {1: [], 3: []}
        end_success = {1: [], 3: []}
        final_distances = []

        for _ in range(num_goals):
            goal_observation, goal_loc = _sample_goal(env, env_id, goal_range, rng)
            goal_policy_observation = _normalize_observation(observation_normalizer, goal_observation)

            observation, _ = env.reset()
            done = False
            steps = 0
            at_counts = {1: 0, 3: 0}
            hit = {1: 0.0, 3: 0.0}
            distance = float('inf')

            while not done:
                policy_observation = _normalize_observation(observation_normalizer, observation)
                latent = _goal_latent(agent, policy_observation, goal_policy_observation)
                action_rng, step_rng = jax.random.split(action_rng)
                action = agent.sample_actions(
                    observations=np.asarray(policy_observation)[None],
                    latents=latent[None],
                    seed=step_rng,
                    temperature=eval_temperature,
                )
                action = np.clip(np.asarray(action)[0], -1.0, 1.0)
                observation, _, terminated, truncated, info = env.step(action)
                done = bool(terminated or truncated)
                steps += 1

                cur_loc = np.asarray(info.get('next_coordinates'), dtype=np.float32).reshape(-1)
                if cur_loc.size == 0:
                    cur_loc = np.asarray(env.unwrapped._get_obs()[: goal_loc.shape[0]], dtype=np.float32)
                distance = float(np.linalg.norm(cur_loc[: goal_loc.shape[0]] - goal_loc))
                for radius in (1, 3):
                    if distance < radius:
                        at_counts[radius] += 1
                        hit[radius] = 1.0

            denom = max(steps, 1)
            for radius in (1, 3):
                staying_counts[radius].append(at_counts[radius] / denom)
                hit_success[radius].append(hit[radius])
                end_success[radius].append(float(distance < radius))
            final_distances.append(distance)

        return {
            'goal_staying_time.radius_1': float(np.mean(staying_counts[1])),
            'goal_staying_time.radius_3': float(np.mean(staying_counts[3])),
            'goal_hit_success.radius_1': float(np.mean(hit_success[1])),
            'goal_hit_success.radius_3': float(np.mean(hit_success[3])),
            'goal_end_success.radius_1': float(np.mean(end_success[1])),
            'goal_end_success.radius_3': float(np.mean(end_success[3])),
            'goal_distance': float(np.mean(final_distances)),
        }
    finally:
        close = getattr(env, 'close', None)
        if callable(close):
            close()
