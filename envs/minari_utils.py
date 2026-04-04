import re

import gymnasium
import minari
import numpy as np
from gymnasium.spaces.utils import flatten, flatten_space

from envs.env_utils import EpisodeMonitor
from utils.datasets import Dataset

ANTMAZE_DATASET_RE = re.compile(
    r'^antmaze-(?P<variant>umaze|umaze-diverse|medium-play|medium-diverse|large-play|large-diverse)-v(?P<version>[12])$'
)
ADROIT_DATASET_RE = re.compile(
    r'^(?P<task>pen|door|hammer|relocate)-(?P<dataset>human|cloned|expert)-v(?P<version>[12])$'
)


class FlattenObservationWrapper(gymnasium.ObservationWrapper):
    """Flatten dict observations into arrays to match the existing agent code."""

    def __init__(self, env):
        super().__init__(env)
        self.observation_space = flatten_space(env.observation_space)

    def observation(self, observation):
        return flatten(self.env.observation_space, observation)


class NormalizedScoreWrapper(gymnasium.Wrapper):
    """Add D4RL-style normalized scores using Minari's reference metadata."""

    def __init__(self, env, ref_min_score, ref_max_score):
        super().__init__(env)
        self.ref_min_score = ref_min_score
        self.ref_max_score = ref_max_score

    def get_normalized_score(self, score):
        return (score - self.ref_min_score) / (self.ref_max_score - self.ref_min_score)


def _resolve_dataset_id(env_name):
    """Map legacy D4RL names to Minari dataset IDs."""
    if env_name.startswith('D4RL/'):
        return env_name

    antmaze_match = ANTMAZE_DATASET_RE.fullmatch(env_name)
    if antmaze_match is not None:
        return f"D4RL/antmaze/{antmaze_match.group('variant')}-v1"

    adroit_match = ADROIT_DATASET_RE.fullmatch(env_name)
    if adroit_match is not None:
        return f"D4RL/{adroit_match.group('task')}/{adroit_match.group('dataset')}-v2"

    raise ValueError(f'Unsupported Minari-backed environment: {env_name}')


def _ensure_dataset_available(dataset_id):
    local_datasets = minari.list_local_datasets()
    if dataset_id not in local_datasets:
        minari.download_dataset(dataset_id)
        local_datasets = minari.list_local_datasets()
    return local_datasets[dataset_id]


def _flatten_episode_observations(observation_space, observations):
    if not isinstance(observation_space, gymnasium.spaces.Dict):
        return np.asarray(observations, dtype=np.float32)

    num_observations = len(next(iter(observations.values())))
    flat_observations = [
        flatten(observation_space, {key: value[idx] for key, value in observations.items()}) for idx in range(num_observations)
    ]
    return np.asarray(flat_observations, dtype=np.float32)


def _wrap_env(env, metadata):
    if isinstance(env.observation_space, gymnasium.spaces.Dict):
        env = FlattenObservationWrapper(env)

    ref_min_score = metadata.get('ref_min_score')
    ref_max_score = metadata.get('ref_max_score')
    if ref_min_score is not None and ref_max_score is not None and ref_max_score != ref_min_score:
        env = NormalizedScoreWrapper(env, ref_min_score=ref_min_score, ref_max_score=ref_max_score)

    return EpisodeMonitor(env)


def make_env(env_name, eval_env=False):
    """Make a Minari-backed environment."""
    dataset_id = _resolve_dataset_id(env_name)
    metadata = _ensure_dataset_available(dataset_id)
    dataset = minari.load_dataset(dataset_id)
    env = dataset.recover_environment(eval_env=eval_env)
    return _wrap_env(env, metadata)


def get_dataset(env_name):
    """Convert a Minari dataset to the project's transition format."""
    dataset_id = _resolve_dataset_id(env_name)
    _ensure_dataset_available(dataset_id)
    minari_dataset = minari.load_dataset(dataset_id)
    observation_space = minari_dataset.spec.observation_space

    dataset = {k: [] for k in ('observations', 'actions', 'next_observations', 'terminals', 'rewards', 'masks')}
    for episode in minari_dataset.iterate_episodes():
        observations = _flatten_episode_observations(observation_space, episode.observations)
        actions = np.asarray(episode.actions, dtype=np.float32)
        rewards = np.asarray(episode.rewards, dtype=np.float32)
        terminations = np.asarray(episode.terminations, dtype=np.float32)
        truncations = np.asarray(episode.truncations, dtype=np.float32)

        terminals = np.zeros_like(rewards, dtype=np.float32)
        terminals[-1] = float(terminations[-1] or truncations[-1])
        masks = 1.0 - terminations

        if 'antmaze' in env_name:
            rewards = rewards - 1.0

        dataset['observations'].append(observations[:-1])
        dataset['actions'].append(actions)
        dataset['next_observations'].append(observations[1:])
        dataset['terminals'].append(terminals)
        dataset['rewards'].append(rewards)
        dataset['masks'].append(masks)

    return Dataset.create(
        observations=np.concatenate(dataset['observations'], axis=0).astype(np.float32),
        actions=np.concatenate(dataset['actions'], axis=0).astype(np.float32),
        next_observations=np.concatenate(dataset['next_observations'], axis=0).astype(np.float32),
        terminals=np.concatenate(dataset['terminals'], axis=0).astype(np.float32),
        rewards=np.concatenate(dataset['rewards'], axis=0).astype(np.float32),
        masks=np.concatenate(dataset['masks'], axis=0).astype(np.float32),
    )
