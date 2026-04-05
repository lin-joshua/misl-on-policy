import collections
import re
import time

import gymnasium
import numpy as np
from gymnasium.spaces import Box


class EpisodeMonitor(gymnasium.Wrapper):
    """Track episode statistics and rounded per-episode coverage."""

    def __init__(self, env, filter_regexes=None, coord_rounding_decimals=None):
        super().__init__(env)
        self.coords = []
        self.total_timesteps = 0
        self.filter_regexes = filter_regexes if filter_regexes is not None else []
        self.coord_rounding_decimals = coord_rounding_decimals if coord_rounding_decimals is not None else 0
        self._reset_stats()

    def _reset_stats(self):
        self.reward_sum = 0.0
        self.episode_length = 0
        self.start_time = time.time()
        self.coords.clear()

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)

        for filter_regex in self.filter_regexes:
            for key in list(info.keys()):
                if re.match(filter_regex, key) is not None:
                    del info[key]

        self.reward_sum += reward
        self.episode_length += 1
        self.total_timesteps += 1
        self.coords.append(info.get('coverage_coords', np.zeros(2)))
        info['total'] = {'timesteps': self.total_timesteps}

        if terminated or truncated:
            coords = np.stack(self.coords, axis=0)
            unique_coords = np.unique(np.round(coords, decimals=self.coord_rounding_decimals), axis=0)

            info['episode'] = {
                'final_reward': reward,
                'return': self.reward_sum,
                'length': self.episode_length,
                'duration': time.time() - self.start_time,
                'state_coverage': len(unique_coords),
            }

            normalized_score_fn = getattr(self.env, 'get_normalized_score', None)
            if callable(normalized_score_fn):
                info['episode']['normalized_return'] = normalized_score_fn(info['episode']['return']) * 100.0

        return observation, reward, terminated, truncated, info

    def reset(self, *args, **kwargs):
        self._reset_stats()
        return self.env.reset(*args, **kwargs)


class FrameStackWrapper(gymnasium.Wrapper):
    """Stack image observations along the channel axis."""

    def __init__(self, env, num_stack):
        super().__init__(env)
        self.num_stack = num_stack
        self.frames = collections.deque(maxlen=num_stack)

        low = np.concatenate([self.observation_space.low] * num_stack, axis=-1)
        high = np.concatenate([self.observation_space.high] * num_stack, axis=-1)
        self.observation_space = Box(low=low, high=high, dtype=self.observation_space.dtype)

    def get_observation(self):
        assert len(self.frames) == self.num_stack
        return np.concatenate(list(self.frames), axis=-1)

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        for _ in range(self.num_stack):
            self.frames.append(observation)
        if 'goal' in info:
            info['goal'] = np.concatenate([info['goal']] * self.num_stack, axis=-1)
        return self.get_observation(), info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(observation)
        return self.get_observation(), reward, terminated, truncated, info
