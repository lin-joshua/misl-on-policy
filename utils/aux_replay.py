from __future__ import annotations

from collections import Counter

import numpy as np


def quantize_coverage_bin(env_id: str, coverage_coords) -> np.ndarray:
    coords = np.asarray(coverage_coords, dtype=np.float32).reshape(-1)
    if env_id == 'ant':
        if coords.size < 2:
            raise ValueError('`ant` coverage coordinates must contain at least `(x, y)`.')
        return np.floor(coords[:2]).astype(np.int32)
    if env_id == 'half_cheetah':
        if coords.size < 1:
            raise ValueError('`half_cheetah` coverage coordinates must contain at least `x`.')
        return np.floor(coords[:1]).astype(np.int32)
    raise ValueError(f'Auxiliary replay coverage quantization is unsupported for `{env_id}`.')


class AuxiliaryReplayBuffer:
    @classmethod
    def create(
        cls,
        transition,
        *,
        size: int,
        env_id: str,
        mode: str,
        priority_alpha: float,
        priority_epsilon: float,
    ):
        def create_buffer(example):
            example = np.asarray(example)
            return np.zeros((size, *example.shape), dtype=example.dtype)

        buffer_dict = {key: create_buffer(value) for key, value in transition.items()}
        return cls(
            buffer_dict=buffer_dict,
            env_id=env_id,
            mode=mode,
            priority_alpha=priority_alpha,
            priority_epsilon=priority_epsilon,
        )

    def __init__(self, *, buffer_dict, env_id: str, mode: str, priority_alpha: float, priority_epsilon: float):
        if mode not in {'uniform', 'coverage_priority'}:
            raise ValueError(f'Unsupported auxiliary replay mode `{mode}`.')
        self._dict = buffer_dict
        self.env_id = env_id
        self.mode = mode
        self.priority_alpha = float(priority_alpha)
        self.priority_epsilon = float(priority_epsilon)
        self.max_size = len(next(iter(self._dict.values())))
        self.size = 0
        self.pointer = 0
        self.total_bin_counts = Counter()
        self.active_bin_counts = Counter()

    @staticmethod
    def _bin_key(coverage_bin) -> tuple[int, ...]:
        array = np.asarray(coverage_bin, dtype=np.int32).reshape(-1)
        return tuple(int(value) for value in array)

    @property
    def unique_bin_count(self) -> int:
        return len(self.active_bin_counts)

    def add_transition(self, transition):
        transition = {key: np.asarray(value) for key, value in transition.items()}
        if 'coverage_bin' not in transition:
            transition['coverage_bin'] = quantize_coverage_bin(self.env_id, transition['coverage_coords'])
        new_bin_key = self._bin_key(transition['coverage_bin'])

        if self.size == self.max_size:
            old_bin_key = self._bin_key(self._dict['coverage_bin'][self.pointer])
            self.active_bin_counts[old_bin_key] -= 1
            if self.active_bin_counts[old_bin_key] <= 0:
                del self.active_bin_counts[old_bin_key]

        for key, value in transition.items():
            self._dict[key][self.pointer] = value

        self.total_bin_counts[new_bin_key] += 1
        self.active_bin_counts[new_bin_key] += 1
        self.pointer = (self.pointer + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def _sample_indices(self, batch_size: int) -> np.ndarray:
        if self.size <= 0:
            raise ValueError('Cannot sample from an empty auxiliary replay buffer.')
        if self.mode == 'uniform':
            return np.random.randint(self.size, size=batch_size)

        weights = np.zeros(self.size, dtype=np.float64)
        for idx in range(self.size):
            bin_key = self._bin_key(self._dict['coverage_bin'][idx])
            count = float(self.total_bin_counts[bin_key])
            weights[idx] = 1.0 / np.power(count + self.priority_epsilon, self.priority_alpha)
        weight_sum = weights.sum()
        if weight_sum <= 0.0:
            return np.random.randint(self.size, size=batch_size)
        probabilities = weights / weight_sum
        return np.random.choice(self.size, size=batch_size, replace=True, p=probabilities)

    def sample(self, batch_size: int):
        idxs = self._sample_indices(batch_size)
        return {key: value[idxs] for key, value in self._dict.items()}
