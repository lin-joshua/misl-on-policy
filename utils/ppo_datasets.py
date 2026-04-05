from typing import Dict, Iterator

import jax
import numpy as np
from flax.core.frozen_dict import FrozenDict

from utils.datasets import get_size


class PPODataset(FrozenDict):
    """Simple dataset wrapper for PPO rollout batches."""

    @classmethod
    def create(cls, **fields):
        assert 'observations' in fields
        return cls(fields)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.size = get_size(self._dict)

    def get_subset(self, idxs):
        return jax.tree_util.tree_map(lambda arr: arr[idxs], self._dict)

    def iterate(self, batch_size: int, shuffle: bool = True, drop_last: bool = True) -> Iterator[Dict]:
        idxs = np.arange(self.size)
        if shuffle:
            np.random.shuffle(idxs)

        if self.size <= batch_size:
            yield self.get_subset(idxs)
            return

        for start in range(0, self.size, batch_size):
            end = start + batch_size
            if end > self.size and drop_last:
                break
            yield self.get_subset(idxs[start:end])


class PPORolloutBuffer:
    """On-policy rollout buffer for PPO."""

    @classmethod
    def create(cls, transition, size):
        def create_buffer(example):
            example = np.array(example)
            return np.zeros((size, *example.shape), dtype=example.dtype)

        buffer_dict = jax.tree_util.tree_map(create_buffer, transition)
        return cls(buffer_dict)

    def __init__(self, buffer_dict):
        self._dict = buffer_dict
        self.max_size = get_size(buffer_dict)
        self.size = 0
        self.pointer = 0

    def add_transition(self, transition):
        if self.pointer >= self.max_size:
            raise IndexError('Rollout buffer is full. Call clear() before reusing it.')

        def set_idx(buffer, new_element):
            buffer[self.pointer] = new_element

        jax.tree_util.tree_map(set_idx, self._dict, transition)
        self.pointer += 1
        self.size = self.pointer

    def clear(self):
        self.pointer = 0
        self.size = 0

    def compute_returns_and_advantages(self, last_value, discount, gae_lambda):
        rewards = self._dict['rewards'][: self.size]
        values = self._dict['values'][: self.size]
        masks = self._dict['masks'][: self.size]

        advantages = np.zeros_like(rewards, dtype=np.float32)
        last_gae = 0.0

        for t in reversed(range(self.size)):
            next_value = float(last_value) if t == self.size - 1 else float(values[t + 1])
            delta = rewards[t] + discount * masks[t] * next_value - values[t]
            last_gae = delta + discount * gae_lambda * masks[t] * last_gae
            advantages[t] = last_gae

        returns = advantages + values
        self._dict['advantages'][: self.size] = advantages
        self._dict['returns'][: self.size] = returns

    def as_dataset(self, normalize_advantages: bool = True):
        batch = {k: v[: self.size].copy() for k, v in self._dict.items()}

        if normalize_advantages:
            advantages = batch['advantages']
            batch['advantages'] = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        return PPODataset.create(**batch)


def explained_variance(y_pred, y_true):
    """Compute explained variance for value predictions."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    var_y = np.var(y_true)
    if var_y < 1e-8:
        return 0.0
    return float(1.0 - np.var(y_true - y_pred) / (var_y + 1e-8))
