from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from flax.core.frozen_dict import FrozenDict


def get_size(data):
    """Return the size of the dataset."""
    sizes = jax.tree_util.tree_map(lambda arr: len(arr), data)
    return max(jax.tree_util.tree_leaves(sizes))


@partial(jax.jit, static_argnames=('padding',))
def random_crop(img, crop_from, padding):
    """Randomly crop an image.

    Args:
        img: Image to crop.
        crop_from: Coordinates to crop from.
        padding: Padding size.
    """
    padded_img = jnp.pad(img, ((padding, padding), (padding, padding), (0, 0)), mode='edge')
    return jax.lax.dynamic_slice(padded_img, crop_from, img.shape)


@partial(jax.jit, static_argnames=('padding',))
def batched_random_crop(imgs, crop_froms, padding):
    """Batched version of random_crop."""
    return jax.vmap(random_crop, (0, 0, None))(imgs, crop_froms, padding)


class Dataset(FrozenDict):
    """Dataset class."""

    @classmethod
    def create(cls, freeze=True, **fields):
        """Create a dataset from the fields.

        Args:
            freeze: Whether to freeze the arrays.
            **fields: Keys and values of the dataset.
        """
        data = fields
        assert 'observations' in data
        if freeze:
            jax.tree_util.tree_map(lambda arr: arr.setflags(write=False), data)
        return cls(data)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.size = get_size(self._dict)
        self.frame_stack = None  # Number of frames to stack; set outside the class.
        self.p_aug = None  # Image augmentation probability; set outside the class.
        self.return_next_actions = False  # Whether to additionally return next actions; set outside the class.
        self.return_sample_indices = False  # Whether to include sampled dataset indices in batches.

    def get_random_idxs(self, num_idxs):
        """Return `num_idxs` random indices."""
        return np.random.randint(self.size, size=num_idxs)

    def sample(self, batch_size: int, idxs=None):
        """Sample a batch of transitions."""
        if idxs is None:
            idxs = self.get_random_idxs(batch_size)
        batch = self.get_subset(idxs)
        if self.p_aug is not None:
            # Apply random-crop image augmentation.
            if np.random.rand() < self.p_aug:
                self.augment(batch, ['observations', 'next_observations'])
        return batch

    def get_subset(self, idxs):
        """Return a subset of the dataset given the indices."""
        result = jax.tree_util.tree_map(lambda arr: arr[idxs], self._dict)
        if self.return_next_actions:
            # WARNING: This is incorrect at the end of the trajectory. Use with caution.
            result['next_actions'] = self._dict['actions'][np.minimum(idxs + 1, self.size - 1)]
        if self.return_sample_indices:
            result['indices'] = np.asarray(idxs, dtype=np.int64)
        return result

    def augment(self, batch, keys):
        """Apply image augmentation to the given keys."""
        padding = 3
        batch_size = len(batch[keys[0]])
        crop_froms = np.random.randint(0, 2 * padding + 1, (batch_size, 2))
        crop_froms = np.concatenate([crop_froms, np.zeros((batch_size, 1), dtype=np.int64)], axis=1)
        for key in keys:
            batch[key] = jax.tree_util.tree_map(
                lambda arr: np.array(batched_random_crop(arr, crop_froms, padding)) if len(arr.shape) == 4 else arr,
                batch[key],
            )


class ReplayBuffer(Dataset):
    """Replay buffer class.

    This class extends Dataset to support adding transitions.
    """

    @classmethod
    def create(cls, transition, size):
        """Create a replay buffer from the example transition.

        Args:
            transition: Example transition (dict).
            size: Size of the replay buffer.
        """

        def create_buffer(example):
            example = np.array(example)
            return np.zeros((size, *example.shape), dtype=example.dtype)

        buffer_dict = jax.tree_util.tree_map(create_buffer, transition)
        return cls(buffer_dict)

    @classmethod
    def create_from_initial_dataset(cls, init_dataset, size):
        """Create a replay buffer from the initial dataset.

        Args:
            init_dataset: Initial dataset.
            size: Size of the replay buffer.
        """

        def create_buffer(init_buffer):
            buffer = np.zeros((size, *init_buffer.shape[1:]), dtype=init_buffer.dtype)
            buffer[: len(init_buffer)] = init_buffer
            return buffer

        buffer_dict = jax.tree_util.tree_map(create_buffer, init_dataset)
        dataset = cls(buffer_dict)
        dataset.size = dataset.pointer = get_size(init_dataset)
        return dataset

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.max_size = get_size(self._dict)
        self.size = 0
        self.pointer = 0
        self.priority_sampling_enabled = False
        self.priority_uniform_prob = 1.0
        self.priority_epsilon = 1e-6
        self.priority_cap = 1.0
        self.initial_priority = 1.0
        self.priorities = np.zeros(self.max_size, dtype=np.float32)
        self.last_priority_diagnostics = {}

    def enable_priority_sampling(
        self,
        *,
        uniform_prob=0.75,
        epsilon=1e-6,
        priority_cap=1.0,
        initial_priority=1.0,
    ):
        """Enable capped priority sampling mixed with uniform replay."""
        self.priority_sampling_enabled = True
        self.priority_uniform_prob = float(np.clip(uniform_prob, 0.0, 1.0))
        self.priority_epsilon = float(max(epsilon, 0.0))
        self.priority_cap = float(max(priority_cap, self.priority_epsilon))
        self.initial_priority = float(np.clip(initial_priority, self.priority_epsilon, self.priority_cap))
        self.priorities[: self.max_size] = self.initial_priority

    def disable_priority_sampling(self):
        """Disable priority sampling and return to uniform replay."""
        self.priority_sampling_enabled = False
        self.priority_uniform_prob = 1.0
        self.last_priority_diagnostics = {}

    def get_random_idxs(self, num_idxs):
        """Return `num_idxs` replay indices."""
        if not self.priority_sampling_enabled or self.priority_uniform_prob >= 1.0:
            return super().get_random_idxs(num_idxs)
        return self.get_mixed_priority_idxs(num_idxs)

    def _valid_priorities(self):
        if self.size <= 0:
            return np.zeros(0, dtype=np.float32)
        priorities = np.asarray(self.priorities[: self.size], dtype=np.float64)
        priorities = np.nan_to_num(priorities, nan=0.0, posinf=self.priority_cap, neginf=0.0)
        priorities = np.clip(priorities, self.priority_epsilon, self.priority_cap)
        return priorities

    def _priority_probs(self):
        priorities = self._valid_priorities()
        if priorities.size == 0:
            return priorities
        if np.allclose(priorities, priorities[0]):
            return np.full(priorities.size, 1.0 / priorities.size, dtype=np.float64)
        total = float(np.sum(priorities))
        if not np.isfinite(total) or total <= 0.0:
            return np.full(priorities.size, 1.0 / priorities.size, dtype=np.float64)
        return priorities / total

    def mixed_priority_probs(self):
        """Return the active uniform-priority mixture distribution."""
        if self.size <= 0:
            return np.zeros(0, dtype=np.float64)
        uniform = np.full(self.size, 1.0 / self.size, dtype=np.float64)
        if not self.priority_sampling_enabled or self.priority_uniform_prob >= 1.0:
            return uniform
        priority_probs = self._priority_probs()
        mixture = self.priority_uniform_prob * uniform + (1.0 - self.priority_uniform_prob) * priority_probs
        total = float(np.sum(mixture))
        if not np.isfinite(total) or total <= 0.0:
            return uniform
        return mixture / total

    def get_mixed_priority_idxs(self, num_idxs):
        """Sample replay indices from the configured uniform-priority mixture."""
        probs = self.mixed_priority_probs()
        if probs.size == 0:
            raise ValueError('Cannot sample from an empty replay buffer.')
        return np.random.choice(self.size, size=num_idxs, replace=True, p=probs)

    def update_priorities(self, idxs, priorities):
        """Update stored priorities for sampled replay indices."""
        if not self.priority_sampling_enabled:
            return {}
        idxs = np.asarray(idxs, dtype=np.int64)
        raw_priorities = np.asarray(priorities, dtype=np.float32).reshape(-1)
        if idxs.size != raw_priorities.size:
            raise ValueError(f'Expected {idxs.size} priorities, got {raw_priorities.size}.')
        capped = np.nan_to_num(raw_priorities, nan=0.0, posinf=self.priority_cap, neginf=0.0)
        capped = np.clip(capped, self.priority_epsilon, self.priority_cap)
        self.priorities[idxs] = capped

        active_priorities = self._valid_priorities()
        active_probs = self.mixed_priority_probs()
        entropy = 0.0
        if active_probs.size > 0:
            entropy = float(-np.sum(active_probs * np.log(np.maximum(active_probs, 1e-12))))
        diagnostics = {
            'replay/sf_disagreement_mean': float(np.mean(raw_priorities)) if raw_priorities.size else 0.0,
            'replay/sf_disagreement_q50': float(np.quantile(raw_priorities, 0.50)) if raw_priorities.size else 0.0,
            'replay/sf_disagreement_q90': float(np.quantile(raw_priorities, 0.90)) if raw_priorities.size else 0.0,
            'replay/priority_entropy': entropy,
            'replay/priority_cap_hit_rate': float(np.mean(raw_priorities >= self.priority_cap)) if raw_priorities.size else 0.0,
            'replay/effective_uniform_fraction': self.priority_uniform_prob,
            'replay/effective_prioritized_fraction': 1.0 - self.priority_uniform_prob,
            'replay/active_priority_mean': float(np.mean(active_priorities)) if active_priorities.size else 0.0,
        }
        self.last_priority_diagnostics = diagnostics
        return diagnostics

    def add_transition(self, transition):
        """Add a transition to the replay buffer."""
        write_idx = self.pointer

        def set_idx(buffer, new_element):
            buffer[write_idx] = new_element

        jax.tree_util.tree_map(set_idx, self._dict, transition)
        if self.priority_sampling_enabled:
            self.priorities[write_idx] = self.initial_priority
        self.pointer = (self.pointer + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
            
    def clear(self):
        """Clear the replay buffer."""
        self.size = self.pointer = 0
        self.last_priority_diagnostics = {}
