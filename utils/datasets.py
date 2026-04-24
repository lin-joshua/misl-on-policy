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
        self.coverage_sampling_enabled = False
        self.coverage_sampling_uniform_mix = 0.0
        self.coverage_sampling_profile = None
        self._coverage_bucket_indices = {}
        self._coverage_bucket_positions = {}
        self._coverage_buckets = []
        self._coverage_index_to_bucket = [None] * self.max_size
        self._coverage_index_positions = np.full(self.max_size, -1, dtype=np.int64)

    def configure_coverage_sampling(self, *, env_id: str, uniform_mix: float = 0.1):
        """Enable online coverage-balanced replay sampling."""
        self.coverage_sampling_enabled = True
        self.coverage_sampling_uniform_mix = float(np.clip(uniform_mix, 0.0, 1.0))
        self.coverage_sampling_profile = _coverage_profile(env_id)
        return self

    def add_transition(self, transition, metadata=None):
        """Add a transition to the replay buffer."""
        index = self.pointer
        if self.coverage_sampling_enabled:
            self._remove_coverage_index(index)

        def set_idx(buffer, new_element):
            buffer[index] = new_element

        jax.tree_util.tree_map(set_idx, self._dict, transition)
        self.pointer = (self.pointer + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
        if self.coverage_sampling_enabled:
            self._add_coverage_index(index, metadata)
            
    def clear(self):
        """Clear the replay buffer."""
        self.size = self.pointer = 0
        self._coverage_bucket_indices.clear()
        self._coverage_bucket_positions.clear()
        self._coverage_buckets.clear()
        self._coverage_index_to_bucket = [None] * self.max_size
        self._coverage_index_positions.fill(-1)

    def get_random_idxs(self, num_idxs):
        """Return `num_idxs` random indices."""
        if not self.coverage_sampling_enabled or len(self._coverage_buckets) == 0:
            return super().get_random_idxs(num_idxs)

        idxs = np.empty(num_idxs, dtype=np.int64)
        uniform_mask = np.random.rand(num_idxs) < self.coverage_sampling_uniform_mix
        if uniform_mask.any():
            idxs[uniform_mask] = super().get_random_idxs(int(uniform_mask.sum()))

        balanced_positions = np.flatnonzero(~uniform_mask)
        for position in balanced_positions:
            bucket = self._coverage_buckets[np.random.randint(len(self._coverage_buckets))]
            bucket_indices = self._coverage_bucket_indices[bucket]
            idxs[position] = bucket_indices[np.random.randint(len(bucket_indices))]
        return idxs

    def _add_coverage_index(self, index, metadata):
        if metadata is None:
            return
        coords = metadata.get('coverage_coords') if isinstance(metadata, dict) else None
        if coords is None:
            coords = metadata.get('next_coordinates') if isinstance(metadata, dict) else None
        if coords is None:
            return

        bucket = _quantize_coverage_coords(coords, self.coverage_sampling_profile)
        if bucket not in self._coverage_bucket_indices:
            self._coverage_bucket_indices[bucket] = []
            self._coverage_bucket_positions[bucket] = len(self._coverage_buckets)
            self._coverage_buckets.append(bucket)

        bucket_indices = self._coverage_bucket_indices[bucket]
        self._coverage_index_to_bucket[index] = bucket
        self._coverage_index_positions[index] = len(bucket_indices)
        bucket_indices.append(index)

    def _remove_coverage_index(self, index):
        bucket = self._coverage_index_to_bucket[index]
        if bucket is None:
            return

        bucket_indices = self._coverage_bucket_indices[bucket]
        position = int(self._coverage_index_positions[index])
        last_index = bucket_indices[-1]
        bucket_indices[position] = last_index
        self._coverage_index_positions[last_index] = position
        bucket_indices.pop()
        self._coverage_index_to_bucket[index] = None
        self._coverage_index_positions[index] = -1

        if len(bucket_indices) == 0:
            del self._coverage_bucket_indices[bucket]
            bucket_position = self._coverage_bucket_positions.pop(bucket)
            last_position = len(self._coverage_buckets) - 1
            last_bucket = self._coverage_buckets[-1]
            if bucket_position != last_position:
                self._coverage_buckets[bucket_position] = last_bucket
                self._coverage_bucket_positions[last_bucket] = bucket_position
            self._coverage_buckets.pop()


def _coverage_profile(env_id: str) -> str:
    if env_id in {'ant', 'quadruped', 'humanoid'}:
        return 'xy_floor'
    if env_id == 'half_cheetah':
        return 'x_floor'
    if env_id == 'kitchen':
        return 'task_coverage'
    if env_id == 'robobin':
        return 'state_round_2'
    raise ValueError(f'Unsupported coverage-balanced replay environment `{env_id}`.')


def _quantize_coverage_coords(coords, profile: str):
    coords = np.asarray(coords, dtype=np.float32).reshape(-1)
    if profile == 'xy_floor':
        return tuple(np.floor(coords[:2]).astype(np.int64).tolist())
    if profile == 'x_floor':
        return tuple(np.floor(coords[:1]).astype(np.int64).tolist())
    if profile == 'state_round_2':
        return tuple(np.round(coords[:9], decimals=2).astype(np.float32).tolist())
    if profile == 'task_coverage':
        return tuple(np.round(coords[:2], decimals=2).astype(np.float32).tolist())
    raise ValueError(f'Unsupported coverage sampling profile `{profile}`.')
