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
        dataset.size = get_size(init_dataset)
        dataset.pointer = dataset.size % dataset.max_size
        return dataset

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.max_size = get_size(self._dict)
        self.size = 0
        self.pointer = 0
        self.latent_bucket_balancing_enabled = False
        self.latent_bucket_uniform_prob = 1.0
        self.latent_bucket_prototype_seed = 0
        self.latent_bucket_ids = None
        self.latent_bucket_positions = None
        self.latent_bucket_members = None
        self.latent_bucket_prototypes = None

    def configure_latent_bucket_balancing(self, *, num_buckets, uniform_prob=0.75, prototype_seed=0):
        """Enable latent-bucket-balanced replay sampling.

        Sampling draws `uniform_prob` of indices uniformly and the remainder by
        first choosing a nonempty latent bucket uniformly, then an index from it.
        """
        if 'latents' not in self._dict:
            raise ValueError('Latent bucket balancing requires replay transitions with `latents`.')
        num_buckets = int(num_buckets)
        if num_buckets <= 0:
            raise ValueError('num_buckets must be positive.')
        uniform_prob = float(uniform_prob)
        if not 0.0 <= uniform_prob <= 1.0:
            raise ValueError('uniform_prob must be in [0, 1].')

        latent_dim = int(self._dict['latents'].shape[-1])
        rng = np.random.default_rng(int(prototype_seed))
        prototypes = rng.normal(size=(num_buckets, latent_dim)).astype(np.float32)
        prototypes /= np.maximum(np.linalg.norm(prototypes, axis=-1, keepdims=True), 1e-6)

        self.latent_bucket_balancing_enabled = True
        self.latent_bucket_uniform_prob = uniform_prob
        self.latent_bucket_prototype_seed = int(prototype_seed)
        self.latent_bucket_prototypes = prototypes
        self.latent_bucket_ids = np.full(self.max_size, -1, dtype=np.int32)
        self.latent_bucket_positions = np.full(self.max_size, -1, dtype=np.int32)
        self.latent_bucket_members = [[] for _ in range(num_buckets)]

        for idx in range(self.size):
            self._add_latent_bucket_membership(idx, self._dict['latents'][idx])

    def _latent_bucket_for_latent(self, latent):
        latent = np.asarray(latent, dtype=np.float32).reshape(-1)
        norm = np.linalg.norm(latent)
        normalized = latent / max(norm, 1e-6)
        return int(np.argmax(self.latent_bucket_prototypes @ normalized))

    def _remove_latent_bucket_membership(self, idx):
        if not self.latent_bucket_balancing_enabled:
            return
        bucket = int(self.latent_bucket_ids[idx])
        if bucket < 0:
            return
        position = int(self.latent_bucket_positions[idx])
        members = self.latent_bucket_members[bucket]
        last_idx = members[-1]
        members[position] = last_idx
        self.latent_bucket_positions[last_idx] = position
        members.pop()
        self.latent_bucket_ids[idx] = -1
        self.latent_bucket_positions[idx] = -1

    def _add_latent_bucket_membership(self, idx, latent):
        bucket = self._latent_bucket_for_latent(latent)
        members = self.latent_bucket_members[bucket]
        self.latent_bucket_ids[idx] = bucket
        self.latent_bucket_positions[idx] = len(members)
        members.append(idx)

    def get_random_idxs(self, num_idxs):
        """Return `num_idxs` random indices."""
        if (
            not self.latent_bucket_balancing_enabled
            or self.latent_bucket_uniform_prob >= 1.0
            or self.size == 0
        ):
            return super().get_random_idxs(num_idxs)

        idxs = np.empty(num_idxs, dtype=np.int64)
        uniform_mask = np.random.rand(num_idxs) < self.latent_bucket_uniform_prob
        num_uniform = int(np.sum(uniform_mask))
        if num_uniform:
            idxs[uniform_mask] = np.random.randint(self.size, size=num_uniform)

        num_balanced = num_idxs - num_uniform
        if num_balanced:
            nonempty_buckets = [bucket for bucket, members in enumerate(self.latent_bucket_members) if members]
            if not nonempty_buckets:
                idxs[~uniform_mask] = np.random.randint(self.size, size=num_balanced)
            else:
                balanced_idxs = []
                for _ in range(num_balanced):
                    bucket = nonempty_buckets[np.random.randint(len(nonempty_buckets))]
                    members = self.latent_bucket_members[bucket]
                    balanced_idxs.append(members[np.random.randint(len(members))])
                idxs[~uniform_mask] = np.asarray(balanced_idxs, dtype=np.int64)
        return idxs

    def add_transition(self, transition):
        """Add a transition to the replay buffer."""

        def set_idx(buffer, new_element):
            buffer[self.pointer] = new_element

        self._remove_latent_bucket_membership(self.pointer)
        jax.tree_util.tree_map(set_idx, self._dict, transition)
        if self.latent_bucket_balancing_enabled:
            self._add_latent_bucket_membership(self.pointer, transition['latents'])
        self.pointer = (self.pointer + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
            
    def clear(self):
        """Clear the replay buffer."""
        self.size = self.pointer = 0
        if self.latent_bucket_balancing_enabled:
            self.latent_bucket_ids.fill(-1)
            self.latent_bucket_positions.fill(-1)
            self.latent_bucket_members = [[] for _ in range(len(self.latent_bucket_members))]
