from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from flax.core.frozen_dict import FrozenDict
from scipy.spatial import cKDTree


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

    FRONTIER_SUPPORTED_ENVS = frozenset({'ant', 'half_cheetah', 'quadruped', 'humanoid'})
    FRONTIER_WEIGHT_EPS = 1e-6
    FRONTIER_TREE_REBUILD_THRESHOLD = 2048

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
        self.replay_sampler = 'uniform'
        self.frontier_enabled = False
        self.frontier_fraction = 0.5
        self.frontier_k = 10
        self.frontier_alpha = 1.0
        self.frontier_tau = 50_000.0
        self.frontier_cache_size = 50_000
        self.frontier_min_size_before_sampling = 1_000
        self.frontier_feature_source = 'next_coordinates'
        self.frontier_feature_dim = None
        self.frontier_features = None
        self.frontier_feature_valid = np.zeros(self.max_size, dtype=bool)
        self.frontier_slot_generations = np.zeros(self.max_size, dtype=np.int64)
        self.frontier_insert_step = 0
        self._frontier_cache_replay_idx = None
        self._frontier_cache_generation = None
        self._frontier_cache_insert_step = None
        self._frontier_cache_rarity = None
        self._frontier_cache_weight = None
        self._frontier_cache_features = None
        self._frontier_cache_active = None
        self._frontier_cache_slot_version = None
        self._frontier_replay_to_cache_slot = np.full(self.max_size, -1, dtype=np.int64)
        self._frontier_cache_count = 0
        self._frontier_next_free_slot = 0
        self._frontier_free_slots = []
        self._frontier_tree = None
        self._frontier_tree_slots = np.empty((0,), dtype=np.int64)
        self._frontier_tree_versions = np.empty((0,), dtype=np.int64)
        self._frontier_tree_slot_positions = None
        self._frontier_tree_dirty = None
        self._frontier_tree_dirty_count = 0
        self._frontier_pending_slots = None
        self._frontier_pending_count = 0
        self._last_sample_diagnostics = None
        self._initialize_frontier_cache_arrays(self.frontier_cache_size)

    def configure_frontier_sampler(
        self,
        *,
        replay_sampler='uniform',
        frontier_fraction=0.5,
        frontier_k=10,
        frontier_alpha=1.0,
        frontier_tau=50_000.0,
        frontier_cache_size=50_000,
        frontier_min_size_before_sampling=1_000,
        frontier_feature_source='next_coordinates',
        env_id=None,
    ):
        self.frontier_fraction = float(frontier_fraction)
        self.frontier_k = max(1, int(frontier_k))
        self.frontier_alpha = float(frontier_alpha)
        self.frontier_tau = float(frontier_tau)
        self.frontier_cache_size = max(1, int(frontier_cache_size))
        self.frontier_min_size_before_sampling = max(1, int(frontier_min_size_before_sampling))
        self.frontier_feature_source = str(frontier_feature_source)
        self.frontier_enabled = (
            replay_sampler == 'frontier_knn'
            and self.frontier_feature_source == 'next_coordinates'
            and (env_id is None or env_id in self.FRONTIER_SUPPORTED_ENVS)
        )
        self.replay_sampler = 'frontier_knn' if self.frontier_enabled else 'uniform'
        self._last_sample_diagnostics = None
        self._initialize_frontier_cache_arrays(self.frontier_cache_size)

    def get_last_sample_diagnostics(self):
        if self._last_sample_diagnostics is None:
            return None
        return dict(self._last_sample_diagnostics)

    def _normalize_sampling_features(self, sampling_features):
        if not self.frontier_enabled or sampling_features is None:
            return None
        features = np.asarray(sampling_features, dtype=np.float32).reshape(-1)
        if features.size == 0 or not np.all(np.isfinite(features)):
            return None
        return features

    def _store_sampling_features(self, idx, sampling_features):
        if sampling_features is None:
            self.frontier_feature_valid[idx] = False
            return None

        if self.frontier_features is None:
            self.frontier_feature_dim = int(sampling_features.shape[0])
            self.frontier_features = np.zeros((self.max_size, self.frontier_feature_dim), dtype=np.float32)
        if sampling_features.shape != (self.frontier_feature_dim,):
            self.frontier_feature_valid[idx] = False
            return None

        self.frontier_features[idx] = sampling_features
        self.frontier_feature_valid[idx] = True
        return sampling_features

    @property
    def frontier_cache(self):
        return self._materialize_frontier_candidates()

    def _initialize_frontier_cache_arrays(self, cache_size):
        cache_size = max(1, int(cache_size))
        self._frontier_cache_replay_idx = np.full(cache_size, -1, dtype=np.int64)
        self._frontier_cache_generation = np.zeros(cache_size, dtype=np.int64)
        self._frontier_cache_insert_step = np.zeros(cache_size, dtype=np.int64)
        self._frontier_cache_rarity = np.zeros(cache_size, dtype=np.float64)
        self._frontier_cache_weight = np.zeros(cache_size, dtype=np.float64)
        self._frontier_cache_active = np.zeros(cache_size, dtype=bool)
        self._frontier_cache_slot_version = np.zeros(cache_size, dtype=np.int64)
        self._frontier_cache_features = (
            None
            if self.frontier_feature_dim is None
            else np.zeros((cache_size, self.frontier_feature_dim), dtype=np.float32)
        )
        self._frontier_replay_to_cache_slot.fill(-1)
        self._frontier_cache_count = 0
        self._frontier_next_free_slot = 0
        self._frontier_free_slots = []
        self._reset_frontier_tree_state(cache_size)

    def _reset_frontier_tree_state(self, cache_size=None):
        if cache_size is None:
            cache_size = self.frontier_cache_size
        self._frontier_tree = None
        self._frontier_tree_slots = np.empty((0,), dtype=np.int64)
        self._frontier_tree_versions = np.empty((0,), dtype=np.int64)
        self._frontier_tree_slot_positions = np.full(cache_size, -1, dtype=np.int64)
        self._frontier_tree_dirty = np.zeros(cache_size, dtype=bool)
        self._frontier_tree_dirty_count = 0
        self._frontier_pending_slots = np.zeros(cache_size, dtype=bool)
        self._frontier_pending_count = 0

    def _ensure_frontier_cache_feature_shape(self, feature_dim):
        if self._frontier_cache_features is not None:
            return
        self._frontier_cache_features = np.zeros((self.frontier_cache_size, feature_dim), dtype=np.float32)

    def _frontier_active_slots(self):
        if self._frontier_cache_count == 0:
            return np.empty((0,), dtype=np.int64)
        return np.flatnonzero(self._frontier_cache_active)

    def _is_valid_frontier_slot(self, slot):
        if not (0 <= slot < self.frontier_cache_size) or not self._frontier_cache_active[slot]:
            return False
        idx = int(self._frontier_cache_replay_idx[slot])
        return (
            0 <= idx < self.max_size
            and self.frontier_feature_valid[idx]
            and self.frontier_slot_generations[idx] == self._frontier_cache_generation[slot]
            and self._frontier_replay_to_cache_slot[idx] == slot
        )

    def _is_valid_frontier_candidate(self, candidate):
        idx = candidate['replay_idx']
        return (
            0 <= idx < self.max_size
            and self.frontier_feature_valid[idx]
            and self.frontier_slot_generations[idx] == candidate['generation']
            and self._frontier_replay_to_cache_slot[idx] >= 0
        )

    def _get_valid_frontier_candidates(self):
        return self._materialize_frontier_candidates()

    def _materialize_frontier_candidates(self):
        slots = self._frontier_active_slots()
        if slots.size == 0:
            return []
        valid_slots = [int(slot) for slot in slots if self._is_valid_frontier_slot(int(slot))]
        valid_slots.sort(key=lambda slot: int(self._frontier_cache_insert_step[slot]))
        return [
            {
                'replay_idx': int(self._frontier_cache_replay_idx[slot]),
                'generation': int(self._frontier_cache_generation[slot]),
                'insert_step': int(self._frontier_cache_insert_step[slot]),
                'rarity': float(self._frontier_cache_rarity[slot]),
                'weight': float(self._frontier_cache_weight[slot]),
            }
            for slot in valid_slots
        ]

    def _recency_factor(self, current_insert_step, candidate_insert_step):
        if self.frontier_tau <= 0:
            return 1.0
        return float(np.exp(-(current_insert_step - candidate_insert_step) / self.frontier_tau))

    def _recency_factors(self, candidate_insert_steps):
        if self.frontier_tau <= 0:
            return np.ones_like(candidate_insert_steps, dtype=np.float64)
        return np.exp(-(self.frontier_insert_step - candidate_insert_steps) / self.frontier_tau).astype(np.float64)

    def _frontier_effective_priorities(self, slots):
        if len(slots) == 0:
            return np.empty((0,), dtype=np.float64)
        return self._frontier_cache_weight[slots] * self._recency_factors(self._frontier_cache_insert_step[slots])

    def _build_frontier_tree(self):
        slots = self._frontier_active_slots()
        if slots.size == 0 or self._frontier_cache_features is None:
            self._reset_frontier_tree_state(self.frontier_cache_size)
            return
        valid_mask = np.asarray([self._is_valid_frontier_slot(int(slot)) for slot in slots], dtype=bool)
        slots = slots[valid_mask]
        if slots.size == 0:
            self._reset_frontier_tree_state(self.frontier_cache_size)
            return
        self._frontier_tree = cKDTree(self._frontier_cache_features[slots])
        self._frontier_tree_slots = slots.astype(np.int64, copy=True)
        self._frontier_tree_versions = self._frontier_cache_slot_version[slots].copy()
        self._frontier_tree_slot_positions.fill(-1)
        self._frontier_tree_slot_positions[slots] = np.arange(slots.size, dtype=np.int64)
        self._frontier_tree_dirty.fill(False)
        self._frontier_tree_dirty_count = 0
        self._frontier_pending_slots.fill(False)
        self._frontier_pending_count = 0

    def _mark_frontier_tree_slot_dirty(self, slot):
        if self._frontier_tree_slot_positions[slot] >= 0 and not self._frontier_tree_dirty[slot]:
            self._frontier_tree_dirty[slot] = True
            self._frontier_tree_dirty_count += 1

    def _mark_frontier_slot_pending(self, slot):
        if not self._frontier_pending_slots[slot]:
            self._frontier_pending_slots[slot] = True
            self._frontier_pending_count += 1

    def _maybe_rebuild_frontier_tree(self):
        if self._frontier_cache_count == 0:
            return
        if self._frontier_tree is None:
            self._build_frontier_tree()
        elif (
            self._frontier_tree_dirty_count > self.FRONTIER_TREE_REBUILD_THRESHOLD
            or self._frontier_pending_count > self.FRONTIER_TREE_REBUILD_THRESHOLD
        ):
            self._build_frontier_tree()

    def _frontier_exact_neighbor_distances(self, sampling_features, slots):
        if len(slots) == 0:
            return np.empty((0,), dtype=np.float64)
        distances = np.linalg.norm(
            self._frontier_cache_features[slots].astype(np.float64) - sampling_features[None].astype(np.float64),
            axis=1,
        )
        return distances[np.isfinite(distances)]

    def _compute_frontier_rarity(self, sampling_features):
        active_count = self._frontier_cache_count
        if active_count == 0 or self._frontier_cache_features is None:
            return 0.0

        num_neighbors = min(active_count, self.frontier_k)
        if num_neighbors == 0:
            return 0.0

        self._maybe_rebuild_frontier_tree()
        distance_chunks = []
        if self._frontier_tree is not None and self._frontier_tree.n > 0:
            tree_k = min(self._frontier_tree.n, num_neighbors + self._frontier_tree_dirty_count)
            tree_distances, tree_positions = self._frontier_tree.query(sampling_features, k=tree_k)
            tree_distances = np.atleast_1d(tree_distances)
            tree_positions = np.atleast_1d(tree_positions)
            valid_tree_distances = []
            for distance, position in zip(tree_distances, tree_positions):
                if not np.isfinite(distance) or position >= len(self._frontier_tree_slots):
                    continue
                slot = int(self._frontier_tree_slots[int(position)])
                if (
                    self._frontier_cache_active[slot]
                    and self._frontier_cache_slot_version[slot] == self._frontier_tree_versions[int(position)]
                    and self._is_valid_frontier_slot(slot)
                ):
                    valid_tree_distances.append(float(distance))
            if valid_tree_distances:
                distance_chunks.append(np.asarray(valid_tree_distances, dtype=np.float64))

        if self._frontier_pending_count > 0:
            pending_slots = np.flatnonzero(self._frontier_pending_slots & self._frontier_cache_active)
            if pending_slots.size:
                valid_pending_slots = np.asarray(
                    [slot for slot in pending_slots if self._is_valid_frontier_slot(int(slot))],
                    dtype=np.int64,
                )
                if valid_pending_slots.size:
                    distance_chunks.append(self._frontier_exact_neighbor_distances(sampling_features, valid_pending_slots))

        distances = np.concatenate(distance_chunks) if distance_chunks else np.empty((0,), dtype=np.float64)
        if distances.size < num_neighbors:
            active_slots = self._frontier_active_slots()
            valid_active_slots = np.asarray(
                [slot for slot in active_slots if self._is_valid_frontier_slot(int(slot))],
                dtype=np.int64,
            )
            distances = self._frontier_exact_neighbor_distances(sampling_features, valid_active_slots)
            if distances.size == 0:
                return 0.0

        num_neighbors = min(distances.size, num_neighbors)
        if num_neighbors == distances.size:
            nearest_distances = distances
        else:
            nearest_indices = np.argpartition(distances, num_neighbors - 1)[:num_neighbors]
            nearest_distances = distances[nearest_indices]
        return float(nearest_distances.mean())

    def _trim_frontier_cache(self):
        slots = self._frontier_active_slots()
        if slots.size == 0:
            return
        replay_idxs = self._frontier_cache_replay_idx[slots]
        in_bounds = (replay_idxs >= 0) & (replay_idxs < self.max_size)
        valid_mask = in_bounds.copy()
        bounded_slots = slots[in_bounds]
        bounded_replay_idxs = replay_idxs[in_bounds]
        valid_mask[in_bounds] = (
            self.frontier_feature_valid[bounded_replay_idxs]
            & (self.frontier_slot_generations[bounded_replay_idxs] == self._frontier_cache_generation[bounded_slots])
            & (self._frontier_replay_to_cache_slot[bounded_replay_idxs] == bounded_slots)
        )
        for slot in slots[~valid_mask]:
            self._invalidate_frontier_cache_slot(int(slot))

    def _build_frontier_candidate(self, idx, generation, sampling_features):
        if sampling_features is None:
            return None
        rarity = self._compute_frontier_rarity(sampling_features)
        weight = float(max(rarity, self.FRONTIER_WEIGHT_EPS) ** self.frontier_alpha)
        return {
            'replay_idx': int(idx),
            'generation': int(generation),
            'insert_step': int(self.frontier_insert_step),
            'rarity': rarity,
            'weight': weight,
        }

    def _invalidate_frontier_cache_slot(self, slot):
        if not (0 <= slot < self.frontier_cache_size) or not self._frontier_cache_active[slot]:
            return
        replay_idx = int(self._frontier_cache_replay_idx[slot])
        if 0 <= replay_idx < self.max_size and self._frontier_replay_to_cache_slot[replay_idx] == slot:
            self._frontier_replay_to_cache_slot[replay_idx] = -1
        self._frontier_cache_active[slot] = False
        self._frontier_cache_count -= 1
        self._frontier_cache_slot_version[slot] += 1
        self._frontier_cache_replay_idx[slot] = -1
        if self._frontier_pending_slots[slot]:
            self._frontier_pending_slots[slot] = False
            self._frontier_pending_count -= 1
        self._mark_frontier_tree_slot_dirty(slot)
        self._frontier_free_slots.append(slot)

    def _invalidate_frontier_replay_idx(self, replay_idx):
        slot = int(self._frontier_replay_to_cache_slot[replay_idx])
        if slot >= 0:
            self._invalidate_frontier_cache_slot(slot)

    def _claim_frontier_cache_slot(self, candidate_priority):
        while self._frontier_free_slots:
            slot = int(self._frontier_free_slots.pop())
            if not self._frontier_cache_active[slot]:
                return slot
        if self._frontier_next_free_slot < self.frontier_cache_size:
            slot = self._frontier_next_free_slot
            self._frontier_next_free_slot += 1
            return slot

        slots = self._frontier_active_slots()
        if slots.size == 0:
            return None
        priorities = self._frontier_effective_priorities(slots)
        replace_position = int(np.argmin(priorities))
        replace_slot = int(slots[replace_position])
        if candidate_priority <= priorities[replace_position]:
            return None
        replay_idx = int(self._frontier_cache_replay_idx[replace_slot])
        if 0 <= replay_idx < self.max_size and self._frontier_replay_to_cache_slot[replay_idx] == replace_slot:
            self._frontier_replay_to_cache_slot[replay_idx] = -1
        self._frontier_cache_active[replace_slot] = False
        self._frontier_cache_count -= 1
        self._frontier_cache_slot_version[replace_slot] += 1
        if self._frontier_pending_slots[replace_slot]:
            self._frontier_pending_slots[replace_slot] = False
            self._frontier_pending_count -= 1
        self._mark_frontier_tree_slot_dirty(replace_slot)
        return replace_slot

    def _insert_frontier_candidate(self, candidate, sampling_features):
        priority = candidate['weight']
        slot = self._claim_frontier_cache_slot(priority)
        if slot is None:
            return
        replay_idx = int(candidate['replay_idx'])
        self._frontier_cache_replay_idx[slot] = replay_idx
        self._frontier_cache_generation[slot] = int(candidate['generation'])
        self._frontier_cache_insert_step[slot] = int(candidate['insert_step'])
        self._frontier_cache_rarity[slot] = float(candidate['rarity'])
        self._frontier_cache_weight[slot] = float(candidate['weight'])
        self._frontier_cache_features[slot] = sampling_features
        self._frontier_cache_active[slot] = True
        self._frontier_cache_count += 1
        self._frontier_cache_slot_version[slot] += 1
        self._frontier_replay_to_cache_slot[replay_idx] = slot
        self._mark_frontier_slot_pending(slot)

    def _uniform_sample(self, batch_size, idxs=None):
        self._last_sample_diagnostics = None
        return super().sample(batch_size, idxs=idxs)

    def _set_frontier_sample_diagnostics(
        self,
        *,
        batch_size,
        frontier_count,
        cache_size,
        valid_candidates,
        mean_sample_weight,
        mean_rarity,
        uniform_fallback_count,
    ):
        divisor = max(batch_size, 1)
        self._last_sample_diagnostics = {
            'replay_frontier_fraction_effective': frontier_count / divisor,
            'replay_frontier_cache_size': float(cache_size),
            'replay_frontier_valid_candidates': float(valid_candidates),
            'replay_frontier_mean_sample_weight': float(mean_sample_weight),
            'replay_frontier_mean_rarity': float(mean_rarity),
            'replay_frontier_uniform_fallback_fraction': uniform_fallback_count / divisor,
        }

    def sample(self, batch_size: int, idxs=None):
        if idxs is not None or not self.frontier_enabled:
            return self._uniform_sample(batch_size, idxs=idxs)

        self._trim_frontier_cache()
        requested_frontier = min(batch_size, max(0, int(round(batch_size * self.frontier_fraction))))
        valid_candidate_count = self._frontier_cache_count

        if self.size < max(batch_size, self.frontier_min_size_before_sampling):
            self._set_frontier_sample_diagnostics(
                batch_size=batch_size,
                frontier_count=0,
                cache_size=valid_candidate_count,
                valid_candidates=valid_candidate_count,
                mean_sample_weight=0.0,
                mean_rarity=0.0,
                uniform_fallback_count=batch_size,
            )
            return super().sample(batch_size)

        frontier_count = min(requested_frontier, valid_candidate_count)
        mean_sample_weight = 0.0
        mean_rarity = 0.0
        frontier_idxs = np.empty((0,), dtype=np.int64)

        if frontier_count > 0:
            candidate_slots = self._frontier_active_slots()
            effective_weights = self._frontier_effective_priorities(candidate_slots)
            positive_mask = np.isfinite(effective_weights) & (effective_weights > 0)
            if np.any(positive_mask):
                weighted_slots = candidate_slots[positive_mask]
                weighted_values = effective_weights[positive_mask]
                frontier_count = min(frontier_count, len(weighted_slots))
                random_values = np.maximum(np.random.random(len(weighted_slots)), np.finfo(np.float64).tiny)
                sampling_keys = np.log(random_values) / weighted_values
                if frontier_count == len(weighted_slots):
                    choice_indices = np.arange(len(weighted_slots))
                else:
                    choice_indices = np.argpartition(sampling_keys, -frontier_count)[-frontier_count:]
                chosen_slots = weighted_slots[choice_indices]
                frontier_idxs = self._frontier_cache_replay_idx[chosen_slots].astype(np.int64, copy=True)
                mean_sample_weight = float(np.mean(self._frontier_cache_weight[chosen_slots]))
                mean_rarity = float(np.mean(self._frontier_cache_rarity[chosen_slots]))
            else:
                frontier_count = 0

        uniform_count = batch_size - frontier_count
        uniform_fallback_count = max(0, requested_frontier - frontier_count)
        uniform_idxs = self.get_random_idxs(uniform_count) if uniform_count > 0 else np.empty((0,), dtype=np.int64)
        sampled_idxs = np.concatenate([frontier_idxs, uniform_idxs], axis=0)
        batch = self.get_subset(sampled_idxs)
        if self.p_aug is not None and np.random.rand() < self.p_aug:
            self.augment(batch, ['observations', 'next_observations'])

        self._set_frontier_sample_diagnostics(
            batch_size=batch_size,
            frontier_count=frontier_count,
            cache_size=self._frontier_cache_count,
            valid_candidates=self._frontier_cache_count,
            mean_sample_weight=mean_sample_weight,
            mean_rarity=mean_rarity,
            uniform_fallback_count=max(0, uniform_fallback_count),
        )
        return batch

    def add_transition(self, transition):
        """Add a transition to the replay buffer."""

        idx = self.pointer
        generation = int(self.frontier_slot_generations[idx]) + 1
        sampling_features = self._normalize_sampling_features(transition.get('sampling_features'))
        stored_transition = {key: transition[key] for key in self._dict}

        def set_idx(buffer, new_element):
            buffer[idx] = new_element

        jax.tree_util.tree_map(set_idx, self._dict, stored_transition)
        if self.frontier_enabled:
            self._invalidate_frontier_replay_idx(idx)
        self.frontier_slot_generations[idx] = generation
        if self.frontier_enabled:
            stored_features = self._store_sampling_features(idx, sampling_features)
            if stored_features is not None:
                self._ensure_frontier_cache_feature_shape(stored_features.shape[0])
                frontier_candidate = self._build_frontier_candidate(idx, generation, stored_features)
                if frontier_candidate is not None:
                    self._insert_frontier_candidate(frontier_candidate, stored_features)
        self.pointer = (self.pointer + 1) % self.max_size
        self.size = max(self.pointer, self.size)
        self.frontier_insert_step += 1

    def clear(self):
        """Clear the replay buffer."""
        self.size = self.pointer = 0
        self.frontier_feature_valid.fill(False)
        self.frontier_slot_generations.fill(0)
        self.frontier_insert_step = 0
        self._initialize_frontier_cache_arrays(self.frontier_cache_size)
        self._last_sample_diagnostics = None
