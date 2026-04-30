import unittest

import numpy as np

from utils.datasets import ReplayBuffer


def _transition(value):
    value = float(value)
    observation = np.array([value, value + 0.5], dtype=np.float32)
    return {
        'observations': observation,
        'actions': np.array([value], dtype=np.float32),
        'rewards': np.float32(value),
        'masks': np.float32(1.0),
        'next_observations': observation + 1.0,
    }


class ReplayBufferFrontierSamplerTest(unittest.TestCase):
    def _make_buffer(self, size=32):
        return ReplayBuffer.create(_transition(0.0), size=size)

    def test_uniform_mode_matches_legacy_random_index_sampling(self):
        buffer = self._make_buffer()
        buffer.configure_frontier_sampler(replay_sampler='uniform', env_id='ant')
        for value in range(10):
            transition = _transition(value)
            transition['sampling_features'] = np.array([value, value + 1], dtype=np.float32)
            buffer.add_transition(transition)

        np.random.seed(123)
        expected_idxs = np.random.randint(buffer.size, size=5)
        expected_batch = buffer.get_subset(expected_idxs)

        np.random.seed(123)
        batch = buffer.sample(5)

        self.assertEqual(set(batch.keys()), set(expected_batch.keys()))
        for key in expected_batch:
            np.testing.assert_array_equal(batch[key], expected_batch[key])
        self.assertNotIn('sampling_features', batch)
        self.assertIsNone(buffer.get_last_sample_diagnostics())

    def test_frontier_mode_falls_back_to_uniform_when_replay_is_too_small(self):
        buffer = self._make_buffer()
        buffer.configure_frontier_sampler(
            replay_sampler='frontier_knn',
            frontier_fraction=0.5,
            frontier_min_size_before_sampling=8,
            env_id='ant',
        )
        for value in range(4):
            transition = _transition(value)
            transition['sampling_features'] = np.array([value, value + 1], dtype=np.float32)
            buffer.add_transition(transition)

        np.random.seed(7)
        expected_idxs = np.random.randint(buffer.size, size=4)
        expected_batch = buffer.get_subset(expected_idxs)

        np.random.seed(7)
        batch = buffer.sample(4)

        for key in expected_batch:
            np.testing.assert_array_equal(batch[key], expected_batch[key])

        diagnostics = buffer.get_last_sample_diagnostics()
        self.assertIsNotNone(diagnostics)
        self.assertEqual(diagnostics['replay_frontier_fraction_effective'], 0.0)
        self.assertEqual(diagnostics['replay_frontier_cache_size'], 4.0)
        self.assertEqual(diagnostics['replay_frontier_valid_candidates'], 4.0)
        self.assertEqual(diagnostics['replay_frontier_uniform_fallback_fraction'], 1.0)

    def test_sampling_features_populate_frontier_candidate_state(self):
        buffer = self._make_buffer()
        buffer.configure_frontier_sampler(replay_sampler='frontier_knn', env_id='ant')

        transition = _transition(1.0)
        transition['sampling_features'] = np.array([[1.0, 2.0]], dtype=np.float32)
        buffer.add_transition(transition)

        self.assertEqual(len(buffer.frontier_cache), 1)
        candidate = buffer.frontier_cache[0]
        self.assertEqual(candidate['replay_idx'], 0)
        self.assertEqual(candidate['generation'], 1)
        self.assertEqual(candidate['insert_step'], 0)
        self.assertTrue(buffer.frontier_feature_valid[0])
        np.testing.assert_array_equal(buffer.frontier_features[0], np.array([1.0, 2.0], dtype=np.float32))

    def test_rare_points_receive_higher_weights_than_dense_points(self):
        buffer = self._make_buffer()
        buffer.configure_frontier_sampler(
            replay_sampler='frontier_knn',
            frontier_k=2,
            env_id='ant',
        )
        features = (
            np.array([0.0, 0.0], dtype=np.float32),
            np.array([0.1, 0.0], dtype=np.float32),
            np.array([0.2, 0.0], dtype=np.float32),
            np.array([10.0, 0.0], dtype=np.float32),
        )
        for value, sampling_features in enumerate(features):
            transition = _transition(value)
            transition['sampling_features'] = sampling_features
            buffer.add_transition(transition)

        dense_weight = buffer.frontier_cache[2]['weight']
        rare_weight = buffer.frontier_cache[3]['weight']
        self.assertGreater(rare_weight, dense_weight)
        self.assertGreater(buffer.frontier_cache[3]['rarity'], buffer.frontier_cache[2]['rarity'])

    def test_frontier_sampling_returns_requested_batch_size_with_mixture(self):
        buffer = self._make_buffer()
        buffer.configure_frontier_sampler(
            replay_sampler='frontier_knn',
            frontier_fraction=0.5,
            frontier_k=2,
            frontier_min_size_before_sampling=1,
            env_id='ant',
        )
        for value in range(12):
            transition = _transition(value)
            transition['sampling_features'] = np.array([value * 2.0, 0.0], dtype=np.float32)
            buffer.add_transition(transition)

        batch = buffer.sample(6)

        self.assertEqual(batch['observations'].shape[0], 6)
        diagnostics = buffer.get_last_sample_diagnostics()
        self.assertIsNotNone(diagnostics)
        self.assertEqual(diagnostics['replay_frontier_fraction_effective'], 0.5)
        self.assertEqual(diagnostics['replay_frontier_uniform_fallback_fraction'], 0.0)
        self.assertGreaterEqual(diagnostics['replay_frontier_mean_sample_weight'], 0.0)
        self.assertGreaterEqual(diagnostics['replay_frontier_mean_rarity'], 0.0)

    def test_overwritten_slots_are_lazily_invalidated(self):
        buffer = self._make_buffer(size=3)
        buffer.configure_frontier_sampler(
            replay_sampler='frontier_knn',
            frontier_fraction=1.0,
            frontier_min_size_before_sampling=1,
            env_id='ant',
        )

        initial_features = (
            np.array([0.0, 0.0], dtype=np.float32),
            np.array([0.1, 0.0], dtype=np.float32),
            np.array([100.0, 0.0], dtype=np.float32),
        )
        for value, sampling_features in enumerate(initial_features):
            transition = _transition(value)
            transition['sampling_features'] = sampling_features
            buffer.add_transition(transition)

        stale_candidate = buffer.frontier_cache[-1]

        overwrite_features = (
            np.array([0.2, 0.0], dtype=np.float32),
            np.array([0.3, 0.0], dtype=np.float32),
            np.array([0.4, 0.0], dtype=np.float32),
        )
        for value, sampling_features in enumerate(overwrite_features, start=3):
            transition = _transition(value)
            transition['sampling_features'] = sampling_features
            buffer.add_transition(transition)

        valid_candidates = buffer._get_valid_frontier_candidates()
        self.assertNotIn(stale_candidate, valid_candidates)
        self.assertTrue(all(candidate['generation'] == buffer.frontier_slot_generations[candidate['replay_idx']] for candidate in valid_candidates))

        current_values = {3.0, 4.0, 5.0}
        for _ in range(8):
            batch = buffer.sample(1)
            self.assertIn(float(batch['observations'][0, 0]), current_values)

    def test_missing_or_malformed_sampling_features_fall_back_without_crashing(self):
        buffer = self._make_buffer()
        buffer.configure_frontier_sampler(
            replay_sampler='frontier_knn',
            frontier_fraction=1.0,
            frontier_min_size_before_sampling=1,
            env_id='ant',
        )

        valid_transition = _transition(0.0)
        valid_transition['sampling_features'] = np.array([0.0, 0.0], dtype=np.float32)
        buffer.add_transition(valid_transition)

        missing_transition = _transition(1.0)
        buffer.add_transition(missing_transition)

        malformed_transition = _transition(2.0)
        malformed_transition['sampling_features'] = np.array([np.nan, 1.0], dtype=np.float32)
        buffer.add_transition(malformed_transition)

        another_valid_transition = _transition(3.0)
        another_valid_transition['sampling_features'] = np.array([3.0, 0.0], dtype=np.float32)
        buffer.add_transition(another_valid_transition)

        batch = buffer.sample(3)

        self.assertEqual(batch['observations'].shape[0], 3)
        self.assertEqual(len(buffer._get_valid_frontier_candidates()), 2)
        diagnostics = buffer.get_last_sample_diagnostics()
        self.assertGreater(diagnostics['replay_frontier_uniform_fallback_fraction'], 0.0)

    def test_frontier_cache_replaces_lowest_priority_candidate_when_full(self):
        buffer = self._make_buffer(size=8)
        buffer.configure_frontier_sampler(
            replay_sampler='frontier_knn',
            frontier_cache_size=2,
            frontier_k=1,
            env_id='ant',
        )

        for value, sampling_features in (
            (0, np.array([0.0, 0.0], dtype=np.float32)),
            (1, np.array([0.1, 0.0], dtype=np.float32)),
            (2, np.array([100.0, 0.0], dtype=np.float32)),
            (3, np.array([0.11, 0.0], dtype=np.float32)),
        ):
            transition = _transition(value)
            transition['sampling_features'] = sampling_features
            buffer.add_transition(transition)

        candidates = buffer._get_valid_frontier_candidates()
        self.assertEqual(len(candidates), 2)
        self.assertEqual({candidate['replay_idx'] for candidate in candidates}, {1, 2})
        self.assertEqual(buffer._frontier_cache_count, 2)

    def test_pending_frontier_slots_are_used_before_tree_rebuild(self):
        buffer = self._make_buffer(size=8)
        buffer.configure_frontier_sampler(
            replay_sampler='frontier_knn',
            frontier_cache_size=8,
            frontier_k=1,
            env_id='ant',
        )

        first_transition = _transition(0)
        first_transition['sampling_features'] = np.array([0.0, 0.0], dtype=np.float32)
        buffer.add_transition(first_transition)

        second_transition = _transition(1)
        second_transition['sampling_features'] = np.array([100.0, 0.0], dtype=np.float32)
        buffer.add_transition(second_transition)

        self.assertGreater(buffer._frontier_pending_count, 0)
        rarity = buffer._compute_frontier_rarity(np.array([101.0, 0.0], dtype=np.float32))
        self.assertLess(rarity, 2.0)

    def test_stale_tree_slots_do_not_sample_overwritten_replay_entries(self):
        buffer = self._make_buffer(size=2)
        buffer.configure_frontier_sampler(
            replay_sampler='frontier_knn',
            frontier_fraction=1.0,
            frontier_min_size_before_sampling=1,
            frontier_cache_size=4,
            frontier_k=1,
            env_id='ant',
        )

        for value in (0, 1):
            transition = _transition(value)
            transition['sampling_features'] = np.array([value, 0.0], dtype=np.float32)
            buffer.add_transition(transition)
        buffer._build_frontier_tree()

        overwrite = _transition(2)
        overwrite['sampling_features'] = np.array([2.0, 0.0], dtype=np.float32)
        buffer.add_transition(overwrite)

        valid_replay_idxs = {candidate['replay_idx'] for candidate in buffer._get_valid_frontier_candidates()}
        self.assertEqual(valid_replay_idxs, {0, 1})
        self.assertEqual(float(buffer['observations'][0, 0]), 2.0)
        self.assertGreater(buffer._frontier_tree_dirty_count, 0)

        for _ in range(8):
            batch = buffer.sample(1)
            self.assertIn(float(batch['observations'][0, 0]), {1.0, 2.0})


if __name__ == '__main__':
    unittest.main()
