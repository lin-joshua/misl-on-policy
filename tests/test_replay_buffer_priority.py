import unittest

import numpy as np

from utils.datasets import ReplayBuffer


def _transition(value, action=None):
    action_value = value if action is None else action
    return {
        'observations': np.array([value], dtype=np.float32),
        'actions': np.array([action_value], dtype=np.float32),
        'rewards': np.float32(value),
        'masks': np.float32(1.0),
        'next_observations': np.array([value + 1], dtype=np.float32),
    }


def _filled_buffer(size=4):
    buffer = ReplayBuffer.create(_transition(0), size=size)
    for value in range(size):
        buffer.add_transition(_transition(value, action=10 + value))
    return buffer


class ReplayBufferPriorityTest(unittest.TestCase):
    def test_priority_storage_caps_and_floors_values(self):
        buffer = _filled_buffer(3)
        buffer.enable_priority_sampling(epsilon=0.1, priority_cap=2.0, initial_priority=0.5)

        diagnostics = buffer.update_priorities([0, 1, 2], [-1.0, 1.5, 10.0])

        np.testing.assert_allclose(buffer.priorities[:3], [0.1, 1.5, 2.0])
        self.assertEqual(diagnostics['replay/priority_cap_hit_rate'], 1.0 / 3.0)
        self.assertIn('replay/priority_entropy', diagnostics)

    def test_ring_buffer_overwrite_resets_priority(self):
        buffer = _filled_buffer(3)
        buffer.enable_priority_sampling(epsilon=0.01, priority_cap=10.0, initial_priority=1.0)
        buffer.update_priorities([0, 1, 2], [9.0, 8.0, 7.0])

        buffer.add_transition(_transition(99))

        self.assertEqual(buffer.size, 3)
        self.assertEqual(buffer.pointer, 1)
        self.assertEqual(buffer.priorities[0], 1.0)
        np.testing.assert_allclose(buffer._dict['observations'][0], [99.0])

    def test_weighted_mixture_sampling_probabilities(self):
        buffer = _filled_buffer(3)
        buffer.enable_priority_sampling(uniform_prob=0.75, epsilon=0.0, priority_cap=100.0, initial_priority=1.0)
        buffer.update_priorities([0, 1, 2], [1.0, 1.0, 8.0])

        probs = buffer.mixed_priority_probs()

        expected = 0.75 * np.array([1 / 3, 1 / 3, 1 / 3]) + 0.25 * np.array([0.1, 0.1, 0.8])
        np.testing.assert_allclose(probs, expected)

    def test_zero_and_all_equal_priorities_fall_back_to_uniform(self):
        buffer = _filled_buffer(4)
        buffer.enable_priority_sampling(uniform_prob=0.0, epsilon=0.0, priority_cap=10.0, initial_priority=1.0)

        buffer.update_priorities([0, 1, 2, 3], [0.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(buffer.mixed_priority_probs(), np.full(4, 0.25))

        buffer.update_priorities([0, 1, 2, 3], [3.0, 3.0, 3.0, 3.0])
        np.testing.assert_allclose(buffer.mixed_priority_probs(), np.full(4, 0.25))

    def test_uniform_probability_one_ignores_priorities(self):
        buffer = _filled_buffer(3)
        buffer.enable_priority_sampling(uniform_prob=1.0, epsilon=0.0, priority_cap=100.0, initial_priority=1.0)
        buffer.update_priorities([0, 1, 2], [1.0, 1.0, 100.0])

        np.testing.assert_allclose(buffer.mixed_priority_probs(), np.full(3, 1 / 3))

    def test_sample_can_return_indices_for_priority_updates(self):
        buffer = _filled_buffer(5)
        buffer.return_sample_indices = True
        batch = buffer.sample(4, idxs=np.array([4, 2, 2, 0]))

        np.testing.assert_array_equal(batch['indices'], [4, 2, 2, 0])
        np.testing.assert_array_equal(batch['observations'].reshape(-1), [4.0, 2.0, 2.0, 0.0])

    def test_return_next_actions_compatibility_with_indices(self):
        buffer = _filled_buffer(4)
        buffer.return_next_actions = True
        buffer.return_sample_indices = True

        batch = buffer.sample(3, idxs=np.array([0, 2, 3]))

        np.testing.assert_array_equal(batch['indices'], [0, 2, 3])
        np.testing.assert_array_equal(batch['actions'].reshape(-1), [10.0, 12.0, 13.0])
        np.testing.assert_array_equal(batch['next_actions'].reshape(-1), [11.0, 13.0, 13.0])


if __name__ == '__main__':
    unittest.main()
