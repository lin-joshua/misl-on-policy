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


def _initial_dataset(values):
    return {
        key: np.stack([_transition(value)[key] for value in values])
        if np.asarray(_transition(values[0])[key]).ndim > 0
        else np.asarray([_transition(value)[key] for value in values])
        for key in _transition(values[0])
    }


class ReplayBufferTest(unittest.TestCase):
    def test_size_reaches_capacity_when_pointer_wraps(self):
        buffer = ReplayBuffer.create(_transition(0.0), size=3)

        for value in range(3):
            buffer.add_transition(_transition(value))

        self.assertEqual(buffer.size, 3)
        self.assertEqual(buffer.pointer, 0)
        batch = buffer.sample(3, idxs=np.array([0, 1, 2]))
        np.testing.assert_array_equal(batch['observations'][:, 0], np.array([0.0, 1.0, 2.0], dtype=np.float32))

    def test_create_from_initial_dataset_full_buffer_wraps_next_write_to_zero(self):
        buffer = ReplayBuffer.create_from_initial_dataset(_initial_dataset([0.0, 1.0, 2.0]), size=3)

        self.assertEqual(buffer.size, 3)
        self.assertEqual(buffer.pointer, 0)
        buffer.add_transition(_transition(9.0))
        np.testing.assert_array_equal(buffer.sample(1, idxs=np.array([0]))['observations'][:, 0], np.array([9.0]))

    def test_recent_sampling_uses_recent_linear_window_before_wrap(self):
        np.random.seed(0)
        buffer = ReplayBuffer.create(_transition(0.0), size=10)
        for value in range(7):
            buffer.add_transition(_transition(value))
        buffer.configure_recent_sampling(fraction=1.0, window=3)

        batch = buffer.sample(256)
        sampled_values = set(batch['observations'][:, 0].astype(int).tolist())
        self.assertLessEqual(sampled_values, {4, 5, 6})

    def test_recent_sampling_uses_recent_ring_window_after_wrap(self):
        np.random.seed(1)
        buffer = ReplayBuffer.create(_transition(0.0), size=10)
        for value in range(12):
            buffer.add_transition(_transition(value))
        buffer.configure_recent_sampling(fraction=1.0, window=3)

        batch = buffer.sample(256)
        sampled_values = set(batch['observations'][:, 0].astype(int).tolist())
        self.assertLessEqual(sampled_values, {9, 10, 11})

    def test_recent_sampling_mixes_with_uniform_samples(self):
        np.random.seed(2)
        buffer = ReplayBuffer.create(_transition(0.0), size=10)
        for value in range(10):
            buffer.add_transition(_transition(value))
        buffer.configure_recent_sampling(fraction=0.5, window=1)

        idxs = buffer.get_random_idxs(10)
        recent_idx = (buffer.pointer - 1) % buffer.max_size
        self.assertGreaterEqual(np.sum(idxs == recent_idx), 5)

    def test_recent_sampling_validates_configuration(self):
        buffer = ReplayBuffer.create(_transition(0.0), size=10)

        with self.assertRaisesRegex(ValueError, 'fraction'):
            buffer.configure_recent_sampling(fraction=1.5, window=3)
        with self.assertRaisesRegex(ValueError, 'window'):
            buffer.configure_recent_sampling(fraction=0.5, window=0)


if __name__ == '__main__':
    unittest.main()
