import unittest

import numpy as np

from utils.datasets import ReplayBuffer


def _transition(value):
    return {
        'observations': np.array([value], dtype=np.float32),
        'actions': np.array([0.0], dtype=np.float32),
        'rewards': np.float32(0.0),
        'masks': np.float32(1.0),
        'next_observations': np.array([value + 1.0], dtype=np.float32),
    }


class ReplayBufferCoverageSamplingTest(unittest.TestCase):
    def test_coverage_balanced_sampling_upsamples_rare_bucket(self):
        np.random.seed(0)
        buffer = ReplayBuffer.create(_transition(0.0), size=16)
        buffer.configure_coverage_sampling(env_id='ant', uniform_mix=0.0)

        for value in range(10):
            buffer.add_transition(_transition(float(value)), metadata={'coverage_coords': np.array([0.2, 0.3])})
        buffer.add_transition(_transition(10.0), metadata={'coverage_coords': np.array([5.2, 0.3])})

        batch = buffer.sample(4000)
        sampled_values = batch['observations'][:, 0]
        rare_fraction = np.mean(sampled_values == 10.0)
        self.assertGreater(rare_fraction, 0.35)
        self.assertLess(rare_fraction, 0.65)
        self.assertNotIn('coverage_coords', batch)

    def test_overwrite_removes_index_from_stale_bucket(self):
        np.random.seed(1)
        buffer = ReplayBuffer.create(_transition(0.0), size=3)
        buffer.configure_coverage_sampling(env_id='ant', uniform_mix=0.0)

        buffer.add_transition(_transition(0.0), metadata={'coverage_coords': np.array([0.0, 0.0])})
        buffer.add_transition(_transition(1.0), metadata={'coverage_coords': np.array([0.0, 0.0])})
        buffer.add_transition(_transition(2.0), metadata={'coverage_coords': np.array([1.0, 0.0])})
        buffer.add_transition(_transition(3.0), metadata={'coverage_coords': np.array([2.0, 0.0])})

        self.assertEqual(buffer.size, 3)
        self.assertEqual(buffer._coverage_bucket_indices[(0, 0)], [1])
        self.assertEqual(buffer._coverage_bucket_indices[(1, 0)], [2])
        self.assertEqual(buffer._coverage_bucket_indices[(2, 0)], [0])

    def test_uniform_sampling_remains_default(self):
        buffer = ReplayBuffer.create(_transition(0.0), size=2)
        buffer.add_transition(_transition(0.0))
        buffer.add_transition(_transition(1.0))

        self.assertFalse(buffer.coverage_sampling_enabled)
        self.assertEqual(buffer.size, 2)
        self.assertEqual(set(buffer.sample(20)['observations'][:, 0].tolist()), {0.0, 1.0})


if __name__ == '__main__':
    unittest.main()
