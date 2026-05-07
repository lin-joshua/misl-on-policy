import unittest

import numpy as np

from utils.datasets import ReplayBuffer


def _transition(idx, latent):
    return {
        'observations': np.array([idx], dtype=np.float32),
        'actions': np.array([idx * 10.0], dtype=np.float32),
        'rewards': np.float32(idx),
        'masks': np.float32(1.0),
        'next_observations': np.array([idx + 1], dtype=np.float32),
        'latents': np.asarray(latent, dtype=np.float32),
    }


def _buffer(size=8):
    buffer = ReplayBuffer.create(_transition(0, [1.0, 0.0]), size=size)
    buffer.configure_latent_bucket_balancing(
        num_buckets=4,
        uniform_prob=0.75,
        prototype_seed=0,
    )
    buffer.latent_bucket_prototypes = np.array(
        [
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
        ],
        dtype=np.float32,
    )
    return buffer


class LatentBalancedReplayTest(unittest.TestCase):
    def test_assigns_latents_to_cosine_nearest_bucket(self):
        buffer = _buffer()

        self.assertEqual(buffer._latent_bucket_for_latent(np.array([0.8, 0.2], dtype=np.float32)), 0)
        self.assertEqual(buffer._latent_bucket_for_latent(np.array([-1.0, 0.1], dtype=np.float32)), 1)
        self.assertEqual(buffer._latent_bucket_for_latent(np.array([0.1, -0.9], dtype=np.float32)), 3)

    def test_overwrite_removes_old_bucket_membership(self):
        buffer = _buffer(size=2)

        buffer.add_transition(_transition(0, [1.0, 0.0]))
        buffer.add_transition(_transition(1, [1.0, 0.0]))
        buffer.add_transition(_transition(2, [-1.0, 0.0]))

        self.assertEqual(buffer.size, 2)
        self.assertEqual(sorted(buffer.latent_bucket_members[0]), [1])
        self.assertEqual(sorted(buffer.latent_bucket_members[1]), [0])
        self.assertEqual(buffer.latent_bucket_ids.tolist()[:2], [1, 0])

    def test_mixed_sampling_preserves_shapes_and_keys(self):
        buffer = _buffer(size=6)
        for idx in range(6):
            latent = [1.0, 0.0] if idx < 3 else [-1.0, 0.0]
            buffer.add_transition(_transition(idx, latent))

        np.random.seed(7)
        batch = buffer.sample(5)

        self.assertEqual(
            set(batch),
            {'observations', 'actions', 'rewards', 'masks', 'next_observations', 'latents'},
        )
        self.assertEqual(batch['observations'].shape, (5, 1))
        self.assertEqual(batch['latents'].shape, (5, 2))

    def test_uniform_probability_one_matches_uniform_sampling(self):
        uniform_buffer = ReplayBuffer.create(_transition(0, [1.0, 0.0]), size=8)
        balanced_buffer = _buffer(size=8)
        balanced_buffer.latent_bucket_uniform_prob = 1.0
        for idx in range(8):
            transition = _transition(idx, [1.0, 0.0])
            uniform_buffer.add_transition(transition)
            balanced_buffer.add_transition(transition)

        np.random.seed(123)
        uniform_batch = uniform_buffer.sample(12)
        np.random.seed(123)
        balanced_batch = balanced_buffer.sample(12)

        for key in uniform_batch:
            np.testing.assert_array_equal(balanced_batch[key], uniform_batch[key])

    def test_empty_buckets_are_skipped_by_balanced_sampling(self):
        buffer = _buffer(size=5)
        buffer.latent_bucket_uniform_prob = 0.0
        for idx in range(5):
            buffer.add_transition(_transition(idx, [1.0, 0.0]))

        np.random.seed(11)
        batch = buffer.sample(20)

        self.assertTrue(np.all(batch['latents'] == np.array([1.0, 0.0], dtype=np.float32)))

    def test_return_next_actions_with_balanced_sampling(self):
        buffer = _buffer(size=5)
        buffer.latent_bucket_uniform_prob = 0.0
        buffer.return_next_actions = True
        for idx in range(5):
            latent = [1.0, 0.0] if idx % 2 == 0 else [-1.0, 0.0]
            buffer.add_transition(_transition(idx, latent))

        np.random.seed(19)
        batch = buffer.sample(20)

        sampled_indices = batch['observations'].astype(np.int64).reshape(-1)
        expected_next_actions = np.minimum(sampled_indices + 1, buffer.size - 1).astype(np.float32) * 10.0
        np.testing.assert_array_equal(batch['next_actions'].reshape(-1), expected_next_actions)


if __name__ == '__main__':
    unittest.main()
