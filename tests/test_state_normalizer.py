import tempfile
import unittest
from pathlib import Path

import numpy as np

from envs.online_env_utils import make_online_env
from utils.state_normalizer import (
    PresetNormalizer,
    PresetStats,
    load_normalizer_preset,
    save_normalizer_preset,
    should_normalize_observations,
)


class StateNormalizerTest(unittest.TestCase):
    def test_round_trip_save_and_load(self):
        mean = np.array([1.0, -2.0], dtype=np.float32)
        std = np.array([0.5, 4.0], dtype=np.float32)
        stats = PresetStats(
            env_id='ant',
            observation_shape=(2,),
            frame_stack=None,
            num_rollouts=10,
            rollout_length=5,
            total_observations=50,
            reset_count=3,
        )

        with tempfile.TemporaryDirectory() as tmp_dir:
            preset_path = save_normalizer_preset('ant', mean, std, stats, preset_dir=tmp_dir)
            self.assertTrue(Path(preset_path).exists())

            preset = load_normalizer_preset('ant', preset_dir=tmp_dir)
            np.testing.assert_allclose(preset['mean'], mean)
            np.testing.assert_allclose(preset['std'], std)
            self.assertEqual(preset['stats'], stats)

    def test_normalize_preserves_shape(self):
        normalizer = PresetNormalizer(mean=[1.0, 2.0], std=[2.0, 4.0])
        values = np.array([[3.0, 10.0]], dtype=np.float32)
        normalized = normalizer.normalize(values)
        np.testing.assert_allclose(normalized, np.array([[1.0, 2.0]], dtype=np.float32))
        self.assertEqual(normalized.shape, values.shape)

    def test_only_vector_observations_are_auto_normalized(self):
        self.assertTrue(should_normalize_observations((17,)))
        self.assertFalse(should_normalize_observations((64, 64, 9)))

    def test_locomotion_presets_match_environment_shapes(self):
        for env_id in ['ant', 'half_cheetah']:
            with self.subTest(env=env_id):
                env = make_online_env(env_id, seed=0)
                try:
                    preset = load_normalizer_preset(env_id)
                    self.assertIsNotNone(preset)
                    self.assertEqual(preset['stats'].observation_shape, tuple(env.observation_space.shape))
                finally:
                    env.close()


if __name__ == '__main__':
    unittest.main()
