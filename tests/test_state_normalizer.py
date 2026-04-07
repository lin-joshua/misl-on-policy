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

ANT_MEAN = np.array(
    [
        0.00486117, 0.011312, 0.7022248, 0.8454677, -0.00102548, -0.00300276, 0.00311523, -0.00139029,
        0.8607109, -0.00185301, -0.8556998, 0.00343217, -0.8585605, -0.00109082, 0.8558013, 0.00278213,
        0.00618173, -0.02584622, -0.00599026, -0.00379596, 0.00526138, -0.0059213, 0.27686235, 0.00512205,
        -0.27617684, -0.0033233, -0.2766923, 0.00268359, 0.27756855,
    ],
    dtype=np.float32,
)
ANT_STD = np.array(
    [
        0.62473416, 0.61958003, 0.1717569, 0.28629342, 0.20020866, 0.20572574, 0.34922406, 0.40098143,
        0.3114514, 0.4024826, 0.31057045, 0.40343934, 0.3110796, 0.40245822, 0.31100526, 0.81786263, 0.8166509,
        0.9870919, 1.7525449, 1.7468817, 1.8596431, 4.502961, 4.4070187, 4.522444, 4.3518476, 4.5105968,
        4.3704205, 4.5175962, 4.3704395,
    ],
    dtype=np.float32,
)
HALF_CHEETAH_MEAN = np.array(
    [
        -0.07861924, -0.08627162, 0.08968642, 0.00960849, 0.02950368, -0.00948337, 0.01661406, -0.05476654,
        -0.04932635, -0.08061652, -0.05205841, 0.04500197, 0.02638421, -0.04570961, 0.03183838, 0.01736591,
        0.0091929, -0.0115027,
    ],
    dtype=np.float32,
)
HALF_CHEETAH_STD = np.array(
    [
        0.4039283, 0.07610687, 0.23817, 0.2515473, 0.2698137, 0.26374814, 0.32229397, 0.2896734, 0.2774097,
        0.73060024, 0.77360505, 1.5871304, 5.5405455, 6.7097645, 6.8253727, 6.3142195, 6.417641, 5.9759197,
    ],
    dtype=np.float32,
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

    def test_locomotion_presets_match_upstream_reference_values(self):
        ant_preset = load_normalizer_preset('ant')
        half_cheetah_preset = load_normalizer_preset('half_cheetah')

        np.testing.assert_array_equal(ant_preset['mean'], ANT_MEAN)
        np.testing.assert_array_equal(ant_preset['std'], ANT_STD)
        np.testing.assert_array_equal(half_cheetah_preset['mean'], HALF_CHEETAH_MEAN)
        np.testing.assert_array_equal(half_cheetah_preset['std'], HALF_CHEETAH_STD)


if __name__ == '__main__':
    unittest.main()
