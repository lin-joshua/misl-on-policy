import math
import unittest

from envs.mujoco.mujoco_utils import scheduled_reset_noise_scale


class MujocoUtilsTest(unittest.TestCase):
    def test_scheduled_reset_noise_scale_starts_at_point_one(self):
        self.assertAlmostEqual(scheduled_reset_noise_scale(0), 0.1)

    def test_scheduled_reset_noise_scale_hits_five_at_ten_million_steps(self):
        self.assertAlmostEqual(scheduled_reset_noise_scale(10_000_000), 5.0)

    def test_scheduled_reset_noise_scale_keeps_growing_after_target(self):
        at_target = scheduled_reset_noise_scale(10_000_000)
        later = scheduled_reset_noise_scale(20_000_000)
        self.assertGreater(later, at_target)
        self.assertAlmostEqual(later, at_target * (at_target / 0.1), places=6)

    def test_scheduled_reset_noise_scale_is_exponential(self):
        midpoint = scheduled_reset_noise_scale(5_000_000)
        self.assertAlmostEqual(midpoint, math.sqrt(0.1 * 5.0), places=6)


if __name__ == '__main__':
    unittest.main()
