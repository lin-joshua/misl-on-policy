import unittest

from envs.online_env_utils import make_online_env


class EnvConstructionTest(unittest.TestCase):
    def test_all_benchmark_envs_construct(self):
        expected = {
            'ant': 1,
            'half_cheetah': 1,
            'humanoid': 3,
            'quadruped': 3,
            'kitchen': 3,
            'robobin': 3,
        }
        for env_name, obs_ndim in expected.items():
            with self.subTest(env=env_name):
                env = make_online_env(env_name, seed=0)
                try:
                    obs, _ = env.reset(seed=0)
                    self.assertEqual(obs.ndim, obs_ndim)
                    _, _, _, _, info = env.step(env.action_space.sample())
                    self.assertIn('coordinates', info)
                    self.assertIn('next_coordinates', info)
                    self.assertIn('coverage_coords', info)
                finally:
                    env.close()


if __name__ == '__main__':
    unittest.main()
