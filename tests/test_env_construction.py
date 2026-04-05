import unittest

from envs.online_env_utils import make_online_env


class EnvConstructionTest(unittest.TestCase):
    def test_online_humanoid_has_standardized_coverage(self):
        env = make_online_env('online-humanoid-v0', seed=0)
        try:
            env.reset(seed=0)
            _, _, _, _, info = env.step(env.action_space.sample())
            self.assertIn('coordinates', info)
            self.assertIn('next_coordinates', info)
            self.assertIn('coverage_coords', info)
        finally:
            env.close()

    def test_legacy_ant_constructs(self):
        env = make_online_env('legacy-ant-v0', seed=0)
        try:
            obs, _ = env.reset(seed=0)
            self.assertEqual(len(obs.shape), 1)
            _, _, _, _, info = env.step(env.action_space.sample())
            self.assertIn('coverage_coords', info)
        finally:
            env.close()

    def test_legacy_dmc_humanoid_constructs(self):
        env = make_online_env('legacy-dmc-humanoid-v0', seed=0)
        try:
            obs, _ = env.reset(seed=0)
            self.assertEqual(obs.shape, (64, 64, 3))
            next_obs, _, _, _, info = env.step(env.action_space.sample())
            self.assertEqual(next_obs.shape, (64, 64, 3))
            self.assertIn('coverage_coords', info)
        finally:
            env.close()

    def test_missing_kitchen_dependency_is_clear(self):
        with self.assertRaisesRegex(ImportError, 'legacy-kitchen-v0 requires'):
            make_online_env('legacy-kitchen-v0', seed=0)


if __name__ == '__main__':
    unittest.main()
