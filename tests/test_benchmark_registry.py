import unittest

from benchmark.registry import build_agent_config, resolve_agents, resolve_envs


class BenchmarkRegistryTest(unittest.TestCase):
    def test_default_suite_resolution(self):
        self.assertEqual(
            resolve_envs('default', None),
            ['ant', 'half_cheetah', 'quadruped', 'humanoid', 'kitchen', 'robobin'],
        )

    def test_agent_resolution(self):
        self.assertEqual(resolve_agents('csf,metra,sac'), ['csf', 'metra', 'sac'])

    def test_paper_latent_dimensions(self):
        self.assertEqual(build_agent_config('csf', 'humanoid')['latent_dim'], 8)
        self.assertEqual(build_agent_config('metra', 'half_cheetah')['latent_dim'], 16)
        self.assertEqual(build_agent_config('metra', 'kitchen')['latent_dim'], 24)


if __name__ == '__main__':
    unittest.main()
