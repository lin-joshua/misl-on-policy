import unittest

from benchmark.registry import build_agent_config, get_collection_round_steps, resolve_agents, resolve_envs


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

    def test_paper_collection_round_steps(self):
        self.assertEqual(get_collection_round_steps('ant'), 1600)
        self.assertEqual(get_collection_round_steps('half_cheetah'), 1600)
        self.assertEqual(get_collection_round_steps('kitchen'), 400)
        self.assertEqual(get_collection_round_steps('robobin'), 2000)

    def test_csf_paper_network_defaults(self):
        config = build_agent_config('csf', 'ant')
        self.assertEqual(config['repr_hidden_dims'], (1024,))
        self.assertEqual(config['sf_hidden_dims'], (1024,))
        self.assertEqual(config['actor_hidden_dims'], (1024,))
        self.assertEqual(config['repr_activation'], 'relu')
        self.assertEqual(config['sf_activation'], 'relu')
        self.assertEqual(config['actor_activation'], 'tanh')

    def test_metra_paper_network_defaults(self):
        config = build_agent_config('metra', 'half_cheetah')
        self.assertEqual(config['repr_hidden_dims'], (1024,))
        self.assertEqual(config['value_hidden_dims'], (1024,))
        self.assertEqual(config['actor_hidden_dims'], (1024,))
        self.assertEqual(config['repr_activation'], 'relu')
        self.assertEqual(config['value_activation'], 'relu')
        self.assertEqual(config['actor_activation'], 'tanh')


if __name__ == '__main__':
    unittest.main()
