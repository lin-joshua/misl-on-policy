import unittest

from benchmark.registry import build_agent_config, get_collection_round_steps, resolve_agents, resolve_envs


class BenchmarkRegistryTest(unittest.TestCase):
    def test_default_suite_resolution(self):
        self.assertEqual(
            resolve_envs('default', None),
            ['ant', 'half_cheetah', 'quadruped', 'humanoid', 'kitchen', 'robobin'],
        )

    def test_agent_resolution(self):
        self.assertEqual(resolve_agents('csf,metra,sac,ppo'), ['csf', 'metra', 'sac', 'ppo'])

    def test_ppo_uses_parallel_worker_count_on_vector_envs(self):
        config = build_agent_config('ppo', 'ant')
        self.assertEqual(config['num_envs'], 8)

    def test_ppo_rejects_image_observation_envs(self):
        with self.assertRaises(ValueError):
            build_agent_config('ppo', 'humanoid')

    def test_paper_latent_dimensions(self):
        self.assertEqual(build_agent_config('csf', 'humanoid')['latent_dim'], 8)
        self.assertEqual(build_agent_config('metra', 'half_cheetah')['latent_dim'], 16)
        self.assertEqual(build_agent_config('metra', 'kitchen')['latent_dim'], 24)
        self.assertTrue(build_agent_config('metra', 'half_cheetah')['discrete_latents'])
        self.assertTrue(build_agent_config('metra', 'kitchen')['discrete_latents'])
        self.assertFalse(build_agent_config('metra', 'ant')['discrete_latents'])

    def test_paper_collection_round_steps(self):
        self.assertEqual(get_collection_round_steps('ant'), 1600)
        self.assertEqual(get_collection_round_steps('half_cheetah'), 1600)
        self.assertEqual(get_collection_round_steps('kitchen'), 400)
        self.assertEqual(get_collection_round_steps('robobin'), 2000)

    def test_csf_paper_network_defaults(self):
        config = build_agent_config('csf', 'ant')
        self.assertEqual(config['repr_hidden_dims'], (1024, 1024))
        self.assertEqual(config['sf_hidden_dims'], (1024, 1024))
        self.assertEqual(config['actor_hidden_dims'], (1024, 1024))
        self.assertEqual(config['lr'], 1e-4)
        self.assertEqual(config['q_agg'], 'min')
        self.assertEqual(config['logsumexp_coef'], 5.0)
        self.assertEqual(config['num_negative_z'], 256)
        self.assertFalse(config['repr_layer_norm'])
        self.assertFalse(config['sf_layer_norm'])
        self.assertFalse(config['actor_layer_norm'])
        self.assertEqual(config['repr_activation'], 'relu')
        self.assertEqual(config['sf_activation'], 'relu')
        self.assertEqual(config['actor_activation'], 'tanh')

    def test_metra_paper_network_defaults(self):
        config = build_agent_config('metra', 'half_cheetah')
        self.assertEqual(config['repr_hidden_dims'], (1024, 1024))
        self.assertEqual(config['value_hidden_dims'], (1024, 1024))
        self.assertEqual(config['actor_hidden_dims'], (1024, 1024))
        self.assertEqual(config['lr'], 1e-4)
        self.assertEqual(config['dual_lam'], 30.0)
        self.assertEqual(config['dual_slack'], 1e-3)
        self.assertFalse(config['repr_layer_norm'])
        self.assertFalse(config['value_layer_norm'])
        self.assertFalse(config['actor_layer_norm'])
        self.assertEqual(config['repr_activation'], 'relu')
        self.assertEqual(config['value_activation'], 'relu')
        self.assertEqual(config['actor_activation'], 'tanh')


if __name__ == '__main__':
    unittest.main()
