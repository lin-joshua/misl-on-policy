import unittest

import jax
import numpy as np

from agents.csf_ppo import CSFPPOAgent, get_config


class CSFPPOAgentTest(unittest.TestCase):
    def _make_agent(self):
        config = get_config()
        config['encoder'] = None
        config['latent_dim'] = 2
        config['total_minibatch_updates'] = 10
        example_batch = {
            'observations': np.zeros((4, 3), dtype=np.float32),
            'actions': np.zeros((4, 2), dtype=np.float32),
            'next_observations': np.zeros((4, 3), dtype=np.float32),
            'latents': np.zeros((4, 2), dtype=np.float32),
        }
        agent = CSFPPOAgent.create(0, example_batch, config)
        return agent

    def _make_replay_batch(self, batch_size=64):
        observations = np.zeros((batch_size, 3), dtype=np.float32)
        next_observations = np.ones((batch_size, 3), dtype=np.float32)
        latents = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (batch_size, 1))
        actions = np.full((batch_size, 2), 0.1, dtype=np.float32)
        return {
            'observations': observations,
            'next_observations': next_observations,
            'actions': actions,
            'critic_actions': np.clip(actions, -1.0, 1.0),
            'latents': latents,
            'masks': np.ones(batch_size, dtype=np.float32),
            'coverage_coords': np.zeros((batch_size, 2), dtype=np.float32),
            'coverage_bin': np.zeros((batch_size, 2), dtype=np.int32),
        }

    def test_sample_actions_and_values_returns_scalar_values(self):
        agent = self._make_agent()
        observations = np.zeros((5, 3), dtype=np.float32)
        latents = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (5, 1))

        actions, log_probs, values = agent.sample_actions_and_values(
            observations,
            latents,
            seed=jax.random.PRNGKey(1),
        )

        self.assertEqual(np.asarray(actions).shape, (5, 2))
        self.assertEqual(np.asarray(log_probs).shape, (5,))
        self.assertEqual(np.asarray(values).shape, (5,))
        self.assertTrue(np.isfinite(np.asarray(values)).all())

    def test_get_values_returns_scalar_values(self):
        agent = self._make_agent()
        observations = np.zeros((7, 3), dtype=np.float32)
        latents = np.tile(np.array([[0.0, 1.0]], dtype=np.float32), (7, 1))

        values = agent.get_values(observations, latents, seed=jax.random.PRNGKey(2))

        self.assertEqual(np.asarray(values).shape, (7,))
        self.assertTrue(np.isfinite(np.asarray(values)).all())

    def test_update_reports_value_loss_and_explained_variance(self):
        agent = self._make_agent()
        batch_size = 64
        observations = np.zeros((batch_size, 3), dtype=np.float32)
        next_observations = np.ones((batch_size, 3), dtype=np.float32)
        latents = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (batch_size, 1))

        sampled_actions, sampled_log_probs, sampled_values = agent.sample_actions_and_values(
            observations,
            latents,
            seed=jax.random.PRNGKey(3),
        )
        actions = np.asarray(sampled_actions, dtype=np.float32)
        log_probs = np.asarray(sampled_log_probs, dtype=np.float32)
        values = np.asarray(sampled_values, dtype=np.float32)

        batch = {
            'observations': observations,
            'next_observations': next_observations,
            'actions': actions,
            'critic_actions': np.clip(actions, -1.0, 1.0),
            'latents': latents,
            'log_probs': log_probs,
            'advantages': np.linspace(-1.0, 1.0, batch_size, dtype=np.float32),
            'returns': np.linspace(-0.5, 0.5, batch_size, dtype=np.float32),
            'values': values,
            'intrinsic_rewards': np.zeros(batch_size, dtype=np.float32),
            'masks': np.ones(batch_size, dtype=np.float32),
        }

        agent, info = agent.update(batch)
        del agent

        self.assertIn('value_loss', info)
        self.assertIn('explained_variance', info)
        self.assertTrue(np.isfinite(float(info['value_loss'])))
        self.assertTrue(np.isfinite(float(info['explained_variance'])))
        self.assertIn('sf/critic_loss', info)
        self.assertIn('repr/repr_loss', info)
        for key in [
            'repr/update_norm',
            'repr/update_to_param_ratio',
            'raw_delta/effective_rank',
            'repr_delta/effective_rank',
            'repr_alignment/margin_mean',
            'repr_alignment/retrieval_top1',
        ]:
            self.assertIn(key, info)
            self.assertTrue(np.isfinite(float(info[key])))

    def test_update_uses_fixed_entropy_coefficient_when_enabled(self):
        config = get_config()
        config['encoder'] = None
        config['latent_dim'] = 2
        config['total_minibatch_updates'] = 10
        config['use_csf_entropy_bonus'] = False
        config['ent_coef'] = 0.123
        example_batch = {
            'observations': np.zeros((4, 3), dtype=np.float32),
            'actions': np.zeros((4, 2), dtype=np.float32),
            'next_observations': np.zeros((4, 3), dtype=np.float32),
            'latents': np.zeros((4, 2), dtype=np.float32),
        }
        agent = CSFPPOAgent.create(0, example_batch, config)

        batch_size = 64
        observations = np.zeros((batch_size, 3), dtype=np.float32)
        next_observations = np.ones((batch_size, 3), dtype=np.float32)
        latents = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (batch_size, 1))

        sampled_actions, sampled_log_probs, sampled_values = agent.sample_actions_and_values(
            observations,
            latents,
            seed=jax.random.PRNGKey(4),
        )
        actions = np.asarray(sampled_actions, dtype=np.float32)
        log_probs = np.asarray(sampled_log_probs, dtype=np.float32)
        values = np.asarray(sampled_values, dtype=np.float32)

        batch = {
            'observations': observations,
            'next_observations': next_observations,
            'actions': actions,
            'critic_actions': np.clip(actions, -1.0, 1.0),
            'latents': latents,
            'log_probs': log_probs,
            'advantages': np.linspace(-1.0, 1.0, batch_size, dtype=np.float32),
            'returns': np.linspace(-0.5, 0.5, batch_size, dtype=np.float32),
            'values': values,
            'intrinsic_rewards': np.zeros(batch_size, dtype=np.float32),
            'masks': np.ones(batch_size, dtype=np.float32),
        }

        _, info = agent.update(batch)

        self.assertAlmostEqual(float(info['entropy_coef']), 0.123, places=6)
        self.assertNotIn('alpha/alpha', info)

    def test_replay_backed_aux_updates_work_without_ppo(self):
        config = get_config()
        config['encoder'] = None
        config['latent_dim'] = 2
        config['aux_replay_mode'] = 'uniform'
        example_batch = {
            'observations': np.zeros((4, 3), dtype=np.float32),
            'actions': np.zeros((4, 2), dtype=np.float32),
            'next_observations': np.zeros((4, 3), dtype=np.float32),
            'latents': np.zeros((4, 2), dtype=np.float32),
        }
        agent = CSFPPOAgent.create(0, example_batch, config)
        replay_batch = self._make_replay_batch()

        agent, info = agent.update(
            None,
            repr_batches=[replay_batch],
            sf_batches=[replay_batch],
            run_ppo=False,
            replay_size=128,
            replay_unique_bin_count=7,
            warm_start_steps_completed=32,
        )

        self.assertEqual(float(info['aux/repr_updates_run']), 1.0)
        self.assertEqual(float(info['aux/sf_updates_run']), 1.0)
        self.assertEqual(float(info['replay/size']), 128.0)
        self.assertEqual(float(info['replay/unique_bin_count']), 7.0)
        self.assertEqual(float(info['warm_start/steps_completed']), 32.0)
        self.assertEqual(float(info['policy_loss']), 0.0)
        self.assertEqual(float(info['value_loss']), 0.0)
        self.assertTrue(np.isfinite(float(info['repr/repr_loss'])))
        self.assertTrue(np.isfinite(float(info['sf/critic_loss'])))
        self.assertGreater(float(info['repr/update_norm']), 0.0)
        self.assertTrue(np.isfinite(float(info['sf/q_mean'])))

    def test_replay_enabled_update_does_not_need_rollout_repr_inputs(self):
        config = get_config()
        config['encoder'] = None
        config['latent_dim'] = 2
        config['total_minibatch_updates'] = 10
        config['aux_replay_mode'] = 'uniform'
        example_batch = {
            'observations': np.zeros((4, 3), dtype=np.float32),
            'actions': np.zeros((4, 2), dtype=np.float32),
            'next_observations': np.zeros((4, 3), dtype=np.float32),
            'latents': np.zeros((4, 2), dtype=np.float32),
        }
        agent = CSFPPOAgent.create(0, example_batch, config)

        batch_size = 64
        observations = np.zeros((batch_size, 3), dtype=np.float32)
        latents = np.tile(np.array([[0.0, 1.0]], dtype=np.float32), (batch_size, 1))
        actions, log_probs, values = agent.sample_actions_and_values(
            observations,
            latents,
            seed=jax.random.PRNGKey(5),
        )
        rollout_batch = {
            'observations': observations,
            'actions': np.asarray(actions, dtype=np.float32),
            'log_probs': np.asarray(log_probs, dtype=np.float32),
            'advantages': np.linspace(-1.0, 1.0, batch_size, dtype=np.float32),
            'returns': np.linspace(-0.5, 0.5, batch_size, dtype=np.float32),
            'values': np.asarray(values, dtype=np.float32),
            'latents': latents,
            'intrinsic_rewards': np.zeros(batch_size, dtype=np.float32),
        }

        _, info = agent.update(
            rollout_batch,
            repr_batches=[self._make_replay_batch(batch_size)],
            sf_batches=[self._make_replay_batch(batch_size)],
            run_ppo=True,
            replay_size=256,
            replay_unique_bin_count=11,
        )

        self.assertTrue(np.isfinite(float(info['policy_loss'])))
        self.assertTrue(np.isfinite(float(info['value_loss'])))
        self.assertTrue(np.isfinite(float(info['repr/repr_loss'])))
        self.assertTrue(np.isfinite(float(info['sf/critic_loss'])))
        self.assertEqual(float(info['aux/repr_updates_run']), 1.0)
        self.assertEqual(float(info['aux/sf_updates_run']), 1.0)


if __name__ == '__main__':
    unittest.main()
