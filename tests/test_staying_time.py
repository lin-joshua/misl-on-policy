import unittest

import numpy as np
from gymnasium import spaces

from utils.staying_time import evaluate_staying_time, supports_staying_time_eval


class _FakeLatentAgent:
    uses_latents = True
    config = {
        'latent_dim': 2,
        'normalize_repr': False,
        'discrete_latents': False,
    }

    def repr_state(self, observations):
        observations = np.asarray(observations)
        return observations[:, :2]

    def sample_actions(self, observations, latents=None, seed=None, temperature=0.0):
        del observations, seed, temperature
        return np.asarray(latents, dtype=np.float32)


class _FakeAntEnv:
    action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)

    def __init__(self):
        self.loc = np.zeros(2, dtype=np.float32)
        self.steps = 0
        self.unwrapped = self

    def reset(self, seed=None, options=None):
        del seed, options
        self.loc = np.zeros(2, dtype=np.float32)
        self.steps = 0
        return self._get_obs(), {}

    def _get_obs(self):
        qpos = np.zeros(15, dtype=np.float32)
        qpos[:2] = self.loc
        qvel = np.zeros(14, dtype=np.float32)
        return np.concatenate([qpos, qvel])

    def set_state(self, qpos, qvel):
        del qvel
        self.loc = np.asarray(qpos[:2], dtype=np.float32)

    def step(self, action):
        self.loc = self.loc + np.asarray(action, dtype=np.float32)
        self.steps += 1
        info = {
            'next_coordinates': self.loc.copy(),
            'coordinates': self.loc.copy(),
        }
        return self._get_obs(), 0.0, False, self.steps >= 1, info

    def close(self):
        return None


class StayingTimeEvalTest(unittest.TestCase):
    def test_supports_only_target_agent_env_pairs(self):
        agent = _FakeLatentAgent()
        self.assertTrue(supports_staying_time_eval('csf', 'ant', agent))
        self.assertTrue(supports_staying_time_eval('csf_ppo', 'half_cheetah', agent))
        self.assertTrue(supports_staying_time_eval('metra', 'ant', agent))
        self.assertFalse(supports_staying_time_eval('ppo', 'ant', agent))
        self.assertFalse(supports_staying_time_eval('csf', 'humanoid', agent))

    def test_staying_time_counts_fraction_near_zero_range_goals(self):
        metrics = evaluate_staying_time(
            agent=_FakeLatentAgent(),
            env_id='ant',
            make_env_fn=_FakeAntEnv,
            num_goals=3,
            goal_range=0.0,
            seed=0,
        )

        self.assertEqual(metrics['goal_staying_time.radius_1'], 1.0)
        self.assertEqual(metrics['goal_staying_time.radius_3'], 1.0)
        self.assertEqual(metrics['goal_hit_success.radius_1'], 1.0)
        self.assertEqual(metrics['goal_end_success.radius_3'], 1.0)
        self.assertEqual(metrics['goal_distance'], 0.0)


if __name__ == '__main__':
    unittest.main()
