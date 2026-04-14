import unittest

import gymnasium
import numpy as np
from gymnasium import spaces

from utils.evaluation import evaluate
from utils.pretraining_metrics import compute_pretraining_metrics


class _BatchEvalAgent:
    uses_latents = False
    sample_actions_inputs = []

    def sample_actions(self, observations, latents=None, seed=None, temperature=1.0):
        del latents, seed, temperature
        type(self).sample_actions_inputs.append(np.asarray(observations))
        return np.zeros((len(observations), 1), dtype=np.float32)


class _LatentBatchEvalAgent:
    uses_latents = True
    sample_actions_inputs = []
    sample_latents_batch_sizes = []

    def sample_latents(self, batch_size, seed=None):
        del seed
        type(self).sample_latents_batch_sizes.append(batch_size)
        latents = np.zeros((batch_size, 2), dtype=np.float32)
        latents[:, 0] = 1.0
        return latents

    def sample_actions(self, observations, latents=None, seed=None, temperature=1.0):
        del seed, temperature
        type(self).sample_actions_inputs.append((np.asarray(observations), np.asarray(latents)))
        return np.zeros((len(observations), 1), dtype=np.float32)


class _OneStepEvalEnv(gymnasium.Env):
    observation_space = spaces.Box(-100, 100, shape=(2,), dtype=np.float32)
    action_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

    def __init__(self, worker_id):
        self.worker_id = worker_id
        self.reset_count = 0

    def reset(self, seed=None, options=None):
        del seed, options
        self.reset_count += 1
        return np.array([self.worker_id, self.reset_count], dtype=np.float32), {}

    def step(self, action):
        info = {
            'coverage_coords': np.array([self.worker_id, self.reset_count], dtype=np.float32),
            'coordinates': np.array([self.worker_id, self.reset_count - 1], dtype=np.float32),
            'next_coordinates': np.array([self.worker_id, self.reset_count], dtype=np.float32),
            'episode_worker': float(self.worker_id),
            'action_norm': float(np.linalg.norm(np.asarray(action))),
        }
        observation = np.array([self.worker_id, self.reset_count], dtype=np.float32)
        return observation, float(self.worker_id), True, False, info

    def close(self):
        return None


class _OneStepCoverageEnv(_OneStepEvalEnv):
    def step(self, action):
        info = {
            'coverage_coords': np.array([self.worker_id, self.reset_count], dtype=np.float32),
            'coordinates': np.array([self.worker_id, self.reset_count - 1], dtype=np.float32),
            'next_coordinates': np.array([self.worker_id, self.reset_count], dtype=np.float32),
            'episode_worker': float(self.worker_id),
            'action_norm': float(np.linalg.norm(np.asarray(action))),
        }
        observation = np.array([self.worker_id, self.reset_count], dtype=np.float32)
        # Coverage metrics should ignore reward values entirely.
        return observation, float('nan'), True, False, info


class VectorEvaluationTest(unittest.TestCase):
    def test_evaluate_supports_vector_envs_without_rendering(self):
        _BatchEvalAgent.sample_actions_inputs = []
        env = gymnasium.vector.SyncVectorEnv(
            [lambda worker_id=worker_id: _OneStepEvalEnv(worker_id) for worker_id in range(2)],
            copy=False,
            autoreset_mode=gymnasium.vector.AutoresetMode.SAME_STEP,
        )
        try:
            stats, trajs, renders = evaluate(
                agent=_BatchEvalAgent(),
                env=env,
                num_eval_episodes=3,
                num_video_episodes=0,
                eval_temperature=0.0,
            )
        finally:
            env.close()

        self.assertEqual(len(trajs), 3)
        self.assertEqual(renders, [])
        self.assertEqual(len(_BatchEvalAgent.sample_actions_inputs), 2)
        self.assertEqual(_BatchEvalAgent.sample_actions_inputs[0].shape, (2, 2))
        self.assertEqual(sum(len(traj['reward']) for traj in trajs), 3)
        self.assertIn('episode_worker', stats)
        self.assertIn('action_norm', stats)

    def test_latent_evaluation_uses_latents_and_coverage_metrics_ignore_rewards(self):
        _LatentBatchEvalAgent.sample_actions_inputs = []
        _LatentBatchEvalAgent.sample_latents_batch_sizes = []
        env = gymnasium.vector.SyncVectorEnv(
            [lambda worker_id=worker_id: _OneStepCoverageEnv(worker_id) for worker_id in range(2)],
            copy=False,
            autoreset_mode=gymnasium.vector.AutoresetMode.SAME_STEP,
        )
        try:
            stats, trajs, renders = evaluate(
                agent=_LatentBatchEvalAgent(),
                env=env,
                num_eval_episodes=3,
                num_video_episodes=0,
                eval_temperature=0.0,
            )
        finally:
            env.close()

        self.assertEqual(renders, [])
        self.assertEqual(_LatentBatchEvalAgent.sample_latents_batch_sizes, [2, 1])
        self.assertEqual(len(_LatentBatchEvalAgent.sample_actions_inputs), 2)
        first_obs, first_latents = _LatentBatchEvalAgent.sample_actions_inputs[0]
        self.assertEqual(first_obs.shape, (2, 2))
        self.assertEqual(first_latents.shape, (2, 2))

        metrics = compute_pretraining_metrics(trajs, env_name='ant')
        self.assertTrue(np.isfinite(metrics['pretraining.num_unique_states']))
        self.assertGreater(metrics['pretraining.num_unique_states'], 0.0)
        self.assertIn('episode_worker', stats)


if __name__ == '__main__':
    unittest.main()
