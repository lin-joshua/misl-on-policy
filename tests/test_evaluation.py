import unittest

import gymnasium
import numpy as np
from gymnasium import spaces

from utils.evaluation import evaluate


class _BatchEvalAgent:
    uses_latents = False
    sample_actions_inputs = []

    def sample_actions(self, observations, latents=None, seed=None, temperature=1.0):
        del latents, seed, temperature
        type(self).sample_actions_inputs.append(np.asarray(observations))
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


if __name__ == '__main__':
    unittest.main()
