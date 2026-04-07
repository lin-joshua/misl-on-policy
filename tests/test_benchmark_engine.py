import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from benchmark.engine import RunConfig, run_single_experiment


class _FakeActionSpace:
    shape = (1,)

    def sample(self):
        return np.array([-0.5], dtype=np.float32)


class _FakeEnv:
    observation_space = SimpleNamespace(shape=(2,))
    action_space = _FakeActionSpace()

    def __init__(self):
        self.actions = []

    def reset(self, seed=None):
        del seed
        return np.zeros(2, dtype=np.float32), {}

    def step(self, action):
        self.actions.append(np.asarray(action, dtype=np.float32))
        info = {
            'coverage_coords': np.zeros(2, dtype=np.float32),
            'coordinates': np.zeros(2, dtype=np.float32),
            'next_coordinates': np.ones(2, dtype=np.float32),
        }
        return np.ones(2, dtype=np.float32), 0.0, False, True, info

    def close(self):
        return None


class _FakeReplayBuffer:
    instances = []

    def __init__(self):
        self.transitions = []
        self.return_next_actions = False
        self.size = 0

    @classmethod
    def create(cls, transition, size):
        del transition, size
        instance = cls()
        cls.instances.append(instance)
        return instance

    def add_transition(self, transition):
        self.transitions.append({key: np.asarray(value) for key, value in transition.items()})
        self.size += 1

    def sample(self, batch_size):
        raise AssertionError(f'Warmup test should not sample replay batches, got batch_size={batch_size}.')


class _FakeLatentAgent:
    uses_latents = True
    needs_next_actions = False
    sample_actions_calls = 0

    @classmethod
    def create(cls, seed, example_batch, config):
        del seed, example_batch, config
        cls.sample_actions_calls = 0
        return cls()

    def sample_latents(self, batch_size, seed):
        del seed
        return np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (batch_size, 1))

    def sample_actions(self, observations, latents=None, seed=None, temperature=1.0):
        del observations, latents, seed, temperature
        type(self).sample_actions_calls += 1
        return np.array([0.25], dtype=np.float32)

    def update(self, batch):
        del batch
        return self, {}


class BenchmarkEngineWarmupTest(unittest.TestCase):
    def test_latent_agents_collect_policy_actions_during_seed_warmup(self):
        train_env = _FakeEnv()
        eval_env = _FakeEnv()
        _FakeReplayBuffer.instances.clear()

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_config = RunConfig(
                agent_id='csf',
                env_id='ant',
                seed=0,
                run_dir=tmp_dir,
                train_steps=1,
                seed_steps=5,
                eval_interval=10,
                eval_episodes=0,
            )

            with (
                mock.patch('benchmark.engine.make_online_env', side_effect=[train_env, eval_env]),
                mock.patch('benchmark.engine.build_agent_config', return_value={'batch_size': 256, 'latent_dim': 2, 'random_action_warmup': False}),
                mock.patch.dict('benchmark.engine.agent_classes', {'csf': _FakeLatentAgent}, clear=False),
                mock.patch('benchmark.engine.ReplayBuffer.create', side_effect=_FakeReplayBuffer.create),
                mock.patch('benchmark.engine._maybe_load_observation_normalizer', return_value=None),
                mock.patch('benchmark.engine.evaluate', return_value=({}, [], [])),
                mock.patch('benchmark.engine.compute_pretraining_metrics', return_value={}),
            ):
                run_single_experiment(run_config)

        replay_buffer = _FakeReplayBuffer.instances[-1]
        self.assertEqual(_FakeLatentAgent.sample_actions_calls, 1)
        np.testing.assert_array_equal(replay_buffer.transitions[0]['latents'], np.array([1.0, 0.0], dtype=np.float32))
        np.testing.assert_array_equal(replay_buffer.transitions[0]['actions'], np.array([0.25], dtype=np.float32))
        np.testing.assert_array_equal(train_env.actions[0], np.array([0.25], dtype=np.float32))


if __name__ == '__main__':
    unittest.main()
