from dataclasses import replace
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import gymnasium
import numpy as np
from gymnasium import spaces

from benchmark.engine import RunConfig, run_single_experiment
from benchmark.registry import ENV_SPECS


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
        self.transitions.append({key: np.array(value) for key, value in transition.items()})
        self.size += 1

    def sample(self, batch_size):
        raise AssertionError(f'Warmup test should not sample replay batches, got batch_size={batch_size}.')


class _FakeSamplingReplayBuffer(_FakeReplayBuffer):
    def sample(self, batch_size):
        return {'observations': np.zeros((batch_size, 2), dtype=np.float32)}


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


class _CountingAgent:
    uses_latents = False
    needs_next_actions = False
    update_calls = 0

    @classmethod
    def create(cls, seed, example_batch, config):
        del seed, example_batch, config
        cls.update_calls = 0
        return cls()

    def sample_actions(self, observations, latents=None, seed=None, temperature=1.0):
        del observations, latents, seed, temperature
        return np.array([0.25], dtype=np.float32)

    def update(self, batch):
        del batch
        type(self).update_calls += 1
        return self, {'loss': np.array(1.0, dtype=np.float32)}


class _ParallelFakeEnv(gymnasium.Env):
    observation_space = spaces.Box(-100, 100, shape=(2,), dtype=np.float32)
    action_space = spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

    def __init__(self, worker_id, terminate_every_step=False):
        self.worker_id = worker_id
        self.terminate_every_step = terminate_every_step
        self.step_count = 0
        self.actions = []

    def reset(self, seed=None, options=None):
        del seed, options
        self.step_count = 0
        return np.array([self.worker_id, 0], dtype=np.float32), {}

    def step(self, action):
        self.actions.append(np.asarray(action, dtype=np.float32))
        self.step_count += 1
        terminated = self.terminate_every_step
        info = {
            'coverage_coords': np.array([self.worker_id, self.step_count], dtype=np.float32),
            'coordinates': np.array([self.worker_id, self.step_count - 1], dtype=np.float32),
            'next_coordinates': np.array([self.worker_id, self.step_count], dtype=np.float32),
            'episode_worker': float(self.worker_id),
        }
        observation = np.array([self.worker_id, self.step_count], dtype=np.float32)
        return observation, float(self.worker_id), terminated, False, info

    def close(self):
        return None


class _VectorLatentAgent:
    uses_latents = True
    needs_next_actions = False
    sample_actions_inputs = []
    sample_latents_calls = []

    @classmethod
    def create(cls, seed, example_batch, config):
        del seed, example_batch, config
        cls.sample_actions_inputs = []
        cls.sample_latents_calls = []
        return cls()

    def sample_latents(self, batch_size, seed):
        del seed
        type(self).sample_latents_calls.append(batch_size)
        value = float(len(type(self).sample_latents_calls))
        latents = np.tile(np.array([[value, 0.0]], dtype=np.float32), (batch_size, 1))
        latents.flags.writeable = False
        return latents

    def sample_actions(self, observations, latents=None, seed=None, temperature=1.0):
        del seed, temperature
        type(self).sample_actions_inputs.append((np.asarray(observations), np.asarray(latents)))
        return np.full((len(observations), 1), 0.25, dtype=np.float32)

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
                mock.patch.dict(
                    'benchmark.engine.ENV_SPECS',
                    {'ant': replace(ENV_SPECS['ant'], parallel_workers=1, vectorization_mode='sync')},
                    clear=False,
                ),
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

    def test_parallel_workers_collect_batched_latent_transitions(self):
        created_envs = []
        _FakeReplayBuffer.instances.clear()

        def make_env(*args, **kwargs):
            del args, kwargs
            worker_id = len(created_envs)
            env = _ParallelFakeEnv(
                worker_id=worker_id,
                terminate_every_step=worker_id == 2,
            )
            created_envs.append(env)
            return env

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_config = RunConfig(
                agent_id='csf',
                env_id='ant',
                seed=0,
                run_dir=tmp_dir,
                train_steps=4,
                seed_steps=0,
                eval_interval=100,
                eval_episodes=0,
            )

            with (
                mock.patch('benchmark.engine.make_online_env', side_effect=make_env),
                mock.patch.dict(
                    'benchmark.engine.ENV_SPECS',
                    {'ant': replace(ENV_SPECS['ant'], parallel_workers=3, vectorization_mode='sync')},
                    clear=False,
                ),
                mock.patch('benchmark.engine.build_agent_config', return_value={'batch_size': 256, 'latent_dim': 2, 'random_action_warmup': False}),
                mock.patch.dict('benchmark.engine.agent_classes', {'csf': _VectorLatentAgent}, clear=False),
                mock.patch('benchmark.engine.ReplayBuffer.create', side_effect=_FakeReplayBuffer.create),
                mock.patch('benchmark.engine._maybe_load_observation_normalizer', return_value=None),
                mock.patch('benchmark.engine.evaluate', return_value=({}, [], [])),
                mock.patch('benchmark.engine.compute_pretraining_metrics', return_value={}),
            ):
                run_single_experiment(run_config)

        replay_buffer = _FakeReplayBuffer.instances[-1]
        self.assertEqual(len(replay_buffer.transitions), 4)
        self.assertEqual(_VectorLatentAgent.sample_latents_calls, [3, 1])
        self.assertEqual(len(_VectorLatentAgent.sample_actions_inputs), 2)
        self.assertEqual(_VectorLatentAgent.sample_actions_inputs[0][0].shape, (3, 2))
        self.assertEqual(_VectorLatentAgent.sample_actions_inputs[0][1].shape, (3, 2))
        np.testing.assert_array_equal(replay_buffer.transitions[0]['latents'], np.array([1.0, 0.0], dtype=np.float32))
        np.testing.assert_array_equal(replay_buffer.transitions[2]['latents'], np.array([1.0, 0.0], dtype=np.float32))
        np.testing.assert_array_equal(replay_buffer.transitions[3]['latents'], np.array([2.0, 0.0], dtype=np.float32))

    def test_default_schedule_spreads_updates_before_full_collection_round(self):
        train_env = _FakeEnv()
        eval_env = _FakeEnv()
        _FakeReplayBuffer.instances.clear()

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_config = RunConfig(
                agent_id='sac',
                env_id='ant',
                seed=0,
                run_dir=tmp_dir,
                train_steps=64,
                seed_steps=0,
                eval_interval=100,
                eval_episodes=0,
            )

            with (
                mock.patch('benchmark.engine.make_online_env', side_effect=[train_env, eval_env]),
                mock.patch.dict(
                    'benchmark.engine.ENV_SPECS',
                    {'ant': replace(ENV_SPECS['ant'], parallel_workers=1, vectorization_mode='sync')},
                    clear=False,
                ),
                mock.patch('benchmark.engine.build_agent_config', return_value={'batch_size': 1, 'random_action_warmup': False}),
                mock.patch.dict('benchmark.engine.agent_classes', {'sac': _CountingAgent}, clear=False),
                mock.patch('benchmark.engine.ReplayBuffer.create', side_effect=_FakeSamplingReplayBuffer.create),
                mock.patch('benchmark.engine._maybe_load_observation_normalizer', return_value=None),
                mock.patch('benchmark.engine.evaluate', return_value=({}, [], [])),
                mock.patch('benchmark.engine.compute_pretraining_metrics', return_value={}),
            ):
                run_single_experiment(run_config)

        self.assertEqual(_CountingAgent.update_calls, 2)


if __name__ == '__main__':
    unittest.main()
