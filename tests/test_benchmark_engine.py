from dataclasses import replace
import csv
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import gymnasium
import numpy as np
from gymnasium import spaces

from benchmark.engine import RunConfig, _log_eval_metrics, _maybe_create_online_observation_normalizer, _set_reset_noise_step, run_single_experiment
from benchmark.registry import ENV_SPECS
from utils.aux_replay import AuxiliaryReplayBuffer
from utils.state_normalizer import OnlineObservationNormalizer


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

    def __init__(self, worker_id, terminate_every_step=False, truncate_every_step=False):
        self.worker_id = worker_id
        self.terminate_every_step = terminate_every_step
        self.truncate_every_step = truncate_every_step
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
        truncated = self.truncate_every_step
        info = {
            'coverage_coords': np.array([self.worker_id, self.step_count], dtype=np.float32),
            'coordinates': np.array([self.worker_id, self.step_count - 1], dtype=np.float32),
            'next_coordinates': np.array([self.worker_id, self.step_count], dtype=np.float32),
            'episode_worker': float(self.worker_id),
        }
        if terminated or truncated:
            info['episode'] = {
                'return': float(self.worker_id),
                'length': float(self.step_count),
            }
        observation = np.array([self.worker_id, self.step_count], dtype=np.float32)
        return observation, float(self.worker_id), terminated, truncated, info

    def close(self):
        return None


class _DeterministicBox(spaces.Box):
    def __init__(self, fixed_value):
        super().__init__(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.fixed_value = float(fixed_value)

    def sample(self, mask=None, probability=None):
        del mask, probability
        return np.array([self.fixed_value], dtype=np.float32)


class _DeterministicWarmStartEnv(gymnasium.Env):
    observation_space = spaces.Box(-100, 100, shape=(2,), dtype=np.float32)

    def __init__(self, worker_id):
        self.worker_id = worker_id
        self.step_count = 0
        self.actions = []
        self.action_space = _DeterministicBox(fixed_value=-0.5)

    def reset(self, seed=None, options=None):
        del seed, options
        self.step_count = 0
        return np.array([self.worker_id, 0], dtype=np.float32), {}

    def step(self, action):
        self.actions.append(np.asarray(action, dtype=np.float32))
        self.step_count += 1
        info = {
            'coverage_coords': np.array([self.worker_id, self.step_count], dtype=np.float32),
            'coordinates': np.array([self.worker_id, self.step_count - 1], dtype=np.float32),
            'next_coordinates': np.array([self.worker_id, self.step_count], dtype=np.float32),
            'episode': {'return': 0.0, 'length': float(self.step_count)},
        }
        return np.array([self.worker_id, self.step_count], dtype=np.float32), 0.0, False, True, info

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


class _FailingReplayBuffer:
    @classmethod
    def create(cls, transition, size):
        del transition, size
        raise AssertionError('On-policy PPO should not create a replay buffer.')


class _FakePPOAgent:
    uses_latents = False
    needs_next_actions = False
    is_on_policy = True
    sample_actions_and_values_shapes = []
    update_batches = []

    @classmethod
    def create(cls, seed, example_batch, config):
        del seed, example_batch, config
        cls.sample_actions_and_values_shapes = []
        cls.update_batches = []
        return cls()

    def sample_actions_and_values(self, observations, seed):
        del seed
        observations = np.asarray(observations, dtype=np.float32)
        type(self).sample_actions_and_values_shapes.append(observations.shape)
        batch_size = len(observations)
        return (
            np.full((batch_size, 1), 0.1, dtype=np.float32),
            np.zeros(batch_size, dtype=np.float32),
            np.zeros(batch_size, dtype=np.float32),
        )

    def get_values(self, observations):
        return np.zeros(len(observations), dtype=np.float32)

    def update(self, batch):
        type(self).update_batches.append({key: np.array(value) for key, value in batch.items()})
        return self, {
            'loss': 1.0,
            'policy_loss': 0.5,
            'value_loss': 0.25,
            'entropy': 0.0,
            'old_approx_kl': 0.0,
            'approx_kl': 0.0,
            'clipfrac': 0.0,
            'std': 0.1,
            'explained_variance': 0.0,
            'num_minibatches': 1.0,
            'stopped_early': 0.0,
        }


class _FakeCSFPPOAgent:
    uses_latents = True
    needs_next_actions = False
    is_on_policy = True
    sample_latents_calls = []
    update_batches = []
    first_observations = None

    @classmethod
    def create(cls, seed, example_batch, config):
        del seed, example_batch, config
        cls.sample_latents_calls = []
        cls.update_batches = []
        cls.first_observations = None
        return cls()

    def sample_latents(self, batch_size, seed):
        del seed
        type(self).sample_latents_calls.append(batch_size)
        latents = np.zeros((batch_size, 2), dtype=np.float32)
        latents[:, 0] = 1.0
        return latents

    def sample_actions_and_values(self, observations, latents, seed):
        del latents, seed
        observations = np.asarray(observations, dtype=np.float32)
        if type(self).first_observations is None:
            type(self).first_observations = observations.copy()
        batch_size = len(observations)
        return (
            np.full((batch_size, 1), 0.1, dtype=np.float32),
            np.zeros(batch_size, dtype=np.float32),
            np.zeros(batch_size, dtype=np.float32),
        )

    def get_values(self, observations, latents, seed):
        del latents, seed
        return np.zeros(len(observations), dtype=np.float32)

    def compute_intrinsic_rewards(self, observations, next_observations, latents):
        del next_observations
        return np.sum(np.asarray(observations) * np.asarray(latents), axis=-1).astype(np.float32)

    def update(self, batch):
        type(self).update_batches.append({key: np.array(value) for key, value in batch.items()})
        return self, {
            'policy_loss': 0.5,
            'value_loss': 0.25,
            'entropy': 0.0,
            'old_approx_kl': 0.0,
            'approx_kl': 0.0,
            'clipfrac': 0.0,
            'intrinsic_reward_mean': float(np.asarray(batch['intrinsic_rewards']).mean()),
            'num_minibatches': 1.0,
            'stopped_early': 0.0,
        }


class _SequencedCSFPPOAgent:
    uses_latents = True
    needs_next_actions = False
    is_on_policy = True
    sample_latents_calls = []
    update_batches = []

    @classmethod
    def create(cls, seed, example_batch, config):
        del seed, example_batch, config
        cls.sample_latents_calls = []
        cls.update_batches = []
        return cls()

    def sample_latents(self, batch_size, seed):
        del seed
        type(self).sample_latents_calls.append(batch_size)
        value = float(len(type(self).sample_latents_calls))
        latents = np.zeros((batch_size, 2), dtype=np.float32)
        latents[:, 0] = value
        latents.flags.writeable = False
        return latents

    def sample_actions_and_values(self, observations, latents, seed):
        del observations, seed
        batch_size = len(latents)
        return (
            np.full((batch_size, 1), 0.1, dtype=np.float32),
            np.zeros(batch_size, dtype=np.float32),
            np.zeros(batch_size, dtype=np.float32),
        )

    def get_values(self, observations, latents, seed):
        del observations, seed
        return np.zeros(len(latents), dtype=np.float32)

    def compute_intrinsic_rewards(self, observations, next_observations, latents):
        del observations, next_observations
        return np.asarray(latents[:, 0], dtype=np.float32)

    def update(self, batch):
        type(self).update_batches.append({key: np.array(value) for key, value in batch.items()})
        return self, {
            'policy_loss': 0.5,
            'value_loss': 0.25,
            'entropy': 0.0,
            'old_approx_kl': 0.0,
            'approx_kl': 0.0,
            'clipfrac': 0.0,
            'intrinsic_reward_mean': float(np.asarray(batch['intrinsic_rewards']).mean()),
            'num_minibatches': 1.0,
            'stopped_early': 0.0,
        }


class _ReplayAwareCSFPPOAgent:
    uses_latents = True
    needs_next_actions = False
    is_on_policy = True
    sample_latents_calls = []
    sample_actions_and_values_calls = 0
    update_calls = []

    @classmethod
    def create(cls, seed, example_batch, config):
        del seed, example_batch, config
        cls.sample_latents_calls = []
        cls.sample_actions_and_values_calls = 0
        cls.update_calls = []
        return cls()

    def sample_latents(self, batch_size, seed):
        del seed
        type(self).sample_latents_calls.append(batch_size)
        latents = np.zeros((batch_size, 2), dtype=np.float32)
        latents[:, 0] = 1.0
        return latents

    def sample_actions_and_values(self, observations, latents, seed):
        del observations, latents, seed
        type(self).sample_actions_and_values_calls += 1
        batch_size = len(latents)
        return (
            np.full((batch_size, 1), 0.25, dtype=np.float32),
            np.zeros(batch_size, dtype=np.float32),
            np.zeros(batch_size, dtype=np.float32),
        )

    def get_values(self, observations, latents, seed):
        del observations, latents, seed
        return np.zeros(len(latents), dtype=np.float32)

    def compute_intrinsic_rewards(self, observations, next_observations, latents):
        del observations, next_observations
        return np.asarray(latents[:, 0], dtype=np.float32)

    def update(
        self,
        batch=None,
        *,
        repr_batches=None,
        sf_batches=None,
        run_ppo=True,
        replay_size=0,
        replay_unique_bin_count=0,
        warm_start_steps_completed=0,
    ):
        rollout_batch = None if batch is None else {key: np.array(value) for key, value in batch.items()}
        type(self).update_calls.append(
            {
                'batch': rollout_batch,
                'repr_batches': [{key: np.array(value) for key, value in replay_batch.items()} for replay_batch in (repr_batches or [])],
                'sf_batches': [{key: np.array(value) for key, value in replay_batch.items()} for replay_batch in (sf_batches or [])],
                'run_ppo': run_ppo,
                'replay_size': replay_size,
                'replay_unique_bin_count': replay_unique_bin_count,
                'warm_start_steps_completed': warm_start_steps_completed,
            }
        )
        return self, {
            'loss': 0.0,
            'policy_loss': 0.5 if run_ppo else 0.0,
            'value_loss': 0.25 if run_ppo else 0.0,
            'entropy': 0.0,
            'old_approx_kl': 0.0,
            'approx_kl': 0.0,
            'clipfrac': 0.0,
            'intrinsic_reward_mean': 1.0 if run_ppo else 0.0,
            'num_minibatches': float((1 if run_ppo else 0) + len(repr_batches or []) + len(sf_batches or [])),
            'stopped_early': 0.0,
            'replay/size': float(replay_size),
            'replay/unique_bin_count': float(replay_unique_bin_count),
            'aux/repr_updates_run': float(len(repr_batches or [])),
            'aux/sf_updates_run': float(len(sf_batches or [])),
            'warm_start/steps_completed': float(warm_start_steps_completed),
        }


class BenchmarkEngineHelpersTest(unittest.TestCase):
    def test_set_reset_noise_step_prefers_vector_call(self):
        class _VectorEnv:
            def __init__(self):
                self.calls = []

            def call(self, name, step):
                self.calls.append((name, step))

        env = _VectorEnv()
        _set_reset_noise_step(env, 123)
        self.assertEqual(env.calls, [('set_reset_noise_step', 123.0)])

    def test_set_reset_noise_step_falls_back_to_direct_setter(self):
        class _Env:
            def __init__(self):
                self.steps = []

            def set_reset_noise_step(self, step):
                self.steps.append(step)

        env = _Env()
        _set_reset_noise_step(env, 456)
        self.assertEqual(env.steps, [456.0])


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

    def test_on_policy_agents_use_dedicated_rollout_path(self):
        created_envs = []

        def make_env(*args, **kwargs):
            del args, kwargs
            worker_id = len(created_envs)
            env = _ParallelFakeEnv(worker_id=worker_id, terminate_every_step=True)
            created_envs.append(env)
            return env

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_config = RunConfig(
                agent_id='ppo',
                env_id='ant',
                seed=0,
                run_dir=tmp_dir,
                train_steps=4,
                seed_steps=0,
                eval_interval=4,
                eval_episodes=0,
                log_interval=4,
            )

            with (
                mock.patch('benchmark.engine.make_online_env', side_effect=make_env),
                mock.patch.dict(
                    'benchmark.engine.ENV_SPECS',
                    {'ant': replace(ENV_SPECS['ant'], parallel_workers=2, vectorization_mode='sync')},
                    clear=False,
                ),
                mock.patch(
                    'benchmark.engine.build_agent_config',
                    return_value={
                        'lr': 3e-4,
                        'adam_eps': 1e-5,
                        'actor_hidden_dims': (64, 64),
                        'value_hidden_dims': (64, 64),
                        'rollout_steps': 2,
                        'num_envs': 2,
                        'num_minibatches': 1,
                        'update_epochs': 1,
                        'anneal_lr': False,
                        'discount': 0.99,
                        'gae_lambda': 0.95,
                        'clip_coef': 0.2,
                        'clip_vloss': True,
                        'ent_coef': 0.0,
                        'vf_coef': 0.5,
                        'max_grad_norm': 0.5,
                        'normalize_advantages': True,
                        'target_kl': None,
                        'normalize_rewards': False,
                    },
                ),
                mock.patch.dict('benchmark.engine.agent_classes', {'ppo': _FakePPOAgent}, clear=False),
                mock.patch('benchmark.engine.ReplayBuffer.create', side_effect=_FailingReplayBuffer.create),
                mock.patch('benchmark.engine._maybe_load_observation_normalizer', return_value=None),
                mock.patch('benchmark.engine.evaluate', return_value=({}, [], [])),
                mock.patch('benchmark.engine.compute_pretraining_metrics', return_value={}),
            ):
                run_single_experiment(run_config)

            with Path(tmp_dir, 'rollout.csv').open(newline='') as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 4)
            self.assertIn('charts/episodic_return', rows[0])
            self.assertIn('charts/episodic_length', rows[0])
            self.assertEqual(float(rows[0]['charts/episodic_length']), 1.0)

        self.assertEqual(_FakePPOAgent.sample_actions_and_values_shapes, [(2, 2), (2, 2)])
        self.assertEqual(len(_FakePPOAgent.update_batches), 1)
        self.assertEqual(_FakePPOAgent.update_batches[0]['observations'].shape, (4, 2))
        self.assertEqual(_FakePPOAgent.update_batches[0]['actions'].shape, (4, 1))

    def test_latent_on_policy_agents_collect_fixed_rollout_batches(self):
        created_envs = []

        def make_env(*args, **kwargs):
            del args, kwargs
            worker_id = len(created_envs)
            env = _ParallelFakeEnv(worker_id=worker_id, terminate_every_step=True)
            created_envs.append(env)
            return env

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_config = RunConfig(
                agent_id='csf_ppo',
                env_id='ant',
                seed=0,
                run_dir=tmp_dir,
                train_steps=4,
                seed_steps=0,
                eval_interval=4,
                eval_episodes=0,
                log_interval=4,
                agent_config_overrides={'observation_normalizer_mode': 'preset'},
            )

            with (
                mock.patch('benchmark.engine.make_online_env', side_effect=make_env),
                mock.patch.dict(
                    'benchmark.engine.ENV_SPECS',
                    {'ant': replace(ENV_SPECS['ant'], parallel_workers=2, vectorization_mode='sync')},
                    clear=False,
                ),
                mock.patch(
                    'benchmark.engine.build_agent_config',
                    return_value={
                        'lr': 1e-4,
                        'latent_dim': 2,
                        'repr_hidden_dims': (64, 64),
                        'sf_hidden_dims': (64, 64),
                        'actor_hidden_dims': (64, 64),
                        'value_hidden_dims': (64, 64),
                        'num_minibatches': 1,
                        'update_epochs': 1,
                        'num_skill_rollouts': 2,
                        'rollout_horizon': 2,
                        'discount': 0.99,
                        'gae_lambda': 0.95,
                        'clip_coef': 0.2,
                        'clip_vloss': True,
                        'ent_coef': 0.0,
                        'vf_coef': 0.5,
                        'max_grad_norm': 0.5,
                        'adam_eps': 1e-5,
                        'anneal_lr': False,
                        'target_kl': None,
                        'normalize_advantages': True,
                        'normalize_rewards': True,
                        'clip_rewards': 10.0,
                        'normalize_observations': True,
                        'observation_normalizer_mode': 'preset',
                        'ant_legacy_reward_override': False,
                        'reset_position_noise_base_scale': 0.2,
                        'reset_position_noise_target_scale': 3.0,
                        'reset_position_noise_target_step': 2_000_000,
                    },
                ),
                mock.patch.dict('benchmark.engine.agent_classes', {'csf_ppo': _FakeCSFPPOAgent}, clear=False),
                mock.patch('benchmark.engine.ReplayBuffer.create', side_effect=_FailingReplayBuffer.create),
                mock.patch('benchmark.engine._maybe_load_observation_normalizer', return_value=None),
                mock.patch('benchmark.engine.evaluate', return_value=({}, [], [])),
                mock.patch('benchmark.engine.compute_pretraining_metrics', return_value={}),
            ):
                run_single_experiment(run_config)

        self.assertEqual(_FakeCSFPPOAgent.sample_latents_calls, [2])
        self.assertEqual(len(_FakeCSFPPOAgent.update_batches), 1)
        batch = _FakeCSFPPOAgent.update_batches[0]
        self.assertEqual(batch['observations'].shape, (4, 2))
        self.assertEqual(batch['next_observations'].shape, (4, 2))
        self.assertEqual(batch['latents'].shape, (4, 2))
        self.assertEqual(batch['actions'].shape, (4, 1))
        self.assertEqual(batch['critic_actions'].shape, (4, 1))
        self.assertEqual(batch['intrinsic_rewards'].shape, (4,))
        self.assertEqual(batch['masks'].shape, (4,))
        self.assertTrue(np.all(batch['latents'][:, 0] == 1.0))
        np.testing.assert_array_equal(batch['critic_actions'], batch['actions'])

    def test_csf_ppo_train_and_eval_share_rollout_horizon(self):
        env_option_calls = []

        def make_env(*args, **kwargs):
            env_option_calls.append(kwargs.get('env_options'))
            return _ParallelFakeEnv(worker_id=len(env_option_calls), terminate_every_step=True)

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_config = RunConfig(
                agent_id='csf_ppo',
                env_id='ant',
                seed=0,
                run_dir=tmp_dir,
                train_steps=1,
                seed_steps=0,
                eval_interval=1,
                eval_episodes=1,
                log_interval=1,
                agent_config_overrides={'observation_normalizer_mode': 'preset'},
            )

            with (
                mock.patch('benchmark.engine.make_online_env', side_effect=make_env),
                mock.patch.dict(
                    'benchmark.engine.ENV_SPECS',
                    {'ant': replace(ENV_SPECS['ant'], parallel_workers=1, vectorization_mode='sync')},
                    clear=False,
                ),
                mock.patch(
                    'benchmark.engine.build_agent_config',
                    return_value={
                        'lr': 3e-4,
                        'adam_eps': 1e-5,
                        'latent_dim': 2,
                        'repr_hidden_dims': (64, 64),
                        'sf_hidden_dims': (64, 64),
                        'actor_hidden_dims': (64, 64),
                        'value_hidden_dims': (64, 64),
                        'num_minibatches': 1,
                        'update_epochs': 1,
                        'num_skill_rollouts': 1,
                        'rollout_horizon': 321,
                        'discount': 0.99,
                        'gae_lambda': 0.95,
                        'clip_coef': 0.2,
                        'clip_vloss': True,
                        'ent_coef': 0.0,
                        'vf_coef': 0.5,
                        'max_grad_norm': 0.5,
                        'anneal_lr': False,
                        'target_kl': None,
                        'normalize_advantages': True,
                        'normalize_rewards': True,
                        'clip_rewards': 10.0,
                        'normalize_observations': True,
                        'observation_normalizer_mode': 'preset',
                        'ant_legacy_reward_override': False,
                        'reset_position_noise_base_scale': 0.2,
                        'reset_position_noise_target_scale': 3.0,
                        'reset_position_noise_target_step': 2_000_000,
                    },
                ),
                mock.patch.dict('benchmark.engine.agent_classes', {'csf_ppo': _FakeCSFPPOAgent}, clear=False),
                mock.patch('benchmark.engine.ReplayBuffer.create', side_effect=_FailingReplayBuffer.create),
                mock.patch('benchmark.engine._maybe_load_observation_normalizer', return_value=None),
                mock.patch('benchmark.engine.evaluate', return_value=({}, [], [])),
                mock.patch('benchmark.engine.compute_pretraining_metrics', return_value={}),
            ):
                run_single_experiment(run_config)

        self.assertGreaterEqual(len(env_option_calls), 3)
        expected = {
            'rollout_horizon': 321,
            'ant_legacy_reward_override': False,
            'reset_position_noise_base_scale': 0.2,
            'reset_position_noise_target_scale': 3.0,
            'reset_position_noise_target_step': 2_000_000.0,
        }
        self.assertEqual(env_option_calls[0], expected)
        self.assertEqual(env_option_calls[1], expected)
        self.assertEqual(env_option_calls[2], expected)

    def test_csf_ppo_csf_skill_treatment_persists_latents_across_rollout_chunks(self):
        created_envs = []

        def make_env(*args, **kwargs):
            del args, kwargs
            worker_id = len(created_envs)
            env = _ParallelFakeEnv(worker_id=worker_id, terminate_every_step=False)
            created_envs.append(env)
            return env

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_config = RunConfig(
                agent_id='csf_ppo',
                env_id='ant',
                seed=0,
                run_dir=tmp_dir,
                train_steps=8,
                seed_steps=0,
                eval_interval=8,
                eval_episodes=0,
                log_interval=8,
                agent_config_overrides={'observation_normalizer_mode': 'preset'},
            )

            with (
                mock.patch('benchmark.engine.make_online_env', side_effect=make_env),
                mock.patch.dict(
                    'benchmark.engine.ENV_SPECS',
                    {'ant': replace(ENV_SPECS['ant'], parallel_workers=2, vectorization_mode='sync')},
                    clear=False,
                ),
                mock.patch(
                    'benchmark.engine.build_agent_config',
                    return_value={
                        'lr': 1e-4,
                        'latent_dim': 2,
                        'repr_hidden_dims': (64, 64),
                        'sf_hidden_dims': (64, 64),
                        'actor_hidden_dims': (64, 64),
                        'value_hidden_dims': (64, 64),
                        'num_minibatches': 1,
                        'update_epochs': 1,
                        'num_skill_rollouts': 2,
                        'rollout_horizon': 2,
                        'discount': 0.99,
                        'gae_lambda': 0.95,
                        'clip_coef': 0.2,
                        'clip_vloss': True,
                        'ent_coef': 0.0,
                        'vf_coef': 0.5,
                        'max_grad_norm': 0.5,
                        'adam_eps': 1e-5,
                        'anneal_lr': False,
                        'target_kl': None,
                        'normalize_advantages': True,
                        'normalize_rewards': True,
                        'clip_rewards': 10.0,
                        'normalize_observations': True,
                        'observation_normalizer_mode': 'preset',
                        'use_csf_skill_treatment': True,
                        'ant_legacy_reward_override': False,
                        'reset_position_noise_base_scale': 0.2,
                        'reset_position_noise_target_scale': 3.0,
                        'reset_position_noise_target_step': 2_000_000,
                    },
                ),
                mock.patch.dict('benchmark.engine.agent_classes', {'csf_ppo': _SequencedCSFPPOAgent}, clear=False),
                mock.patch('benchmark.engine.ReplayBuffer.create', side_effect=_FailingReplayBuffer.create),
                mock.patch('benchmark.engine._maybe_load_observation_normalizer', return_value=None),
                mock.patch('benchmark.engine.evaluate', return_value=({}, [], [])),
                mock.patch('benchmark.engine.compute_pretraining_metrics', return_value={}),
            ):
                run_single_experiment(run_config)

        self.assertEqual(_SequencedCSFPPOAgent.sample_latents_calls, [2])
        self.assertEqual(len(_SequencedCSFPPOAgent.update_batches), 2)
        for batch in _SequencedCSFPPOAgent.update_batches:
            np.testing.assert_array_equal(batch['latents'][:, 0], np.ones(4, dtype=np.float32))

    def test_csf_ppo_csf_skill_treatment_resamples_latents_on_episode_end(self):
        created_envs = []

        def make_env(*args, **kwargs):
            del args, kwargs
            worker_id = len(created_envs)
            env = _ParallelFakeEnv(worker_id=worker_id, terminate_every_step=True)
            created_envs.append(env)
            return env

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_config = RunConfig(
                agent_id='csf_ppo',
                env_id='ant',
                seed=0,
                run_dir=tmp_dir,
                train_steps=4,
                seed_steps=0,
                eval_interval=4,
                eval_episodes=0,
                log_interval=4,
                agent_config_overrides={'observation_normalizer_mode': 'preset'},
            )

            with (
                mock.patch('benchmark.engine.make_online_env', side_effect=make_env),
                mock.patch.dict(
                    'benchmark.engine.ENV_SPECS',
                    {'ant': replace(ENV_SPECS['ant'], parallel_workers=2, vectorization_mode='sync')},
                    clear=False,
                ),
                mock.patch(
                    'benchmark.engine.build_agent_config',
                    return_value={
                        'lr': 1e-4,
                        'latent_dim': 2,
                        'repr_hidden_dims': (64, 64),
                        'sf_hidden_dims': (64, 64),
                        'actor_hidden_dims': (64, 64),
                        'value_hidden_dims': (64, 64),
                        'num_minibatches': 1,
                        'update_epochs': 1,
                        'num_skill_rollouts': 2,
                        'rollout_horizon': 2,
                        'discount': 0.99,
                        'gae_lambda': 0.95,
                        'clip_coef': 0.2,
                        'clip_vloss': True,
                        'ent_coef': 0.0,
                        'vf_coef': 0.5,
                        'max_grad_norm': 0.5,
                        'adam_eps': 1e-5,
                        'anneal_lr': False,
                        'target_kl': None,
                        'normalize_advantages': True,
                        'normalize_rewards': True,
                        'clip_rewards': 10.0,
                        'normalize_observations': True,
                        'observation_normalizer_mode': 'preset',
                        'use_csf_skill_treatment': True,
                        'ant_legacy_reward_override': False,
                        'reset_position_noise_base_scale': 0.2,
                        'reset_position_noise_target_scale': 3.0,
                        'reset_position_noise_target_step': 2_000_000,
                    },
                ),
                mock.patch.dict('benchmark.engine.agent_classes', {'csf_ppo': _SequencedCSFPPOAgent}, clear=False),
                mock.patch('benchmark.engine.ReplayBuffer.create', side_effect=_FailingReplayBuffer.create),
                mock.patch('benchmark.engine._maybe_load_observation_normalizer', return_value=None),
                mock.patch('benchmark.engine.evaluate', return_value=({}, [], [])),
                mock.patch('benchmark.engine.compute_pretraining_metrics', return_value={}),
            ):
                run_single_experiment(run_config)

        self.assertEqual(_SequencedCSFPPOAgent.sample_latents_calls, [2, 2])
        self.assertEqual(len(_SequencedCSFPPOAgent.update_batches), 1)
        np.testing.assert_array_equal(
            _SequencedCSFPPOAgent.update_batches[0]['latents'][:, 0],
            np.array([1.0, 1.0, 2.0, 2.0], dtype=np.float32),
        )

    def test_csf_ppo_aux_replay_batches_stay_off_rollout_path(self):
        created_envs = []

        def make_env(*args, **kwargs):
            del args, kwargs
            worker_id = len(created_envs)
            env = _ParallelFakeEnv(worker_id=worker_id, terminate_every_step=True)
            created_envs.append(env)
            return env

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_config = RunConfig(
                agent_id='csf_ppo',
                env_id='ant',
                seed=0,
                run_dir=tmp_dir,
                train_steps=4,
                seed_steps=0,
                eval_interval=4,
                eval_episodes=0,
                log_interval=4,
                agent_config_overrides={'observation_normalizer_mode': 'preset'},
            )

            with (
                mock.patch('benchmark.engine.make_online_env', side_effect=make_env),
                mock.patch.dict(
                    'benchmark.engine.ENV_SPECS',
                    {'ant': replace(ENV_SPECS['ant'], parallel_workers=2, vectorization_mode='sync')},
                    clear=False,
                ),
                mock.patch(
                    'benchmark.engine.build_agent_config',
                    return_value={
                        'lr': 1e-4,
                        'latent_dim': 2,
                        'repr_hidden_dims': (64, 64),
                        'sf_hidden_dims': (64, 64),
                        'actor_hidden_dims': (64, 64),
                        'value_hidden_dims': (64, 64),
                        'num_minibatches': 1,
                        'update_epochs': 1,
                        'num_skill_rollouts': 2,
                        'rollout_horizon': 2,
                        'discount': 0.99,
                        'gae_lambda': 0.95,
                        'clip_coef': 0.2,
                        'clip_vloss': True,
                        'ent_coef': 0.0,
                        'vf_coef': 0.5,
                        'max_grad_norm': 0.5,
                        'adam_eps': 1e-5,
                        'anneal_lr': False,
                        'target_kl': None,
                        'normalize_advantages': True,
                        'normalize_rewards': True,
                        'clip_rewards': 10.0,
                        'normalize_observations': True,
                        'observation_normalizer_mode': 'preset',
                        'aux_replay_mode': 'uniform',
                        'aux_replay_size': 64,
                        'aux_replay_batch_size': 2,
                        'aux_replay_min_size': 1,
                        'aux_replay_priority_alpha': 0.5,
                        'aux_replay_priority_epsilon': 1.0,
                        'aux_repr_updates_per_rollout': 2,
                        'aux_sf_updates_per_rollout': 3,
                        'warm_start_steps': 0,
                        'warm_start_policy': 'random',
                        'ant_legacy_reward_override': False,
                        'reset_position_noise_base_scale': 0.2,
                        'reset_position_noise_target_scale': 3.0,
                        'reset_position_noise_target_step': 2_000_000,
                    },
                ),
                mock.patch.dict('benchmark.engine.agent_classes', {'csf_ppo': _ReplayAwareCSFPPOAgent}, clear=False),
                mock.patch('benchmark.engine._maybe_load_observation_normalizer', return_value=None),
                mock.patch('benchmark.engine.evaluate', return_value=({}, [], [])),
                mock.patch('benchmark.engine.compute_pretraining_metrics', return_value={}),
            ):
                run_single_experiment(run_config)

        self.assertEqual(len(_ReplayAwareCSFPPOAgent.update_calls), 1)
        update_call = _ReplayAwareCSFPPOAgent.update_calls[0]
        self.assertTrue(update_call['run_ppo'])
        self.assertEqual(update_call['batch']['observations'].shape, (4, 2))
        self.assertNotIn('coverage_coords', update_call['batch'])
        self.assertEqual(len(update_call['repr_batches']), 2)
        self.assertEqual(len(update_call['sf_batches']), 3)
        self.assertEqual(update_call['repr_batches'][0]['coverage_coords'].shape, (2, 2))
        self.assertEqual(update_call['replay_size'], 4)
        self.assertEqual(update_call['replay_unique_bin_count'], 4)

    def test_csf_ppo_warm_start_uses_random_actions_and_delays_ppo(self):
        created_envs = []

        def make_env(*args, **kwargs):
            del args, kwargs
            env = _DeterministicWarmStartEnv(worker_id=len(created_envs))
            created_envs.append(env)
            return env

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_config = RunConfig(
                agent_id='csf_ppo',
                env_id='ant',
                seed=0,
                run_dir=tmp_dir,
                train_steps=3,
                seed_steps=0,
                eval_interval=3,
                eval_episodes=0,
                log_interval=3,
                agent_config_overrides={'observation_normalizer_mode': 'preset'},
            )

            with (
                mock.patch('benchmark.engine.make_online_env', side_effect=make_env),
                mock.patch.dict(
                    'benchmark.engine.ENV_SPECS',
                    {'ant': replace(ENV_SPECS['ant'], parallel_workers=1, vectorization_mode='sync')},
                    clear=False,
                ),
                mock.patch(
                    'benchmark.engine.build_agent_config',
                    return_value={
                        'lr': 1e-4,
                        'latent_dim': 2,
                        'repr_hidden_dims': (64, 64),
                        'sf_hidden_dims': (64, 64),
                        'actor_hidden_dims': (64, 64),
                        'value_hidden_dims': (64, 64),
                        'num_minibatches': 1,
                        'update_epochs': 1,
                        'num_skill_rollouts': 1,
                        'rollout_horizon': 1,
                        'discount': 0.99,
                        'gae_lambda': 0.95,
                        'clip_coef': 0.2,
                        'clip_vloss': True,
                        'ent_coef': 0.0,
                        'vf_coef': 0.5,
                        'max_grad_norm': 0.5,
                        'adam_eps': 1e-5,
                        'anneal_lr': False,
                        'target_kl': None,
                        'normalize_advantages': True,
                        'normalize_rewards': True,
                        'clip_rewards': 10.0,
                        'normalize_observations': True,
                        'observation_normalizer_mode': 'preset',
                        'aux_replay_mode': 'uniform',
                        'aux_replay_size': 64,
                        'aux_replay_batch_size': 1,
                        'aux_replay_min_size': 1,
                        'aux_replay_priority_alpha': 0.5,
                        'aux_replay_priority_epsilon': 1.0,
                        'aux_repr_updates_per_rollout': 1,
                        'aux_sf_updates_per_rollout': 1,
                        'warm_start_steps': 1,
                        'warm_start_policy': 'random',
                        'ant_legacy_reward_override': False,
                        'reset_position_noise_base_scale': 0.2,
                        'reset_position_noise_target_scale': 3.0,
                        'reset_position_noise_target_step': 2_000_000,
                    },
                ),
                mock.patch.dict('benchmark.engine.agent_classes', {'csf_ppo': _ReplayAwareCSFPPOAgent}, clear=False),
                mock.patch('benchmark.engine._maybe_load_observation_normalizer', return_value=None),
                mock.patch('benchmark.engine.evaluate', return_value=({}, [], [])),
                mock.patch('benchmark.engine.compute_pretraining_metrics', return_value={}),
            ):
                run_single_experiment(run_config)

        self.assertGreaterEqual(len(_ReplayAwareCSFPPOAgent.update_calls), 2)
        self.assertFalse(_ReplayAwareCSFPPOAgent.update_calls[0]['run_ppo'])
        self.assertIsNone(_ReplayAwareCSFPPOAgent.update_calls[0]['batch'])
        self.assertEqual(_ReplayAwareCSFPPOAgent.update_calls[0]['warm_start_steps_completed'], 1)
        self.assertTrue(any(call['run_ppo'] for call in _ReplayAwareCSFPPOAgent.update_calls[1:]))
        self.assertEqual(_ReplayAwareCSFPPOAgent.sample_actions_and_values_calls, 2)
        collection_env = max(created_envs, key=lambda env: len(env.actions))
        self.assertGreaterEqual(len(collection_env.actions), 3)
        np.testing.assert_array_equal(collection_env.actions[0], np.array([-0.5], dtype=np.float32))
        np.testing.assert_array_equal(collection_env.actions[1], np.array([0.25], dtype=np.float32))

    def test_auxiliary_replay_coverage_priority_favors_rare_bins(self):
        example_transition = {
            'observations': np.zeros(2, dtype=np.float32),
            'next_observations': np.zeros(2, dtype=np.float32),
            'actions': np.zeros(1, dtype=np.float32),
            'critic_actions': np.zeros(1, dtype=np.float32),
            'masks': np.array(1.0, dtype=np.float32),
            'latents': np.zeros(2, dtype=np.float32),
            'coverage_coords': np.zeros(2, dtype=np.float32),
            'coverage_bin': np.zeros(2, dtype=np.int32),
        }
        replay = AuxiliaryReplayBuffer.create(
            example_transition,
            size=2,
            env_id='ant',
            mode='coverage_priority',
            priority_alpha=0.5,
            priority_epsilon=1.0,
        )
        for _ in range(100):
            replay.add_transition({**example_transition, 'coverage_coords': np.array([0.0, 0.0], dtype=np.float32), 'coverage_bin': np.array([0, 0], dtype=np.int32)})
        replay.add_transition(
            {**example_transition, 'coverage_coords': np.array([10.0, 10.0], dtype=np.float32), 'coverage_bin': np.array([10, 10], dtype=np.int32)}
        )
        common = 0
        rare = 0
        for _ in range(1000):
            sample = replay.sample(1)
            if tuple(sample['coverage_bin'][0]) == (10, 10):
                rare += 1
            else:
                common += 1
        self.assertGreater(rare, common)


class _RecordingPPOAgent:
    uses_latents = False
    needs_next_actions = False
    is_on_policy = True
    first_observations = None

    @classmethod
    def create(cls, seed, example_batch, config):
        del seed, example_batch, config
        cls.first_observations = None
        return cls()

    def sample_actions_and_values(self, observations, seed):
        del seed
        observations = np.asarray(observations, dtype=np.float32)
        if type(self).first_observations is None:
            type(self).first_observations = observations.copy()
        batch_size = len(observations)
        return (
            np.full((batch_size, 1), 0.1, dtype=np.float32),
            np.zeros(batch_size, dtype=np.float32),
            np.zeros(batch_size, dtype=np.float32),
        )

    def get_values(self, observations):
        return np.zeros(len(observations), dtype=np.float32)

    def update(self, batch):
        del batch
        return self, {
            'loss': 1.0,
            'policy_loss': 0.5,
            'value_loss': 0.25,
            'entropy': 0.0,
            'old_approx_kl': 0.0,
            'approx_kl': 0.0,
            'clipfrac': 0.0,
            'std': 0.1,
            'explained_variance': 0.0,
            'num_minibatches': 1.0,
            'stopped_early': 0.0,
        }


class _RecordingLogger:
    def __init__(self):
        self.rows = []

    def log(self, metrics, step):
        self.rows.append((step, dict(metrics)))


class BenchmarkEngineObservationNormalizerTest(unittest.TestCase):
    def test_online_observation_normalizer_is_scoped_to_ppo_ant(self):
        env = SimpleNamespace(observation_space=SimpleNamespace(shape=(2,)))
        config = {'normalize_observations': True, 'clip_observations': 0.25}

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir)
            ppo_ant_run = RunConfig(
                agent_id='ppo',
                env_id='ant',
                seed=0,
                run_dir=str(run_dir),
                train_steps=4,
                seed_steps=0,
                eval_interval=4,
                eval_episodes=0,
            )
            normalizer = _maybe_create_online_observation_normalizer(ppo_ant_run, env, config, run_dir)
            self.assertIsInstance(normalizer, OnlineObservationNormalizer)

            self.assertIsNone(
                _maybe_create_online_observation_normalizer(
                    replace(ppo_ant_run, env_id='half_cheetah'),
                    env,
                    config,
                    run_dir,
                )
            )
            self.assertIsNone(
                _maybe_create_online_observation_normalizer(
                    replace(ppo_ant_run, agent_id='sac'),
                    env,
                    config,
                    run_dir,
                )
            )

    def test_csf_ppo_online_normalizer_mode_uses_online_stats(self):
        env = SimpleNamespace(observation_space=SimpleNamespace(shape=(2,)))
        config = {
            'normalize_observations': True,
            'clip_observations': 0.25,
            'observation_normalizer_mode': 'online',
        }

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_dir = Path(tmp_dir)
            run_config = RunConfig(
                agent_id='csf_ppo',
                env_id='half_cheetah',
                seed=0,
                run_dir=str(run_dir),
                train_steps=4,
                seed_steps=0,
                eval_interval=4,
                eval_episodes=0,
            )
            normalizer = _maybe_create_online_observation_normalizer(run_config, env, config, run_dir)
            self.assertIsInstance(normalizer, OnlineObservationNormalizer)

    def test_ppo_ant_uses_online_observation_normalizer_in_rollouts(self):
        created_envs = []
        saved_normalizer = None

        def make_env(*args, **kwargs):
            del args, kwargs
            worker_id = len(created_envs)
            env = _ParallelFakeEnv(worker_id=worker_id, terminate_every_step=True)
            created_envs.append(env)
            return env

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_config = RunConfig(
                agent_id='ppo',
                env_id='ant',
                seed=0,
                run_dir=tmp_dir,
                train_steps=4,
                seed_steps=0,
                eval_interval=4,
                eval_episodes=0,
                log_interval=4,
            )

            with (
                mock.patch('benchmark.engine.make_online_env', side_effect=make_env),
                mock.patch.dict(
                    'benchmark.engine.ENV_SPECS',
                    {'ant': replace(ENV_SPECS['ant'], parallel_workers=2, vectorization_mode='sync')},
                    clear=False,
                ),
                mock.patch(
                    'benchmark.engine.build_agent_config',
                    return_value={
                        'lr': 3e-4,
                        'adam_eps': 1e-5,
                        'actor_hidden_dims': (64, 64),
                        'value_hidden_dims': (64, 64),
                        'rollout_steps': 2,
                        'num_envs': 2,
                        'num_minibatches': 1,
                        'update_epochs': 1,
                        'anneal_lr': False,
                        'discount': 0.99,
                        'gae_lambda': 0.95,
                        'clip_coef': 0.2,
                        'clip_vloss': True,
                        'ent_coef': 0.0,
                        'vf_coef': 0.5,
                        'max_grad_norm': 0.5,
                        'normalize_advantages': True,
                        'target_kl': None,
                        'normalize_rewards': False,
                        'normalize_observations': True,
                        'clip_observations': 0.25,
                    },
                ),
                mock.patch.dict('benchmark.engine.agent_classes', {'ppo': _RecordingPPOAgent}, clear=False),
                mock.patch('benchmark.engine.ReplayBuffer.create', side_effect=_FailingReplayBuffer.create),
                mock.patch(
                    'benchmark.engine._maybe_load_observation_normalizer',
                    side_effect=AssertionError('PPO ant should not load the preset observation normalizer.'),
                ),
                mock.patch('benchmark.engine.evaluate', return_value=({}, [], [])),
                mock.patch('benchmark.engine.compute_pretraining_metrics', return_value={}),
            ):
                run_single_experiment(run_config)
                with Path(tmp_dir, 'observation_normalizer.json').open() as handle:
                    saved_normalizer = json.load(handle)

        self.assertIsNotNone(_RecordingPPOAgent.first_observations)
        self.assertTrue(np.all(np.abs(_RecordingPPOAgent.first_observations) <= 0.25 + 1e-6))
        np.testing.assert_allclose(
            _RecordingPPOAgent.first_observations[:, 1],
            np.zeros(2, dtype=np.float32),
            atol=1e-6,
        )
        self.assertFalse(
            np.allclose(
                _RecordingPPOAgent.first_observations,
                np.array([[0.0, 0.0], [1.0, 0.0]], dtype=np.float32),
            )
        )
        self.assertIsNotNone(saved_normalizer)
        self.assertGreater(saved_normalizer['count'], 0.0001)


class BenchmarkEvalLoggingTest(unittest.TestCase):
    def test_eval_logging_uses_pretraining_coverage_not_episode_state_coverage(self):
        logger = _RecordingLogger()
        run_config = RunConfig(
            agent_id='csf_ppo',
            env_id='ant',
            seed=0,
            run_dir='/tmp/unused',
            train_steps=1,
            seed_steps=0,
            eval_interval=1,
            eval_episodes=1,
        )

        with (
            mock.patch(
                'benchmark.engine.evaluate',
                return_value=(
                    {
                        'episode.return': 1.0,
                        'episode.state_coverage': 39.0,
                    },
                    [{'info': []}],
                    [],
                ),
            ),
            mock.patch(
                'benchmark.engine.compute_pretraining_metrics',
                return_value={'pretraining.num_unique_states': 4.0},
            ),
        ):
            _log_eval_metrics(run_config, agent=None, eval_env=None, eval_logger=logger, observation_normalizer=None, step=10)

        self.assertEqual(len(logger.rows), 1)
        step, metrics = logger.rows[0]
        self.assertEqual(step, 10)
        self.assertEqual(metrics['evaluation/episode.return'], 1.0)
        self.assertEqual(metrics['evaluation/pretraining.num_unique_states'], 4.0)
        self.assertNotIn('evaluation/episode.state_coverage', metrics)


if __name__ == '__main__':
    unittest.main()
