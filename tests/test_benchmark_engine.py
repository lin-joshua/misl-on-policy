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


class _ConfigurableReplayBuffer(_FakeReplayBuffer):
    instances = []

    def __init__(self):
        super().__init__()
        self.replay_sampler = 'uniform'
        self._last_sample_diagnostics = None

    @classmethod
    def create(cls, transition, size):
        del transition, size
        instance = cls()
        cls.instances.append(instance)
        return instance

    def configure_frontier_sampler(self, *, replay_sampler='uniform', env_id=None, **kwargs):
        del kwargs
        supported_envs = {'ant', 'half_cheetah', 'quadruped', 'humanoid'}
        self.replay_sampler = 'frontier_knn' if replay_sampler == 'frontier_knn' and env_id in supported_envs else 'uniform'

    def sample(self, batch_size):
        if self.replay_sampler == 'frontier_knn':
            self._last_sample_diagnostics = {
                'replay_frontier_fraction_effective': 0.5,
                'replay_frontier_cache_size': 8.0,
                'replay_frontier_valid_candidates': 6.0,
                'replay_frontier_mean_sample_weight': 1.5,
                'replay_frontier_mean_rarity': 2.5,
                'replay_frontier_uniform_fallback_fraction': 0.0,
            }
        else:
            self._last_sample_diagnostics = None
        return {'observations': np.zeros((batch_size, 2), dtype=np.float32)}

    def get_last_sample_diagnostics(self):
        if self._last_sample_diagnostics is None:
            return None
        return dict(self._last_sample_diagnostics)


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


class BenchmarkEngineReplaySamplerTest(unittest.TestCase):
    def test_csf_collection_passes_sampling_features_into_replay_metadata(self):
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
                mock.patch(
                    'benchmark.engine.build_agent_config',
                    return_value={
                        'batch_size': 256,
                        'latent_dim': 2,
                        'random_action_warmup': False,
                        'replay_sampler': 'frontier_knn',
                    },
                ),
                mock.patch.dict('benchmark.engine.agent_classes', {'csf': _FakeLatentAgent}, clear=False),
                mock.patch('benchmark.engine.ReplayBuffer.create', side_effect=_FakeReplayBuffer.create),
                mock.patch('benchmark.engine._maybe_load_observation_normalizer', return_value=None),
                mock.patch('benchmark.engine.evaluate', return_value=({}, [], [])),
                mock.patch('benchmark.engine.compute_pretraining_metrics', return_value={}),
            ):
                run_single_experiment(run_config)

        replay_buffer = _FakeReplayBuffer.instances[-1]
        np.testing.assert_array_equal(
            replay_buffer.transitions[0]['sampling_features'],
            np.array([1.0, 1.0], dtype=np.float32),
        )

    def test_non_csf_agents_ignore_frontier_sampler_configuration(self):
        train_env = _FakeEnv()
        eval_env = _FakeEnv()
        _ConfigurableReplayBuffer.instances.clear()

        with tempfile.TemporaryDirectory() as tmp_dir:
            run_config = RunConfig(
                agent_id='sac',
                env_id='ant',
                seed=0,
                run_dir=tmp_dir,
                train_steps=1,
                seed_steps=0,
                eval_interval=10,
                eval_episodes=0,
                log_interval=1,
                num_epochs=2,
            )

            with (
                mock.patch('benchmark.engine.make_online_env', side_effect=[train_env, eval_env]),
                mock.patch.dict(
                    'benchmark.engine.ENV_SPECS',
                    {'ant': replace(ENV_SPECS['ant'], parallel_workers=1, vectorization_mode='sync')},
                    clear=False,
                ),
                mock.patch(
                    'benchmark.engine.build_agent_config',
                    return_value={
                        'batch_size': 1,
                        'random_action_warmup': False,
                        'replay_sampler': 'frontier_knn',
                    },
                ),
                mock.patch.dict('benchmark.engine.agent_classes', {'sac': _CountingAgent}, clear=False),
                mock.patch('benchmark.engine.ReplayBuffer.create', side_effect=_ConfigurableReplayBuffer.create),
                mock.patch('benchmark.engine._maybe_load_observation_normalizer', return_value=None),
                mock.patch('benchmark.engine.evaluate', return_value=({}, [], [])),
                mock.patch('benchmark.engine.compute_pretraining_metrics', return_value={}),
            ):
                run_single_experiment(run_config)

        replay_buffer = _ConfigurableReplayBuffer.instances[-1]
        self.assertEqual(replay_buffer.replay_sampler, 'uniform')

    def test_frontier_diagnostics_log_only_when_frontier_sampler_is_enabled(self):
        def run_case(replay_sampler):
            train_env = _FakeEnv()
            eval_env = _FakeEnv()
            _ConfigurableReplayBuffer.instances.clear()

            with tempfile.TemporaryDirectory() as tmp_dir:
                run_config = RunConfig(
                    agent_id='csf',
                    env_id='ant',
                    seed=0,
                    run_dir=tmp_dir,
                    train_steps=1,
                    seed_steps=0,
                    eval_interval=10,
                    eval_episodes=0,
                    log_interval=1,
                    num_epochs=2,
                )

                with (
                    mock.patch('benchmark.engine.make_online_env', side_effect=[train_env, eval_env]),
                    mock.patch.dict(
                        'benchmark.engine.ENV_SPECS',
                        {'ant': replace(ENV_SPECS['ant'], parallel_workers=1, vectorization_mode='sync')},
                        clear=False,
                    ),
                    mock.patch(
                        'benchmark.engine.build_agent_config',
                        return_value={
                            'batch_size': 1,
                            'latent_dim': 2,
                            'random_action_warmup': False,
                            'replay_sampler': replay_sampler,
                        },
                    ),
                    mock.patch.dict('benchmark.engine.agent_classes', {'csf': _FakeLatentAgent}, clear=False),
                    mock.patch('benchmark.engine.ReplayBuffer.create', side_effect=_ConfigurableReplayBuffer.create),
                    mock.patch('benchmark.engine._maybe_load_observation_normalizer', return_value=None),
                    mock.patch('benchmark.engine.evaluate', return_value=({}, [], [])),
                    mock.patch('benchmark.engine.compute_pretraining_metrics', return_value={}),
                ):
                    run_single_experiment(run_config)

                with Path(tmp_dir, 'train.csv').open(newline='') as handle:
                    rows = list(csv.DictReader(handle))

            return rows[0]

        frontier_row = run_case('frontier_knn')
        uniform_row = run_case('uniform')

        self.assertIn('training/replay_frontier_fraction_effective', frontier_row)
        self.assertIn('training/replay_frontier_mean_rarity', frontier_row)
        self.assertNotIn('training/replay_frontier_fraction_effective', uniform_row)
        self.assertNotIn('training/replay_frontier_mean_rarity', uniform_row)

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
