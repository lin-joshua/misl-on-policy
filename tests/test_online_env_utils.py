import unittest
from unittest import mock

from envs.online_env_utils import make_online_env


class OnlineEnvUtilsTest(unittest.TestCase):
    def test_ppo_ant_threads_agent_id_to_env_constructor(self):
        fake_env = object()

        with (
            mock.patch('envs.online_env_utils._make_ant', return_value=(fake_env, 200)) as make_ant,
            mock.patch('envs.online_env_utils._wrap_common', return_value=fake_env),
        ):
            env = make_online_env('ant', seed=7, agent_id='ppo')

        self.assertIs(env, fake_env)
        make_ant.assert_called_once_with(7, agent_id='ppo', env_options=None)

    def test_default_ant_env_keeps_legacy_behavior(self):
        fake_env = object()

        with (
            mock.patch('envs.online_env_utils._make_ant', return_value=(fake_env, 200)) as make_ant,
            mock.patch('envs.online_env_utils._wrap_common', return_value=fake_env),
        ):
            env = make_online_env('ant', seed=7)

        self.assertIs(env, fake_env)
        make_ant.assert_called_once_with(7, agent_id=None, env_options=None)

    def test_ppo_locomotion_envs_use_cleanrl_horizon(self):
        fake_env = object()

        with (
            mock.patch('envs.online_env_utils._make_half_cheetah', return_value=(fake_env, 1000)),
            mock.patch('envs.online_env_utils._wrap_common', return_value=fake_env) as wrap_common,
        ):
            env = make_online_env('half_cheetah', seed=7, agent_id='ppo')

        self.assertIs(env, fake_env)
        self.assertEqual(wrap_common.call_args.kwargs['max_episode_steps'], 1000)

    def test_non_ppo_locomotion_envs_keep_legacy_horizon(self):
        fake_env = object()

        with (
            mock.patch('envs.online_env_utils._make_half_cheetah', return_value=(fake_env, 200)),
            mock.patch('envs.online_env_utils._wrap_common', return_value=fake_env) as wrap_common,
        ):
            env = make_online_env('half_cheetah', seed=7)

        self.assertIs(env, fake_env)
        self.assertEqual(wrap_common.call_args.kwargs['max_episode_steps'], 200)

    def test_ant_env_options_override_reward_and_horizon(self):
        fake_env = object()

        with (
            mock.patch('envs.online_env_utils._make_ant', return_value=(fake_env, 321)) as make_ant,
            mock.patch('envs.online_env_utils._wrap_common', return_value=fake_env) as wrap_common,
        ):
            env = make_online_env(
                'ant',
                seed=7,
                agent_id='csf_ppo',
                env_options={'rollout_horizon': 321, 'ant_legacy_reward_override': True},
            )

        self.assertIs(env, fake_env)
        make_ant.assert_called_once_with(
            7,
            agent_id='csf_ppo',
            env_options={'rollout_horizon': 321, 'ant_legacy_reward_override': True},
        )
        self.assertEqual(wrap_common.call_args.kwargs['max_episode_steps'], 321)

    def test_half_cheetah_env_options_override_horizon(self):
        fake_env = object()

        with (
            mock.patch('envs.online_env_utils._make_half_cheetah', return_value=(fake_env, 321)) as make_half_cheetah,
            mock.patch('envs.online_env_utils._wrap_common', return_value=fake_env),
        ):
            env = make_online_env(
                'half_cheetah',
                seed=7,
                agent_id='csf_ppo',
                env_options={'rollout_horizon': 321},
            )

        self.assertIs(env, fake_env)
        make_half_cheetah.assert_called_once_with(7, agent_id='csf_ppo', env_options={'rollout_horizon': 321})


if __name__ == '__main__':
    unittest.main()
