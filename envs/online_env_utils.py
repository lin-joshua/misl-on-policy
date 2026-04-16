import os
import platform
from pathlib import Path

import gymnasium
import numpy as np

from envs.env_utils import EpisodeMonitor, FrameStackWrapper


class LegacyGymAdapter(gymnasium.Env):
    """Adapt legacy Gym-style environments to Gymnasium's reset/step API."""

    def __init__(self, env):
        self.env = env
        self.action_space = env.action_space
        self.observation_space = env.observation_space
        self.metadata = getattr(env, 'metadata', {})
        self.reward_range = getattr(env, 'reward_range', (-np.inf, np.inf))
        self.spec = getattr(env, 'spec', None)

    def __getattr__(self, name):
        return getattr(self.env, name)

    def reset(self, *, seed=None, options=None):
        del options
        if seed is not None:
            try:
                observation = self.env.reset(seed=seed)
            except TypeError:
                seed_fn = getattr(self.env, 'seed', None)
                if callable(seed_fn):
                    seed_fn(seed)
                observation = self.env.reset()
        else:
            observation = self.env.reset()

        if isinstance(observation, tuple) and len(observation) == 2:
            return observation
        return observation, {}

    def step(self, action):
        transition = self.env.step(action)
        if len(transition) == 5:
            return transition
        observation, reward, done, info = transition
        return observation, reward, bool(done), False, info

    def render(self):
        return self.env.render(mode='rgb_array')

    def close(self):
        close_fn = getattr(self.env, 'close', None)
        if callable(close_fn):
            close_fn()


class CoverageFromNextCoordinatesWrapper(gymnasium.Wrapper):
    """Backfill the legacy per-step coverage field from standardized coordinates."""

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if 'next_coordinates' not in info:
            raise KeyError('Expected `next_coordinates` in info for benchmark coverage logging.')
        info['coverage_coords'] = np.asarray(info['next_coordinates'], dtype=np.float32).reshape(-1)
        return observation, reward, terminated, truncated, info


class CoordinateInfoWrapper(gymnasium.Wrapper):
    """Inject standardized coordinates for Gymnasium MuJoCo envs."""

    def __init__(self, env, coord_getter):
        super().__init__(env)
        self.coord_getter = coord_getter
        self.last_coordinates = None

    def reset(self, *args, **kwargs):
        observation, info = self.env.reset(*args, **kwargs)
        self.last_coordinates = self.coord_getter(self.env, observation, info)
        return observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        next_coordinates = self.coord_getter(self.env, observation, info)
        info['coordinates'] = self.last_coordinates.copy()
        info['next_coordinates'] = next_coordinates.copy()
        if 'qpos' not in info and hasattr(self.env.unwrapped, 'data') and getattr(self.env.unwrapped.data, 'qpos', None) is not None:
            info['qpos'] = np.asarray(self.env.unwrapped.data.qpos).copy()
        if 'qvel' not in info and hasattr(self.env.unwrapped, 'data') and getattr(self.env.unwrapped.data, 'qvel', None) is not None:
            info['qvel'] = np.asarray(self.env.unwrapped.data.qvel).copy()
        self.last_coordinates = next_coordinates
        return observation, reward, terminated, truncated, info


def _maybe_pin_nvidia_egl_vendor():
    if os.environ.get('MUJOCO_GL') == 'egl' or os.environ.get('PYOPENGL_PLATFORM') == 'egl':
        nvidia_egl_vendor = Path(
            os.environ.get('NVIDIA_EGL_VENDOR_JSON', '/usr/share/glvnd/egl_vendor.d/10_nvidia.json')
        )
        if nvidia_egl_vendor.exists():
            os.environ.setdefault('__EGL_VENDOR_LIBRARY_FILENAMES', str(nvidia_egl_vendor))


_maybe_pin_nvidia_egl_vendor()


def _configure_headless_mujoco():
    if platform.system() == 'Darwin':
        return
    os.environ.setdefault('MUJOCO_GL', 'egl')
    os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
    _maybe_pin_nvidia_egl_vendor()


def _extract_ant_coordinates(env, _observation, info):
    if 'x_position' in info and 'y_position' in info:
        return np.array([info['x_position'], info['y_position']], dtype=np.float32)
    return np.asarray(env.unwrapped.data.qpos[:2], dtype=np.float32)


def _extract_half_cheetah_coordinates(env, _observation, info):
    if 'x_position' in info:
        return np.array([info['x_position']], dtype=np.float32)
    return np.asarray([env.unwrapped.data.qpos[0]], dtype=np.float32)


def _wrap_common(env, frame_stack, coord_rounding_decimals, seed, max_episode_steps):
    env = gymnasium.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)
    if not isinstance(env, CoordinateInfoWrapper):
        env = CoverageFromNextCoordinatesWrapper(env)
    env = EpisodeMonitor(env, coord_rounding_decimals=coord_rounding_decimals)
    if frame_stack is not None:
        env = FrameStackWrapper(env, frame_stack)
    env.reset(seed=seed)
    return env


def _apply_reset_noise_options(env, env_options):
    if not env_options:
        return env
    if 'reset_position_noise_base_scale' in env_options:
        env.RESET_NOISE_BASE_SCALE = float(env_options['reset_position_noise_base_scale'])
    if 'reset_position_noise_target_scale' in env_options:
        env.RESET_NOISE_TARGET_SCALE = float(env_options['reset_position_noise_target_scale'])
    if 'reset_position_noise_target_step' in env_options:
        env.RESET_NOISE_TARGET_STEP = float(env_options['reset_position_noise_target_step'])
    return env


def _make_ant(seed, agent_id=None, env_options=None):
    from envs.mujoco.ant_env import AntEnv

    del seed
    env_options = {} if env_options is None else dict(env_options)
    legacy_reward_override = env_options.get('ant_legacy_reward_override', agent_id != 'ppo')
    env = AntEnv(legacy_reward_override=legacy_reward_override)
    env = _apply_reset_noise_options(env, env_options)
    max_episode_steps = env_options.get('rollout_horizon', 1000 if agent_id == 'ppo' else 200)
    return env, max_episode_steps


def _make_half_cheetah(seed, agent_id=None, env_options=None):
    from envs.mujoco.half_cheetah_env import HalfCheetahEnv

    del seed
    env_options = {} if env_options is None else dict(env_options)
    env = HalfCheetahEnv()
    env = _apply_reset_noise_options(env, env_options)
    max_episode_steps = env_options.get('rollout_horizon', 1000 if agent_id == 'ppo' else 200)
    return env, max_episode_steps


def _make_dmc_humanoid(seed, agent_id=None, env_options=None):
    del agent_id, env_options
    _configure_headless_mujoco()
    from envs.custom_dmc_tasks import dmc

    env = LegacyGymAdapter(dmc.make('humanoid_run_color', obs_type='pixels', frame_stack=1, action_repeat=2, seed=seed or 0))
    return env, 200


def _make_dmc_quadruped(seed, agent_id=None, env_options=None):
    del agent_id, env_options
    _configure_headless_mujoco()
    from envs.custom_dmc_tasks import dmc

    env = LegacyGymAdapter(
        dmc.make('quadruped_run_forward_color', obs_type='pixels', frame_stack=1, action_repeat=2, seed=seed or 0)
    )
    return env, 200


def _make_kitchen(seed, agent_id=None, env_options=None):
    del seed, agent_id, env_options
    from envs.lexa.mykitchen import MyKitchenEnv

    env = LegacyGymAdapter(MyKitchenEnv(log_per_goal=True))
    return env, 50


def _make_robobin(seed, agent_id=None, env_options=None):
    del seed, agent_id, env_options
    from envs.lexa.robobin import MyRoboBinEnv

    env = LegacyGymAdapter(MyRoboBinEnv(obs_type='image', log_per_goal=True))
    return env, 200


def make_pretraining_env(
    env_name,
    frame_stack=None,
    coord_rounding_decimals=0,
    height=None,
    width=None,
    seed=None,
    agent_id=None,
    env_options=None,
):
    """Build one of the benchmark environments used in the CSF pretraining suite."""
    del height, width

    constructors = {
        'ant': _make_ant,
        'half_cheetah': _make_half_cheetah,
        'humanoid': _make_dmc_humanoid,
        'quadruped': _make_dmc_quadruped,
        'kitchen': _make_kitchen,
        'robobin': _make_robobin,
    }
    if env_name not in constructors:
        supported = ', '.join(sorted(constructors))
        raise ValueError(f'Unsupported benchmark environment `{env_name}`. Supported: {supported}.')

    env, max_episode_steps = constructors[env_name](seed, agent_id=agent_id, env_options=env_options)
    return _wrap_common(
        env,
        frame_stack=frame_stack,
        coord_rounding_decimals=coord_rounding_decimals,
        seed=seed,
        max_episode_steps=max_episode_steps,
    )


def make_online_env(
    env_name,
    frame_stack=None,
    coord_rounding_decimals=0,
    height=None,
    width=None,
    seed=None,
    agent_id=None,
    env_options=None,
):
    return make_pretraining_env(
        env_name,
        frame_stack=frame_stack,
        coord_rounding_decimals=coord_rounding_decimals,
        height=height,
        width=width,
        seed=seed,
        agent_id=agent_id,
        env_options=env_options,
    )
