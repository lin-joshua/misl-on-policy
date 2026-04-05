import re

import gymnasium
import numpy as np

from envs.env_utils import EpisodeMonitor, FrameStackWrapper

_CUBE_BLOCK_RE = re.compile(r'.*privileged/block_\d+_pos.*')


class LegacyGymAdapter(gymnasium.Env):
    """Adapt legacy Gym-style environments to Gymnasium's step/reset API."""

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


class CoordinateInfoWrapper(gymnasium.Wrapper):
    """Populate standardized coordinate fields for environments with raw state info."""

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
        info['coverage_coords'] = next_coordinates.copy()
        if 'qpos' not in info and hasattr(self.env.unwrapped, 'data') and getattr(self.env.unwrapped.data, 'qpos', None) is not None:
            info['qpos'] = np.asarray(self.env.unwrapped.data.qpos).copy()
        if 'qvel' not in info and hasattr(self.env.unwrapped, 'data') and getattr(self.env.unwrapped.data, 'qvel', None) is not None:
            info['qvel'] = np.asarray(self.env.unwrapped.data.qvel).copy()
        self.last_coordinates = next_coordinates
        return observation, reward, terminated, truncated, info


class CoverageFromNextCoordinatesWrapper(gymnasium.Wrapper):
    """Backfill coverage coordinates for environments that already emit transitions."""

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        if 'next_coordinates' not in info:
            raise KeyError('Expected `next_coordinates` in info for pretraining coverage logging.')
        info['coverage_coords'] = np.asarray(info['next_coordinates'], dtype=np.float32).reshape(-1)
        return observation, reward, terminated, truncated, info


def _extract_cube_coordinates(_env, _observation, info):
    block_keys = sorted(key for key in info if _CUBE_BLOCK_RE.match(key))
    if len(block_keys) == 0:
        raise AssertionError('Missing cube block positions for coverage tracking.')
    return np.concatenate([np.asarray(info[key], dtype=np.float32).reshape(-1) for key in block_keys], axis=0)


def _extract_ant_coordinates(env, _observation, info):
    if 'x_position' in info and 'y_position' in info:
        return np.array([info['x_position'], info['y_position']], dtype=np.float32)
    return np.asarray(env.unwrapped.data.qpos[:2], dtype=np.float32)


def _extract_humanoid_coordinates(env, _observation, info):
    if 'xy' in info:
        return np.asarray(info['xy'], dtype=np.float32).reshape(-1)
    get_xy = getattr(env.unwrapped, 'get_xy', None)
    if callable(get_xy):
        return np.asarray(get_xy(), dtype=np.float32).reshape(-1)
    return np.asarray(env.unwrapped.data.qpos[:2], dtype=np.float32)


def _wrap_common(env, frame_stack, coord_rounding_decimals, seed):
    env = EpisodeMonitor(env, coord_rounding_decimals=coord_rounding_decimals)
    if frame_stack is not None:
        env = FrameStackWrapper(env, frame_stack)
    env.reset(seed=seed)
    return env


def _make_ogbench_env(env_name, frame_stack=None, coord_rounding_decimals=0, height=None, width=None, seed=None):
    import ogbench.online_locomotion  # noqa
    import ogbench.locomaze  # noqa
    import ogbench.manipspace  # noqa

    extra_kwargs = {}
    if 'humanoid' in env_name or 'ant' in env_name:
        extra_kwargs.update(render_mode='rgb_array', camera_name='back')
        if 'ant' in env_name:
            extra_kwargs['terminate_when_unhealthy'] = False
    elif 'cube' in env_name:
        if 'visual' in env_name:
            extra_kwargs.update(height=64 if height is None else height, width=64 if width is None else width)
        extra_kwargs['visualize_info'] = False
    else:
        raise NotImplementedError(f'Unsupported OGBench environment: {env_name}')

    env = gymnasium.make(env_name, **extra_kwargs)
    if 'ant' in env_name:
        env = CoordinateInfoWrapper(env, _extract_ant_coordinates)
    elif 'humanoid' in env_name:
        env = CoordinateInfoWrapper(env, _extract_humanoid_coordinates)
    elif 'cube' in env_name:
        env = CoordinateInfoWrapper(env, _extract_cube_coordinates)
    else:
        raise NotImplementedError(f'Unsupported OGBench coverage profile: {env_name}')

    return _wrap_common(env, frame_stack, coord_rounding_decimals, seed)


def _make_legacy_env(env_name, frame_stack=None, coord_rounding_decimals=0, height=None, width=None, seed=None):
    del width, height

    if env_name == 'legacy-ant-v0':
        env = gymnasium.make('Ant-v5', render_mode='rgb_array', terminate_when_unhealthy=False)
        env = CoordinateInfoWrapper(env, lambda wrapped_env, _observation, _info: np.asarray(wrapped_env.unwrapped.data.qpos[:2]))
    elif env_name == 'legacy-half-cheetah-v0':
        env = gymnasium.make('HalfCheetah-v5', render_mode='rgb_array')
        env = CoordinateInfoWrapper(env, lambda wrapped_env, _observation, _info: np.asarray([wrapped_env.unwrapped.data.qpos[0]]))
    elif env_name == 'legacy-dmc-humanoid-v0':
        from envs.custom_dmc_tasks import dmc

        env = LegacyGymAdapter(dmc.make('humanoid_run_color', obs_type='pixels', frame_stack=1, action_repeat=2, seed=seed or 0))
    elif env_name == 'legacy-dmc-quadruped-v0':
        from envs.custom_dmc_tasks import dmc

        env = LegacyGymAdapter(
            dmc.make('quadruped_run_forward_color', obs_type='pixels', frame_stack=1, action_repeat=2, seed=seed or 0)
        )
    elif env_name == 'legacy-kitchen-v0':
        try:
            from envs.lexa.mykitchen import MyKitchenEnv
        except Exception as exc:
            raise ImportError(
                'legacy-kitchen-v0 requires the sibling lexa kitchen stack and its mujoco_py/cv2 dependencies.'
            ) from exc

        env = LegacyGymAdapter(MyKitchenEnv(log_per_goal=True))
    elif env_name == 'legacy-robobin-image-v0':
        try:
            from envs.lexa.robobin import MyRoboBinEnv
        except Exception as exc:
            raise ImportError(
                'legacy-robobin-image-v0 requires the sibling lexa MetaWorld stack and mujoco_py.'
            ) from exc

        env = LegacyGymAdapter(MyRoboBinEnv(obs_type='image', log_per_goal=True))
    else:
        raise NotImplementedError(f'Unsupported legacy environment: {env_name}')

    if env_name not in {'legacy-ant-v0', 'legacy-half-cheetah-v0'}:
        env = CoverageFromNextCoordinatesWrapper(env)
    return _wrap_common(env, frame_stack, coord_rounding_decimals, seed)


def make_pretraining_env(env_name, frame_stack=None, coord_rounding_decimals=0, height=None, width=None, seed=None):
    """Build an environment for pretraining coverage experiments."""

    if env_name.startswith('legacy-'):
        return _make_legacy_env(
            env_name,
            frame_stack=frame_stack,
            coord_rounding_decimals=coord_rounding_decimals,
            height=height,
            width=width,
            seed=seed,
        )

    return _make_ogbench_env(
        env_name,
        frame_stack=frame_stack,
        coord_rounding_decimals=coord_rounding_decimals,
        height=height,
        width=width,
        seed=seed,
    )


def make_online_env(env_name, frame_stack=None, coord_rounding_decimals=0, height=None, width=None, seed=None):
    return make_pretraining_env(
        env_name,
        frame_stack=frame_stack,
        coord_rounding_decimals=coord_rounding_decimals,
        height=height,
        width=width,
        seed=seed,
    )
