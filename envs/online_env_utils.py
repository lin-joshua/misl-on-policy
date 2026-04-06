import re
import numpy as np
import gymnasium

from envs.env_utils import EpisodeMonitor, FrameStackWrapper


class CoverageWrapper(gymnasium.Wrapper):
    """Coverage wrapper for locomotion tasks."""

    def __init__(self, env, coverage_regexes):
        """Initialize the wrapper.

        Args:
            env: Environment.
            coverage_regexes: Regular expressions for fetching the coverage attributes.
        """
        self.coverage_regexes = coverage_regexes

        super().__init__(env)

    def step(self, action):
        ob, reward, terminated, truncated, info = self.env.step(action)

        # record the coverage
        coverage_coords = []
        for coverage_regex in self.coverage_regexes:
            for key in list(info.keys()):
                if re.match(coverage_regex, key) is not None:
                    coverage_coords.append(info[key])
        assert len(coverage_coords) > 0, "Error in the coverage regular expressions."

        info['coverage_coords'] = np.array(coverage_coords).reshape(-1)

        return ob, reward, terminated, truncated, info


def make_online_env(env_name, frame_stack=None, coord_rounding_decimals=0, height=None, width=None, max_episode_steps=None):
    """Make online environment.

    Args:
        env_name: Name of the environment.
        frame_stack: Number of frame stacks (optional).
        coord_rounding_decimals: Rounding decimals used to compute the state coverage (optional).
        height: Height of the rendered image (optional).
        width: Width of the rendered image (optional).
    """
    if env_name == 'online-ant-v0':
        raise ValueError('online-ant-v0 has been removed. Use ant-public-repo instead.')

    import ogbench.online_locomotion  # noqa
    import ogbench.locomaze  # noqa
    import ogbench.manipspace  # noqa

    # Set camera.
    extra_kwargs = dict()
    if env_name == 'ant-public-repo':
        extra_kwargs.update(
            render_mode='rgb_array',
            camera_name='back',
        )
        if height is not None:
            extra_kwargs['height'] = height
        if width is not None:
            extra_kwargs['width'] = width
    elif 'humanoid' in env_name or 'ant' in env_name:
        extra_kwargs.update(
            render_mode='rgb_array',
            camera_name='back'
        )
        if 'ant' in env_name:
            extra_kwargs.update(
                terminate_when_unhealthy=False,
            )
    elif 'cube' in env_name:
        if 'visual' in env_name:
            extra_kwargs.update(
                height=64 if height is None else height,
                width=64 if width is None else width,
            )
        extra_kwargs.update(
            visualize_info=False
        )
    else:
        raise NotImplementedError()

    # Make environment.
    if env_name == 'ant-public-repo':
        from envs.mujoco import AntEnv

        env = AntEnv(**extra_kwargs)
    else:
        env = gymnasium.make(env_name, **extra_kwargs)

    if env_name == 'ant-public-repo':
        env = CoverageWrapper(env, ['coordinates'])
    elif 'humanoid' in env_name or 'ant' in env_name:
        env = CoverageWrapper(env, ['.*position'])
    elif 'cube' in env_name:
        env = CoverageWrapper(env, ['.*privileged/block_\d+_pos.*'])
    else:
        raise NotImplementedError

    if max_episode_steps is not None:
        env = gymnasium.wrappers.TimeLimit(env, max_episode_steps=max_episode_steps)
    env = EpisodeMonitor(env, coord_rounding_decimals=coord_rounding_decimals)
    
    if frame_stack is not None:
        env = FrameStackWrapper(env, frame_stack)

    env.reset()

    return env
