import gymnasium
from envs.env_utils import EpisodeMonitor


class XYWrapper(gymnasium.Wrapper):
    """Wrapper for directional locomotion tasks."""

    def __init__(self, env):
        """Initialize the wrapper.

        Args:
            env: Environment.
        """
        super().__init__(env)

    def step(self, action):
        ob, reward, terminated, truncated, info = self.env.step(action)
        next_xy = self.unwrapped.data.qpos[:2].copy()

        # record the xy position
        info['xy'] = next_xy

        return ob, reward, terminated, truncated, info


def make_online_env(env_name, height=200, width=200, coord_rounding_decimals=0):
    """Make online environment.

    If the environment name contains the '-xy' suffix, the environment will be wrapped with a directional locomotion
    wrapper. For example, 'online-ant-xy-v0' will return an 'online-ant-v0' environment wrapped with GymXYWrapper.

    Args:
        env_name: Name of the environment.
        height: Height of the rendered image.
        width: Width of the rendered image.
        coord_rounding_decimals: Rounding decimals used to compute the state coverage.
    """
    import ogbench.online_locomotion  # noqa

    # We must use the '-xy' suffix, which indicates that the environment should be wrapped with a directional
    # locomotion wrapper. This will be used to compute state coverage.
    assert '-xy' in env_name
    env_name = env_name.replace('-xy', '')
    apply_xy_wrapper = True

    # Set camera.
    if 'humanoid' in env_name:
        extra_kwargs = dict(camera_id=0)
    elif 'ant' in env_name:
        extra_kwargs = dict(camera_id=0)
    else:
        extra_kwargs = dict()

    # Make environment.
    env = gymnasium.make(env_name, render_mode='rgb_array', height=height, width=width, **extra_kwargs)

    if apply_xy_wrapper:
        env = XYWrapper(env)

    env = EpisodeMonitor(env, coord_rounding_decimals=coord_rounding_decimals)

    return env
