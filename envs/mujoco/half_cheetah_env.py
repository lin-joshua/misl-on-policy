from __future__ import annotations

import os

import numpy as np
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box

from envs.mujoco.mujoco_utils import MujocoTrait


class HalfCheetahEnv(MujocoTrait, MujocoEnv, utils.EzPickle):
    """Custom CSF HalfCheetah environment adapted to Gymnasium."""

    metadata = {
        'render_modes': ['human', 'rgb_array', 'depth_array'],
        'render_fps': 20,
    }

    def __init__(
        self,
        expose_obs_idxs=None,
        expose_all_qpos=True,
        task='default',
        target_velocity=None,
        model_path=None,
        fixed_initial_state=False,
        render_hw=100,
        render_mode=None,
        width=None,
        height=None,
        camera_id=None,
        camera_name=None,
    ):
        utils.EzPickle.__init__(**locals())

        if model_path is None:
            model_path = 'half_cheetah.xml'

        self._expose_obs_idxs = expose_obs_idxs
        self._expose_all_qpos = expose_all_qpos
        self._task = task
        self._target_velocity = target_velocity
        self.fixed_initial_state = fixed_initial_state

        xml_path = os.path.join(os.path.dirname(__file__), 'assets', model_path)

        base_obs_dim = 18 if expose_all_qpos else 17
        if expose_obs_idxs is not None:
            base_obs_dim = len(expose_obs_idxs)
        observation_space = Box(low=-np.inf, high=np.inf, shape=(base_obs_dim,), dtype=np.float64)

        if width is None:
            width = render_hw
        if height is None:
            height = render_hw

        MujocoEnv.__init__(
            self,
            model_path=os.path.abspath(xml_path),
            frame_skip=5,
            observation_space=observation_space,
            render_mode=render_mode,
            width=width,
            height=height,
            camera_id=camera_id,
            camera_name=camera_name,
        )

    def compute_reward(self, **kwargs):
        del kwargs
        return None

    def _get_done(self):
        return False

    def step(self, action):
        obsbefore = self._get_obs()
        xposbefore = float(self.data.qpos[0])
        self.do_simulation(action, self.frame_skip)
        obsafter = self._get_obs()
        xposafter = float(self.data.qpos[0])
        xvelafter = float(self.data.qvel[0])
        reward_ctrl = -0.1 * np.square(action).sum()

        reward = self.compute_reward(xposbefore=xposbefore, xposafter=xposafter)
        if reward is None:
            if self._task == 'default':
                reward = reward_ctrl + (xposafter - xposbefore) / self.dt
            elif self._task == 'target_velocity':
                reward = reward_ctrl - (self._target_velocity - xvelafter) ** 2
            elif self._task == 'run_back':
                reward = reward_ctrl + (xposbefore - xposafter) / self.dt
            else:
                raise ValueError(f'Unsupported HalfCheetah task: {self._task}')

        info = {
            'coordinates': np.array([xposbefore], dtype=np.float32),
            'next_coordinates': np.array([xposafter], dtype=np.float32),
            'ori_obs': obsbefore,
            'next_ori_obs': obsafter,
            'x_position': xposafter,
            'x_velocity': xvelafter,
            'reward_ctrl': float(reward_ctrl),
            'reward_forward': float((xposafter - xposbefore) / self.dt),
            'qpos': np.asarray(self.data.qpos).copy(),
            'qvel': np.asarray(self.data.qvel).copy(),
        }
        return self._get_obs(), reward, False, False, info

    def _get_obs(self):
        if self._expose_all_qpos:
            obs = np.concatenate([self.data.qpos.flat, self.data.qvel.flat])
        else:
            obs = np.concatenate([self.data.qpos.flat[1:], self.data.qvel.flat])

        if self._expose_obs_idxs is not None:
            obs = obs[self._expose_obs_idxs]

        return obs

    def reset_model(self):
        if self.fixed_initial_state:
            qpos = self.init_qpos.copy()
            qvel = self.init_qvel.copy()
        else:
            base_noise_scale = self.RESET_NOISE_BASE_SCALE
            position_noise_scale = self.get_reset_noise_scale()
            qpos = self.init_qpos + self.np_random.uniform(
                low=-base_noise_scale,
                high=base_noise_scale,
                size=self.model.nq,
            )
            qpos[0] = self.init_qpos[0] + self.np_random.uniform(
                low=-position_noise_scale,
                high=position_noise_scale,
            )
            qvel = self.init_qvel + self.np_random.standard_normal(self.model.nv) * base_noise_scale
        self.set_state(qpos, qvel)
        return self._get_obs()

    def viewer_setup(self):
        if self.viewer is not None:
            self.viewer.cam.distance = self.model.stat.extent * 0.5

    def plot_trajectory(self, trajectory, color, ax):
        from matplotlib.collections import LineCollection

        linewidths = np.linspace(0.2, 1.2, len(trajectory))
        points = np.reshape(trajectory, (-1, 1, 2))
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        lc = LineCollection(segments, linewidths=linewidths, color=color)
        ax.add_collection(lc)

    def _get_coordinates_trajectories(self, trajectories):
        coordinates_trajectories = super()._get_coordinates_trajectories(trajectories)
        for i, traj in enumerate(coordinates_trajectories):
            traj[:, 1] = (i - len(coordinates_trajectories) / 2) / 1.25
        return coordinates_trajectories

    def calc_eval_metrics(self, trajectories, is_option_trajectories):
        coord_dims = [0]
        return super().calc_eval_metrics(trajectories, is_option_trajectories, coord_dims)
