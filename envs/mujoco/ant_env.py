from __future__ import annotations

import os

import numpy as np
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box

from envs.mujoco.mujoco_utils import MujocoTrait


def q_inv(a):
    return [a[0], -a[1], -a[2], -a[3]]


def q_mult(a, b):  # multiply two quaternion
    w = a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]
    i = a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2]
    j = a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1]
    k = a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]
    return [w, i, j, k]


class AntEnv(MujocoTrait, MujocoEnv, utils.EzPickle):
    """Custom CSF Ant environment adapted to Gymnasium."""

    metadata = {
        'render_modes': ['human', 'rgb_array', 'depth_array'],
        'render_fps': 20,
    }

    def __init__(
        self,
        task='motion',
        goal=None,
        expose_obs_idxs=None,
        expose_all_qpos=True,
        expose_body_coms=None,
        expose_body_comvels=None,
        expose_foot_sensors=False,
        use_alt_path=False,
        model_path=None,
        fixed_initial_state=False,
        done_allowing_step_unit=None,
        original_env=False,
        legacy_reward_override=True,
        render_hw=100,
        render_mode=None,
        width=None,
        height=None,
        camera_id=None,
        camera_name=None,
    ):
        del use_alt_path
        utils.EzPickle.__init__(**locals())

        if model_path is None:
            model_path = 'ant.xml'

        self._task = task
        self._goal = goal
        self._expose_obs_idxs = expose_obs_idxs
        self._expose_all_qpos = expose_all_qpos
        self._expose_body_coms = expose_body_coms
        self._expose_body_comvels = expose_body_comvels
        self._expose_foot_sensors = expose_foot_sensors
        self._body_com_indices = {}
        self._body_comvel_indices = {}
        self.fixed_initial_state = fixed_initial_state
        self._done_allowing_step_unit = done_allowing_step_unit
        self._original_env = original_env
        self._legacy_reward_override = legacy_reward_override

        xml_path = os.path.join(os.path.dirname(__file__), 'assets', model_path)

        base_obs_dim = 29 if expose_all_qpos else 27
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
        if hasattr(self, '_step_count'):
            self._step_count += 1

        obsbefore = self._get_obs()
        xposbefore = self.data.qpos.flat[0]
        yposbefore = self.data.qpos.flat[1]
        self.do_simulation(action, self.frame_skip)
        obsafter = self._get_obs()
        xposafter = self.data.qpos.flat[0]
        yposafter = self.data.qpos.flat[1]

        reward = self.compute_reward(
            xposbefore=xposbefore,
            yposbefore=yposbefore,
            xposafter=xposafter,
            yposafter=yposafter,
        )
        if reward is None:
            forward_reward = (xposafter - xposbefore) / self.dt
            sideward_reward = (yposafter - yposbefore) / self.dt
            ctrl_cost = 0.5 * np.square(action).sum()
            survive_reward = 1.0

            if self._task == 'forward':
                reward = forward_reward - ctrl_cost + survive_reward
            elif self._task == 'backward':
                reward = -forward_reward - ctrl_cost + survive_reward
            elif self._task == 'left':
                reward = sideward_reward - ctrl_cost + survive_reward
            elif self._task == 'right':
                reward = -sideward_reward - ctrl_cost + survive_reward
            elif self._task == 'goal':
                reward = -np.linalg.norm(np.array([xposafter, yposafter]) - self._goal)
            elif self._task == 'motion':
                reward = np.max(np.abs(np.array([forward_reward, sideward_reward]))) - ctrl_cost + survive_reward

            if self._legacy_reward_override:
                contact_cost = 0.5 * 1e-3 * np.sum(np.square(np.clip(self.data.cfrc_ext, -1, 1)))
                reward = forward_reward - ctrl_cost - contact_cost + survive_reward

        info = {
            'coordinates': np.array([xposbefore, yposbefore], dtype=np.float32),
            'next_coordinates': np.array([xposafter, yposafter], dtype=np.float32),
            'ori_obs': obsbefore,
            'next_ori_obs': obsafter,
            'x_position': float(xposafter),
            'y_position': float(yposafter),
            'x_velocity': float((xposafter - xposbefore) / self.dt),
            'y_velocity': float((yposafter - yposbefore) / self.dt),
            'forward_reward': float((xposafter - xposbefore) / self.dt),
            'qpos': np.asarray(self.data.qpos).copy(),
            'qvel': np.asarray(self.data.qvel).copy(),
        }
        return self._get_obs(), reward, False, False, info

    def _get_obs(self):
        if self._original_env:
            return np.concatenate(
                [
                    self.data.qpos.flat[2:],
                    self.data.qvel.flat,
                    np.clip(self.data.cfrc_ext, -1, 1).flat,
                ]
            )

        if self._expose_all_qpos:
            obs = np.concatenate(
                [
                    self.data.qpos.flat[:15],
                    self.data.qvel.flat[:14],
                ]
            )
        else:
            obs = np.concatenate(
                [
                    self.data.qpos.flat[2:15],
                    self.data.qvel.flat[:14],
                ]
            )

        if self._expose_body_coms is not None:
            for name in self._expose_body_coms:
                com = self.get_body_com(name)
                if name not in self._body_com_indices:
                    indices = range(len(obs), len(obs) + len(com))
                    self._body_com_indices[name] = indices
                obs = np.concatenate([obs, com])

        if self._expose_body_comvels is not None:
            for name in self._expose_body_comvels:
                comvel = self.get_body_comvel(name)
                if name not in self._body_comvel_indices:
                    indices = range(len(obs), len(obs) + len(comvel))
                    self._body_comvel_indices[name] = indices
                obs = np.concatenate([obs, comvel])

        if self._expose_foot_sensors:
            obs = np.concatenate([obs, self.data.sensordata])

        if self._expose_obs_idxs is not None:
            obs = obs[self._expose_obs_idxs]

        return obs

    def reset_model(self):
        self._step_count = 0
        self._done_internally = False

        if self.fixed_initial_state:
            qpos = self.init_qpos.copy()
            qvel = self.init_qvel.copy()
        else:
            base_noise_scale = self.RESET_NOISE_BASE_SCALE
            position_noise_scale = self.get_reset_noise_scale()
            qpos = self.init_qpos + self.np_random.uniform(
                size=self.model.nq,
                low=-base_noise_scale,
                high=base_noise_scale,
            )
            qpos[:2] = self.init_qpos[:2] + self.np_random.uniform(
                size=2,
                low=-position_noise_scale,
                high=position_noise_scale,
            )
            qvel = self.init_qvel + self.np_random.standard_normal(self.model.nv) * base_noise_scale

        if not self._original_env:
            qpos[15:] = self.init_qpos[15:]
            qvel[14:] = 0.0

        self.set_state(qpos, qvel)
        return self._get_obs()

    def viewer_setup(self):
        return

    @property
    def body_com_indices(self):
        return self._body_com_indices

    @property
    def body_comvel_indices(self):
        return self._body_comvel_indices

    def calc_eval_metrics(self, trajectories, is_option_trajectories):
        coord_dims = [0, 1]
        return super().calc_eval_metrics(trajectories, is_option_trajectories, coord_dims)
