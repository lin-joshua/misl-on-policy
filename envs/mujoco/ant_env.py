from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os

import numpy as np
from gymnasium import utils
from gymnasium.envs.mujoco import MujocoEnv
from gymnasium.spaces import Box

from envs.mujoco.mujoco_utils import calc_eval_metrics as mujoco_calc_eval_metrics


class AntEnv(MujocoEnv, utils.EzPickle):
    """Public CSF Ant environment adapted to Gymnasium API."""

    metadata = {
        'render_modes': [
            'human',
            'rgb_array',
            'depth_array',
        ],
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

        xml_path = os.path.join(os.path.dirname(__file__), 'assets', model_path)
        obs_space = Box(low=-np.inf, high=np.inf, shape=(29,), dtype=np.float64)

        if width is None:
            width = render_hw
        if height is None:
            height = render_hw

        MujocoEnv.__init__(
            self,
            model_path=os.path.abspath(xml_path),
            frame_skip=5,
            observation_space=obs_space,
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

            # Match the public CSF repo's reward override.
            contact_cost = 0.5 * 1e-3 * np.sum(np.square(np.clip(self.data.cfrc_ext, -1, 1)))
            reward = forward_reward - ctrl_cost - contact_cost + survive_reward

        ob = self._get_obs()
        info = dict(
            coordinates=np.array([xposbefore, yposbefore]),
            next_coordinates=np.array([xposafter, yposafter]),
            ori_obs=obsbefore,
            next_ori_obs=obsafter,
            x_position=xposafter,
            y_position=yposafter,
            x_velocity=(xposafter - xposbefore) / self.dt,
            y_velocity=(yposafter - yposbefore) / self.dt,
            forward_reward=(xposafter - xposbefore) / self.dt,
        )

        return ob, reward, False, False, info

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
            qpos = self.init_qpos + self.np_random.uniform(size=self.model.nq, low=-0.1, high=0.1)
            qvel = self.init_qvel + self.np_random.standard_normal(self.model.nv) * 0.1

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
        del is_option_trajectories
        return mujoco_calc_eval_metrics(trajectories, coord_dims=[0, 1])
