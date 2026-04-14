import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from benchmark.trajectory_plotting import save_skill_trajectory_plot


class _FakePlotEnv:
    def __init__(self):
        self.unwrapped = self
        self.calls = []

    def render_trajectories(self, trajectories, colors, plot_axis, ax):
        self.calls.append((trajectories, colors, plot_axis))
        for idx, trajectory in enumerate(trajectories):
            coords = trajectory['env_infos']['coordinates']
            ax.plot(coords[:, 0], coords[:, min(1, coords.shape[1] - 1)], color=colors[idx], linewidth=0.7)

    def close(self):
        return None


class TrajectoryPlottingTest(unittest.TestCase):
    def test_save_skill_trajectory_plot_writes_step_and_latest_images(self):
        trajs = [
            {
                'latent': [np.array([1.0, 0.0], dtype=np.float32)],
                'info': [
                    {
                        'coordinates': np.array([0.0, 0.0], dtype=np.float32),
                        'next_coordinates': np.array([1.0, 0.5], dtype=np.float32),
                    },
                    {
                        'coordinates': np.array([1.0, 0.5], dtype=np.float32),
                        'next_coordinates': np.array([1.5, 1.0], dtype=np.float32),
                    },
                ],
            },
            {
                'latent': [np.array([0.0, 1.0], dtype=np.float32)],
                'info': [
                    {
                        'coordinates': np.array([0.0, 0.0], dtype=np.float32),
                        'next_coordinates': np.array([-0.5, 1.0], dtype=np.float32),
                    },
                ],
            },
        ]
        fake_env = _FakePlotEnv()

        with tempfile.TemporaryDirectory() as tmp_dir:
            with mock.patch('benchmark.trajectory_plotting.make_online_env', return_value=fake_env):
                step_path = save_skill_trajectory_plot(
                    run_dir=tmp_dir,
                    env_id='ant',
                    agent_id='csf_ppo',
                    trajs=trajs,
                    step=100800,
                )

            self.assertIsNotNone(step_path)
            self.assertTrue(Path(step_path).exists())
            self.assertTrue((Path(tmp_dir) / 'plots' / 'skill_trajectories_latest.png').exists())
            self.assertEqual(len(fake_env.calls), 1)
            trajectories, _, _ = fake_env.calls[0]
            np.testing.assert_array_equal(
                trajectories[0]['env_infos']['coordinates'][0],
                np.zeros(2, dtype=np.float32),
            )

    def test_half_cheetah_plotter_receives_padded_2d_coordinates(self):
        trajs = [
            {
                'latent': [np.array([1.0, 0.0], dtype=np.float32)],
                'info': [
                    {
                        'coordinates': np.array([0.0], dtype=np.float32),
                        'next_coordinates': np.array([1.0], dtype=np.float32),
                    },
                    {
                        'coordinates': np.array([1.0], dtype=np.float32),
                        'next_coordinates': np.array([1.5], dtype=np.float32),
                    },
                ],
            },
        ]
        fake_env = _FakePlotEnv()

        with tempfile.TemporaryDirectory() as tmp_dir:
            with mock.patch('benchmark.trajectory_plotting.make_online_env', return_value=fake_env):
                save_skill_trajectory_plot(
                    run_dir=tmp_dir,
                    env_id='half_cheetah',
                    agent_id='csf',
                    trajs=trajs,
                    step=100800,
                )

        trajectories, _, _ = fake_env.calls[0]
        self.assertEqual(trajectories[0]['env_infos']['coordinates'].shape[-1], 2)
        self.assertEqual(trajectories[0]['env_infos']['next_coordinates'].shape[-1], 2)
        np.testing.assert_array_equal(
            trajectories[0]['env_infos']['coordinates'][0],
            np.zeros(2, dtype=np.float32),
        )


if __name__ == '__main__':
    unittest.main()
