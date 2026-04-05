import unittest

import numpy as np

from utils.pretraining_metrics import compute_pretraining_metrics


def make_traj(info_list):
    return {
        'info': info_list,
        'latent': [],
    }


class PretrainingMetricsTest(unittest.TestCase):
    def test_xy_floor_metrics(self):
        trajs = [
            make_traj(
                [
                    {'coordinates': np.array([0.1, 0.1]), 'next_coordinates': np.array([1.2, 0.9])},
                    {'coordinates': np.array([1.2, 0.9]), 'next_coordinates': np.array([1.8, 1.2])},
                ]
            ),
            make_traj(
                [
                    {'coordinates': np.array([0.4, 0.2]), 'next_coordinates': np.array([0.6, 1.1])},
                ]
            ),
        ]

        metrics = compute_pretraining_metrics(trajs, 'legacy-ant-v0')
        self.assertEqual(metrics['pretraining.num_trajectories'], 2.0)
        self.assertEqual(metrics['pretraining.num_states'], 5.0)
        self.assertEqual(metrics['pretraining.avg_trajectory_length'], 1.5)
        self.assertEqual(metrics['pretraining.num_unique_states'], 4.0)

    def test_x_floor_metrics(self):
        trajs = [
            make_traj(
                [
                    {'coordinates': np.array([0.1]), 'next_coordinates': np.array([0.9])},
                    {'coordinates': np.array([0.9]), 'next_coordinates': np.array([1.2])},
                ]
            ),
            make_traj(
                [
                    {'coordinates': np.array([2.2]), 'next_coordinates': np.array([2.8])},
                ]
            ),
        ]

        metrics = compute_pretraining_metrics(trajs, 'legacy-half-cheetah-v0')
        self.assertEqual(metrics['pretraining.num_states'], 5.0)
        self.assertEqual(metrics['pretraining.num_unique_states'], 3.0)

    def test_state_round_2_metrics(self):
        base = np.zeros(9)
        trajs = [
            make_traj(
                [
                    {'coordinates': base, 'next_coordinates': np.full(9, 0.004), 'success': 0.0},
                ]
            ),
            make_traj(
                [
                    {'coordinates': np.full(9, 1.234), 'next_coordinates': np.full(9, 1.236), 'success': 1.0},
                ]
            ),
        ]

        metrics = compute_pretraining_metrics(trajs, 'legacy-robobin-image-v0')
        self.assertEqual(metrics['pretraining.num_states'], 4.0)
        self.assertEqual(metrics['pretraining.num_unique_states'], 3.0)
        self.assertEqual(metrics['pretraining.success_rate'], 0.5)

    def test_task_coverage_metrics(self):
        trajs = [
            make_traj(
                [
                    {
                        'coordinates': np.array([0.0, 0.0]),
                        'next_coordinates': np.array([0.1, 0.2]),
                        'metric_success_task_relevant/goal_0': 1,
                        'metric_success_task_relevant/goal_3': 1,
                    }
                ]
            ),
            make_traj(
                [
                    {
                        'coordinates': np.array([0.2, 0.2]),
                        'next_coordinates': np.array([0.3, 0.4]),
                        'metric_success_task_relevant/goal_4': 1,
                    }
                ]
            ),
        ]

        metrics = compute_pretraining_metrics(trajs, 'legacy-kitchen-v0')
        self.assertEqual(metrics['pretraining.kitchen.bottom_burner'], 1.0)
        self.assertEqual(metrics['pretraining.kitchen.hinge_cabinet'], 1.0)
        self.assertEqual(metrics['pretraining.kitchen.microwave'], 1.0)
        self.assertEqual(metrics['pretraining.kitchen.total_completed_tasks'], 3.0)


if __name__ == '__main__':
    unittest.main()
