from collections.abc import Callable

import matplotlib.pyplot as plt
import numpy as np
import wandb
from sklearn.decomposition import PCA

from utils.log_utils import get_latent_colors

KITCHEN_GOAL_NAMES = (
    'bottom_burner',
    'light_switch',
    'slide_cabinet',
    'hinge_cabinet',
    'microwave',
    'kettle',
)

LEGACY_METRIC_ALIASES = {
    'xy_floor': {
        'pretraining.num_trajectories': 'MjNumTrajs',
        'pretraining.avg_trajectory_length': 'MjAvgTrajLen',
        'pretraining.num_states': 'MjNumCoords',
        'pretraining.num_unique_states': 'MjNumUniqueCoords',
    },
    'x_floor': {
        'pretraining.num_trajectories': 'MjNumTrajs',
        'pretraining.avg_trajectory_length': 'MjAvgTrajLen',
        'pretraining.num_states': 'MjNumCoords',
        'pretraining.num_unique_states': 'MjNumUniqueCoords',
    },
    'task_coverage': {
        'pretraining.kitchen.total_completed_tasks': 'KitchenOverall',
        **{
            f'pretraining.kitchen.{goal_name}': f'KitchenTask{"".join(part.capitalize() for part in goal_name.split("_"))}'
            for goal_name in KITCHEN_GOAL_NAMES
        },
    },
    'state_round_2': {
        'pretraining.num_trajectories': 'MjNumTrajs',
        'pretraining.avg_trajectory_length': 'MjAvgTrajLen',
        'pretraining.num_states': 'MjNumCoords',
        'pretraining.num_unique_states': 'MjNumUniqueCoords',
        'pretraining.success_rate': 'MjSuccessRate',
    },
    'ogbench_cube': {
        'pretraining.num_trajectories': 'MjNumTrajs',
        'pretraining.avg_trajectory_length': 'MjAvgTrajLen',
        'pretraining.num_states': 'MjNumCoords',
        'pretraining.num_unique_states': 'MjNumUniqueCoords',
    },
}


def get_metric_profile_name(env_name: str) -> str:
    if env_name in {'legacy-ant-v0', 'legacy-dmc-humanoid-v0', 'legacy-dmc-quadruped-v0'}:
        return 'xy_floor'
    if env_name == 'legacy-half-cheetah-v0':
        return 'x_floor'
    if env_name == 'legacy-kitchen-v0':
        return 'task_coverage'
    if env_name == 'legacy-robobin-image-v0':
        return 'state_round_2'
    if 'cube' in env_name:
        return 'ogbench_cube'
    if 'ant' in env_name or 'humanoid' in env_name:
        return 'xy_floor'
    raise ValueError(f'Unsupported pretraining metric profile for environment: {env_name}')


def get_legacy_metric_aliases(env_name: str) -> dict[str, str]:
    return LEGACY_METRIC_ALIASES[get_metric_profile_name(env_name)].copy()


def _traj_infos(traj) -> list[dict]:
    return list(traj.get('info', []))


def _traj_points(traj) -> np.ndarray:
    infos = _traj_infos(traj)
    if len(infos) == 0:
        return np.zeros((0, 0), dtype=np.float32)

    points = [np.asarray(info['coordinates'], dtype=np.float32).reshape(-1) for info in infos]
    points.append(np.asarray(infos[-1]['next_coordinates'], dtype=np.float32).reshape(-1))
    return np.stack(points, axis=0)


def _traj_points_or_none(traj):
    points = _traj_points(traj)
    if points.size == 0:
        return None
    return points


def _collect_points(
    trajs,
    selector: Callable[[np.ndarray], np.ndarray],
) -> list[np.ndarray]:
    points = []
    for traj in trajs:
        traj_points = _traj_points_or_none(traj)
        if traj_points is None:
            continue
        points.append(selector(traj_points))
    return points


def _base_count_metrics(trajs, point_batches: list[np.ndarray], quantizer: Callable[[np.ndarray], np.ndarray]) -> dict[str, float]:
    if len(point_batches) == 0:
        return {
            'pretraining.num_trajectories': float(len(trajs)),
            'pretraining.avg_trajectory_length': 0.0,
            'pretraining.num_states': 0.0,
            'pretraining.num_unique_states': 0.0,
        }

    coords = np.concatenate(point_batches, axis=0)
    uniq_coords = np.unique(quantizer(coords), axis=0)
    num_states = float(len(coords))
    num_trajectories = float(len(point_batches))
    return {
        'pretraining.num_trajectories': num_trajectories,
        'pretraining.avg_trajectory_length': num_states / num_trajectories - 1.0,
        'pretraining.num_states': num_states,
        'pretraining.num_unique_states': float(len(uniq_coords)),
    }


def _aggregate_xy_floor(trajs):
    points = _collect_points(trajs, lambda traj_points: traj_points[:, :2])
    return _base_count_metrics(trajs, points, lambda coords: np.floor(coords))


def _aggregate_x_floor(trajs):
    points = _collect_points(trajs, lambda traj_points: traj_points[:, :1])
    return _base_count_metrics(trajs, points, lambda coords: np.floor(coords))


def _aggregate_state_round_2(trajs):
    points = _collect_points(trajs, lambda traj_points: traj_points[:, :9])
    metrics = _base_count_metrics(trajs, points, lambda coords: np.round(coords, decimals=2))

    successes = []
    for traj in trajs:
        traj_success = [float(np.asarray(info.get('success', 0.0)).max()) for info in _traj_infos(traj)]
        successes.append(float(np.sum(traj_success) >= 1.0))
    metrics['pretraining.success_rate'] = float(np.mean(successes)) if len(successes) > 0 else 0.0
    return metrics


def _aggregate_task_coverage(trajs):
    point_batches = _collect_points(trajs, lambda traj_points: traj_points[:, :2])
    metrics = _base_count_metrics(trajs, point_batches, lambda coords: np.round(coords, decimals=2))

    total_completed = 0.0
    for goal_idx, goal_name in enumerate(KITCHEN_GOAL_NAMES):
        metric_key = f'metric_success_task_relevant/goal_{goal_idx}'
        success = 0.0
        for traj in trajs:
            for info in _traj_infos(traj):
                success = max(success, float(np.asarray(info.get(metric_key, 0.0)).max()))
        metrics[f'pretraining.kitchen.{goal_name}'] = success
        total_completed += success

    metrics['pretraining.kitchen.total_completed_tasks'] = total_completed
    return metrics


def _aggregate_cube(trajs, coord_rounding_decimals: int):
    points = _collect_points(trajs, lambda traj_points: traj_points)
    return _base_count_metrics(trajs, points, lambda coords: np.round(coords, decimals=coord_rounding_decimals))


def compute_pretraining_metrics(trajs, env_name: str, coord_rounding_decimals: int = 2) -> dict[str, float]:
    profile_name = get_metric_profile_name(env_name)
    if profile_name == 'xy_floor':
        return _aggregate_xy_floor(trajs)
    if profile_name == 'x_floor':
        return _aggregate_x_floor(trajs)
    if profile_name == 'task_coverage':
        return _aggregate_task_coverage(trajs)
    if profile_name == 'state_round_2':
        return _aggregate_state_round_2(trajs)
    if profile_name == 'ogbench_cube':
        return _aggregate_cube(trajs, coord_rounding_decimals=coord_rounding_decimals)
    raise ValueError(f'Unknown metric profile: {profile_name}')


def _latent_colors(trajs) -> np.ndarray:
    latents = []
    for traj in trajs:
        traj_latents = list(traj.get('latent', []))
        latents.append(traj_latents[0] if len(traj_latents) > 0 else None)

    if len(latents) == 0 or not all(latent is not None for latent in latents):
        return np.tile(np.array([[0.25, 0.25, 0.25, 0.8]]), (len(trajs), 1))

    return get_latent_colors(np.asarray(latents))


def _plot_xy_trajectories(trajs, selector: Callable[[np.ndarray], np.ndarray]) -> wandb.Image:
    traj_points = _collect_points(trajs, selector)
    fig, ax = plt.figure(dpi=300), plt.gca()
    colors = _latent_colors(trajs)

    square_axis_limit = 0.0
    for points, color in zip(traj_points, colors):
        ax.plot(points[:, 0], points[:, 1], color=color, linewidth=0.7)
        square_axis_limit = max(square_axis_limit, float(np.max(np.abs(points[:, :2]))))

    square_axis_limit = max(square_axis_limit * 1.2, 1e-6)
    ax.axis([-square_axis_limit, square_axis_limit, -square_axis_limit, square_axis_limit])
    ax.set_aspect('equal')
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('y', fontsize=12)
    return wandb.Image(fig, file_type='png')


def _plot_x_trajectories(trajs) -> wandb.Image:
    traj_points = _collect_points(trajs, lambda points: points[:, :1])
    fig, ax = plt.figure(dpi=300), plt.gca()
    colors = _latent_colors(trajs)

    max_abs_x = 0.0
    for idx, (points, color) in enumerate(zip(traj_points, colors)):
        y = np.full(points.shape[0], (idx - len(traj_points) / 2.0) / 1.25)
        ax.plot(points[:, 0], y, color=color, linewidth=0.7)
        max_abs_x = max(max_abs_x, float(np.max(np.abs(points[:, 0]))))

    x_limit = max(max_abs_x * 1.2, 1e-6)
    y_limit = max(len(traj_points) / 2.0 / 1.25 + 1.0, 1.0)
    ax.axis([-x_limit, x_limit, -y_limit, y_limit])
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('trajectory', fontsize=12)
    return wandb.Image(fig, file_type='png')


def _plot_cube_trajectories(trajs) -> wandb.Image:
    traj_points = _collect_points(trajs, lambda points: points)
    colors = _latent_colors(trajs)

    if len(traj_points) == 0:
        fig, _ = plt.figure(dpi=300), plt.gca()
        return wandb.Image(fig, file_type='png')

    coord_dim = traj_points[0].shape[-1]
    if coord_dim > 2:
        pca = PCA(n_components=2)
        pca.fit(np.concatenate(traj_points, axis=0))
        traj_points = [pca.transform(points) for points in traj_points]

    fig, ax = plt.figure(dpi=300), plt.gca()
    square_axis_limit = 0.0
    for points, color in zip(traj_points, colors):
        ax.plot(points[:, 0], points[:, 1], color=color, linewidth=0.7)
        square_axis_limit = max(square_axis_limit, float(np.max(np.abs(points[:, :2]))))

    square_axis_limit = max(square_axis_limit * 1.2, 1e-6)
    ax.axis([-square_axis_limit, square_axis_limit, -square_axis_limit, square_axis_limit])
    ax.set_aspect('equal')
    ax.set_xlabel('x' if coord_dim == 2 else 'PCA dim 0', fontsize=12)
    ax.set_ylabel('y' if coord_dim == 2 else 'PCA dim 1', fontsize=12)
    return wandb.Image(fig, file_type='png')


def _plot_kitchen_coverage(trajs) -> wandb.Image:
    metrics = _aggregate_task_coverage(trajs)
    task_values = [metrics[f'pretraining.kitchen.{goal_name}'] for goal_name in KITCHEN_GOAL_NAMES]

    fig, ax = plt.figure(dpi=300), plt.gca()
    ax.bar(np.arange(len(KITCHEN_GOAL_NAMES)), task_values, color='#3c6e71')
    ax.set_xticks(np.arange(len(KITCHEN_GOAL_NAMES)), [goal.replace('_', '\n') for goal in KITCHEN_GOAL_NAMES], fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel('success', fontsize=12)
    ax.set_title('Kitchen Task Coverage', fontsize=12)
    return wandb.Image(fig, file_type='png')


def get_pretraining_coverage_fig(trajs, env_name: str) -> wandb.Image:
    profile_name = get_metric_profile_name(env_name)
    if profile_name == 'xy_floor':
        return _plot_xy_trajectories(trajs, lambda points: points[:, :2])
    if profile_name == 'x_floor':
        return _plot_x_trajectories(trajs)
    if profile_name == 'task_coverage':
        return _plot_kitchen_coverage(trajs)
    if profile_name == 'state_round_2':
        return _plot_xy_trajectories(trajs, lambda points: points[:, :2])
    if profile_name == 'ogbench_cube':
        return _plot_cube_trajectories(trajs)
    raise ValueError(f'Unknown metric profile: {profile_name}')
