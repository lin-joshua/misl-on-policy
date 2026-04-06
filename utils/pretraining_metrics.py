import numpy as np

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
}


def get_metric_profile_name(env_name: str) -> str:
    if env_name in {'ant', 'quadruped', 'humanoid'}:
        return 'xy_floor'
    if env_name == 'half_cheetah':
        return 'x_floor'
    if env_name == 'kitchen':
        return 'task_coverage'
    if env_name == 'robobin':
        return 'state_round_2'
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


def _collect_points(trajs, selector):
    point_batches = []
    for traj in trajs:
        traj_points = _traj_points(traj)
        if traj_points.size == 0:
            continue
        point_batches.append(selector(traj_points))
    return point_batches


def _base_count_metrics(trajs, point_batches, quantizer):
    if len(point_batches) == 0:
        return {
            'pretraining.num_trajectories': float(len(trajs)),
            'pretraining.avg_trajectory_length': 0.0,
            'pretraining.num_states': 0.0,
            'pretraining.num_unique_states': 0.0,
        }

    coords = np.concatenate(point_batches, axis=0)
    unique_coords = np.unique(quantizer(coords), axis=0)
    num_states = float(len(coords))
    num_trajectories = float(len(point_batches))
    return {
        'pretraining.num_trajectories': num_trajectories,
        'pretraining.avg_trajectory_length': num_states / num_trajectories - 1.0,
        'pretraining.num_states': num_states,
        'pretraining.num_unique_states': float(len(unique_coords)),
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


def compute_pretraining_metrics(trajs, env_name: str, coord_rounding_decimals: int = 2) -> dict[str, float]:
    del coord_rounding_decimals
    profile_name = get_metric_profile_name(env_name)
    if profile_name == 'xy_floor':
        return _aggregate_xy_floor(trajs)
    if profile_name == 'x_floor':
        return _aggregate_x_floor(trajs)
    if profile_name == 'task_coverage':
        return _aggregate_task_coverage(trajs)
    if profile_name == 'state_round_2':
        return _aggregate_state_round_2(trajs)
    raise ValueError(f'Unknown metric profile: {profile_name}')
