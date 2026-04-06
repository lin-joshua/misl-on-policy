import numpy as np


def calc_eval_metrics(trajectories, coord_dims=None):
    """Compute METRA-style MuJoCo evaluation metrics from trajectory env_infos."""
    eval_metrics = {}

    if coord_dims is not None:
        coords = []
        for traj in trajectories:
            traj1 = np.asarray(traj['env_infos']['coordinates'])[:, coord_dims]
            traj2 = np.asarray(traj['env_infos']['next_coordinates'])[-1:, coord_dims]
            coords.append(traj1)
            coords.append(traj2)
        coords = np.concatenate(coords, axis=0)
        uniq_coords = np.unique(np.floor(coords), axis=0)
        eval_metrics.update(
            {
                'MjNumTrajs': float(len(trajectories)),
                'MjAvgTrajLen': float(len(coords) / len(trajectories) - 1),
                'MjNumCoords': float(len(coords)),
                'MjNumUniqueCoords': float(len(uniq_coords)),
            }
        )

    return eval_metrics
