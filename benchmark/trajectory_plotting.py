from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import hsv_to_rgb

from benchmark.registry import ENV_SPECS
from envs.online_env_utils import make_online_env


def _extract_skill_latent(traj) -> np.ndarray | None:
    latents = traj.get('latent', [])
    if len(latents) == 0:
        return None
    latent = np.asarray(latents[0], dtype=np.float32).reshape(-1)
    return latent if latent.size > 0 else None


def _trajectory_to_env_format(env_id: str, traj):
    infos = list(traj.get('info', []))
    if len(infos) == 0:
        return None

    coordinates = [info.get('coordinates') for info in infos]
    next_coordinates = [info.get('next_coordinates') for info in infos]
    if any(coord is None for coord in coordinates) or any(coord is None for coord in next_coordinates):
        return None

    coordinates = [np.asarray(coord, dtype=np.float32).reshape(-1) for coord in coordinates]
    next_coordinates = [np.asarray(coord, dtype=np.float32).reshape(-1) for coord in next_coordinates]

    # For Figure 12-style skill visualizations, align every trajectory to its
    # own starting point so different skills are directly comparable.
    origin = coordinates[0].copy()
    coordinates = [coord - origin for coord in coordinates]
    next_coordinates = [coord - origin for coord in next_coordinates]

    # HalfCheetah plotting helpers expect 2D points so they can place each
    # trajectory on a separate horizontal band while using x as the first axis.
    if env_id == 'half_cheetah':
        coordinates = [
            coord if coord.shape[-1] >= 2 else np.pad(coord, (0, 2 - coord.shape[-1]), mode='constant')
            for coord in coordinates
        ]
        next_coordinates = [
            coord if coord.shape[-1] >= 2 else np.pad(coord, (0, 2 - coord.shape[-1]), mode='constant')
            for coord in next_coordinates
        ]

    return {
        'env_infos': {
            'coordinates': np.stack(coordinates, axis=0),
            'next_coordinates': np.stack(next_coordinates, axis=0),
        }
    }


def _latent_to_color(latent: np.ndarray | None):
    if latent is None or latent.size == 0:
        return np.array([0.35, 0.35, 0.35], dtype=np.float32)

    latent = np.asarray(latent, dtype=np.float32).reshape(-1)
    if latent.size >= 2:
        hue = (np.arctan2(float(latent[1]), float(latent[0])) + np.pi) / (2.0 * np.pi)
        saturation = min(1.0, float(np.linalg.norm(latent[:2])))
    else:
        hue = (np.tanh(float(latent[0])) + 1.0) * 0.5
        saturation = 0.85

    return hsv_to_rgb([hue % 1.0, max(0.55, saturation), 0.92])


def _select_trajectories(trajs, max_trajectories: int):
    if len(trajs) <= max_trajectories:
        return list(trajs)
    selected_indices = np.linspace(0, len(trajs) - 1, num=max_trajectories, dtype=int)
    return [trajs[index] for index in selected_indices]


def save_skill_trajectory_plot(
    *,
    run_dir: str | Path,
    env_id: str,
    agent_id: str,
    trajs,
    step: int,
    env_options=None,
    coord_rounding_decimals: int = 2,
    max_trajectories: int = 24,
):
    if len(trajs) == 0:
        return None

    selected_trajs = _select_trajectories(trajs, max_trajectories=max_trajectories)
    formatted_trajs = []
    colors = []
    for traj in selected_trajs:
        formatted = _trajectory_to_env_format(env_id, traj)
        if formatted is None:
            continue
        formatted_trajs.append(formatted)
        colors.append(_latent_to_color(_extract_skill_latent(traj)))

    if not formatted_trajs:
        return None

    env_spec = ENV_SPECS[env_id]
    plot_env = make_online_env(
        env_id,
        frame_stack=env_spec.frame_stack,
        coord_rounding_decimals=coord_rounding_decimals,
        seed=0,
        agent_id=agent_id,
        env_options=env_options,
    )
    plotting_env = plot_env.unwrapped

    output_dir = Path(run_dir) / 'plots'
    output_dir.mkdir(parents=True, exist_ok=True)
    if env_id == 'half_cheetah':
        figsize = (6.2, 2.8)
    else:
        figsize = (4.4, 4.4)

    fig, ax = plt.subplots(figsize=figsize)
    try:
        plotting_env.render_trajectories(formatted_trajs, colors, plot_axis=None, ax=ax)
        ax.set_title(f'{env_spec.label} Skill Trajectories @ {step:,}')
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)
        fig.tight_layout()

        step_path = output_dir / f'skill_trajectories_step_{int(step):09d}.png'
        latest_path = output_dir / 'skill_trajectories_latest.png'
        fig.savefig(step_path, dpi=220, bbox_inches='tight')
        fig.savefig(latest_path, dpi=220, bbox_inches='tight')
        return step_path
    finally:
        plt.close(fig)
        plot_env.close()
