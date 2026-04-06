from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


EPSILON = 1e-8
MIN_STD = 1e-6
PRESET_ROOT = Path(__file__).resolve().parents[1] / 'presets' / 'state_normalizers'


@dataclass(frozen=True)
class PresetStats:
    env_id: str
    observation_shape: tuple[int, ...]
    frame_stack: int | None
    num_rollouts: int
    rollout_length: int
    total_observations: int
    reset_count: int

    def to_dict(self):
        return asdict(self)


class PresetNormalizer:
    def __init__(self, mean, std, epsilon: float = EPSILON):
        self.mean = np.asarray(mean, dtype=np.float32)
        self.std = np.asarray(std, dtype=np.float32)
        self.epsilon = float(epsilon)

    def normalize(self, values):
        values = np.asarray(values, dtype=np.float32)
        return ((values - self.mean) / (self.std + self.epsilon)).astype(np.float32)

    def denormalize(self, values):
        values = np.asarray(values, dtype=np.float32)
        return (values * (self.std + self.epsilon) + self.mean).astype(np.float32)


def get_preset_path(env_id: str, preset_dir: str | Path | None = None) -> Path:
    root = PRESET_ROOT if preset_dir is None else Path(preset_dir)
    return root / f'{env_id}.npz'


def should_normalize_observations(observation_shape) -> bool:
    return len(tuple(observation_shape)) == 1


def save_normalizer_preset(
    env_id: str,
    mean,
    std,
    stats: PresetStats,
    preset_dir: str | Path | None = None,
) -> Path:
    mean = np.asarray(mean, dtype=np.float32)
    std = np.maximum(np.asarray(std, dtype=np.float32), MIN_STD)

    preset_path = get_preset_path(env_id, preset_dir=preset_dir)
    preset_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        preset_path,
        mean=mean,
        std=std,
        env_id=np.asarray(env_id),
        observation_shape=np.asarray(stats.observation_shape, dtype=np.int64),
        frame_stack=np.asarray(-1 if stats.frame_stack is None else stats.frame_stack, dtype=np.int64),
        num_rollouts=np.asarray(stats.num_rollouts, dtype=np.int64),
        rollout_length=np.asarray(stats.rollout_length, dtype=np.int64),
        total_observations=np.asarray(stats.total_observations, dtype=np.int64),
        reset_count=np.asarray(stats.reset_count, dtype=np.int64),
    )
    return preset_path


def load_normalizer_preset(env_id: str, preset_dir: str | Path | None = None):
    preset_path = get_preset_path(env_id, preset_dir=preset_dir)
    if not preset_path.exists():
        return None

    with np.load(preset_path, allow_pickle=False) as preset:
        stats = PresetStats(
            env_id=str(preset['env_id'].item()),
            observation_shape=tuple(int(dim) for dim in preset['observation_shape'].tolist()),
            frame_stack=None if int(preset['frame_stack'].item()) < 0 else int(preset['frame_stack'].item()),
            num_rollouts=int(preset['num_rollouts'].item()),
            rollout_length=int(preset['rollout_length'].item()),
            total_observations=int(preset['total_observations'].item()),
            reset_count=int(preset['reset_count'].item()),
        )
        mean = preset['mean'].astype(np.float32)
        std = preset['std'].astype(np.float32)

    return {
        'path': preset_path,
        'stats': stats,
        'mean': mean,
        'std': std,
        'normalizer': PresetNormalizer(mean, std),
    }
