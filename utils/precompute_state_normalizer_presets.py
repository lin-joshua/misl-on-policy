from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from tqdm.auto import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark.registry import ENV_SPECS, resolve_envs
from envs.online_env_utils import make_online_env
from utils.state_normalizer import PresetStats, get_preset_path, save_normalizer_preset


def _build_parser():
    parser = argparse.ArgumentParser(description='Precompute observation normalizer presets for benchmark environments.')
    parser.add_argument('--suite', default='default')
    parser.add_argument('--envs', default=None)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--num_rollouts', type=int, default=10_000)
    parser.add_argument('--rollout_length', type=int, default=50)
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--overwrite', action='store_true')
    return parser


def _accumulate_environment_statistics(
    env_id: str,
    *,
    num_rollouts: int,
    rollout_length: int,
    seed: int,
):
    env_spec = ENV_SPECS[env_id]
    env = make_online_env(
        env_id,
        frame_stack=env_spec.frame_stack,
        coord_rounding_decimals=0,
        seed=seed,
    )
    try:
        env.action_space.seed(seed)

        observation, _ = env.reset(seed=seed)
        observation = np.asarray(observation, dtype=np.float64)
        observation_sum = np.zeros_like(observation, dtype=np.float64)
        observation_sum_sq = np.zeros_like(observation, dtype=np.float64)

        total_observations = 0
        reset_count = 0

        progress = tqdm(range(num_rollouts), desc=env_id, unit='rollout')
        for rollout_idx in progress:
            observation, _ = env.reset(seed=seed + rollout_idx)
            for _ in range(rollout_length):
                observation_array = np.asarray(observation, dtype=np.float64)
                observation_sum += observation_array
                observation_sum_sq += observation_array * observation_array
                total_observations += 1

                action = env.action_space.sample()
                next_observation, _, terminated, truncated, _ = env.step(action)
                if terminated or truncated:
                    reset_count += 1
                    observation, _ = env.reset()
                else:
                    observation = next_observation

        mean = observation_sum / total_observations
        variance = np.maximum((observation_sum_sq / total_observations) - np.square(mean), 1e-12)
        std = np.sqrt(variance)
        stats = PresetStats(
            env_id=env_id,
            observation_shape=tuple(int(dim) for dim in mean.shape),
            frame_stack=env_spec.frame_stack,
            num_rollouts=num_rollouts,
            rollout_length=rollout_length,
            total_observations=total_observations,
            reset_count=reset_count,
        )
        return mean.astype(np.float32), std.astype(np.float32), stats
    finally:
        env.close()


def main(argv=None):
    args = _build_parser().parse_args(argv)
    env_ids = resolve_envs(args.suite, args.envs)

    for env_id in env_ids:
        preset_path = get_preset_path(env_id, preset_dir=args.output_dir)
        if preset_path.exists() and not args.overwrite:
            print(f'Skipping {env_id}; preset already exists at {preset_path}')
            continue

        mean, std, stats = _accumulate_environment_statistics(
            env_id,
            num_rollouts=args.num_rollouts,
            rollout_length=args.rollout_length,
            seed=args.seed,
        )
        preset_path = save_normalizer_preset(
            env_id,
            mean,
            std,
            stats,
            preset_dir=args.output_dir,
        )
        print(
            f'Saved {env_id} preset to {preset_path} '
            f'(shape={stats.observation_shape}, resets={stats.reset_count}, samples={stats.total_observations})'
        )


if __name__ == '__main__':
    main()
