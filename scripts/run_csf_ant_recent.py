from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmark import launchers
from benchmark.engine import RunConfig, run_single_experiment


def _build_parser():
    parser = argparse.ArgumentParser(description='Run the CSF Ant recent-replay candidate.')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--train_steps', type=int, default=60_000_000)
    parser.add_argument('--seed_steps', type=int, default=10_000)
    parser.add_argument('--eval_interval', type=int, default=100_000)
    parser.add_argument('--eval_episodes', type=int, default=48)
    parser.add_argument('--save_dir', required=True)
    parser.add_argument('--recent_replay_fraction', type=float, default=0.25)
    parser.add_argument('--recent_replay_window', type=int, default=100_000)
    parser.add_argument('--skip_existing', action='store_true')
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--wandb_project', default='misl-in-jax')
    parser.add_argument('--wandb_entity', default='joshua-lin')
    parser.add_argument('--wandb_group', default=None)
    parser.add_argument('--wandb_tags', default='slurm,ant,csf,replay,recent,60m')
    parser.add_argument('--wandb_mode', choices=('online', 'offline'), default='offline')
    return parser


def _parse_tags(raw_tags: str):
    return tuple(tag.strip() for tag in raw_tags.split(',') if tag.strip())


def _agent_config_overrides(args):
    return {
        'replay_sampling': 'recent_uniform',
        'recent_replay_fraction': args.recent_replay_fraction,
        'recent_replay_window': args.recent_replay_window,
    }


def main(argv=None):
    args = _build_parser().parse_args(argv)
    benchmark_dir = Path(args.save_dir)
    benchmark_dir.mkdir(parents=True, exist_ok=True)

    wandb_tags = _parse_tags(args.wandb_tags)
    manifest = {
        'created_at': datetime.now().isoformat(),
        'benchmark_dir': str(benchmark_dir),
        'agents': ['csf'],
        'envs': ['ant'],
        'seeds': [args.seed],
        'suite': 'csf_ant_recent_60m',
        'train_steps': args.train_steps,
        'seed_steps': args.seed_steps,
        'eval_interval': args.eval_interval,
        'eval_episodes': args.eval_episodes,
        'agent_config_overrides': _agent_config_overrides(args),
        'wandb': {
            'enabled': args.wandb,
            'project': args.wandb_project,
            'entity': args.wandb_entity,
            'group': args.wandb_group or benchmark_dir.name,
            'tags': list(wandb_tags),
            'mode': args.wandb_mode,
        },
    }
    launchers.write_manifest(benchmark_dir, manifest)
    jobs = launchers.materialize_jobs(
        benchmark_dir,
        env_ids=['ant'],
        agent_ids=['csf'],
        seeds=[args.seed],
        train_steps=args.train_steps,
        seed_steps=args.seed_steps,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        wandb_enabled=args.wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_group=args.wandb_group or benchmark_dir.name,
        wandb_mode=args.wandb_mode,
        wandb_tags=wandb_tags,
        agent_config_overrides=_agent_config_overrides(args),
    )
    launchers.write_launcher_state(
        benchmark_dir,
        {
            'launcher': 'dedicated_slurm',
            'job_id': os.environ.get('SLURM_ARRAY_JOB_ID') or os.environ.get('SLURM_JOB_ID'),
            'array_task_id': os.environ.get('SLURM_ARRAY_TASK_ID'),
            'resources': {
                'partition': os.environ.get('SLURM_JOB_PARTITION'),
                'cpus_per_task': int(os.environ.get('SLURM_CPUS_PER_TASK', '0') or 0),
                'gpus': os.environ.get('CUDA_VISIBLE_DEVICES'),
            },
        },
    )

    for job in jobs:
        if args.skip_existing and launchers.inspect_job_output(job, args.train_steps)['state'] == 'complete':
            continue
        run_config = RunConfig(**json.loads(Path(job.run_config_path).read_text()))
        run_single_experiment(run_config)

    launchers.aggregate_and_validate(
        benchmark_dir,
        manifest,
        jobs,
        launcher_state=launchers.load_launcher_state(benchmark_dir),
    )


if __name__ == '__main__':
    main()
