from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

from benchmark import launchers
from benchmark.engine import RunConfig, run_single_experiment
from benchmark.registry import DEFAULT_AGENTS, parse_seed_list, resolve_agents, resolve_envs


def build_parser():
    parser = argparse.ArgumentParser(description='Benchmark pretraining agents on the CSF state-coverage suite.')
    parser.add_argument('--agents', default=','.join(DEFAULT_AGENTS))
    parser.add_argument('--suite', default='default')
    parser.add_argument('--envs', default=None)
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--train_steps', type=int, default=1_000_000)
    parser.add_argument('--seed_steps', type=int, default=10_000)
    parser.add_argument('--eval_interval', type=int, default=100_000)
    parser.add_argument('--eval_episodes', type=int, default=48)
    parser.add_argument('--eval_staying_time_goals', type=int, default=0)
    parser.add_argument('--eval_staying_time_interval', type=int, default=0)
    parser.add_argument('--save_dir', default=None)
    parser.add_argument('--skip_existing', action='store_true')
    parser.add_argument('--plot_only', action='store_true')
    parser.add_argument('--launcher', choices=('local', 'slurm'), default='local')
    parser.add_argument('--max_concurrent_runs', type=int, default=1)
    parser.add_argument('--devices', default=None)
    parser.add_argument('--submit_only', action='store_true')
    parser.add_argument('--slurm_partition', default=None)
    parser.add_argument('--slurm_time', default=None)
    parser.add_argument('--slurm_cpus_per_task', type=int, default=None)
    parser.add_argument('--slurm_gpus_per_task', type=int, default=None)
    parser.add_argument('--slurm_account', default=None)
    parser.add_argument('--slurm_mem', default=None)
    parser.add_argument('--slurm_group_by', choices=('run', 'agent_env'), default='run')
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--wandb_project', default='misl-working')
    parser.add_argument('--wandb_entity', default='alexa-princeton')
    parser.add_argument('--wandb_group', default=None)
    parser.add_argument('--wandb_tags', default=None)
    parser.add_argument('--wandb_mode', choices=('online', 'offline'), default='online')

    parser.add_argument('--_mode', choices=('orchestrate', 'single_run'), default='orchestrate')
    parser.add_argument('--_run_config_path', default=None)
    return parser


def parse_args(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    return args


def _validate_args(parser: argparse.ArgumentParser, args):
    if args.max_concurrent_runs < 1:
        parser.error('--max_concurrent_runs must be at least 1.')
    if args.submit_only and args.launcher != 'slurm':
        parser.error('--submit_only is only valid with --launcher=slurm.')
    if args.devices is not None and args.launcher != 'local':
        parser.error('--devices is only valid with --launcher=local.')
    if args.submit_only and args.plot_only:
        parser.error('--submit_only cannot be combined with --plot_only.')

    devices = launchers.parse_devices(args.devices)
    if args.devices is not None and not devices:
        parser.error('--devices must contain at least one device id.')

    if args.launcher == 'slurm' and not args.plot_only:
        required = {
            '--slurm_partition': args.slurm_partition,
            '--slurm_time': args.slurm_time,
            '--slurm_cpus_per_task': args.slurm_cpus_per_task,
            '--slurm_gpus_per_task': args.slurm_gpus_per_task,
        }
        missing = [flag for flag, value in required.items() if value is None]
        if missing:
            parser.error(f'Missing required SLURM options: {", ".join(missing)}.')


def _default_benchmark_dir():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return Path('results') / f'benchmark_{timestamp}'


def _orchestrate(args):
    benchmark_dir = Path(args.save_dir) if args.save_dir is not None else _default_benchmark_dir()
    benchmark_dir.mkdir(parents=True, exist_ok=True)
    main_script_path = Path(__file__).resolve()
    cwd = main_script_path.parent

    if args.plot_only:
        manifest = launchers.load_manifest(benchmark_dir)
        jobs = launchers.load_job_matrix(benchmark_dir)
        if manifest is None or jobs is None:
            raise FileNotFoundError(
                f'Expected both manifest.json and {launchers.JOB_MATRIX_NAME} in {benchmark_dir}.'
            )
        launcher_state = launchers.load_launcher_state(benchmark_dir)
        launchers.aggregate_and_validate(benchmark_dir, manifest, jobs, launcher_state=launcher_state)
        return

    env_ids = resolve_envs(args.suite, args.envs)
    agent_ids = resolve_agents(args.agents)
    seeds = parse_seed_list(args.seeds)

    manifest = {
        'created_at': datetime.now().isoformat(),
        'benchmark_dir': str(benchmark_dir),
        'agents': agent_ids,
        'envs': env_ids,
        'seeds': seeds,
        'suite': args.suite,
        'train_steps': args.train_steps,
        'seed_steps': args.seed_steps,
        'eval_interval': args.eval_interval,
        'eval_episodes': args.eval_episodes,
        'eval_staying_time_goals': args.eval_staying_time_goals,
        'eval_staying_time_interval': args.eval_staying_time_interval,
        'wandb': {
            'enabled': args.wandb,
            'project': args.wandb_project,
            'entity': args.wandb_entity,
            'group': args.wandb_group,
            'tags': [] if args.wandb_tags is None else [tag.strip() for tag in args.wandb_tags.split(',') if tag.strip()],
            'mode': args.wandb_mode,
        },
    }
    launchers.write_manifest(benchmark_dir, manifest)
    jobs = launchers.materialize_jobs(
        benchmark_dir,
        env_ids=env_ids,
        agent_ids=agent_ids,
        seeds=seeds,
        train_steps=args.train_steps,
        seed_steps=args.seed_steps,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        eval_staying_time_goals=args.eval_staying_time_goals,
        eval_staying_time_interval=args.eval_staying_time_interval,
        wandb_enabled=args.wandb,
        wandb_project=args.wandb_project,
        wandb_entity=args.wandb_entity,
        wandb_group=args.wandb_group,
        wandb_mode=args.wandb_mode,
        wandb_tags=tuple(
            tag.strip() for tag in ([] if args.wandb_tags is None else args.wandb_tags.split(',')) if tag.strip()
        ),
    )

    pending_jobs = jobs
    if args.skip_existing:
        pending_jobs = launchers.filter_pending_jobs(jobs, args.train_steps)

    if args.launcher == 'slurm':
        if args.slurm_group_by == 'run':
            launchers.submit_slurm_array(
                pending_jobs,
                benchmark_dir=benchmark_dir,
                main_script_path=main_script_path,
                cwd=cwd,
                max_concurrent_runs=args.max_concurrent_runs,
                partition=args.slurm_partition,
                time_limit=args.slurm_time,
                cpus_per_task=args.slurm_cpus_per_task,
                gpus_per_task=args.slurm_gpus_per_task,
                account=args.slurm_account,
                mem=args.slurm_mem,
            )
        else:
            launchers.submit_slurm_batches(
                pending_jobs,
                benchmark_dir=benchmark_dir,
                main_script_path=main_script_path,
                cwd=cwd,
                group_by=args.slurm_group_by,
                partition=args.slurm_partition,
                time_limit=args.slurm_time,
                cpus_per_task=args.slurm_cpus_per_task,
                gpus_per_task=args.slurm_gpus_per_task,
                account=args.slurm_account,
                mem=args.slurm_mem,
            )
        return

    devices = launchers.parse_devices(args.devices)
    launchers.write_launcher_state(
        benchmark_dir,
        {
            'launcher': 'local',
            'max_concurrent_runs': min(args.max_concurrent_runs, len(devices)) if devices else args.max_concurrent_runs,
            'devices': devices,
        },
    )
    launchers.launch_local_jobs(
        pending_jobs,
        max_concurrent_runs=args.max_concurrent_runs,
        devices=devices,
        main_script_path=main_script_path,
        cwd=cwd,
    )
    launchers.aggregate_and_validate(
        benchmark_dir,
        manifest,
        jobs,
        launcher_state=launchers.load_launcher_state(benchmark_dir),
    )


def _run_single(args):
    if args._run_config_path is None:
        raise ValueError('Expected --_run_config_path in single-run mode.')
    run_config = RunConfig(**json.loads(Path(args._run_config_path).read_text()))
    run_single_experiment(run_config)


def main(argv=None):
    args = parse_args(argv)
    if args._mode == 'single_run':
        _run_single(args)
    else:
        _orchestrate(args)


if __name__ == '__main__':
    main()
