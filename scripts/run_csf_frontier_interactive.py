from __future__ import annotations

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('PYOPENGL_PLATFORM', 'egl')
os.environ.setdefault('EGL_DEVICE_ID', '0')
_NVIDIA_EGL_VENDOR_JSON = '/usr/share/glvnd/egl_vendor.d/10_nvidia.json'
if Path(_NVIDIA_EGL_VENDOR_JSON).exists():
    os.environ.setdefault('__EGL_VENDOR_LIBRARY_FILENAMES', _NVIDIA_EGL_VENDOR_JSON)

from benchmark import launchers
from benchmark.engine import RunConfig, run_single_experiment
from benchmark.registry import parse_seed_list, resolve_envs


def _parse_csv(raw_value: str):
    return [item.strip() for item in raw_value.split(',') if item.strip()]


def _parse_bool(raw_value: str):
    return raw_value.lower() not in {'0', 'false', 'no', 'off'}


def _default_benchmark_dir():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return Path('results') / 'experiments' / f'csf_frontier_interactive_{timestamp}'


def _build_parser():
    parser = argparse.ArgumentParser(description='Run CSF frontier training from an interactive SLURM allocation.')
    parser.add_argument('--envs', default=os.environ.get('CSF_INTERACTIVE_ENVS', 'ant,half_cheetah'))
    parser.add_argument('--seeds', default=os.environ.get('CSF_INTERACTIVE_SEEDS', '0'))
    parser.add_argument('--train_steps', type=int, default=int(os.environ.get('CSF_TRAIN_STEPS', '64000000')))
    parser.add_argument('--seed_steps', type=int, default=int(os.environ.get('CSF_SEED_STEPS', '10000')))
    parser.add_argument('--eval_interval', type=int, default=int(os.environ.get('CSF_EVAL_INTERVAL', '100000')))
    parser.add_argument('--eval_episodes', type=int, default=int(os.environ.get('CSF_EVAL_EPISODES', '48')))
    parser.add_argument('--save_dir', default=os.environ.get('CSF_BENCHMARK_DIR'))
    parser.add_argument('--skip_existing', action='store_true')
    parser.add_argument('--wandb', default=os.environ.get('WANDB_ENABLED', '0'))
    parser.add_argument('--wandb_project', default=os.environ.get('WANDB_PROJECT', 'misl-working'))
    parser.add_argument('--wandb_entity', default=os.environ.get('WANDB_ENTITY', 'alexa-princeton'))
    parser.add_argument('--wandb_group', default=os.environ.get('WANDB_GROUP'))
    parser.add_argument('--wandb_tags', default=os.environ.get('WANDB_TAGS', 'interactive,csf,frontier'))
    parser.add_argument('--wandb_mode', default=os.environ.get('WANDB_MODE', 'offline'), choices=('online', 'offline'))
    return parser


def _csf_overrides():
    return {
        'replay_sampler': os.environ.get('CSF_REPLAY_SAMPLER', 'frontier_knn'),
        'frontier_fraction': float(os.environ.get('CSF_FRONTIER_FRACTION', '0.5')),
        'frontier_k': int(os.environ.get('CSF_FRONTIER_K', '10')),
        'frontier_alpha': float(os.environ.get('CSF_FRONTIER_ALPHA', '1.0')),
        'frontier_tau': float(os.environ.get('CSF_FRONTIER_TAU', '50000.0')),
        'frontier_cache_size': int(os.environ.get('CSF_FRONTIER_CACHE_SIZE', '50000')),
        'frontier_min_size_before_sampling': int(os.environ.get('CSF_FRONTIER_MIN_SIZE_BEFORE_SAMPLING', '1000')),
        'frontier_feature_source': os.environ.get('CSF_FRONTIER_FEATURE_SOURCE', 'next_coordinates'),
    }


class PartialPlotWriter:
    def __init__(self, benchmark_dir: Path, manifest: dict, jobs):
        self.benchmark_dir = benchmark_dir
        self.manifest = manifest
        self.jobs = jobs
        self._writing = False

    def write(self):
        if self._writing:
            return
        self._writing = True
        try:
            try:
                launchers.aggregate_and_validate(self.benchmark_dir, self.manifest, self.jobs)
            except RuntimeError as exc:
                print(str(exc), file=sys.stderr)
        finally:
            self._writing = False


def main(argv=None):
    args = _build_parser().parse_args(argv)
    benchmark_dir = Path(args.save_dir) if args.save_dir else _default_benchmark_dir()
    benchmark_dir.mkdir(parents=True, exist_ok=True)

    env_ids = resolve_envs('default', args.envs)
    seeds = parse_seed_list(args.seeds)
    wandb_tags = tuple(_parse_csv(args.wandb_tags))
    manifest = {
        'created_at': datetime.now().isoformat(),
        'benchmark_dir': str(benchmark_dir),
        'agents': ['csf'],
        'envs': env_ids,
        'seeds': seeds,
        'suite': 'interactive_csf_frontier',
        'train_steps': args.train_steps,
        'seed_steps': args.seed_steps,
        'eval_interval': args.eval_interval,
        'eval_episodes': args.eval_episodes,
        'wandb': {
            'enabled': _parse_bool(args.wandb),
            'project': args.wandb_project,
            'entity': args.wandb_entity or None,
            'group': args.wandb_group or benchmark_dir.name,
            'tags': list(wandb_tags),
            'mode': args.wandb_mode,
        },
    }
    launchers.write_manifest(benchmark_dir, manifest)
    jobs = launchers.materialize_jobs(
        benchmark_dir,
        env_ids=env_ids,
        agent_ids=['csf'],
        seeds=seeds,
        train_steps=args.train_steps,
        seed_steps=args.seed_steps,
        eval_interval=args.eval_interval,
        eval_episodes=args.eval_episodes,
        wandb_enabled=manifest['wandb']['enabled'],
        wandb_project=manifest['wandb']['project'],
        wandb_entity=manifest['wandb']['entity'],
        wandb_group=manifest['wandb']['group'],
        wandb_mode=manifest['wandb']['mode'],
        wandb_tags=wandb_tags,
        agent_config_overrides=_csf_overrides(),
    )
    launchers.write_launcher_state(
        benchmark_dir,
        {
            'launcher': 'interactive',
            'job_id': os.environ.get('SLURM_JOB_ID'),
            'array_size': len(jobs),
            'resources': {
                'partition': os.environ.get('SLURM_JOB_PARTITION'),
                'cpus_per_task': int(os.environ.get('SLURM_CPUS_PER_TASK', '0') or 0),
                'gpus': os.environ.get('CUDA_VISIBLE_DEVICES'),
            },
        },
    )

    plot_writer = PartialPlotWriter(benchmark_dir, manifest, jobs)

    def handle_signal(signum, _frame):
        print(f'Received signal {signum}; writing partial aggregate plots in {benchmark_dir}.', file=sys.stderr)
        plot_writer.write()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    print(f'Benchmark directory: {benchmark_dir}', flush=True)
    print(f'CSF overrides: {json.dumps(_csf_overrides(), sort_keys=True)}', flush=True)
    try:
        for job in jobs:
            if args.skip_existing and launchers.inspect_job_output(job, args.train_steps)['state'] == 'complete':
                continue
            print(f'Running {job.label}', flush=True)
            run_config = RunConfig(**json.loads(Path(job.run_config_path).read_text()))
            run_single_experiment(run_config)
            plot_writer.write()
    finally:
        plot_writer.write()

    print(f'Finished. Plots are under {benchmark_dir / "plots"}.', flush=True)


if __name__ == '__main__':
    main()
