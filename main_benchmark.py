from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

from benchmark.aggregate import aggregate_benchmark
from benchmark.engine import RunConfig, run_single_experiment
from benchmark.plotting import generate_benchmark_plots
from benchmark.registry import DEFAULT_AGENTS, DEFAULT_SUITE, parse_seed_list, resolve_agents, resolve_envs


def parse_args():
    parser = argparse.ArgumentParser(description='Benchmark pretraining agents on the CSF state-coverage suite.')
    parser.add_argument('--agents', default=','.join(DEFAULT_AGENTS))
    parser.add_argument('--suite', default='default')
    parser.add_argument('--envs', default=None)
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--train_steps', type=int, default=1_000_000)
    parser.add_argument('--seed_steps', type=int, default=10_000)
    parser.add_argument('--eval_interval', type=int, default=100_000)
    parser.add_argument('--eval_episodes', type=int, default=48)
    parser.add_argument('--save_dir', default=None)
    parser.add_argument('--skip_existing', action='store_true')
    parser.add_argument('--plot_only', action='store_true')

    parser.add_argument('--_mode', choices=('orchestrate', 'single_run'), default='orchestrate')
    parser.add_argument('--_run_config_path', default=None)
    return parser.parse_args()


def _default_benchmark_dir():
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return Path('results') / f'benchmark_{timestamp}'


def _load_manifest_if_present(benchmark_dir: Path):
    manifest_path = benchmark_dir / 'manifest.json'
    if not manifest_path.exists():
        return None
    return json.loads(manifest_path.read_text())


def _last_logged_step(eval_path: Path):
    if not eval_path.exists():
        return None
    with eval_path.open() as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    return int(float(rows[-1]['step']))


def _orchestrate(args):
    benchmark_dir = Path(args.save_dir) if args.save_dir is not None else _default_benchmark_dir()
    benchmark_dir.mkdir(parents=True, exist_ok=True)

    manifest = _load_manifest_if_present(benchmark_dir)
    if manifest is not None and args.plot_only and args.envs is None and args.agents == ','.join(DEFAULT_AGENTS) and args.seeds == '0,1,2':
        env_ids = manifest['envs']
        agent_ids = manifest['agents']
        seeds = manifest['seeds']
    else:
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
    }
    (benchmark_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2))

    if not args.plot_only:
        for env_id in env_ids:
            for agent_id in agent_ids:
                for seed in seeds:
                    run_dir = benchmark_dir / 'runs' / env_id / agent_id / f'seed_{seed}'
                    eval_path = run_dir / 'eval.csv'
                    if args.skip_existing:
                        last_step = _last_logged_step(eval_path)
                        if last_step is not None and last_step >= args.train_steps:
                            continue

                    run_config = RunConfig(
                        agent_id=agent_id,
                        env_id=env_id,
                        seed=seed,
                        run_dir=str(run_dir),
                        train_steps=args.train_steps,
                        seed_steps=args.seed_steps,
                        eval_interval=args.eval_interval,
                        eval_episodes=args.eval_episodes,
                    )
                    run_config_path = run_dir / 'run_config.request.json'
                    run_dir.mkdir(parents=True, exist_ok=True)
                    run_config_path.write_text(json.dumps(asdict(run_config), indent=2))

                    subprocess.run(
                        [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            '--_mode',
                            'single_run',
                            '--_run_config_path',
                            str(run_config_path),
                        ],
                        check=True,
                        cwd=Path(__file__).resolve().parent,
                    )

    curve_rows, _ = aggregate_benchmark(str(benchmark_dir), env_ids, agent_ids, seeds)
    generate_benchmark_plots(str(benchmark_dir), env_ids, agent_ids, curve_rows)


def _run_single(args):
    if args._run_config_path is None:
        raise ValueError('Expected --_run_config_path in single-run mode.')
    run_config = RunConfig(**json.loads(Path(args._run_config_path).read_text()))
    run_single_experiment(run_config)


def main():
    args = parse_args()
    if args._mode == 'single_run':
        _run_single(args)
    else:
        _orchestrate(args)


if __name__ == '__main__':
    main()
