from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


REQUIRED_ACCOUNT = 'eladgroup'
REQUIRED_PARTITION = 'pli'
REQUIRED_QOS = 'pli-low'
REQUIRED_GRES = 'gpu:1'
REQUIRED_CONSTRAINT = 'gpu80'
REQUIRED_CPUS_PER_TASK = '8'
REQUIRED_MAX_SECONDS = 12 * 60 * 60
REQUIRED_WANDB_ENTITY = 'joshua-lin'
REQUIRED_WANDB_PROJECT = 'misl-in-jax'


def parse_sbatch_directives(text: str):
    directives = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line.startswith('#SBATCH'):
            continue
        body = line.removeprefix('#SBATCH').strip()
        if not body.startswith('--'):
            continue
        if '=' in body:
            key, value = body.split('=', 1)
        else:
            parts = body.split(None, 1)
            key = parts[0]
            value = parts[1] if len(parts) > 1 else ''
        directives[key] = value.strip()
    return directives


def _parse_time_seconds(raw_time: str):
    if not raw_time:
        return None
    days = 0
    time_part = raw_time
    if '-' in raw_time:
        day_part, time_part = raw_time.split('-', 1)
        days = int(day_part)
    pieces = [int(piece) for piece in time_part.split(':')]
    if len(pieces) == 3:
        hours, minutes, seconds = pieces
    elif len(pieces) == 2:
        hours = 0
        minutes, seconds = pieces
    elif len(pieces) == 1:
        hours = 0
        minutes = pieces[0]
        seconds = 0
    else:
        return None
    return days * 24 * 60 * 60 + hours * 60 * 60 + minutes * 60 + seconds


def _contains_flag(text: str, flag: str, value: str | None = None):
    if value is None:
        pattern = rf'(^|\s){re.escape(flag)}(\s|\\|$)'
    else:
        pattern = rf'(^|\s){re.escape(flag)}(=|\s+){re.escape(value)}(\s|\\|$)'
    return re.search(pattern, text, flags=re.MULTILINE) is not None


def _add_check(checks, name: str, ok: bool, *, observed=None, expected=None):
    check = {'name': name, 'ok': bool(ok)}
    if observed is not None:
        check['observed'] = observed
    if expected is not None:
        check['expected'] = expected
    checks.append(check)


def check_replay_slurm_script(script_path: Path):
    text = script_path.read_text()
    directives = parse_sbatch_directives(text)
    checks = []

    _add_check(
        checks,
        'job_name_identifies_csf_ant_replay',
        directives.get('--job-name', '').startswith('csf-ant-replay-'),
        observed=directives.get('--job-name'),
        expected='csf-ant-replay-<hypothesis>-...',
    )
    _add_check(checks, 'account', directives.get('--account') == REQUIRED_ACCOUNT, observed=directives.get('--account'), expected=REQUIRED_ACCOUNT)
    _add_check(
        checks,
        'partition',
        directives.get('--partition') == REQUIRED_PARTITION,
        observed=directives.get('--partition'),
        expected=REQUIRED_PARTITION,
    )
    _add_check(checks, 'qos', directives.get('--qos') == REQUIRED_QOS, observed=directives.get('--qos'), expected=REQUIRED_QOS)
    _add_check(checks, 'gres', directives.get('--gres') == REQUIRED_GRES, observed=directives.get('--gres'), expected=REQUIRED_GRES)
    _add_check(
        checks,
        'constraint',
        directives.get('--constraint') == REQUIRED_CONSTRAINT,
        observed=directives.get('--constraint'),
        expected=REQUIRED_CONSTRAINT,
    )
    _add_check(
        checks,
        'cpus_per_task',
        directives.get('--cpus-per-task') == REQUIRED_CPUS_PER_TASK,
        observed=directives.get('--cpus-per-task'),
        expected=REQUIRED_CPUS_PER_TASK,
    )

    requested_seconds = _parse_time_seconds(directives.get('--time', ''))
    _add_check(
        checks,
        'time_at_most_12h',
        requested_seconds is not None and requested_seconds <= REQUIRED_MAX_SECONDS,
        observed=directives.get('--time'),
        expected='<=12:00:00',
    )
    _add_check(
        checks,
        'slurm_logs_under_results',
        str(directives.get('--output', '')).startswith('results/slurm_logs/')
        and str(directives.get('--error', '')).startswith('results/slurm_logs/'),
        observed={'output': directives.get('--output'), 'error': directives.get('--error')},
        expected='results/slurm_logs/...',
    )

    _add_check(checks, 'excludes_metra', 'metra' not in text, expected='no metra in candidate script')
    _add_check(checks, 'excludes_half_cheetah', 'half_cheetah' not in text, expected='no half_cheetah in candidate script')
    _add_check(checks, 'seed0_only_initial_array', 'SEEDS=(0)' in text, expected='SEEDS=(0)')
    _add_check(checks, 'train_steps_60m', _contains_flag(text, '--train_steps', '60000000'), expected='--train_steps=60000000')
    _add_check(checks, 'seed_steps_10000', _contains_flag(text, '--seed_steps', '10000'), expected='--seed_steps=10000')
    _add_check(checks, 'eval_interval_100000', _contains_flag(text, '--eval_interval', '100000'), expected='--eval_interval=100000')
    _add_check(checks, 'eval_episodes_48', _contains_flag(text, '--eval_episodes', '48'), expected='--eval_episodes=48')
    _add_check(checks, 'wandb_flag', _contains_flag(text, '--wandb'), expected='--wandb')
    _add_check(
        checks,
        'wandb_entity',
        _contains_flag(text, '--wandb_entity', REQUIRED_WANDB_ENTITY),
        expected=f'--wandb_entity={REQUIRED_WANDB_ENTITY}',
    )
    _add_check(
        checks,
        'wandb_project',
        _contains_flag(text, '--wandb_project', REQUIRED_WANDB_PROJECT),
        expected=f'--wandb_project={REQUIRED_WANDB_PROJECT}',
    )
    _add_check(checks, 'wandb_mode_offline', _contains_flag(text, '--wandb_mode', 'offline'), expected='--wandb_mode=offline')
    _add_check(checks, 'gpu_preflight', 'scripts/require_jax_gpu.py' in text, expected='uv run python scripts/require_jax_gpu.py')

    has_canonical_benchmark_flags = _contains_flag(text, '--agents', 'csf') and _contains_flag(text, '--envs', 'ant')
    has_dedicated_recent_runner = 'scripts/run_csf_ant_recent.py' in text
    _add_check(
        checks,
        'ant_only_csf_command',
        has_canonical_benchmark_flags or has_dedicated_recent_runner,
        expected='main_benchmark.py --agents=csf --envs=ant or dedicated Ant CSF runner',
    )

    return {
        'ok': all(check['ok'] for check in checks),
        'script': str(script_path),
        'directives': directives,
        'checks': checks,
    }


def _build_parser():
    parser = argparse.ArgumentParser(description='Check dedicated Ant CSF replay SLURM scripts.')
    parser.add_argument('scripts', type=Path, nargs='+')
    parser.add_argument('--output_json', type=Path, default=None)
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    reports = [check_replay_slurm_script(script_path) for script_path in args.scripts]
    payload = {'ok': all(report['ok'] for report in reports), 'reports': reports}
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + '\n')
    print(text)
    return 0 if payload['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
