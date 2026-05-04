from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import subprocess
import time


ERROR_PATTERNS = (
    'Traceback',
    'RuntimeError',
    'ValueError',
    'Error:',
    'Exception',
    'NaN',
    'nan',
    'FAILED',
    'CANCELLED',
)


def _read_csv_rows(path: Path):
    with path.open() as f:
        return list(csv.DictReader(f))


def _parse_float(value):
    if value in (None, ''):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _nonfinite_fields(rows):
    fields = []
    for row_idx, row in enumerate(rows):
        for key, value in row.items():
            parsed = _parse_float(value)
            if parsed is not None and not math.isfinite(parsed):
                fields.append({'row': row_idx, 'field': key, 'value': value})
    return fields


def _csv_summary(path: Path, *, target_step: int, now: float, warn_stale_seconds: float | None):
    if not path.exists():
        return {'path': str(path), 'exists': False, 'state': 'missing'}

    rows = _read_csv_rows(path)
    if not rows:
        return {'path': str(path), 'exists': True, 'state': 'empty'}

    last_row = rows[-1]
    last_step = int(float(last_row['step'])) if last_row.get('step') not in (None, '') else None
    age_seconds = now - path.stat().st_mtime
    nonfinite = _nonfinite_fields(rows)
    complete = last_step is not None and last_step >= target_step
    stale = warn_stale_seconds is not None and age_seconds > warn_stale_seconds and not complete

    return {
        'path': str(path),
        'exists': True,
        'state': 'complete' if complete else 'incomplete',
        'num_rows': len(rows),
        'last_step': last_step,
        'age_seconds': age_seconds,
        'stale': stale,
        'nonfinite_fields': nonfinite,
        'last_row': last_row,
    }


def _tail_text(path: Path, max_bytes: int = 200_000):
    if not path.exists():
        return ''
    size = path.stat().st_size
    with path.open('rb') as f:
        if size > max_bytes:
            f.seek(size - max_bytes)
        return f.read().decode(errors='replace')


def _log_summary(path: Path):
    if not path.exists():
        return {'path': str(path), 'exists': False, 'matched_patterns': []}
    text = _tail_text(path)
    matches = [pattern for pattern in ERROR_PATTERNS if pattern in text]
    return {
        'path': str(path),
        'exists': True,
        'size_bytes': path.stat().st_size,
        'matched_patterns': matches,
    }


def _run_command(command):
    try:
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
    except FileNotFoundError as exc:
        return {'available': False, 'error': str(exc), 'command': command}
    return {
        'available': True,
        'command': command,
        'returncode': completed.returncode,
        'stdout': completed.stdout,
        'stderr': completed.stderr,
    }


def inspect_run(
    run_dir: Path,
    *,
    target_step: int,
    warn_stale_seconds: float | None = 1800.0,
    min_steps_per_second: float | None = None,
    log_paths=(),
    job_id: str | None = None,
):
    now = time.time()
    eval_summary = _csv_summary(run_dir / 'eval.csv', target_step=target_step, now=now, warn_stale_seconds=warn_stale_seconds)
    train_summary = _csv_summary(run_dir / 'train.csv', target_step=target_step, now=now, warn_stale_seconds=warn_stale_seconds)

    train_tail = train_summary.get('last_row') if train_summary.get('exists') else None
    total_time = _parse_float(train_tail.get('time/total_time')) if train_tail else None
    train_step = train_summary.get('last_step')
    steps_per_second = train_step / total_time if train_step and total_time and total_time > 0 else None
    slow = (
        min_steps_per_second is not None
        and steps_per_second is not None
        and steps_per_second < min_steps_per_second
    )

    log_summaries = [_log_summary(Path(path)) for path in log_paths]
    problems = []
    for name, summary in (('eval', eval_summary), ('train', train_summary)):
        if summary['state'] in {'missing', 'empty'}:
            problems.append(f'{name}_csv_{summary["state"]}')
        if summary.get('stale'):
            problems.append(f'{name}_csv_stale')
        if summary.get('nonfinite_fields'):
            problems.append(f'{name}_csv_nonfinite')
    for log_summary in log_summaries:
        if log_summary.get('matched_patterns'):
            problems.append(f'log_error_patterns:{log_summary["path"]}')
    if slow:
        problems.append('low_steps_per_second')

    slurm = {}
    if job_id:
        slurm['squeue'] = _run_command(
            ['squeue', '-j', job_id, '-o', '%.18i %.9P %.40j %.8u %.2t %.10M %.10l %.20R']
        )
        slurm['sacct'] = _run_command(
            ['sacct', '-j', job_id, '--format=JobID,JobName%40,State,Elapsed,Start,End,ExitCode', '-P']
        )

    return {
        'run_dir': str(run_dir),
        'target_step': target_step,
        'eval': eval_summary,
        'train': train_summary,
        'logs': log_summaries,
        'derived_steps_per_second': steps_per_second,
        'min_steps_per_second': min_steps_per_second,
        'problems': problems,
        'slurm': slurm,
    }


def _build_parser():
    parser = argparse.ArgumentParser(description='Monitor an Ant CSF replay SLURM run directory.')
    parser.add_argument('--run_dir', type=Path, required=True, help='Path to runs/ant/csf/seed_<seed>.')
    parser.add_argument('--job_id', default=None)
    parser.add_argument('--target_step', type=int, default=60_000_000)
    parser.add_argument('--warn_stale_seconds', type=float, default=1800.0)
    parser.add_argument('--min_steps_per_second', type=float, default=None)
    parser.add_argument('--log_path', action='append', default=[])
    parser.add_argument('--output_json', type=Path, default=None)
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    report = inspect_run(
        args.run_dir,
        target_step=args.target_step,
        warn_stale_seconds=args.warn_stale_seconds,
        min_steps_per_second=args.min_steps_per_second,
        log_paths=args.log_path,
        job_id=args.job_id,
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()
