from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess


DEFAULT_MAX_SECONDS = 12 * 60 * 60
DEFAULT_ACCOUNT = 'eladgroup'
DEFAULT_PARTITION = 'pli'
DEFAULT_QOS = 'pli-low'


def parse_sacct_output(text: str):
    rows = []
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return rows
    header = [field.strip() for field in lines[0].split('|')]
    for line in lines[1:]:
        values = [field.strip() for field in line.split('|')]
        if len(values) < len(header):
            values.extend([''] * (len(header) - len(values)))
        rows.append(dict(zip(header, values)))
    return rows


def parse_elapsed_seconds(raw_elapsed: str):
    if not raw_elapsed:
        return None
    days = 0
    time_part = raw_elapsed
    if '-' in raw_elapsed:
        day_part, time_part = raw_elapsed.split('-', 1)
        days = int(day_part)
    pieces = [int(piece) for piece in time_part.split(':')]
    if len(pieces) == 3:
        hours, minutes, seconds = pieces
    elif len(pieces) == 2:
        hours = 0
        minutes, seconds = pieces
    elif len(pieces) == 1:
        hours = 0
        minutes = 0
        seconds = pieces[0]
    else:
        return None
    return days * 24 * 60 * 60 + hours * 60 * 60 + minutes * 60 + seconds


def primary_job_rows(rows):
    return [
        row
        for row in rows
        if row.get('JobID')
        and not row['JobID'].endswith('.batch')
        and not row['JobID'].endswith('.extern')
    ]


def _add_check(checks, name: str, ok: bool, *, observed=None, expected=None):
    check = {'name': name, 'ok': bool(ok)}
    if observed is not None:
        check['observed'] = observed
    if expected is not None:
        check['expected'] = expected
    checks.append(check)


def summarize_job_row(
    row: dict,
    *,
    max_seconds: int = DEFAULT_MAX_SECONDS,
    require_resource_contract: bool = True,
    expected_account: str = DEFAULT_ACCOUNT,
    expected_partition: str = DEFAULT_PARTITION,
    expected_qos: str = DEFAULT_QOS,
):
    elapsed_seconds = parse_elapsed_seconds(row.get('Elapsed', ''))
    checks = []
    _add_check(checks, 'state_completed', row.get('State') == 'COMPLETED', observed=row.get('State'), expected='COMPLETED')
    _add_check(checks, 'exit_code_zero', row.get('ExitCode') == '0:0', observed=row.get('ExitCode'), expected='0:0')
    _add_check(
        checks,
        'elapsed_under_limit',
        elapsed_seconds is not None and elapsed_seconds <= max_seconds,
        observed=elapsed_seconds,
        expected=f'<= {max_seconds}',
    )
    if require_resource_contract:
        _add_check(checks, 'account', row.get('Account') == expected_account, observed=row.get('Account'), expected=expected_account)
        _add_check(
            checks,
            'partition',
            row.get('Partition') == expected_partition,
            observed=row.get('Partition'),
            expected=expected_partition,
        )
        _add_check(checks, 'qos', row.get('QOS') == expected_qos, observed=row.get('QOS'), expected=expected_qos)

    return {
        'job_id': row.get('JobID'),
        'elapsed_seconds': elapsed_seconds,
        'row': row,
        'checks': checks,
        'ok': all(check['ok'] for check in checks),
    }


def build_wallclock_report(
    *,
    job_id: str,
    sacct_stdout: str,
    sacct_stderr: str = '',
    sacct_returncode: int = 0,
    max_seconds: int = DEFAULT_MAX_SECONDS,
    require_resource_contract: bool = True,
    expected_account: str = DEFAULT_ACCOUNT,
    expected_partition: str = DEFAULT_PARTITION,
    expected_qos: str = DEFAULT_QOS,
):
    rows = parse_sacct_output(sacct_stdout)
    jobs = [
        summarize_job_row(
            row,
            max_seconds=max_seconds,
            require_resource_contract=require_resource_contract,
            expected_account=expected_account,
            expected_partition=expected_partition,
            expected_qos=expected_qos,
        )
        for row in primary_job_rows(rows)
    ]
    problems = []
    if sacct_returncode != 0:
        problems.append('sacct_failed')
    if not jobs:
        problems.append('no_primary_job_rows')
    if any(not job['ok'] for job in jobs):
        problems.append('job_gate_failed')

    return {
        'job_id': job_id,
        'ok': sacct_returncode == 0 and bool(jobs) and all(job['ok'] for job in jobs),
        'max_seconds': max_seconds,
        'require_resource_contract': require_resource_contract,
        'expected_resources': {
            'account': expected_account,
            'partition': expected_partition,
            'qos': expected_qos,
        }
        if require_resource_contract
        else None,
        'rows': rows,
        'jobs': jobs,
        'problems': problems,
        'sacct': {
            'returncode': sacct_returncode,
            'stdout': sacct_stdout,
            'stderr': sacct_stderr,
        },
    }


def check_wallclock(
    job_id: str,
    *,
    max_seconds: int = DEFAULT_MAX_SECONDS,
    require_resource_contract: bool = True,
    expected_account: str = DEFAULT_ACCOUNT,
    expected_partition: str = DEFAULT_PARTITION,
    expected_qos: str = DEFAULT_QOS,
):
    command = [
        'sacct',
        '-j',
        job_id,
        '--format=JobID,JobName%40,Partition,Account,QOS,State,ExitCode,Elapsed,Timelimit',
        '-P',
    ]
    try:
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
    except FileNotFoundError as exc:
        return {
            'job_id': job_id,
            'ok': False,
            'command': command,
            'problems': ['sacct_unavailable'],
            'error': str(exc),
        }
    report = build_wallclock_report(
        job_id=job_id,
        sacct_stdout=completed.stdout,
        sacct_stderr=completed.stderr,
        sacct_returncode=completed.returncode,
        max_seconds=max_seconds,
        require_resource_contract=require_resource_contract,
        expected_account=expected_account,
        expected_partition=expected_partition,
        expected_qos=expected_qos,
    )
    report['command'] = command
    return report


def _build_parser():
    parser = argparse.ArgumentParser(description='Check SLURM wall-clock and resource contract evidence for replay jobs.')
    parser.add_argument('--job_id', action='append', required=True)
    parser.add_argument('--max_seconds', type=int, default=DEFAULT_MAX_SECONDS)
    parser.add_argument('--skip_resource_contract', action='store_true')
    parser.add_argument('--expected_account', default=DEFAULT_ACCOUNT)
    parser.add_argument('--expected_partition', default=DEFAULT_PARTITION)
    parser.add_argument('--expected_qos', default=DEFAULT_QOS)
    parser.add_argument('--output_json', type=Path, default=None)
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    reports = [
        check_wallclock(
            job_id,
            max_seconds=args.max_seconds,
            require_resource_contract=not args.skip_resource_contract,
            expected_account=args.expected_account,
            expected_partition=args.expected_partition,
            expected_qos=args.expected_qos,
        )
        for job_id in args.job_id
    ]
    payload = {'ok': all(report['ok'] for report in reports), 'reports': reports}
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + '\n')
    print(text)
    return 0 if payload['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
