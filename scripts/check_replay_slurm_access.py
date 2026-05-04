from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess


DEFAULT_ACCOUNT = 'eladgroup'
DEFAULT_QOS = 'pli-low'


def parse_assoc_output(text: str):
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


def _split_qos(raw_qos: str):
    return {item.strip() for item in raw_qos.split(',') if item.strip()}


def has_required_qos(rows, *, account: str, required_qos: str):
    for row in rows:
        if row.get('Account') != account:
            continue
        qos_entries = _split_qos(row.get('QOS', ''))
        if 'ALL' in qos_entries or required_qos in qos_entries:
            return True
    return False


def check_slurm_access(*, user: str, account: str = DEFAULT_ACCOUNT, required_qos: str = DEFAULT_QOS):
    command = [
        'sacctmgr',
        '-p',
        'show',
        'assoc',
        'where',
        f'user={user}',
        f'account={account}',
        'format=Cluster,Account,User,Partition,QOS,DefaultQOS',
    ]
    try:
        completed = subprocess.run(command, check=False, capture_output=True, text=True)
    except FileNotFoundError as exc:
        return {
            'ok': False,
            'command': command,
            'error': str(exc),
            'rows': [],
        }

    rows = parse_assoc_output(completed.stdout)
    return {
        'ok': completed.returncode == 0 and has_required_qos(rows, account=account, required_qos=required_qos),
        'command': command,
        'returncode': completed.returncode,
        'stdout': completed.stdout,
        'stderr': completed.stderr,
        'account': account,
        'required_qos': required_qos,
        'rows': rows,
    }


def _build_parser():
    parser = argparse.ArgumentParser(description='Check whether the required replay SLURM QOS is available.')
    parser.add_argument('--user', default=os.environ.get('USER'))
    parser.add_argument('--account', default=DEFAULT_ACCOUNT)
    parser.add_argument('--required_qos', default=DEFAULT_QOS)
    parser.add_argument('--output_json', type=Path, default=None)
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    if not args.user:
        raise SystemExit('Unable to determine user; pass --user.')

    report = check_slurm_access(user=args.user, account=args.account, required_qos=args.required_qos)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + '\n')
    print(text)
    raise SystemExit(0 if report['ok'] else 1)


if __name__ == '__main__':
    main()
