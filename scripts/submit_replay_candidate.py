from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.check_replay_slurm_access import DEFAULT_ACCOUNT, DEFAULT_QOS
from scripts.check_replay_submission_ready import check_submission_ready


def _run_sbatch(command: list[str]):
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    return {
        'command': command,
        'returncode': completed.returncode,
        'stdout': completed.stdout,
        'stderr': completed.stderr,
    }


def _parse_job_id(stdout: str):
    match = re.search(r'Submitted batch job (\d+)', stdout)
    return match.group(1) if match else None


def guarded_submit(
    *,
    script_path: Path,
    user: str,
    account: str = DEFAULT_ACCOUNT,
    required_qos: str = DEFAULT_QOS,
    submit: bool = False,
):
    readiness = check_submission_ready(
        user=user,
        script_paths=[script_path],
        account=account,
        required_qos=required_qos,
    )
    report = {
        'ok': False,
        'script': str(script_path),
        'submit_requested': submit,
        'readiness': readiness,
        'test_only': None,
        'submission': None,
        'job_id': None,
    }
    if not readiness['ready_to_submit']:
        report['reason'] = 'not_ready'
        return report

    test_only = _run_sbatch(['sbatch', '--test-only', str(script_path)])
    report['test_only'] = test_only
    if test_only['returncode'] != 0:
        report['reason'] = 'test_only_failed'
        return report

    if not submit:
        report['ok'] = True
        report['reason'] = 'test_only_passed_submit_not_requested'
        return report

    submission = _run_sbatch(['sbatch', str(script_path)])
    report['submission'] = submission
    report['job_id'] = _parse_job_id(submission['stdout'])
    report['ok'] = submission['returncode'] == 0 and report['job_id'] is not None
    report['reason'] = 'submitted' if report['ok'] else 'submission_failed'
    return report


def _build_parser():
    parser = argparse.ArgumentParser(description='Guarded submission for one Ant CSF replay candidate script.')
    parser.add_argument('script', type=Path, help='Dedicated candidate SLURM script.')
    parser.add_argument('--user', default=os.environ.get('USER'))
    parser.add_argument('--account', default=DEFAULT_ACCOUNT)
    parser.add_argument('--required_qos', default=DEFAULT_QOS)
    parser.add_argument('--submit', action='store_true', help='Actually submit after readiness and sbatch --test-only pass.')
    parser.add_argument('--output_json', type=Path, default=None)
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    if not args.user:
        raise SystemExit('Unable to determine user; pass --user.')

    report = guarded_submit(
        script_path=args.script,
        user=args.user,
        account=args.account,
        required_qos=args.required_qos,
        submit=args.submit,
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + '\n')
    print(text)
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
