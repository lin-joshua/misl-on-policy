from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.check_replay_slurm_access import DEFAULT_ACCOUNT, DEFAULT_QOS, check_slurm_access
from scripts.check_replay_slurm_script import check_replay_slurm_script


def build_readiness_report(*, access_report: dict, script_reports: list[dict]):
    blockers = []
    if not access_report.get('ok'):
        blockers.append(
            {
                'name': 'slurm_qos_access',
                'message': (
                    f"Account `{access_report.get('account')}` does not expose required QOS "
                    f"`{access_report.get('required_qos')}`."
                ),
            }
        )

    for report in script_reports:
        if report.get('ok'):
            continue
        failed = [check['name'] for check in report.get('checks', []) if not check.get('ok')]
        blockers.append(
            {
                'name': 'slurm_script_contract',
                'script': report.get('script'),
                'failed_checks': failed,
            }
        )

    ready = not blockers
    return {
        'ready_to_submit': ready,
        'ok': ready,
        'access': access_report,
        'scripts': script_reports,
        'blockers': blockers,
        'next_actions': _next_actions(ready=ready, blockers=blockers, script_reports=script_reports),
    }


def check_submission_ready(*, user: str, script_paths: list[Path], account: str = DEFAULT_ACCOUNT, required_qos: str = DEFAULT_QOS):
    access_report = check_slurm_access(user=user, account=account, required_qos=required_qos)
    script_reports = [check_replay_slurm_script(script_path) for script_path in script_paths]
    return build_readiness_report(access_report=access_report, script_reports=script_reports)


def _next_actions(*, ready: bool, blockers: list[dict], script_reports: list[dict]):
    if not ready:
        actions = ['Do not submit a candidate SLURM job yet.']
        if any(blocker['name'] == 'slurm_qos_access' for blocker in blockers):
            actions.append('Wait for eladgroup to expose pli-low, or get an explicit goal change for account/QOS.')
        if any(blocker['name'] == 'slurm_script_contract' for blocker in blockers):
            actions.append('Fix failed dedicated-script contract checks before running sbatch.')
        return actions

    return [
        f"Run `sbatch --test-only {report['script']}` before real submission."
        for report in script_reports
    ] + [
        'Submit only the selected seed-0 candidate after test-only succeeds, then record the job ID and monitor it.',
    ]


def _build_parser():
    parser = argparse.ArgumentParser(description='Check whether Ant CSF replay candidates are ready for SLURM submission.')
    parser.add_argument('scripts', type=Path, nargs='+', help='Dedicated candidate SLURM scripts to check.')
    parser.add_argument('--user', default=os.environ.get('USER'))
    parser.add_argument('--account', default=DEFAULT_ACCOUNT)
    parser.add_argument('--required_qos', default=DEFAULT_QOS)
    parser.add_argument('--output_json', type=Path, default=None)
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    if not args.user:
        raise SystemExit('Unable to determine user; pass --user.')

    report = check_submission_ready(
        user=args.user,
        script_paths=args.scripts,
        account=args.account,
        required_qos=args.required_qos,
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + '\n')
    print(text)
    return 0 if report['ready_to_submit'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
