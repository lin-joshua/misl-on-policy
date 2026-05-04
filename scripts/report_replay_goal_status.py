from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_READINESS = Path('results/test_runs/replay_submission_ready.json')
DEFAULT_SCRIPT_CHECK = Path('results/test_runs/replay_candidate_script_check.json')
DEFAULT_SEED_MATRIX = Path('results/test_runs/ant_csf_6802326_seed_matrix.json')
DEFAULT_BASELINE_WALLCLOCK = Path('results/test_runs/ant_csf_baseline_wallclock.json')
DEFAULT_WANDB_DRY_RUN = Path('results/test_runs/ant_csf_baseline_wandb_dry_run.json')


def _read_json(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _status(ok: bool | None):
    if ok is None:
        return 'missing'
    return 'done' if ok else 'blocked'


def build_status_report(
    *,
    readiness: dict | None,
    script_check: dict | None,
    seed_matrix: dict | None,
    baseline_wallclock: dict | None,
    wandb_dry_run: dict | None,
):
    script_ok = None if script_check is None else bool(script_check.get('ok'))
    readiness_ok = None if readiness is None else bool(readiness.get('ready_to_submit'))
    seed_ok = None
    if seed_matrix is not None:
        seed_ok = bool(seed_matrix.get('aggregate', {}).get('passes_any_metric_gate'))
    wallclock_ok = None if baseline_wallclock is None else bool(baseline_wallclock.get('ok'))
    wandb_dry_run_ok = None if wandb_dry_run is None else bool(wandb_dry_run.get('ok'))

    missing = []
    blockers = []

    if readiness is None:
        missing.append('live submission readiness report')
    elif not readiness_ok:
        blockers.extend(readiness.get('blockers', []))

    if script_check is None:
        missing.append('dedicated candidate script check report')
    elif not script_ok:
        blockers.append({'name': 'slurm_script_contract', 'message': 'Candidate script check failed.'})

    if seed_matrix is None:
        missing.append('seed 0,1,2 metric matrix report')
    elif not seed_ok:
        missing.append('passing compliant seed 0,1,2 metric matrix')

    if baseline_wallclock is None:
        missing.append('baseline wall-clock report')

    if wandb_dry_run is None:
        missing.append('wandb offline-run discovery report')

    required_deliverables = [
        {
            'name': 'candidate_scripts_ready',
            'status': _status(script_ok),
        },
        {
            'name': 'ready_to_submit_seed0',
            'status': _status(readiness_ok),
        },
        {
            'name': 'compliant_60m_candidate_seed0',
            'status': 'missing',
        },
        {
            'name': 'seed_0_1_2_metric_gate',
            'status': _status(seed_ok),
        },
        {
            'name': 'candidate_sacct_wallclock_gate',
            'status': 'missing',
        },
        {
            'name': 'candidate_wandb_sync_links',
            'status': 'missing',
        },
        {
            'name': 'baseline_wallclock_reference',
            'status': _status(wallclock_ok),
        },
        {
            'name': 'wandb_sync_helper_ready',
            'status': _status(wandb_dry_run_ok),
        },
    ]

    complete = all(item['status'] == 'done' for item in required_deliverables)
    next_action = 'ready_to_submit_and_monitor_seed0'
    if blockers:
        if any(blocker.get('name') == 'slurm_qos_access' for blocker in blockers):
            next_action = 'wait_for_eladgroup_pli_low_or_explicit_constraint_change'
        else:
            next_action = 'resolve_blockers'
    elif missing:
        next_action = 'produce_missing_evidence'

    return {
        'complete': complete,
        'next_action': next_action,
        'required_deliverables': required_deliverables,
        'blockers': blockers,
        'missing': missing,
        'source_status': {
            'readiness_loaded': readiness is not None,
            'script_check_loaded': script_check is not None,
            'seed_matrix_loaded': seed_matrix is not None,
            'baseline_wallclock_loaded': baseline_wallclock is not None,
            'wandb_dry_run_loaded': wandb_dry_run is not None,
        },
    }


def _build_parser():
    parser = argparse.ArgumentParser(description='Summarize current replay-buffer goal status from generated reports.')
    parser.add_argument('--readiness_json', type=Path, default=DEFAULT_READINESS)
    parser.add_argument('--script_check_json', type=Path, default=DEFAULT_SCRIPT_CHECK)
    parser.add_argument('--seed_matrix_json', type=Path, default=DEFAULT_SEED_MATRIX)
    parser.add_argument('--baseline_wallclock_json', type=Path, default=DEFAULT_BASELINE_WALLCLOCK)
    parser.add_argument('--wandb_dry_run_json', type=Path, default=DEFAULT_WANDB_DRY_RUN)
    parser.add_argument('--output_json', type=Path, default=None)
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    report = build_status_report(
        readiness=_read_json(args.readiness_json),
        script_check=_read_json(args.script_check_json),
        seed_matrix=_read_json(args.seed_matrix_json),
        baseline_wallclock=_read_json(args.baseline_wallclock_json),
        wandb_dry_run=_read_json(args.wandb_dry_run_json),
    )
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + '\n')
    print(text)
    return 0 if report['complete'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
