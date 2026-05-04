from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_ant_csf_replay import METRIC, analyze_candidate


DEFAULT_BASELINE_RUN = Path('results/experiments/ant_halfcheetah_60m_6677654/runs/ant/csf/seed_0')
REQUIRED_TRAIN_STEPS = 60_000_000
WALL_CLOCK_LIMIT_SECONDS = 12 * 60 * 60


def _parse_seed_list(raw: str):
    return tuple(int(item.strip()) for item in raw.split(',') if item.strip())


def resolve_seed_run(candidate_root: Path, seed: int):
    seed_name = f'seed_{seed}'
    candidates = [
        candidate_root / 'runs' / 'ant' / 'csf' / seed_name,
        candidate_root / 'ant' / 'csf' / seed_name,
        candidate_root / 'csf' / seed_name,
        candidate_root / seed_name,
    ]
    for path in candidates:
        if path.exists():
            return path
    return candidates[0]


def _mean_or_none(values):
    if not values:
        return None
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _min_or_none(values):
    if not values:
        return None
    return float(np.min(np.asarray(values, dtype=np.float64)))


def analyze_seed_matrix(
    candidate_root: Path,
    *,
    baseline_run: Path = DEFAULT_BASELINE_RUN,
    seeds=(0, 1, 2),
    metric: str = METRIC,
    require_goal_artifact_contract: bool = True,
):
    per_seed = {}
    successful = []

    for seed in seeds:
        run_dir = resolve_seed_run(candidate_root, seed)
        try:
            summary = analyze_candidate(
                run_dir,
                baseline_run,
                metric=metric,
                include_goal_artifact_contract=require_goal_artifact_contract,
            )
        except (FileNotFoundError, KeyError, ValueError) as exc:
            per_seed[str(seed)] = {
                'seed': seed,
                'run_dir': str(run_dir),
                'ok': False,
                'error': str(exc),
            }
            continue

        candidate_summary = summary['candidate_summary']
        artifact_contract = summary.get('goal_artifact_contract')
        seed_ok = True
        if artifact_contract is not None:
            seed_ok = artifact_contract['passes_artifact_contract']
        per_seed[str(seed)] = {
            'seed': seed,
            'run_dir': str(run_dir),
            'ok': seed_ok,
            'candidate_summary': candidate_summary,
            'goal_artifact_contract': artifact_contract,
        }
        successful.append(per_seed[str(seed)])

    baseline_final = None
    baseline_first95 = None
    for item in successful:
        baseline_final = analyze_candidate(Path(item['run_dir']), baseline_run, metric=metric)['baseline_final']
        baseline_first95 = analyze_candidate(Path(item['run_dir']), baseline_run, metric=metric)['baseline_first95_step']
        break

    if baseline_final is None:
        baseline_summary = analyze_candidate(baseline_run, baseline_run, metric=metric)
        baseline_final = baseline_summary['baseline_final']
        baseline_first95 = baseline_summary['baseline_first95_step']

    final_threshold = 0.95 * baseline_final
    improvement_threshold = 1.10 * baseline_final
    sample_efficiency_step_gate = int(np.floor(0.85 * baseline_first95))

    completed_seed_reports = [
        item for item in per_seed.values() if item.get('ok') and 'candidate_summary' in item
    ]
    final_coverages = [item['candidate_summary']['final_coverage'] for item in completed_seed_reports]
    final_steps = [item['candidate_summary']['final_step'] for item in completed_seed_reports]
    first95_steps = [item['candidate_summary']['first95_baseline_final_step'] for item in completed_seed_reports]
    train_total_times = [
        item['candidate_summary']['train_total_time']
        for item in completed_seed_reports
        if item['candidate_summary'].get('train_total_time') is not None
    ]

    all_required_seeds_ok = len(completed_seed_reports) == len(seeds)
    all_final_steps_60m = all(step == REQUIRED_TRAIN_STEPS for step in final_steps) and all_required_seeds_ok
    all_seed_final_gate = all(value >= final_threshold for value in final_coverages) and all_required_seeds_ok
    all_seed_sample_efficiency_gate = (
        all(step is not None and step <= sample_efficiency_step_gate for step in first95_steps) and all_required_seeds_ok
    )
    final_mean = _mean_or_none(final_coverages)
    final_min = _min_or_none(final_coverages)
    mean_first95 = _mean_or_none([step for step in first95_steps if step is not None])
    train_total_time_under_12h = (
        len(train_total_times) == len(seeds)
        and all(total_time <= WALL_CLOCK_LIMIT_SECONDS for total_time in train_total_times)
    )

    final_mean_gate = final_mean is not None and final_mean >= final_threshold and all_required_seeds_ok
    final_coverage_metric_gate = final_mean_gate and all_seed_final_gate and all_final_steps_60m
    final_improvement_metric_gate = final_coverage_metric_gate and final_mean >= improvement_threshold
    sample_efficiency_metric_gate = final_coverage_metric_gate and all_seed_sample_efficiency_gate

    return {
        'metric': metric,
        'candidate_root': str(candidate_root),
        'baseline_run': str(baseline_run),
        'baseline_final': baseline_final,
        'baseline_first95_step': baseline_first95,
        'required_seeds': list(seeds),
        'thresholds': {
            'final_95pct_baseline': final_threshold,
            'final_110pct_baseline': improvement_threshold,
            'sample_efficiency_first95_step': sample_efficiency_step_gate,
            'wall_clock_limit_seconds': WALL_CLOCK_LIMIT_SECONDS,
        },
        'per_seed': per_seed,
        'aggregate': {
            'all_required_seeds_ok': all_required_seeds_ok,
            'all_final_steps_60m': all_final_steps_60m,
            'all_seed_final_gate': all_seed_final_gate,
            'all_seed_sample_efficiency_gate': all_seed_sample_efficiency_gate,
            'final_mean': final_mean,
            'final_min': final_min,
            'final_mean_pct_baseline': None if final_mean is None else final_mean / baseline_final,
            'mean_first95_baseline_final_step': mean_first95,
            'train_total_time_under_12h': train_total_time_under_12h,
            'final_coverage_metric_gate': final_coverage_metric_gate,
            'final_improvement_metric_gate': final_improvement_metric_gate,
            'sample_efficiency_metric_gate': sample_efficiency_metric_gate,
            'passes_any_metric_gate': final_improvement_metric_gate or sample_efficiency_metric_gate,
        },
        'external_evidence_required': [
            'SLURM elapsed wall-clock from sacct for each seed.',
            'Wandb offline sync status and run/group links.',
            'Monitoring evidence showing no collapse, NaNs, failed evals, stale CSVs, or abnormal slowdown.',
        ],
    }


def _json_ready(value):
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def _build_parser():
    parser = argparse.ArgumentParser(description='Aggregate Ant CSF replay candidate gates across seeds.')
    parser.add_argument('--candidate_root', type=Path, required=True)
    parser.add_argument('--baseline_run', type=Path, default=DEFAULT_BASELINE_RUN)
    parser.add_argument('--seeds', default='0,1,2')
    parser.add_argument('--metric', default=METRIC)
    parser.add_argument('--skip_goal_artifact_contract', action='store_true')
    parser.add_argument('--require_metric_gate', action='store_true')
    parser.add_argument('--output_json', type=Path, default=None)
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    report = analyze_seed_matrix(
        args.candidate_root,
        baseline_run=args.baseline_run,
        seeds=_parse_seed_list(args.seeds),
        metric=args.metric,
        require_goal_artifact_contract=not args.skip_goal_artifact_contract,
    )
    payload = _json_ready(report)
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + '\n')
    print(text)
    if args.require_metric_gate and not payload['aggregate']['passes_any_metric_gate']:
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
