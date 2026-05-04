from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

METRIC = 'evaluation/pretraining.num_unique_states'
REQUIRED_TRAIN_STEPS = 60_000_000
REQUIRED_WANDB_ENTITY = 'joshua-lin'
REQUIRED_WANDB_PROJECT = 'misl-in-jax'


def _read_csv_rows(path: Path):
    with path.open() as f:
        return list(csv.DictReader(f))


def _read_eval_curve(eval_path: Path, metric: str = METRIC):
    rows = _read_csv_rows(eval_path)
    if not rows:
        raise ValueError(f'Empty eval CSV: {eval_path}')
    if metric not in rows[-1]:
        raise KeyError(f'Missing metric `{metric}` in {eval_path}')
    steps = np.asarray([int(float(row['step'])) for row in rows], dtype=np.int64)
    values = np.asarray([float(row[metric]) for row in rows], dtype=np.float64)
    return steps, values


def _first_reaching_step(steps, values, threshold: float):
    matching = np.flatnonzero(values >= threshold)
    if matching.size == 0:
        return None
    return int(steps[int(matching[0])])


def _read_train_tail(train_path: Path):
    if not train_path.exists():
        return {}
    rows = _read_csv_rows(train_path)
    if not rows:
        return {}
    tail = rows[-1]
    result = {}
    for key in ('time/total_time', 'time/epoch_time', 'charts/SPS'):
        value = tail.get(key)
        if value not in (None, ''):
            result[key] = float(value)
    return result


def summarize_run(run_dir: Path, baseline_final: float, baseline_first95_step: int, metric: str = METRIC):
    eval_path = run_dir / 'eval.csv'
    train_path = run_dir / 'train.csv'
    steps, values = _read_eval_curve(eval_path, metric=metric)

    threshold90 = 0.90 * baseline_final
    threshold95 = 0.95 * baseline_final
    final_step = int(steps[-1])
    final_coverage = float(values[-1])
    auc = float(np.trapezoid(values, steps)) if len(steps) > 1 else 0.0
    first90 = _first_reaching_step(steps, values, threshold90)
    first95 = _first_reaching_step(steps, values, threshold95)
    final_gate = final_coverage >= threshold95
    sample_efficiency_step_gate = int(np.floor(0.85 * baseline_first95_step))
    sample_efficiency_gate = first95 is not None and first95 <= sample_efficiency_step_gate and final_gate
    final_improvement_gate = final_coverage >= 1.10 * baseline_final

    train_tail = _read_train_tail(train_path)
    total_time = train_tail.get('time/total_time')
    throughput = final_step / total_time if total_time and total_time > 0 else None

    return {
        'run_dir': str(run_dir),
        'final_step': final_step,
        'final_coverage': final_coverage,
        'final_pct_baseline': final_coverage / baseline_final,
        'auc': auc,
        'first90_baseline_final_step': first90,
        'first95_baseline_final_step': first95,
        'final_gate': final_gate,
        'final_improvement_gate': final_improvement_gate,
        'sample_efficiency_gate': sample_efficiency_gate,
        'sample_efficiency_step_gate': sample_efficiency_step_gate,
        'train_total_time': total_time,
        'train_epoch_time': train_tail.get('time/epoch_time'),
        'train_sps': train_tail.get('charts/SPS'),
        'derived_steps_per_second': throughput,
    }


def _find_experiment_root(run_dir: Path):
    for path in (run_dir, *run_dir.parents):
        if (path / 'manifest.json').exists():
            return path
    return None


def _read_json_if_present(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


def _add_check(checks, name: str, ok: bool, *, observed=None, expected=None):
    check = {'name': name, 'ok': bool(ok)}
    if observed is not None:
        check['observed'] = observed
    if expected is not None:
        check['expected'] = expected
    checks.append(check)


def check_goal_artifact_contract(candidate_run: Path, candidate_summary: dict, required_train_steps: int = REQUIRED_TRAIN_STEPS):
    """Check artifact evidence that can be verified from CSVs and manifests.

    SLURM account/QOS, GPU constraint, and wall-clock elapsed still require
    separate scheduler evidence from sacct/squeue and are reported as warnings.
    """

    checks = []
    run_dir = candidate_run
    seed_name = run_dir.name
    agent_name = run_dir.parent.name if len(run_dir.parents) >= 1 else None
    env_name = run_dir.parent.parent.name if len(run_dir.parents) >= 2 else None
    runs_name = run_dir.parent.parent.parent.name if len(run_dir.parents) >= 3 else None

    _add_check(checks, 'path_uses_seed_directory', seed_name.startswith('seed_'), observed=seed_name, expected='seed_<n>')
    _add_check(checks, 'path_agent_is_csf', agent_name == 'csf', observed=agent_name, expected='csf')
    _add_check(checks, 'path_env_is_ant', env_name == 'ant', observed=env_name, expected='ant')
    _add_check(checks, 'path_under_runs_directory', runs_name == 'runs', observed=runs_name, expected='runs')
    _add_check(
        checks,
        'final_eval_step_is_60m',
        candidate_summary['final_step'] == required_train_steps,
        observed=candidate_summary['final_step'],
        expected=required_train_steps,
    )

    experiment_root = _find_experiment_root(run_dir)
    manifest = _read_json_if_present(experiment_root / 'manifest.json') if experiment_root is not None else None
    _add_check(checks, 'manifest_present', manifest is not None, observed=str(experiment_root) if experiment_root else None)

    if manifest is not None:
        seed = int(seed_name.removeprefix('seed_')) if seed_name.removeprefix('seed_').isdigit() else None
        wandb = manifest.get('wandb') or {}
        _add_check(checks, 'manifest_agents_ant_only_csf', manifest.get('agents') == ['csf'], observed=manifest.get('agents'), expected=['csf'])
        _add_check(checks, 'manifest_envs_ant_only', manifest.get('envs') == ['ant'], observed=manifest.get('envs'), expected=['ant'])
        _add_check(checks, 'manifest_includes_seed', seed in set(manifest.get('seeds') or []), observed=manifest.get('seeds'), expected=seed)
        _add_check(
            checks,
            'manifest_train_steps_is_60m',
            manifest.get('train_steps') == required_train_steps,
            observed=manifest.get('train_steps'),
            expected=required_train_steps,
        )
        _add_check(checks, 'manifest_wandb_enabled', wandb.get('enabled') is True, observed=wandb.get('enabled'), expected=True)
        _add_check(
            checks,
            'manifest_wandb_entity',
            wandb.get('entity') == REQUIRED_WANDB_ENTITY,
            observed=wandb.get('entity'),
            expected=REQUIRED_WANDB_ENTITY,
        )
        _add_check(
            checks,
            'manifest_wandb_project',
            wandb.get('project') == REQUIRED_WANDB_PROJECT,
            observed=wandb.get('project'),
            expected=REQUIRED_WANDB_PROJECT,
        )
        _add_check(checks, 'manifest_wandb_mode_offline', wandb.get('mode') == 'offline', observed=wandb.get('mode'), expected='offline')

    return {
        'passes_artifact_contract': all(check['ok'] for check in checks),
        'checks': checks,
        'warnings': [
            'SLURM account, partition, QOS, GPU constraint, elapsed wall-clock, and wandb sync links require separate scheduler/wandb evidence.',
        ],
    }


def analyze_candidate(candidate_run: Path, baseline_run: Path, metric: str = METRIC, include_goal_artifact_contract: bool = False):
    baseline_steps, baseline_values = _read_eval_curve(baseline_run / 'eval.csv', metric=metric)
    baseline_final = float(baseline_values[-1])
    baseline_first95 = _first_reaching_step(baseline_steps, baseline_values, 0.95 * baseline_final)
    if baseline_first95 is None:
        raise ValueError('Baseline never reaches 95% of its final coverage.')

    baseline_summary = summarize_run(
        baseline_run,
        baseline_final=baseline_final,
        baseline_first95_step=baseline_first95,
        metric=metric,
    )
    candidate_summary = summarize_run(
        candidate_run,
        baseline_final=baseline_final,
        baseline_first95_step=baseline_first95,
        metric=metric,
    )
    result = {
        'metric': metric,
        'baseline_final': baseline_final,
        'baseline_first95_step': baseline_first95,
        'baseline_summary': baseline_summary,
        'candidate_summary': candidate_summary,
    }
    if include_goal_artifact_contract:
        result['goal_artifact_contract'] = check_goal_artifact_contract(candidate_run, candidate_summary)
    return result


def _json_ready(value):
    if isinstance(value, dict):
        return {key: _json_ready(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_ready(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def _build_parser():
    parser = argparse.ArgumentParser(description='Analyze CSF Ant replay candidate gates.')
    parser.add_argument(
        '--baseline_run',
        type=Path,
        default=Path('results/experiments/ant_halfcheetah_60m_6677654/runs/ant/csf/seed_0'),
        help='Path to baseline runs/ant/csf/seed_<seed> directory.',
    )
    parser.add_argument(
        '--candidate_run',
        type=Path,
        required=True,
        help='Path to candidate runs/ant/csf/seed_<seed> directory.',
    )
    parser.add_argument('--metric', default=METRIC)
    parser.add_argument('--output_json', type=Path, default=None)
    parser.add_argument(
        '--require_goal_artifact_contract',
        action='store_true',
        help='Also verify manifest/path/60M/wandb artifact evidence and exit nonzero if it fails.',
    )
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    summary = analyze_candidate(
        args.candidate_run,
        args.baseline_run,
        metric=args.metric,
        include_goal_artifact_contract=args.require_goal_artifact_contract,
    )
    payload = _json_ready(summary)
    text = json.dumps(payload, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + '\n')
    print(text)
    if args.require_goal_artifact_contract and not payload['goal_artifact_contract']['passes_artifact_contract']:
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
