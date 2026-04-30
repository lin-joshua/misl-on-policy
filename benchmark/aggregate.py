import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

from benchmark.registry import ENV_SPECS

STATE_COVERAGE_METRIC = 'evaluation/pretraining.num_unique_states'


def _read_csv_rows(path: Path):
    with path.open() as f:
        return list(csv.DictReader(f))


def _parse_float(value):
    if value is None or value == '':
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _parse_step(row):
    value = _parse_float(row.get('step'))
    if value is None:
        return None
    return int(value)


def _metric_keys_for_env(env_spec):
    metric_keys = [env_spec.primary_metric, *env_spec.secondary_metrics, STATE_COVERAGE_METRIC]
    return tuple(dict.fromkeys(metric_keys))


def aggregate_benchmark(benchmark_dir: str, env_ids, agent_ids, seeds):
    benchmark_path = Path(benchmark_dir)
    aggregate_dir = benchmark_path / 'aggregate'
    aggregate_dir.mkdir(parents=True, exist_ok=True)

    curve_values = defaultdict(list)
    final_values = defaultdict(list)

    for env_id in env_ids:
        env_spec = ENV_SPECS[env_id]
        metric_keys = _metric_keys_for_env(env_spec)
        for agent_id in agent_ids:
            for seed in seeds:
                eval_path = benchmark_path / 'runs' / env_id / agent_id / f'seed_{seed}' / 'eval.csv'
                if not eval_path.exists():
                    continue
                rows = _read_csv_rows(eval_path)
                if not rows:
                    continue

                last_valid_by_metric = {}
                for row in rows:
                    step = _parse_step(row)
                    if step is None:
                        continue
                    for metric_key in metric_keys:
                        metric_value = _parse_float(row.get(metric_key))
                        if metric_value is None:
                            continue
                        curve_values[(env_id, agent_id, metric_key, step)].append(metric_value)
                        last_valid_by_metric[metric_key] = (step, metric_value)

                for metric_key, (step, metric_value) in last_valid_by_metric.items():
                    final_values[(env_id, agent_id, metric_key, step)].append(metric_value)

    curve_rows = []
    for (env_id, agent_id, metric_key, step), values in sorted(curve_values.items()):
        curve_rows.append(
            {
                'env': env_id,
                'agent': agent_id,
                'metric': metric_key,
                'step': step,
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'num_seeds': len(values),
            }
        )

    final_rows = []
    for (env_id, agent_id, metric_key, step), values in sorted(final_values.items()):
        final_rows.append(
            {
                'env': env_id,
                'agent': agent_id,
                'metric': metric_key,
                'step': step,
                'mean': float(np.mean(values)),
                'std': float(np.std(values)),
                'num_seeds': len(values),
            }
        )

    _write_csv(
        aggregate_dir / 'coverage_curves.csv',
        curve_rows,
        ['env', 'agent', 'metric', 'step', 'mean', 'std', 'num_seeds'],
    )
    _write_csv(
        aggregate_dir / 'final_metrics.csv',
        final_rows,
        ['env', 'agent', 'metric', 'step', 'mean', 'std', 'num_seeds'],
    )
    return curve_rows, final_rows


def _write_csv(path: Path, rows, fieldnames):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
