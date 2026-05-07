import csv
from collections import defaultdict
import math
from pathlib import Path

import numpy as np

from benchmark.registry import ENV_SPECS

T_CRITICAL_95 = {
    1: 12.706,
    2: 4.303,
    3: 3.182,
    4: 2.776,
    5: 2.571,
    6: 2.447,
    7: 2.365,
    8: 2.306,
    9: 2.262,
    10: 2.228,
    11: 2.201,
    12: 2.179,
    13: 2.160,
    14: 2.145,
    15: 2.131,
    16: 2.120,
    17: 2.110,
    18: 2.101,
    19: 2.093,
    20: 2.086,
    21: 2.080,
    22: 2.074,
    23: 2.069,
    24: 2.064,
    25: 2.060,
    26: 2.056,
    27: 2.052,
    28: 2.048,
    29: 2.045,
    30: 2.042,
}


def _read_csv_rows(path: Path):
    with path.open() as f:
        return list(csv.DictReader(f))


def _parse_float(value):
    if value is None or value == '':
        return None
    return float(value)


def _ci95(values):
    values = np.asarray(values, dtype=float)
    count = int(values.size)
    mean = float(np.mean(values))
    std = float(np.std(values))
    if count <= 1:
        return {
            'mean': mean,
            'std': std,
            'sem': 0.0,
            'ci95': 0.0,
            'ci95_low': mean,
            'ci95_high': mean,
        }

    sem = float(np.std(values, ddof=1) / math.sqrt(count))
    t_critical = T_CRITICAL_95.get(count - 1, 1.96)
    ci95 = float(t_critical * sem)
    return {
        'mean': mean,
        'std': std,
        'sem': sem,
        'ci95': ci95,
        'ci95_low': mean - ci95,
        'ci95_high': mean + ci95,
    }


def aggregate_benchmark(benchmark_dir: str, env_ids, agent_ids, seeds):
    benchmark_path = Path(benchmark_dir)
    aggregate_dir = benchmark_path / 'aggregate'
    aggregate_dir.mkdir(parents=True, exist_ok=True)

    curve_values = defaultdict(list)
    final_values = defaultdict(list)
    seed_curve_rows = []
    final_seed_rows = []
    auc_inputs = defaultdict(list)

    for env_id in env_ids:
        env_spec = ENV_SPECS[env_id]
        metric_keys = (env_spec.primary_metric, *env_spec.secondary_metrics)
        for agent_id in agent_ids:
            for seed in seeds:
                eval_path = benchmark_path / 'runs' / env_id / agent_id / f'seed_{seed}' / 'eval.csv'
                if not eval_path.exists():
                    continue
                rows = _read_csv_rows(eval_path)
                if not rows:
                    continue

                for row in rows:
                    step = int(float(row['step']))
                    for metric_key in metric_keys:
                        metric_value = _parse_float(row.get(metric_key))
                        if metric_value is None:
                            continue
                        curve_values[(env_id, agent_id, metric_key, step)].append(metric_value)
                        seed_curve_rows.append(
                            {
                                'env': env_id,
                                'agent': agent_id,
                                'seed': seed,
                                'metric': metric_key,
                                'step': step,
                                'value': metric_value,
                            }
                        )
                        auc_inputs[(env_id, agent_id, seed, metric_key)].append((step, metric_value))

                last_row = rows[-1]
                last_step = int(float(last_row['step']))
                for metric_key in metric_keys:
                    metric_value = _parse_float(last_row.get(metric_key))
                    if metric_value is None:
                        continue
                    final_values[(env_id, agent_id, metric_key, last_step)].append(metric_value)
                    final_seed_rows.append(
                        {
                            'env': env_id,
                            'agent': agent_id,
                            'seed': seed,
                            'metric': metric_key,
                            'step': last_step,
                            'value': metric_value,
                        }
                    )

    curve_rows = []
    for (env_id, agent_id, metric_key, step), values in sorted(curve_values.items()):
        stats = _ci95(values)
        curve_rows.append(
            {
                'env': env_id,
                'agent': agent_id,
                'metric': metric_key,
                'step': step,
                **stats,
                'num_seeds': len(values),
            }
        )

    final_rows = []
    for (env_id, agent_id, metric_key, step), values in sorted(final_values.items()):
        stats = _ci95(values)
        final_rows.append(
            {
                'env': env_id,
                'agent': agent_id,
                'metric': metric_key,
                'step': step,
                **stats,
                'num_seeds': len(values),
            }
        )

    auc_seed_rows = []
    auc_values = defaultdict(list)
    for (env_id, agent_id, seed, metric_key), step_values in sorted(auc_inputs.items()):
        step_values = sorted(step_values)
        steps = np.asarray([item[0] for item in step_values], dtype=float)
        values = np.asarray([item[1] for item in step_values], dtype=float)
        if len(step_values) == 1:
            auc = 0.0
            normalized_auc = float(values[0])
        else:
            auc = float(np.trapezoid(values, steps))
            step_span = max(float(steps[-1] - steps[0]), 1.0)
            normalized_auc = auc / step_span
        auc_seed_rows.append(
            {
                'env': env_id,
                'agent': agent_id,
                'seed': seed,
                'metric': metric_key,
                'auc': auc,
                'normalized_auc': normalized_auc,
                'num_points': len(step_values),
            }
        )
        auc_values[(env_id, agent_id, metric_key)].append(normalized_auc)

    auc_rows = []
    for (env_id, agent_id, metric_key), values in sorted(auc_values.items()):
        stats = _ci95(values)
        auc_rows.append(
            {
                'env': env_id,
                'agent': agent_id,
                'metric': metric_key,
                **stats,
                'num_seeds': len(values),
            }
        )

    _write_csv(
        aggregate_dir / 'coverage_curves.csv',
        curve_rows,
        ['env', 'agent', 'metric', 'step', 'mean', 'std', 'sem', 'ci95', 'ci95_low', 'ci95_high', 'num_seeds'],
    )
    _write_csv(
        aggregate_dir / 'final_metrics.csv',
        final_rows,
        ['env', 'agent', 'metric', 'step', 'mean', 'std', 'sem', 'ci95', 'ci95_low', 'ci95_high', 'num_seeds'],
    )
    _write_csv(
        aggregate_dir / 'eval_metrics_by_seed.csv',
        seed_curve_rows,
        ['env', 'agent', 'seed', 'metric', 'step', 'value'],
    )
    _write_csv(
        aggregate_dir / 'final_metrics_by_seed.csv',
        final_seed_rows,
        ['env', 'agent', 'seed', 'metric', 'step', 'value'],
    )
    _write_csv(
        aggregate_dir / 'auc_metrics.csv',
        auc_rows,
        ['env', 'agent', 'metric', 'mean', 'std', 'sem', 'ci95', 'ci95_low', 'ci95_high', 'num_seeds'],
    )
    _write_csv(
        aggregate_dir / 'auc_metrics_by_seed.csv',
        auc_seed_rows,
        ['env', 'agent', 'seed', 'metric', 'auc', 'normalized_auc', 'num_points'],
    )
    return curve_rows, final_rows


def _write_csv(path: Path, rows, fieldnames):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
