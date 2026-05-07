from collections import defaultdict
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from benchmark.registry import AGENT_SPECS, ENV_SPECS

STATE_COVERAGE_METRIC = 'evaluation/pretraining.num_unique_states'


def generate_benchmark_plots(benchmark_dir: str, env_ids, agent_ids, curve_rows):
    plot_dir = Path(benchmark_dir) / 'plots'
    plot_dir.mkdir(parents=True, exist_ok=True)

    grouped = defaultdict(list)
    for row in curve_rows:
        grouped[(row['env'], row['metric'], row['agent'])].append(row)

    colors = plt.get_cmap('tab10')
    agent_colors = {agent_id: colors(idx % 10) for idx, agent_id in enumerate(agent_ids)}

    for env_id in env_ids:
        env_spec = ENV_SPECS[env_id]
        metric_specs = [(env_spec.primary_metric, env_spec.primary_label)]
        metric_specs.extend(zip(env_spec.secondary_metrics, env_spec.secondary_labels))

        fig, axes = plt.subplots(len(metric_specs), 1, figsize=(7, 4 * len(metric_specs)), squeeze=False)
        axes = axes[:, 0]

        for axis, (metric_key, metric_label) in zip(axes, metric_specs):
            for agent_id in agent_ids:
                rows = sorted(grouped.get((env_id, metric_key, agent_id), []), key=lambda row: row['step'])
                if not rows:
                    continue
                steps = np.array([row['step'] for row in rows], dtype=float)
                means = np.array([row['mean'] for row in rows], dtype=float)
                lows, highs = _interval_bounds(rows, means)
                label = AGENT_SPECS[agent_id].label
                color = agent_colors[agent_id]
                axis.plot(steps, means, label=label, color=color, linewidth=2)
                axis.fill_between(steps, lows, highs, color=color, alpha=0.18)
            axis.set_title(f'{env_spec.label}: {metric_label} with 95% CI')
            axis.set_xlabel('Env steps')
            axis.set_ylabel(metric_label)
            axis.grid(alpha=0.25)
        axes[0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(plot_dir / f'{env_id}__coverage.png', dpi=200)
        plt.close(fig)

    _plot_benchmark_grid(plot_dir / 'benchmark_grid.png', env_ids, agent_ids, grouped, agent_colors)
    _plot_state_coverage_grid(plot_dir / 'state_coverage_vs_env_steps.png', env_ids, agent_ids, grouped, agent_colors)
    _plot_relative_coverage(Path(benchmark_dir), plot_dir / 'coverage_ratio_vs_env_steps.png', env_ids)
    _plot_final_seed_scatter(Path(benchmark_dir), plot_dir / 'final_metric_seed_scatter.png', env_ids, agent_ids)
    _plot_auc_bars(Path(benchmark_dir), plot_dir / 'auc_sample_efficiency.png', env_ids, agent_ids, agent_colors)
    _plot_training_diagnostics(Path(benchmark_dir), plot_dir, env_ids, agent_ids, agent_colors)


def _read_csv(path: Path):
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def _to_float(value, default=np.nan):
    if value is None or value == '':
        return default
    return float(value)


def _interval_bounds(rows, means):
    if rows and 'ci95_low' in rows[0] and rows[0].get('ci95_low') != '':
        lows = np.array([_to_float(row.get('ci95_low')) for row in rows], dtype=float)
        highs = np.array([_to_float(row.get('ci95_high')) for row in rows], dtype=float)
        return lows, highs
    stds = np.array([_to_float(row.get('std'), 0.0) for row in rows], dtype=float)
    return means - stds, means + stds


def _ci95_width(values):
    values = np.asarray(values, dtype=float)
    if len(values) <= 1:
        return 0.0
    t_critical = {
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
    }.get(len(values) - 1, 1.96)
    return float(t_critical * np.std(values, ddof=1) / math.sqrt(len(values)))


def _plot_benchmark_grid(path: Path, env_ids, agent_ids, grouped, agent_colors):
    cols = min(3, max(1, len(env_ids)))
    rows = math.ceil(len(env_ids) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows), squeeze=False)

    for axis in axes.flat:
        axis.axis('off')

    for axis, env_id in zip(axes.flat, env_ids):
        axis.axis('on')
        env_spec = ENV_SPECS[env_id]
        for agent_id in agent_ids:
            rows = sorted(grouped.get((env_id, env_spec.primary_metric, agent_id), []), key=lambda row: row['step'])
            if not rows:
                continue
            steps = np.array([row['step'] for row in rows], dtype=float)
            means = np.array([row['mean'] for row in rows], dtype=float)
            lows, highs = _interval_bounds(rows, means)
            label = AGENT_SPECS[agent_id].label
            color = agent_colors[agent_id]
            axis.plot(steps, means, label=label, color=color, linewidth=2)
            axis.fill_between(steps, lows, highs, color=color, alpha=0.18)
        axis.set_title(env_spec.label)
        axis.set_xlabel('Env steps')
        axis.set_ylabel(env_spec.primary_label)
        axis.grid(alpha=0.25)

    handles, labels = _collect_legend_handles(axes)
    if handles:
        fig.legend(handles, labels, loc='upper center', ncol=max(1, len(agent_ids)), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_state_coverage_grid(path: Path, env_ids, agent_ids, grouped, agent_colors):
    coverage_env_ids = [env_id for env_id in env_ids if ENV_SPECS[env_id].primary_metric == STATE_COVERAGE_METRIC]
    if not coverage_env_ids:
        return

    cols = min(3, max(1, len(coverage_env_ids)))
    rows = math.ceil(len(coverage_env_ids) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 4 * rows), squeeze=False)

    for axis in axes.flat:
        axis.axis('off')

    for axis, env_id in zip(axes.flat, coverage_env_ids):
        axis.axis('on')
        env_spec = ENV_SPECS[env_id]
        for agent_id in agent_ids:
            rows = sorted(grouped.get((env_id, STATE_COVERAGE_METRIC, agent_id), []), key=lambda row: row['step'])
            if not rows:
                continue
            steps = np.array([row['step'] for row in rows], dtype=float)
            means = np.array([row['mean'] for row in rows], dtype=float)
            lows, highs = _interval_bounds(rows, means)
            label = AGENT_SPECS[agent_id].label
            color = agent_colors[agent_id]
            axis.plot(steps, means, label=label, color=color, linewidth=2)
            axis.fill_between(steps, lows, highs, color=color, alpha=0.18)
        axis.set_title(env_spec.label)
        axis.set_xlabel('Env steps')
        axis.set_ylabel('State coverage')
        axis.grid(alpha=0.25)

    handles, labels = _collect_legend_handles(axes)
    if handles:
        fig.legend(handles, labels, loc='upper center', ncol=max(1, len(agent_ids)), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_relative_coverage(benchmark_path: Path, path: Path, env_ids):
    rows = _read_csv(benchmark_path / 'aggregate' / 'coverage_curves.csv')
    if not rows:
        return

    cols = min(3, max(1, len(env_ids)))
    fig_rows = math.ceil(len(env_ids) / cols)
    fig, axes = plt.subplots(fig_rows, cols, figsize=(6 * cols, 3.6 * fig_rows), squeeze=False)
    for axis in axes.flat:
        axis.axis('off')

    any_plotted = False
    for axis, env_id in zip(axes.flat, env_ids):
        env_spec = ENV_SPECS[env_id]
        if env_spec.primary_metric != STATE_COVERAGE_METRIC:
            continue
        csf_rows = {
            int(float(row['step'])): _to_float(row['mean'])
            for row in rows
            if row['env'] == env_id and row['agent'] == 'csf' and row['metric'] == env_spec.primary_metric
        }
        ppo_rows = {
            int(float(row['step'])): _to_float(row['mean'])
            for row in rows
            if row['env'] == env_id and row['agent'] == 'csf_ppo' and row['metric'] == env_spec.primary_metric
        }
        common_steps = sorted(set(csf_rows) & set(ppo_rows))
        if not common_steps:
            continue
        ratios = [ppo_rows[step] / csf_rows[step] if csf_rows[step] else np.nan for step in common_steps]
        axis.axis('on')
        axis.plot(common_steps, ratios, color='black', linewidth=2)
        axis.axhline(1.0, color='0.55', linestyle='--', linewidth=1)
        axis.set_title(f'{env_spec.label}: CSF-PPO / CSF')
        axis.set_xlabel('Env steps')
        axis.set_ylabel('Coverage ratio')
        axis.grid(alpha=0.25)
        any_plotted = True

    if any_plotted:
        fig.tight_layout()
        fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_final_seed_scatter(benchmark_path: Path, path: Path, env_ids, agent_ids):
    rows = _read_csv(benchmark_path / 'aggregate' / 'final_metrics_by_seed.csv')
    if not rows:
        return

    cols = min(3, max(1, len(env_ids)))
    fig_rows = math.ceil(len(env_ids) / cols)
    fig, axes = plt.subplots(fig_rows, cols, figsize=(5.6 * cols, 3.8 * fig_rows), squeeze=False)
    for axis in axes.flat:
        axis.axis('off')

    any_plotted = False
    for axis, env_id in zip(axes.flat, env_ids):
        env_spec = ENV_SPECS[env_id]
        metric = env_spec.primary_metric
        axis.axis('on')
        for agent_index, agent_id in enumerate(agent_ids):
            values = [
                _to_float(row['value'])
                for row in rows
                if row['env'] == env_id and row['agent'] == agent_id and row['metric'] == metric
            ]
            if not values:
                continue
            jitter = np.linspace(-0.08, 0.08, len(values)) if len(values) > 1 else np.array([0.0])
            axis.scatter(np.full(len(values), agent_index) + jitter, values, s=38, alpha=0.75)
            axis.plot([agent_index - 0.18, agent_index + 0.18], [np.mean(values), np.mean(values)], color='black')
            any_plotted = True
        axis.set_title(f'{env_spec.label}: final {env_spec.primary_label}')
        axis.set_ylabel(env_spec.primary_label)
        axis.set_xticks(range(len(agent_ids)))
        axis.set_xticklabels([AGENT_SPECS[agent_id].label for agent_id in agent_ids], rotation=20, ha='right')
        axis.grid(axis='y', alpha=0.25)

    if any_plotted:
        fig.tight_layout()
        fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_auc_bars(benchmark_path: Path, path: Path, env_ids, agent_ids, agent_colors):
    rows = _read_csv(benchmark_path / 'aggregate' / 'auc_metrics.csv')
    if not rows:
        return

    cols = min(3, max(1, len(env_ids)))
    fig_rows = math.ceil(len(env_ids) / cols)
    fig, axes = plt.subplots(fig_rows, cols, figsize=(5.6 * cols, 3.8 * fig_rows), squeeze=False)
    for axis in axes.flat:
        axis.axis('off')

    any_plotted = False
    for axis, env_id in zip(axes.flat, env_ids):
        env_spec = ENV_SPECS[env_id]
        metric = env_spec.primary_metric
        env_rows = {
            row['agent']: row
            for row in rows
            if row['env'] == env_id and row['metric'] == metric
        }
        if not env_rows:
            continue
        axis.axis('on')
        xs = np.arange(len(agent_ids))
        values = np.array([_to_float(env_rows.get(agent_id, {}).get('mean')) for agent_id in agent_ids])
        errors = np.array([_to_float(env_rows.get(agent_id, {}).get('ci95'), 0.0) for agent_id in agent_ids])
        colors = [agent_colors[agent_id] for agent_id in agent_ids]
        axis.bar(xs, values, yerr=errors, color=colors, alpha=0.75, capsize=4)
        axis.set_title(f'{env_spec.label}: coverage AUC')
        axis.set_ylabel(f'Mean {env_spec.primary_label}')
        axis.set_xticks(xs)
        axis.set_xticklabels([AGENT_SPECS[agent_id].label for agent_id in agent_ids], rotation=20, ha='right')
        axis.grid(axis='y', alpha=0.25)
        any_plotted = True

    if any_plotted:
        fig.tight_layout()
        fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_training_diagnostics(benchmark_path: Path, plot_dir: Path, env_ids, agent_ids, agent_colors):
    diagnostic_metrics = [
        ('training/entropy', 'Entropy'),
        ('training/std', 'Action std'),
        ('training/approx_kl', 'Approx KL'),
        ('training/clipfrac', 'Clip fraction'),
        ('training/value_loss', 'Value loss'),
        ('training/explained_variance', 'Explained variance'),
        ('training/intrinsic_reward_mean', 'Intrinsic reward'),
        ('training/repr_alignment/retrieval_top1', 'Retrieval top-1'),
        ('training/repr_alignment/margin_mean', 'Skill margin'),
        ('training/repr_delta/effective_rank', 'Representation rank'),
        ('training/sf/critic_loss', 'SF critic loss'),
    ]

    for env_id in env_ids:
        for agent_id in agent_ids:
            grouped = defaultdict(list)
            run_root = benchmark_path / 'runs' / env_id / agent_id
            for train_path in sorted(run_root.glob('seed_*/train.csv')):
                for row in _read_csv(train_path):
                    step = int(float(row['step']))
                    for metric, _ in diagnostic_metrics:
                        value = _to_float(row.get(metric))
                        if np.isfinite(value):
                            grouped[(metric, step)].append(value)

            available_metrics = [metric for metric in diagnostic_metrics if any(key[0] == metric[0] for key in grouped)]
            if not available_metrics:
                continue

            cols = 3
            rows = math.ceil(len(available_metrics) / cols)
            fig, axes = plt.subplots(rows, cols, figsize=(5.4 * cols, 3.2 * rows), squeeze=False)
            for axis in axes.flat:
                axis.axis('off')

            color = agent_colors[agent_id]
            for axis, (metric, label) in zip(axes.flat, available_metrics):
                step_values = sorted((step, values) for (group_metric, step), values in grouped.items() if group_metric == metric)
                if not step_values:
                    continue
                steps = np.asarray([item[0] for item in step_values], dtype=float)
                means = np.asarray([np.mean(item[1]) for item in step_values], dtype=float)
                ci = np.asarray([_ci95_width(item[1]) for item in step_values])
                axis.axis('on')
                axis.plot(steps, means, color=color, linewidth=2)
                axis.fill_between(steps, means - ci, means + ci, color=color, alpha=0.18)
                axis.set_title(label)
                axis.set_xlabel('Env steps')
                axis.grid(alpha=0.25)

            fig.suptitle(f'{ENV_SPECS[env_id].label}: {AGENT_SPECS[agent_id].label} diagnostics', y=0.995)
            fig.tight_layout()
            fig.savefig(plot_dir / f'{env_id}__{agent_id}__diagnostics.png', dpi=200)
            plt.close(fig)


def _collect_legend_handles(axes):
    for axis in axes.flat:
        handles, labels = axis.get_legend_handles_labels()
        if handles:
            return handles, labels
    return [], []
