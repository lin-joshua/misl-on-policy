from collections import defaultdict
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
                stds = np.array([row['std'] for row in rows], dtype=float)
                label = AGENT_SPECS[agent_id].label
                color = agent_colors[agent_id]
                axis.plot(steps, means, label=label, color=color, linewidth=2)
                axis.fill_between(steps, means - stds, means + stds, color=color, alpha=0.18)
            axis.set_title(f'{env_spec.label}: {metric_label}')
            axis.set_xlabel('Env steps')
            axis.set_ylabel(metric_label)
            axis.grid(alpha=0.25)
        axes[0].legend(frameon=False)
        fig.tight_layout()
        fig.savefig(plot_dir / f'{env_id}__coverage.png', dpi=200)
        plt.close(fig)

    _plot_benchmark_grid(plot_dir / 'benchmark_grid.png', env_ids, agent_ids, grouped, agent_colors)
    _plot_state_coverage_grid(plot_dir / 'state_coverage_vs_env_steps.png', env_ids, agent_ids, grouped, agent_colors)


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
            stds = np.array([row['std'] for row in rows], dtype=float)
            label = AGENT_SPECS[agent_id].label
            color = agent_colors[agent_id]
            axis.plot(steps, means, label=label, color=color, linewidth=2)
            axis.fill_between(steps, means - stds, means + stds, color=color, alpha=0.18)
        axis.set_title(env_spec.label)
        axis.set_xlabel('Env steps')
        axis.set_ylabel(env_spec.primary_label)
        axis.grid(alpha=0.25)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='upper center', ncol=max(1, len(agent_ids)), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _plot_state_coverage_grid(path: Path, env_ids, agent_ids, grouped, agent_colors):
    coverage_env_ids = [
        env_id
        for env_id in env_ids
        if ENV_SPECS[env_id].primary_metric == STATE_COVERAGE_METRIC
        or any(grouped.get((env_id, STATE_COVERAGE_METRIC, agent_id)) for agent_id in agent_ids)
    ]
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
            stds = np.array([row['std'] for row in rows], dtype=float)
            label = AGENT_SPECS[agent_id].label
            color = agent_colors[agent_id]
            axis.plot(steps, means, label=label, color=color, linewidth=2)
            axis.fill_between(steps, means - stds, means + stds, color=color, alpha=0.18)
        axis.set_title(env_spec.label)
        axis.set_xlabel('Env steps')
        axis.set_ylabel('State coverage')
        axis.grid(alpha=0.25)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='upper center', ncol=max(1, len(agent_ids)), frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)
