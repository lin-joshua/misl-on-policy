from __future__ import annotations

import csv
from pathlib import Path


def _read_csv(path: Path):
    if not path.exists():
        return []
    with path.open() as f:
        return list(csv.DictReader(f))


def _log_table(wandb, run, name: str, rows):
    if not rows:
        return None
    columns = list(rows[0])
    table = wandb.Table(columns=columns)
    for row in rows:
        table.add_data(*[_coerce_table_value(column, row.get(column, '')) for column in columns])
    run.log({name: table})
    return table


def _coerce_table_value(column: str, value):
    if column in {'env', 'agent', 'metric'} or value == '':
        return value
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return value
    return int(numeric_value) if numeric_value.is_integer() else numeric_value


def log_benchmark_summary_to_wandb(benchmark_dir: str | Path, manifest: dict):
    wandb_config = manifest.get('wandb', {})
    if not wandb_config.get('enabled'):
        return None

    import wandb

    benchmark_path = Path(benchmark_dir)
    aggregate_dir = benchmark_path / 'aggregate'
    plot_dir = benchmark_path / 'plots'
    summary_dir = benchmark_path / 'wandb_summary'
    summary_dir.mkdir(parents=True, exist_ok=True)

    group = wandb_config.get('group') or benchmark_path.name
    tags = list(wandb_config.get('tags', ()))
    if 'summary' not in tags:
        tags.append('summary')

    run = wandb.init(
        project=wandb_config.get('project'),
        entity=wandb_config.get('entity'),
        group=group,
        name=f'{benchmark_path.name}-summary',
        job_type='benchmark-summary',
        tags=tags,
        mode=wandb_config.get('mode', 'online'),
        dir=str(summary_dir),
        config=manifest,
        settings=wandb.Settings(start_method='thread'),
    )
    try:
        artifact = wandb.Artifact(f'{benchmark_path.name}-benchmark-results', type='benchmark-results')
        for path in sorted(aggregate_dir.glob('*.csv')):
            artifact.add_file(str(path), name=f'aggregate/{path.name}')
        for path in sorted(plot_dir.glob('*.png')):
            artifact.add_file(str(path), name=f'plots/{path.name}')
        run.log_artifact(artifact)

        for path in sorted(plot_dir.glob('*.png')):
            run.log({f'plots/{path.stem}': wandb.Image(str(path))})

        coverage_rows = _read_csv(aggregate_dir / 'coverage_curves.csv')
        final_rows = _read_csv(aggregate_dir / 'final_metrics.csv')
        final_seed_rows = _read_csv(aggregate_dir / 'final_metrics_by_seed.csv')
        auc_rows = _read_csv(aggregate_dir / 'auc_metrics.csv')
        auc_seed_rows = _read_csv(aggregate_dir / 'auc_metrics_by_seed.csv')

        _log_table(wandb, run, 'tables/coverage_curves_with_ci', coverage_rows)
        _log_table(wandb, run, 'tables/final_metrics_with_ci', final_rows)
        _log_table(wandb, run, 'tables/final_metrics_by_seed', final_seed_rows)
        _log_table(wandb, run, 'tables/auc_metrics_with_ci', auc_rows)
        _log_table(wandb, run, 'tables/auc_metrics_by_seed', auc_seed_rows)

        for env_id in manifest.get('envs', ()):
            env_rows = [row for row in coverage_rows if row['env'] == env_id]
            if not env_rows:
                continue
            metric = env_rows[0]['metric']
            primary_rows = [row for row in env_rows if row['metric'] == metric]
            table = _log_table(wandb, run, f'tables/{env_id}_primary_curve', primary_rows)
            if table is not None:
                run.log(
                    {
                        f'charts/{env_id}_primary_curve': wandb.plot.line(
                            table,
                            x='step',
                            y='mean',
                            stroke='agent',
                            title=f'{env_id} primary metric mean',
                        )
                    }
                )

        return run
    finally:
        run.finish()
