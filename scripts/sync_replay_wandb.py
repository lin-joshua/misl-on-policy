from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess


def discover_offline_runs(root: Path):
    return sorted(path for path in root.rglob('offline-run-*') if path.is_dir())


def _run_dir_for_offline_dir(offline_dir: Path):
    if offline_dir.parent.name == 'wandb':
        return offline_dir.parent.parent
    return offline_dir.parent


def _read_json_if_present(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text())


def build_sync_items(root: Path):
    items = []
    for offline_dir in discover_offline_runs(root):
        run_dir = _run_dir_for_offline_dir(offline_dir)
        wandb_run = _read_json_if_present(run_dir / 'wandb_run.json') or {}
        items.append(
            {
                'offline_dir': str(offline_dir),
                'run_dir': str(run_dir),
                'run_id': wandb_run.get('run_id'),
                'run_name': wandb_run.get('run_name') or wandb_run.get('name'),
                'run_url': wandb_run.get('run_url'),
                'project': wandb_run.get('project'),
                'entity': wandb_run.get('entity'),
                'group': wandb_run.get('group'),
                'mode': wandb_run.get('mode'),
                'command': ['uv', 'run', 'wandb', 'sync', str(offline_dir)],
            }
        )
    return items


def sync_wandb_runs(root: Path, *, sync: bool = False):
    items = build_sync_items(root)
    report = {
        'root': str(root),
        'sync_requested': sync,
        'num_offline_runs': len(items),
        'items': items,
        'ok': True,
    }
    if not sync:
        report['status'] = 'dry_run'
        return report

    for item in report['items']:
        completed = subprocess.run(item['command'], check=False, capture_output=True, text=True)
        item['returncode'] = completed.returncode
        item['stdout'] = completed.stdout
        item['stderr'] = completed.stderr
        item['synced'] = completed.returncode == 0
        report['ok'] = report['ok'] and item['synced']
    report['status'] = 'synced' if report['ok'] else 'sync_failed'
    return report


def _build_parser():
    parser = argparse.ArgumentParser(description='Discover or sync wandb offline runs for replay experiments.')
    parser.add_argument('root', type=Path, help='Experiment root or results subtree to scan.')
    parser.add_argument('--sync', action='store_true', help='Run `uv run wandb sync` for each discovered offline run.')
    parser.add_argument('--output_json', type=Path, default=None)
    return parser


def main(argv=None):
    args = _build_parser().parse_args(argv)
    report = sync_wandb_runs(args.root, sync=args.sync)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + '\n')
    print(text)
    return 0 if report['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
