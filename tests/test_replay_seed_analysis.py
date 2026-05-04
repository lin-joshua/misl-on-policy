import csv
import json
from pathlib import Path
import tempfile
import unittest

from scripts.analyze_ant_csf_replay_seeds import analyze_seed_matrix


METRIC = 'evaluation/pretraining.num_unique_states'


def _write_eval(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['step', METRIC])
        writer.writeheader()
        for step, value in rows:
            writer.writerow({'step': step, METRIC: value})


def _write_train(path: Path, total_time=24_000.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['step', 'time/total_time', 'time/epoch_time'])
        writer.writeheader()
        writer.writerow({'step': 60_000_000, 'time/total_time': total_time, 'time/epoch_time': 0.001})


def _write_manifest(path: Path, seeds=(0, 1, 2)):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                'agents': ['csf'],
                'envs': ['ant'],
                'seeds': list(seeds),
                'train_steps': 60_000_000,
                'wandb': {
                    'enabled': True,
                    'entity': 'joshua-lin',
                    'project': 'misl-in-jax',
                    'mode': 'offline',
                },
            }
        )
    )


class ReplaySeedAnalysisTest(unittest.TestCase):
    def test_reports_metric_gates_across_three_seeds(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline = root / 'baseline'
            candidate = root / 'exp'
            _write_eval(baseline / 'eval.csv', [(30_000_000, 95), (60_000_000, 100)])
            _write_manifest(candidate / 'manifest.json')
            for seed, final in [(0, 110), (1, 111), (2, 112)]:
                run_dir = candidate / 'runs' / 'ant' / 'csf' / f'seed_{seed}'
                _write_eval(run_dir / 'eval.csv', [(20_000_000, 95), (60_000_000, final)])
                _write_train(run_dir / 'train.csv')

            report = analyze_seed_matrix(candidate, baseline_run=baseline)

            self.assertTrue(report['aggregate']['all_required_seeds_ok'])
            self.assertTrue(report['aggregate']['final_improvement_metric_gate'])
            self.assertTrue(report['aggregate']['sample_efficiency_metric_gate'])
            self.assertEqual(report['aggregate']['final_mean'], 111.0)

    def test_missing_seed_blocks_seed_confirmation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline = root / 'baseline'
            candidate = root / 'exp'
            _write_eval(baseline / 'eval.csv', [(30_000_000, 95), (60_000_000, 100)])
            _write_manifest(candidate / 'manifest.json')
            run_dir = candidate / 'runs' / 'ant' / 'csf' / 'seed_0'
            _write_eval(run_dir / 'eval.csv', [(20_000_000, 95), (60_000_000, 100)])

            report = analyze_seed_matrix(candidate, baseline_run=baseline)

            self.assertFalse(report['aggregate']['all_required_seeds_ok'])
            self.assertFalse(report['aggregate']['passes_any_metric_gate'])
            self.assertIn('error', report['per_seed']['1'])

    def test_single_bad_seed_blocks_final_coverage_gate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline = root / 'baseline'
            candidate = root / 'exp'
            _write_eval(baseline / 'eval.csv', [(30_000_000, 95), (60_000_000, 100)])
            _write_manifest(candidate / 'manifest.json')
            for seed, final in [(0, 100), (1, 100), (2, 80)]:
                run_dir = candidate / 'runs' / 'ant' / 'csf' / f'seed_{seed}'
                _write_eval(run_dir / 'eval.csv', [(20_000_000, 95), (60_000_000, final)])
                _write_train(run_dir / 'train.csv')

            report = analyze_seed_matrix(candidate, baseline_run=baseline)

            self.assertFalse(report['aggregate']['all_seed_final_gate'])
            self.assertFalse(report['aggregate']['final_coverage_metric_gate'])


if __name__ == '__main__':
    unittest.main()
