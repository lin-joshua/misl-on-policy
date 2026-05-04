import csv
from pathlib import Path
import tempfile
import unittest

from scripts.monitor_ant_csf_replay import inspect_run


def _write_csv(path: Path, rows, fieldnames):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


class ReplayMonitorTest(unittest.TestCase):
    def test_inspect_run_reports_progress_and_throughput(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            _write_csv(run_dir / 'eval.csv', [{'step': 10, 'metric': 2.0}], ['step', 'metric'])
            _write_csv(
                run_dir / 'train.csv',
                [{'step': 10, 'time/total_time': 2.0, 'loss': 1.0}],
                ['step', 'time/total_time', 'loss'],
            )

            report = inspect_run(run_dir, target_step=20, warn_stale_seconds=None, min_steps_per_second=4.0)

            self.assertEqual(report['eval']['last_step'], 10)
            self.assertEqual(report['train']['last_step'], 10)
            self.assertEqual(report['derived_steps_per_second'], 5.0)
            self.assertEqual(report['problems'], [])

    def test_inspect_run_flags_nonfinite_and_log_errors(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run_dir = Path(tmpdir)
            log_path = run_dir / 'slurm.err'
            _write_csv(run_dir / 'eval.csv', [{'step': 10, 'metric': 'nan'}], ['step', 'metric'])
            _write_csv(run_dir / 'train.csv', [{'step': 10, 'time/total_time': 2.0}], ['step', 'time/total_time'])
            log_path.write_text('Traceback: failed eval\n')

            report = inspect_run(
                run_dir,
                target_step=20,
                warn_stale_seconds=None,
                min_steps_per_second=10.0,
                log_paths=[log_path],
            )

            self.assertIn('eval_csv_nonfinite', report['problems'])
            self.assertIn('low_steps_per_second', report['problems'])
            self.assertTrue(any(problem.startswith('log_error_patterns:') for problem in report['problems']))

    def test_inspect_run_flags_missing_outputs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            report = inspect_run(Path(tmpdir), target_step=20, warn_stale_seconds=None)

            self.assertIn('eval_csv_missing', report['problems'])
            self.assertIn('train_csv_missing', report['problems'])


if __name__ == '__main__':
    unittest.main()
