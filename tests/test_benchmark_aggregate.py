import csv
from pathlib import Path
import tempfile
import unittest

from benchmark.aggregate import aggregate_benchmark


class BenchmarkAggregateTest(unittest.TestCase):
    def test_seed_aggregation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            for seed, final_value in [(0, 10.0), (1, 14.0)]:
                run_dir = root / 'runs' / 'ant' / 'csf' / f'seed_{seed}'
                run_dir.mkdir(parents=True, exist_ok=True)
                with (run_dir / 'eval.csv').open('w', newline='') as f:
                    writer = csv.DictWriter(
                        f,
                        fieldnames=['evaluation/pretraining.num_unique_states', 'step'],
                    )
                    writer.writeheader()
                    writer.writerow({'step': 2, 'evaluation/pretraining.num_unique_states': 8.0 + seed})
                    writer.writerow({'step': 4, 'evaluation/pretraining.num_unique_states': final_value})

            curve_rows, final_rows = aggregate_benchmark(str(root), ['ant'], ['csf'], [0, 1])
            ant_curve = [row for row in curve_rows if row['env'] == 'ant' and row['step'] == 4]
            self.assertEqual(len(ant_curve), 1)
            self.assertEqual(ant_curve[0]['mean'], 12.0)
            self.assertEqual(ant_curve[0]['std'], 2.0)

            ant_final = [row for row in final_rows if row['env'] == 'ant']
            self.assertEqual(len(ant_final), 1)
            self.assertEqual(ant_final[0]['mean'], 12.0)

    def test_aggregation_ignores_malformed_tail_rows(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            run_dir = root / 'runs' / 'ant' / 'csf' / 'seed_0'
            run_dir.mkdir(parents=True, exist_ok=True)
            eval_path = run_dir / 'eval.csv'
            with eval_path.open('w', newline='') as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=['step', 'evaluation/pretraining.num_unique_states'],
                )
                writer.writeheader()
                writer.writerow({'step': 1, 'evaluation/pretraining.num_unique_states': 3.0})
                writer.writerow({'step': 2, 'evaluation/pretraining.num_unique_states': 5.0})
                f.write('partial-write\n')

            curve_rows, final_rows = aggregate_benchmark(str(root), ['ant'], ['csf'], [0])

            self.assertEqual([row['step'] for row in curve_rows], [1, 2])
            self.assertEqual(len(final_rows), 1)
            self.assertEqual(final_rows[0]['step'], 2)
            self.assertEqual(final_rows[0]['mean'], 5.0)

    def test_state_coverage_metric_is_aggregated_when_not_primary_metric(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            run_dir = root / 'runs' / 'kitchen' / 'csf' / 'seed_0'
            run_dir.mkdir(parents=True, exist_ok=True)
            with (run_dir / 'eval.csv').open('w', newline='') as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=[
                        'step',
                        'evaluation/pretraining.kitchen.total_completed_tasks',
                        'evaluation/pretraining.num_unique_states',
                    ],
                )
                writer.writeheader()
                writer.writerow(
                    {
                        'step': 1,
                        'evaluation/pretraining.kitchen.total_completed_tasks': 2.0,
                        'evaluation/pretraining.num_unique_states': 7.0,
                    }
                )

            curve_rows, _ = aggregate_benchmark(str(root), ['kitchen'], ['csf'], [0])

            metrics = {row['metric'] for row in curve_rows}
            self.assertIn('evaluation/pretraining.kitchen.total_completed_tasks', metrics)
            self.assertIn('evaluation/pretraining.num_unique_states', metrics)


if __name__ == '__main__':
    unittest.main()
