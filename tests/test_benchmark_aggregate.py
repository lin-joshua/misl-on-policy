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
            self.assertAlmostEqual(ant_curve[0]['sem'], 2.0)
            self.assertAlmostEqual(ant_curve[0]['ci95'], 25.412)
            self.assertAlmostEqual(ant_curve[0]['ci95_low'], -13.412)
            self.assertAlmostEqual(ant_curve[0]['ci95_high'], 37.412)

            ant_final = [row for row in final_rows if row['env'] == 'ant']
            self.assertEqual(len(ant_final), 1)
            self.assertEqual(ant_final[0]['mean'], 12.0)
            self.assertTrue((root / 'aggregate' / 'eval_metrics_by_seed.csv').exists())
            self.assertTrue((root / 'aggregate' / 'final_metrics_by_seed.csv').exists())
            self.assertTrue((root / 'aggregate' / 'auc_metrics.csv').exists())
            self.assertTrue((root / 'aggregate' / 'auc_metrics_by_seed.csv').exists())


if __name__ == '__main__':
    unittest.main()
