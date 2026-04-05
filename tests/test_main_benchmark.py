from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class MainBenchmarkSmokeTest(unittest.TestCase):
    def test_main_benchmark_smoke(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            benchmark_dir = Path(tmpdir) / 'benchmark'
            cmd = [
                sys.executable,
                'main_benchmark.py',
                '--agents=csf,metra',
                '--envs=ant,half_cheetah',
                '--seeds=0,1',
                '--train_steps=2',
                '--seed_steps=1',
                '--eval_interval=1',
                '--eval_episodes=1',
                f'--save_dir={benchmark_dir}',
            ]
            subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], check=True)

            for env_name in ['ant', 'half_cheetah']:
                for agent_name in ['csf', 'metra']:
                    for seed in [0, 1]:
                        eval_csv = benchmark_dir / 'runs' / env_name / agent_name / f'seed_{seed}' / 'eval.csv'
                        self.assertTrue(eval_csv.exists())

            self.assertTrue((benchmark_dir / 'aggregate' / 'coverage_curves.csv').exists())
            self.assertTrue((benchmark_dir / 'aggregate' / 'final_metrics.csv').exists())
            self.assertTrue((benchmark_dir / 'plots' / 'ant__coverage.png').exists())
            self.assertTrue((benchmark_dir / 'plots' / 'half_cheetah__coverage.png').exists())
            self.assertTrue((benchmark_dir / 'plots' / 'benchmark_grid.png').exists())

            subprocess.run(
                [
                    sys.executable,
                    'main_benchmark.py',
                    '--plot_only',
                    f'--save_dir={benchmark_dir}',
                ],
                cwd=Path(__file__).resolve().parents[1],
                check=True,
            )
            subprocess.run(
                [
                    sys.executable,
                    'main_benchmark.py',
                    '--agents=csf,metra',
                    '--envs=ant,half_cheetah',
                    '--seeds=0,1',
                    '--train_steps=2',
                    '--seed_steps=1',
                    '--eval_interval=1',
                    '--eval_episodes=1',
                    '--skip_existing',
                    f'--save_dir={benchmark_dir}',
                ],
                cwd=Path(__file__).resolve().parents[1],
                check=True,
            )


if __name__ == '__main__':
    unittest.main()
