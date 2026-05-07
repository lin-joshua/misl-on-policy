from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from main_benchmark import main, parse_args


class MainBenchmarkSmokeTest(unittest.TestCase):
    def test_main_benchmark_smoke(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            benchmark_dir = Path(tmpdir) / 'benchmark'
            cmd = [
                sys.executable,
                'main_benchmark.py',
                '--launcher=local',
                '--max_concurrent_runs=1',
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
                        run_dir = benchmark_dir / 'runs' / env_name / agent_name / f'seed_{seed}'
                        self.assertTrue((run_dir / 'eval.csv').exists())
                        self.assertTrue((run_dir / 'launcher.stdout.log').exists())
                        self.assertTrue((run_dir / 'launcher.stderr.log').exists())

            self.assertTrue((benchmark_dir / 'manifest.json').exists())
            self.assertTrue((benchmark_dir / 'job_matrix.json').exists())
            self.assertTrue((benchmark_dir / 'launcher_state.json').exists())
            self.assertTrue((benchmark_dir / 'aggregate' / 'coverage_curves.csv').exists())
            self.assertTrue((benchmark_dir / 'aggregate' / 'final_metrics.csv').exists())
            self.assertTrue((benchmark_dir / 'plots' / 'ant__coverage.png').exists())
            self.assertTrue((benchmark_dir / 'plots' / 'half_cheetah__coverage.png').exists())
            self.assertTrue((benchmark_dir / 'plots' / 'benchmark_grid.png').exists())
            self.assertTrue((benchmark_dir / 'plots' / 'state_coverage_vs_env_steps.png').exists())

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
                    '--launcher=local',
                    '--max_concurrent_runs=1',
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


class MainBenchmarkCliValidationTest(unittest.TestCase):
    def test_submit_only_requires_slurm(self):
        with self.assertRaises(SystemExit):
            parse_args(['--submit_only'])

    def test_devices_are_local_only(self):
        with self.assertRaises(SystemExit):
            parse_args(['--launcher=slurm', '--devices=0'])

    def test_slurm_requires_resource_flags(self):
        with self.assertRaises(SystemExit):
            parse_args(['--launcher=slurm'])

    def test_agent_config_overrides_json_must_be_object(self):
        with self.assertRaises(SystemExit):
            parse_args(['--agent_config_overrides_json=[]'])

    def test_agent_config_overrides_json_accepts_object(self):
        args = parse_args(['--agent_config_overrides_json={"replay_priority_mode":"sf_disagreement"}'])

        self.assertEqual(args.agent_config_overrides_json, '{"replay_priority_mode":"sf_disagreement"}')

    def test_plot_only_requires_existing_manifest(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            benchmark_dir = Path(tmpdir) / 'benchmark'
            with self.assertRaises(FileNotFoundError):
                main(['--plot_only', f'--save_dir={benchmark_dir}'])


if __name__ == '__main__':
    unittest.main()
