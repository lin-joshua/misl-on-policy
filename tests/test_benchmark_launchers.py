from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

from benchmark import launchers
from main_benchmark import main


def _write_eval_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text('')
        return

    fieldnames = list(rows[0])
    with path.open('w', newline='') as f:
        f.write(','.join(fieldnames) + '\n')
        for row in rows:
            f.write(','.join(str(row[field]) for field in fieldnames) + '\n')


class BenchmarkLauncherTest(unittest.TestCase):
    def test_filter_pending_jobs_skips_completed_runs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            benchmark_dir = Path(tmpdir) / 'benchmark'
            jobs = launchers.materialize_jobs(
                benchmark_dir,
                env_ids=['ant'],
                agent_ids=['csf'],
                seeds=[0, 1],
                train_steps=2,
                seed_steps=1,
                eval_interval=1,
                eval_episodes=1,
            )

            completed_job = next(job for job in jobs if job.seed == 0)
            _write_eval_csv(completed_job.eval_path, [{'step': 2}])

            pending_jobs = launchers.filter_pending_jobs(jobs, target_train_steps=2)
            self.assertEqual([job.seed for job in pending_jobs], [1])

    def test_submit_slurm_array_writes_index_and_state(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            benchmark_dir = Path(tmpdir) / 'benchmark'
            jobs = launchers.materialize_jobs(
                benchmark_dir,
                env_ids=['ant'],
                agent_ids=['csf'],
                seeds=[0, 1],
                train_steps=2,
                seed_steps=1,
                eval_interval=1,
                eval_episodes=1,
            )

            with mock.patch('benchmark.launchers.subprocess.run') as mock_run:
                mock_run.return_value = subprocess.CompletedProcess(
                    ['sbatch'],
                    0,
                    stdout='Submitted batch job 12345\n',
                    stderr='',
                )
                state = launchers.submit_slurm_array(
                    jobs,
                    benchmark_dir=benchmark_dir,
                    main_script_path=Path('/tmp/main_benchmark.py'),
                    cwd=benchmark_dir,
                    max_concurrent_runs=2,
                    partition='gpu',
                    time_limit='01:00:00',
                    cpus_per_task=4,
                    gpus_per_task=1,
                    account='research',
                    mem='16G',
                )

            command = mock_run.call_args.args[0]
            self.assertEqual(command[0], 'sbatch')
            self.assertIn('--array=0-1%2', command)
            self.assertTrue((benchmark_dir / launchers.SLURM_ARRAY_JOBS_NAME).exists())
            self.assertTrue((benchmark_dir / launchers.SLURM_WRAPPER_NAME).exists())
            self.assertEqual(state['job_id'], '12345')

            saved_state = launchers.load_launcher_state(benchmark_dir)
            self.assertEqual(saved_state['job_id'], '12345')
            self.assertEqual(saved_state['array_size'], 2)
            self.assertEqual(saved_state['resources']['partition'], 'gpu')

    def test_plot_only_writes_partial_aggregates_and_reports_missing_runs(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            benchmark_dir = Path(tmpdir) / 'benchmark'
            manifest = {
                'created_at': '2026-04-05T00:00:00',
                'benchmark_dir': str(benchmark_dir),
                'agents': ['csf'],
                'envs': ['ant'],
                'seeds': [0, 1],
                'suite': 'default',
                'train_steps': 2,
                'seed_steps': 1,
                'eval_interval': 1,
                'eval_episodes': 1,
            }
            launchers.write_manifest(benchmark_dir, manifest)
            jobs = launchers.materialize_jobs(
                benchmark_dir,
                env_ids=['ant'],
                agent_ids=['csf'],
                seeds=[0, 1],
                train_steps=2,
                seed_steps=1,
                eval_interval=1,
                eval_episodes=1,
            )

            completed_job = next(job for job in jobs if job.seed == 0)
            _write_eval_csv(
                completed_job.eval_path,
                [
                    {'step': 1, 'evaluation/pretraining.num_unique_states': 1.0},
                    {'step': 2, 'evaluation/pretraining.num_unique_states': 2.0},
                ],
            )

            array_jobs_path = benchmark_dir / launchers.SLURM_ARRAY_JOBS_NAME
            array_jobs_path.write_text(json.dumps({'jobs': [asdict(job) for job in jobs]}, indent=2))
            launchers.write_launcher_state(
                benchmark_dir,
                {
                    'launcher': 'slurm',
                    'job_id': '123',
                    'array_jobs_path': str(array_jobs_path),
                },
            )

            with mock.patch('benchmark.launchers.subprocess.run') as mock_run:
                mock_run.return_value = subprocess.CompletedProcess(
                    ['sacct'],
                    0,
                    stdout='123_1|FAILED|1:0\n',
                    stderr='',
                )
                with self.assertRaises(RuntimeError) as ctx:
                    main(['--plot_only', f'--save_dir={benchmark_dir}'])

            self.assertIn('slurm_state=FAILED', str(ctx.exception))
            self.assertTrue((benchmark_dir / 'aggregate' / 'coverage_curves.csv').exists())
            self.assertTrue((benchmark_dir / 'aggregate' / 'final_metrics.csv').exists())
            self.assertTrue((benchmark_dir / 'plots' / 'ant__coverage.png').exists())
            self.assertTrue((benchmark_dir / 'plots' / 'benchmark_grid.png').exists())
            self.assertTrue((benchmark_dir / 'plots' / 'state_coverage_vs_env_steps.png').exists())


if __name__ == '__main__':
    unittest.main()
