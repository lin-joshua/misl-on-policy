import json
from pathlib import Path
from unittest import mock
import tempfile
import unittest

from scripts.sync_replay_wandb import build_sync_items, sync_wandb_runs


class WandbSyncTest(unittest.TestCase):
    def test_build_sync_items_reads_run_metadata(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            run_dir = root / 'runs' / 'ant' / 'csf' / 'seed_0'
            offline_dir = run_dir / 'wandb' / 'offline-run-20260503_120000-abc123'
            offline_dir.mkdir(parents=True)
            (run_dir / 'wandb_run.json').write_text(
                json.dumps(
                    {
                        'project': 'misl-in-jax',
                        'entity': 'joshua-lin',
                        'group': 'candidate',
                        'run_id': 'abc123',
                        'run_name': 'ant-csf-seed0',
                        'mode': 'offline',
                    }
                )
            )

            items = build_sync_items(root)

            self.assertEqual(len(items), 1)
            self.assertEqual(items[0]['offline_dir'], str(offline_dir))
            self.assertEqual(items[0]['run_dir'], str(run_dir))
            self.assertEqual(items[0]['entity'], 'joshua-lin')
            self.assertEqual(items[0]['project'], 'misl-in-jax')
            self.assertEqual(items[0]['command'], ['uv', 'run', 'wandb', 'sync', str(offline_dir)])

    def test_dry_run_does_not_call_subprocess(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            offline_dir = Path(tmpdir) / 'wandb' / 'offline-run-20260503_120000-abc123'
            offline_dir.mkdir(parents=True)

            with mock.patch('scripts.sync_replay_wandb.subprocess.run') as mock_run:
                report = sync_wandb_runs(Path(tmpdir), sync=False)

            self.assertTrue(report['ok'])
            self.assertEqual(report['status'], 'dry_run')
            self.assertEqual(report['num_offline_runs'], 1)
            mock_run.assert_not_called()

    def test_sync_records_subprocess_result(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            offline_dir = Path(tmpdir) / 'wandb' / 'offline-run-20260503_120000-abc123'
            offline_dir.mkdir(parents=True)
            completed = mock.Mock(returncode=0, stdout='synced\n', stderr='')

            with mock.patch('scripts.sync_replay_wandb.subprocess.run', return_value=completed) as mock_run:
                report = sync_wandb_runs(Path(tmpdir), sync=True)

            self.assertTrue(report['ok'])
            self.assertEqual(report['status'], 'synced')
            self.assertTrue(report['items'][0]['synced'])
            mock_run.assert_called_once_with(
                ['uv', 'run', 'wandb', 'sync', str(offline_dir)],
                check=False,
                capture_output=True,
                text=True,
            )

    def test_sync_failure_marks_report_failed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            offline_dir = Path(tmpdir) / 'wandb' / 'offline-run-20260503_120000-abc123'
            offline_dir.mkdir(parents=True)
            completed = mock.Mock(returncode=1, stdout='', stderr='network error\n')

            with mock.patch('scripts.sync_replay_wandb.subprocess.run', return_value=completed):
                report = sync_wandb_runs(Path(tmpdir), sync=True)

            self.assertFalse(report['ok'])
            self.assertEqual(report['status'], 'sync_failed')
            self.assertFalse(report['items'][0]['synced'])


if __name__ == '__main__':
    unittest.main()
