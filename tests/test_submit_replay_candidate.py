from pathlib import Path
from unittest import mock
import unittest

from scripts.submit_replay_candidate import guarded_submit


class SubmitReplayCandidateTest(unittest.TestCase):
    def test_does_not_call_sbatch_when_readiness_fails(self):
        readiness = {'ready_to_submit': False, 'blockers': [{'name': 'slurm_qos_access'}]}

        with mock.patch('scripts.submit_replay_candidate.check_submission_ready', return_value=readiness):
            with mock.patch('scripts.submit_replay_candidate.subprocess.run') as mock_run:
                report = guarded_submit(script_path=Path('/tmp/candidate.slurm'), user='jl5824')

        self.assertFalse(report['ok'])
        self.assertEqual(report['reason'], 'not_ready')
        mock_run.assert_not_called()

    def test_runs_test_only_without_real_submission_by_default(self):
        readiness = {'ready_to_submit': True, 'blockers': []}
        completed = mock.Mock(returncode=0, stdout='sbatch: Job 123 to start at ...\n', stderr='')

        with mock.patch('scripts.submit_replay_candidate.check_submission_ready', return_value=readiness):
            with mock.patch('scripts.submit_replay_candidate.subprocess.run', return_value=completed) as mock_run:
                report = guarded_submit(script_path=Path('/tmp/candidate.slurm'), user='jl5824')

        self.assertTrue(report['ok'])
        self.assertEqual(report['reason'], 'test_only_passed_submit_not_requested')
        mock_run.assert_called_once_with(['sbatch', '--test-only', '/tmp/candidate.slurm'], check=False, capture_output=True, text=True)
        self.assertIsNone(report['submission'])

    def test_submit_runs_after_successful_test_only_and_parses_job_id(self):
        readiness = {'ready_to_submit': True, 'blockers': []}
        test_only = mock.Mock(returncode=0, stdout='test-only accepted\n', stderr='')
        submit = mock.Mock(returncode=0, stdout='Submitted batch job 7654321\n', stderr='')

        with mock.patch('scripts.submit_replay_candidate.check_submission_ready', return_value=readiness):
            with mock.patch('scripts.submit_replay_candidate.subprocess.run', side_effect=[test_only, submit]) as mock_run:
                report = guarded_submit(script_path=Path('/tmp/candidate.slurm'), user='jl5824', submit=True)

        self.assertTrue(report['ok'])
        self.assertEqual(report['reason'], 'submitted')
        self.assertEqual(report['job_id'], '7654321')
        self.assertEqual(mock_run.call_args_list[0].args[0], ['sbatch', '--test-only', '/tmp/candidate.slurm'])
        self.assertEqual(mock_run.call_args_list[1].args[0], ['sbatch', '/tmp/candidate.slurm'])

    def test_failed_test_only_blocks_real_submission(self):
        readiness = {'ready_to_submit': True, 'blockers': []}
        test_only = mock.Mock(returncode=1, stdout='', stderr='invalid qos\n')

        with mock.patch('scripts.submit_replay_candidate.check_submission_ready', return_value=readiness):
            with mock.patch('scripts.submit_replay_candidate.subprocess.run', return_value=test_only) as mock_run:
                report = guarded_submit(script_path=Path('/tmp/candidate.slurm'), user='jl5824', submit=True)

        self.assertFalse(report['ok'])
        self.assertEqual(report['reason'], 'test_only_failed')
        mock_run.assert_called_once()
        self.assertIsNone(report['submission'])


if __name__ == '__main__':
    unittest.main()
