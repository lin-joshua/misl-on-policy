import unittest

from scripts.check_replay_submission_ready import build_readiness_report


def _access(ok):
    return {
        'ok': ok,
        'account': 'eladgroup',
        'required_qos': 'pli-low',
    }


def _script(ok, failed_checks=None):
    failed_checks = set(failed_checks or [])
    return {
        'ok': ok,
        'script': '/tmp/candidate.slurm',
        'checks': [
            {'name': 'qos', 'ok': 'qos' not in failed_checks},
            {'name': 'wandb_entity', 'ok': 'wandb_entity' not in failed_checks},
        ],
    }


class SubmissionReadyTest(unittest.TestCase):
    def test_blocks_submission_when_qos_access_missing(self):
        report = build_readiness_report(access_report=_access(False), script_reports=[_script(True)])

        self.assertFalse(report['ready_to_submit'])
        self.assertEqual(report['blockers'][0]['name'], 'slurm_qos_access')
        self.assertIn('Do not submit', report['next_actions'][0])

    def test_blocks_submission_when_script_contract_fails(self):
        report = build_readiness_report(access_report=_access(True), script_reports=[_script(False, failed_checks=['qos'])])

        self.assertFalse(report['ready_to_submit'])
        self.assertEqual(report['blockers'][0]['name'], 'slurm_script_contract')
        self.assertEqual(report['blockers'][0]['failed_checks'], ['qos'])

    def test_ready_report_lists_test_only_commands(self):
        report = build_readiness_report(access_report=_access(True), script_reports=[_script(True)])

        self.assertTrue(report['ready_to_submit'])
        self.assertIn('sbatch --test-only /tmp/candidate.slurm', report['next_actions'][0])


if __name__ == '__main__':
    unittest.main()
