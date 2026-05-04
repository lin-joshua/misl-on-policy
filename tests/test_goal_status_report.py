import unittest

from scripts.report_replay_goal_status import build_status_report


class GoalStatusReportTest(unittest.TestCase):
    def test_reports_qos_blocker_as_next_action(self):
        report = build_status_report(
            readiness={
                'ready_to_submit': False,
                'blockers': [{'name': 'slurm_qos_access'}],
            },
            script_check={'ok': True},
            seed_matrix={'aggregate': {'passes_any_metric_gate': False}},
            baseline_wallclock={'ok': True},
            wandb_dry_run={'ok': True},
        )

        self.assertFalse(report['complete'])
        self.assertEqual(report['next_action'], 'wait_for_eladgroup_pli_low_or_explicit_constraint_change')
        self.assertIn('passing compliant seed 0,1,2 metric matrix', report['missing'])

    def test_reports_missing_source_files(self):
        report = build_status_report(
            readiness=None,
            script_check=None,
            seed_matrix=None,
            baseline_wallclock=None,
            wandb_dry_run=None,
        )

        self.assertFalse(report['complete'])
        self.assertIn('live submission readiness report', report['missing'])
        self.assertIn('dedicated candidate script check report', report['missing'])
        self.assertEqual(report['next_action'], 'produce_missing_evidence')

    def test_even_passing_metrics_do_not_complete_without_candidate_external_evidence(self):
        report = build_status_report(
            readiness={'ready_to_submit': True, 'blockers': []},
            script_check={'ok': True},
            seed_matrix={'aggregate': {'passes_any_metric_gate': True}},
            baseline_wallclock={'ok': True},
            wandb_dry_run={'ok': True},
        )

        statuses = {item['name']: item['status'] for item in report['required_deliverables']}

        self.assertFalse(report['complete'])
        self.assertEqual(statuses['compliant_60m_candidate_seed0'], 'missing')
        self.assertEqual(statuses['candidate_sacct_wallclock_gate'], 'missing')
        self.assertEqual(statuses['candidate_wandb_sync_links'], 'missing')


if __name__ == '__main__':
    unittest.main()
