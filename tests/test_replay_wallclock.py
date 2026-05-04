import unittest

from scripts.check_replay_wallclock import (
    build_wallclock_report,
    parse_elapsed_seconds,
    parse_sacct_output,
    primary_job_rows,
)


SACCT_HEADER = 'JobID|JobName|Partition|Account|QOS|State|ExitCode|Elapsed|Timelimit\n'


class ReplayWallclockTest(unittest.TestCase):
    def test_parse_elapsed_seconds(self):
        self.assertEqual(parse_elapsed_seconds('06:53:59'), 24839)
        self.assertEqual(parse_elapsed_seconds('1-02:03:04'), 93784)
        self.assertEqual(parse_elapsed_seconds('10:25'), 625)
        self.assertEqual(parse_elapsed_seconds('7'), 7)

    def test_parse_sacct_output_and_primary_rows(self):
        rows = parse_sacct_output(
            SACCT_HEADER
            + '6677654_0|job|ailab|ehazan|gpu-short|COMPLETED|0:0|06:53:59|12:00:00\n'
            + '6677654_0.batch|batch||ehazan||COMPLETED|0:0|06:53:59|\n'
        )

        self.assertEqual(rows[0]['JobID'], '6677654_0')
        self.assertEqual([row['JobID'] for row in primary_job_rows(rows)], ['6677654_0'])

    def test_build_wallclock_report_passes_goal_resources(self):
        report = build_wallclock_report(
            job_id='123_0',
            sacct_stdout=(
                SACCT_HEADER
                + '123_0|job|pli|eladgroup|pli-low|COMPLETED|0:0|06:00:00|12:00:00\n'
            ),
        )

        self.assertTrue(report['ok'])
        self.assertEqual(report['jobs'][0]['elapsed_seconds'], 21600)

    def test_build_wallclock_report_rejects_timeout_and_long_elapsed(self):
        report = build_wallclock_report(
            job_id='123_0',
            sacct_stdout=(
                SACCT_HEADER
                + '123_0|job|pli|eladgroup|pli-low|TIMEOUT|0:0|13:00:00|12:00:00\n'
            ),
        )
        failed = {check['name'] for check in report['jobs'][0]['checks'] if not check['ok']}

        self.assertFalse(report['ok'])
        self.assertIn('state_completed', failed)
        self.assertIn('elapsed_under_limit', failed)

    def test_build_wallclock_report_rejects_wrong_resources(self):
        report = build_wallclock_report(
            job_id='123_0',
            sacct_stdout=(
                SACCT_HEADER
                + '123_0|job|gputest|ehazan|gpu-test|COMPLETED|0:0|00:10:00|00:05:00\n'
            ),
        )
        failed = {check['name'] for check in report['jobs'][0]['checks'] if not check['ok']}

        self.assertFalse(report['ok'])
        self.assertIn('account', failed)
        self.assertIn('partition', failed)
        self.assertIn('qos', failed)

    def test_can_skip_resource_contract_for_baseline_wallclock_only(self):
        report = build_wallclock_report(
            job_id='6677654_0',
            sacct_stdout=(
                SACCT_HEADER
                + '6677654_0|job|ailab|ehazan|gpu-short|COMPLETED|0:0|06:53:59|12:00:00\n'
            ),
            require_resource_contract=False,
        )

        self.assertTrue(report['ok'])


if __name__ == '__main__':
    unittest.main()
