import unittest

from scripts.check_replay_slurm_access import has_required_qos, parse_assoc_output


class SlurmAccessTest(unittest.TestCase):
    def test_parse_assoc_output(self):
        rows = parse_assoc_output(
            'Cluster|Account|User|Partition|QOS|Def QOS|\n'
            'della|eladgroup|jl5824||pli-low||\n'
            'della|ehazan|jl5824||gpu-short,gpu-test||\n'
        )

        self.assertEqual(rows[0]['Account'], 'eladgroup')
        self.assertEqual(rows[0]['QOS'], 'pli-low')
        self.assertEqual(rows[1]['QOS'], 'gpu-short,gpu-test')

    def test_has_required_qos_matches_account_and_qos(self):
        rows = parse_assoc_output(
            'Cluster|Account|User|Partition|QOS|Def QOS|\n'
            'della|eladgroup|jl5824||pli-low||\n'
            'della|ehazan|jl5824||gpu-short||\n'
        )

        self.assertTrue(has_required_qos(rows, account='eladgroup', required_qos='pli-low'))
        self.assertFalse(has_required_qos(rows, account='eladgroup', required_qos='gpu-short'))

    def test_has_required_qos_accepts_all(self):
        rows = parse_assoc_output(
            'Cluster|Account|User|Partition|QOS|Def QOS|\n'
            'della|eladgroup|jl5824||ALL||\n'
        )

        self.assertTrue(has_required_qos(rows, account='eladgroup', required_qos='pli-low'))


if __name__ == '__main__':
    unittest.main()
