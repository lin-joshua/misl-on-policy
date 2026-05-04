from pathlib import Path
import tempfile
import unittest

from scripts.check_replay_slurm_script import check_replay_slurm_script, parse_sbatch_directives


GOOD_SCRIPT = """#!/bin/bash
#SBATCH --job-name=csf-ant-replay-recent-12h
#SBATCH --account=eladgroup
#SBATCH --partition=pli
#SBATCH --qos=pli-low
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --array=0-0
#SBATCH --output=results/slurm_logs/csf_ant_replay_%A_%a.out
#SBATCH --error=results/slurm_logs/csf_ant_replay_%A_%a.err

SEEDS=(0)
uv run python scripts/require_jax_gpu.py
uv run python main_benchmark.py \\
  --agents=csf \\
  --envs=ant \\
  --seeds="${SEED}" \\
  --train_steps=60000000 \\
  --seed_steps=10000 \\
  --eval_interval=100000 \\
  --eval_episodes=48 \\
  --wandb \\
  --wandb_entity=joshua-lin \\
  --wandb_project=misl-in-jax \\
  --wandb_mode=offline
"""


class SlurmScriptCheckTest(unittest.TestCase):
    def test_parse_sbatch_directives_accepts_equals_and_space_forms(self):
        directives = parse_sbatch_directives(
            '#SBATCH --account=eladgroup\n'
            '#SBATCH --partition pli\n'
            '#SBATCH --qos=pli-low\n'
        )

        self.assertEqual(directives['--account'], 'eladgroup')
        self.assertEqual(directives['--partition'], 'pli')
        self.assertEqual(directives['--qos'], 'pli-low')

    def test_accepts_goal_compliant_script(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            script = Path(tmpdir) / 'run.slurm'
            script.write_text(GOOD_SCRIPT)

            report = check_replay_slurm_script(script)

            self.assertTrue(report['ok'])

    def test_rejects_wrong_qos_and_broader_suite(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            script = Path(tmpdir) / 'run.slurm'
            script.write_text(
                GOOD_SCRIPT.replace('#SBATCH --qos=pli-low', '#SBATCH --qos=gpu-short')
                .replace('--envs=ant', '--envs=ant,half_cheetah')
                .replace('--agents=csf', '--agents=csf,metra')
                .replace('--wandb_entity=joshua-lin', '--wandb_entity=alexa-princeton')
            )

            report = check_replay_slurm_script(script)
            failed = {check['name'] for check in report['checks'] if not check['ok']}

            self.assertFalse(report['ok'])
            self.assertIn('qos', failed)
            self.assertIn('excludes_metra', failed)
            self.assertIn('excludes_half_cheetah', failed)
            self.assertIn('wandb_entity', failed)

    def test_rejects_time_over_12_hours(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            script = Path(tmpdir) / 'run.slurm'
            script.write_text(GOOD_SCRIPT.replace('#SBATCH --time=12:00:00', '#SBATCH --time=13:00:00'))

            report = check_replay_slurm_script(script)
            failed = {check['name'] for check in report['checks'] if not check['ok']}

            self.assertFalse(report['ok'])
            self.assertIn('time_at_most_12h', failed)


if __name__ == '__main__':
    unittest.main()
