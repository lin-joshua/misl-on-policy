import csv
import json
from pathlib import Path
import tempfile
import unittest

from scripts.analyze_ant_csf_replay import analyze_candidate


METRIC = 'evaluation/pretraining.num_unique_states'


def _write_eval(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['step', METRIC])
        writer.writeheader()
        for step, value in rows:
            writer.writerow({'step': step, METRIC: value})


def _write_train(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['step', 'time/total_time', 'time/epoch_time', 'charts/SPS'])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_manifest(path: Path, *, agents, envs, seeds, train_steps, wandb=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'agents': agents,
        'envs': envs,
        'seeds': seeds,
        'train_steps': train_steps,
        'wandb': wandb
        or {
            'enabled': True,
            'entity': 'joshua-lin',
            'project': 'misl-in-jax',
            'mode': 'offline',
        },
    }
    path.write_text(json.dumps(payload))


class ReplayAnalysisTest(unittest.TestCase):
    def test_analyze_candidate_identifies_sample_efficiency_gate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline = root / 'baseline'
            candidate = root / 'candidate'
            _write_eval(baseline / 'eval.csv', [(10, 50), (20, 95), (30, 100)])
            _write_train(baseline / 'train.csv', [{'step': 30, 'time/total_time': 6, 'time/epoch_time': 0.2, 'charts/SPS': 5}])
            _write_eval(candidate / 'eval.csv', [(10, 95), (20, 96), (30, 97)])
            _write_train(candidate / 'train.csv', [{'step': 30, 'time/total_time': 3, 'time/epoch_time': 0.1, 'charts/SPS': 10}])

            summary = analyze_candidate(candidate, baseline)
            candidate_summary = summary['candidate_summary']

            self.assertEqual(summary['baseline_final'], 100.0)
            self.assertEqual(summary['baseline_first95_step'], 20)
            self.assertEqual(candidate_summary['first95_baseline_final_step'], 10)
            self.assertTrue(candidate_summary['final_gate'])
            self.assertTrue(candidate_summary['sample_efficiency_gate'])
            self.assertFalse(candidate_summary['final_improvement_gate'])
            self.assertEqual(candidate_summary['derived_steps_per_second'], 10.0)

    def test_analyze_candidate_requires_final_coverage_for_sample_efficiency_gate(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline = root / 'baseline'
            candidate = root / 'candidate'
            _write_eval(baseline / 'eval.csv', [(10, 50), (20, 95), (30, 100)])
            _write_eval(candidate / 'eval.csv', [(10, 95), (20, 90), (30, 90)])

            summary = analyze_candidate(candidate, baseline)
            candidate_summary = summary['candidate_summary']

            self.assertFalse(candidate_summary['final_gate'])
            self.assertFalse(candidate_summary['sample_efficiency_gate'])

    def test_goal_artifact_contract_accepts_ant_only_csf_manifest(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline = root / 'baseline'
            candidate = root / 'exp' / 'runs' / 'ant' / 'csf' / 'seed_0'
            _write_eval(baseline / 'eval.csv', [(30_000_000, 95), (60_000_000, 100)])
            _write_eval(candidate / 'eval.csv', [(20_000_000, 95), (60_000_000, 100)])
            _write_manifest(root / 'exp' / 'manifest.json', agents=['csf'], envs=['ant'], seeds=[0], train_steps=60_000_000)

            summary = analyze_candidate(candidate, baseline, include_goal_artifact_contract=True)

            self.assertTrue(summary['goal_artifact_contract']['passes_artifact_contract'])

    def test_goal_artifact_contract_rejects_broader_incomplete_artifact(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            baseline = root / 'baseline'
            candidate = root / 'exp' / 'runs' / 'ant' / 'csf' / 'seed_0'
            _write_eval(baseline / 'eval.csv', [(30_000_000, 95), (60_000_000, 100)])
            _write_eval(candidate / 'eval.csv', [(1_000_000, 4), (1_700_000, 6)])
            _write_manifest(
                root / 'exp' / 'manifest.json',
                agents=['csf', 'metra'],
                envs=['ant', 'half_cheetah'],
                seeds=[0],
                train_steps=64_000_000,
                wandb={
                    'enabled': True,
                    'entity': 'alexa-princeton',
                    'project': 'misl-working',
                    'mode': 'offline',
                },
            )

            contract = analyze_candidate(candidate, baseline, include_goal_artifact_contract=True)['goal_artifact_contract']
            failed_checks = {check['name'] for check in contract['checks'] if not check['ok']}

            self.assertFalse(contract['passes_artifact_contract'])
            self.assertIn('final_eval_step_is_60m', failed_checks)
            self.assertIn('manifest_agents_ant_only_csf', failed_checks)
            self.assertIn('manifest_envs_ant_only', failed_checks)
            self.assertIn('manifest_train_steps_is_60m', failed_checks)
            self.assertIn('manifest_wandb_entity', failed_checks)
            self.assertIn('manifest_wandb_project', failed_checks)


if __name__ == '__main__':
    unittest.main()
