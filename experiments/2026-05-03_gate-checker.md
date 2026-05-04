# 2026-05-03 Gate Checker

## Hypothesis

Future 60M Ant CSF replay results should be analyzed with a deterministic script rather than manual CSV calculations, reducing the risk of accepting a candidate against the wrong threshold.

## Branch/worktree

- Branch: `codex/main`
- Worktree: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`

## Code changes

- `scripts/analyze_ant_csf_replay.py`: reads a candidate `runs/ant/csf/seed_<seed>` directory and compares it against the canonical baseline run.
- `scripts/analyze_ant_csf_replay.py --require_goal_artifact_contract`: additionally checks artifact evidence for the Ant-only CSF path, 60M final eval step, manifest train steps, and required offline wandb entity/project.
- `tests/test_replay_analysis.py`: verifies final-coverage gate, sample-efficiency gate, AUC-adjacent summary fields, train-time throughput parsing, and artifact-contract acceptance/rejection.

## Exact commands

```bash
uv run python -m unittest tests.test_replay_analysis
uv run python scripts/analyze_ant_csf_replay.py --candidate_run results/experiments/ant_halfcheetah_60m_6677654/runs/ant/csf/seed_0 --output_json results/test_runs/ant_csf_baseline_gate.json
uv run python scripts/analyze_ant_csf_replay.py --candidate_run results/experiments/ant_halfcheetah_60m_6802326/runs/ant/csf/seed_0 --require_goal_artifact_contract --output_json results/test_runs/ant_csf_6802326_contract_reject.json || true
uv run python -m unittest discover -s tests
```

## SLURM job IDs

- None. This is an analysis utility only.

## Results directories

- Baseline self-check output: `results/test_runs/ant_csf_baseline_gate.json`
- Non-candidate artifact-contract rejection output: `results/test_runs/ant_csf_6802326_contract_reject.json`

## SLURM logs

- None.

## Wandb offline directories and sync status

- None.

## Metric table

Baseline self-check output from `scripts/analyze_ant_csf_replay.py`:

| Run | Final coverage | AUC | First 90% baseline final | First 95% baseline final | Sample-efficiency step gate | Train total time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline as candidate | 2856.0 | 139,997,800,000 | 19,100,000 | 26,900,000 | 22,865,000 | 24,800.5s |

Artifact-contract rejection for `ant_halfcheetah_60m_6802326`:

| Check | Observed | Expected | Pass |
| --- | --- | --- | --- |
| Final eval step | 1,700,000 | 60,000,000 | false |
| Manifest agents | `csf,metra` | `csf` | false |
| Manifest envs | `ant,half_cheetah` | `ant` | false |
| Manifest train steps | 64,000,000 | 60,000,000 | false |
| Wandb entity/project | `alexa-princeton` / `misl-working` | `joshua-lin` / `misl-in-jax` | false |

## Wall-clock comparison against baseline

The script reads `time/total_time`, `time/epoch_time`, optional `charts/SPS`, and derived steps per second from `train.csv`. It does not query `sacct`; SLURM elapsed still needs to be recorded separately from the completed job ID.

## Decision

Use this script for future candidate outputs before deciding whether a run passes the final-coverage or sample-efficiency acceptance gates. For goal acceptance, run it with `--require_goal_artifact_contract` and combine it with separate `sacct`/wandb sync evidence for SLURM account/QOS, wall-clock, and graph links. Focused tests passed, and the main-worktree full unittest suite passed with CPU-selected JAX (`100` tests):

```bash
env -u JAX_PLATFORMS -u CUDA_VISIBLE_DEVICES JAX_PLATFORM_NAME=cpu uv run python -m unittest discover -s tests
```

This does not complete the goal because no compliant candidate 60M run exists yet.
