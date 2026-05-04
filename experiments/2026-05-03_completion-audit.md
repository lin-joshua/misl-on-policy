# 2026-05-03 Completion Audit

## Objective restatement

Modify the off-policy `utils.datasets.ReplayBuffer` path for CSF on Ant so eval coverage improves, or sample efficiency improves while final eval coverage is maintained. Verify the candidate against the canonical 60M Ant CSF baseline, then only merge an improving seed-0/1/2 candidate into `codex/main`.

## Prompt-to-artifact checklist

| Requirement | Evidence | Status |
| --- | --- | --- |
| Read `goal.md` and required context files | `experiments/2026-05-03_artifact-audit.md`, candidate notes in `misl-fullness` and `misl-recent` | Done |
| Use branch names `codex/<short-description>` | `git worktree list`: `codex/fullness`, `codex/recent` | Done |
| Use worktree names `/scratch/gpfs/EHAZAN/jl5824/misl-<short-description>` | `misl-fullness`, `misl-recent` in `git worktree list` | Done |
| Keep one hypothesis per worktree | `codex/fullness`: fullness accounting; `codex/recent`: recent-uniform replay | Done |
| Primary agent/env: CSF on Ant | Candidate SLURM scripts and dedicated runner are Ant-only CSF | Done locally |
| Do not merge into `codex/main` until gates pass | `codex/main` has documentation-only experiment notes; implementation remains in candidate worktrees | Done |
| Preserve eval semantics/env wrappers/update ratios/seed handling/metric | Candidate changes touch replay sampling/configuration only; smoke tests completed | Locally checked, not fully proven by 60M gates |
| Add focused replay tests | `misl-fullness/tests/test_datasets.py`; `misl-recent/tests/test_datasets.py`; engine contract tests | Done |
| Run full unit suite | `misl-fullness`: `uv run python -m unittest discover -s tests`, 73 passed; `misl-recent`: same command, 74 passed | Done |
| Run required smoke benchmark under `results/test_runs/` | `misl-fullness/results/test_runs/smoke_fullness`; `misl-recent/results/test_runs/smoke_recent` | Done |
| Dedicated SLURM scripts with required account/partition/QOS/GPU/offline wandb | `misl-fullness/scripts/pretrain_csf_ant_fullness.slurm`; `misl-recent/scripts/pretrain_csf_ant_recent.slurm` | Done |
| Run `sbatch --test-only` before submission | Fullness and recent notes record successful `--test-only` commands | Done |
| Submit compliant Ant-only seed-0 SLURM job | Fullness jobs `7644955` and `7644989` were canceled because scheduler assigned `QOS=pli-low`; recent was not submitted for same blocker | Blocked |
| Monitor submitted SLURM jobs | No compliant job has started; no monitoring cadence applies yet | Blocked |
| Measure 60M candidate final coverage, AUC, 90/95% steps | No compliant 60M candidate output exists | Missing |
| Compare wall clock via `sacct` and `train.csv` | Baseline measured; candidate missing | Missing |
| Confirm promising result on seeds `0,1,2` | No seed-0 candidate result yet | Missing |
| Wandb offline sync and links | Candidate offline runs pending compliant SLURM execution | Missing |
| Reusable gate analysis command | `scripts/analyze_ant_csf_replay.py`; tested by `tests/test_replay_analysis.py`; baseline self-check written to `results/test_runs/ant_csf_baseline_gate.json` | Done |
| Required seed-matrix analysis command | `scripts/analyze_ant_csf_replay_seeds.py`; tested by `tests/test_replay_seed_analysis.py`; `results/test_runs/ant_csf_6802326_seed_matrix.json` rejects the incomplete/non-compliant existing artifact and missing seeds 1/2 | Done |
| Artifact-contract rejection for non-compliant results | `scripts/analyze_ant_csf_replay.py --require_goal_artifact_contract`; `results/test_runs/ant_csf_6802326_contract_reject.json` rejects broader-suite/incomplete artifact `6802326` | Done |
| Reusable monitoring command | `scripts/monitor_ant_csf_replay.py`; tested by `tests/test_replay_monitor.py`; baseline self-check written to `results/test_runs/ant_csf_baseline_monitor.json` | Done |
| Reusable wall-clock checker | `scripts/check_replay_wallclock.py`; tested by `tests/test_replay_wallclock.py`; `results/test_runs/ant_csf_baseline_wallclock.json` checks baseline elapsed and `results/test_runs/ant_csf_6802326_wallclock_reject.json` rejects a timed-out non-candidate | Done |
| Required-QOS pre-submit guardrail | `scripts/check_replay_slurm_access.py`; tested by `tests/test_slurm_access.py`; live check written to `results/test_runs/slurm_access_check.json` and returned `ok=false` | Done |
| Dedicated-script pre-submit guardrail | `scripts/check_replay_slurm_script.py`; tested by `tests/test_slurm_script_check.py`; `results/test_runs/replay_candidate_script_check.json` passes for fullness and recent candidate scripts | Done |
| Combined submission-readiness guardrail | `scripts/check_replay_submission_ready.py`; tested by `tests/test_submission_ready.py`; `results/test_runs/replay_submission_ready.json` reports `ready_to_submit=false` only because `slurm_qos_access` is blocked | Done |
| Guarded submit helper | `scripts/submit_replay_candidate.py`; tested by `tests/test_submit_replay_candidate.py`; `results/test_runs/replay_submit_guard_recent.json` shows no `sbatch` call when readiness is blocked | Done |
| Wandb sync helper | `scripts/sync_replay_wandb.py`; tested by `tests/test_wandb_sync.py`; `results/test_runs/ant_csf_baseline_wandb_dry_run.json` verifies offline-run discovery without syncing | Done |
| Goal status report | `scripts/report_replay_goal_status.py`; tested by `tests/test_goal_status_report.py`; `results/test_runs/replay_goal_status.json` summarizes the current blocker and missing deliverables | Done |
| Main-worktree verification for analysis/monitor/access/script/readiness/submit/seed/wandb/wallclock/status tooling | `env -u JAX_PLATFORMS -u CUDA_VISIBLE_DEVICES JAX_PLATFORM_NAME=cpu uv run python -m unittest discover -s tests`, 103 passed | Done |

## Current candidate artifacts

### Fullness

- Branch/worktree: `codex/fullness`, `/scratch/gpfs/EHAZAN/jl5824/misl-fullness`
- Experiment notes: `/scratch/gpfs/EHAZAN/jl5824/misl-fullness/experiments/2026-05-03_fullness.md`
- Local smoke: `/scratch/gpfs/EHAZAN/jl5824/misl-fullness/results/test_runs/smoke_fullness`
- Required gate blocker: submitted jobs were assigned `QOS=pli-low` despite requesting `pli-short`; both were canceled before start.

### Recent

- Branch/worktree: `codex/recent`, `/scratch/gpfs/EHAZAN/jl5824/misl-recent`
- Experiment notes: `/scratch/gpfs/EHAZAN/jl5824/misl-recent/experiments/2026-05-03_recent.md`
- Local smoke: `/scratch/gpfs/EHAZAN/jl5824/misl-recent/results/test_runs/smoke_recent`
- Dedicated runner check: `/scratch/gpfs/EHAZAN/jl5824/misl-recent/results/test_runs/recent_runner`
- Required gate blocker: not submitted because the same `eladgroup` QOS association exposes only `pli-low`.

## Baseline evidence

- Canonical eval: `results/experiments/ant_halfcheetah_60m_6677654/runs/ant/csf/seed_0/eval.csv`
- Canonical train: `results/experiments/ant_halfcheetah_60m_6677654/runs/ant/csf/seed_0/train.csv`
- Baseline final `evaluation/pretraining.num_unique_states`: `2856.0`
- 90% of baseline final: `2570.4`, first reached at `19,100,000`
- 95% of baseline final: `2713.2`, first reached at `26,900,000`
- Sample-efficiency gate: candidate must reach `2713.2` at or before `22,865,000`
- Baseline `sacct` elapsed: `06:53:59`
- Baseline `train.csv` final `time/total_time`: `24,800.5s`

## Blocker evidence

Commands inspected:

```bash
squeue -u $USER -o '%.18i %.9P %.40j %.8u %.2t %.10M %.10l %.20R'
sacctmgr -p show assoc where user=$USER format=Cluster,Account,User,Partition,QOS,DefaultQOS
```

Relevant association output:

```text
Cluster|Account|User|Partition|QOS|Def QOS|
della|eladgroup|jl5824||pli-low||
```

The `ehazan` account exposes GPU QOS names, but `goal.md` explicitly requires `eladgroup`, partition `pli`, and QOS `pli-short`; using a different account/QOS would violate the current objective unless the user authorizes it.

Root cause note: see `experiments/2026-05-04_slurm-qos-root-cause.md`. The candidate scripts are requesting the required triple correctly; the account association does not currently grant `pli-short` for `eladgroup`.

The live guardrail output is saved at `results/test_runs/slurm_access_check.json` and currently reports `ok=false`.

Latest artifact rescan found `results/experiments/ant_halfcheetah_60m_6802326`, but it is not a valid candidate result: manifest uses agents `csf,metra`, envs `ant,half_cheetah`, account `ehazan`, partition `gputest`, QOS `gpu-test`, project/entity `misl-working`/`alexa-princeton`; Ant CSF seed 0 stopped at 1.7M eval steps with final coverage `6.0`, and `sacct` reports `TIMEOUT`. It remains below every acceptance gate and violates the current SLURM constraints.

The candidate submission scripts were re-inspected after the artifact-contract guard was added. Both `misl-fullness/scripts/pretrain_csf_ant_fullness.slurm` and `misl-recent/scripts/pretrain_csf_ant_recent.slurm` still encode account `eladgroup`, partition `pli`, QOS `pli-short`, `--gres=gpu:1`, `--constraint=gpu80`, `--time=12:00:00`, Ant-only CSF seed 0, 60M train steps, and offline wandb with entity `joshua-lin` and project `misl-in-jax`.

## Verification note

The exact default full-suite command `uv run python -m unittest discover -s tests` hit a local JAX CUDA/cuSolver runtime error in the existing CSF PPO test. A CPU-selected JAX run that leaves `JAX_PLATFORMS` and `CUDA_VISIBLE_DEVICES` absent for launcher-contract tests passed all 103 tests:

```bash
env -u JAX_PLATFORMS -u CUDA_VISIBLE_DEVICES JAX_PLATFORM_NAME=cpu uv run python -m unittest discover -s tests
```

## Decision

Do not mark the goal complete. The local implementation and smoke-test portions are complete for two candidates, but the objective requires 60M Ant CSF acceptance measurements and seed confirmation. Work cannot continue productively on the required experiment gates until `jl5824` has `pli-short` on `eladgroup`, or the user explicitly changes the SLURM account/QOS constraint.
