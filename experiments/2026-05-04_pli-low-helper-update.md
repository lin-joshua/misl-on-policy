# 2026-05-04 PLI-Low Helper Update

## Hypothesis

The previous replay-candidate blocker was a stale QOS contract, not candidate code. Updating helpers and dedicated scripts from `pli-short` to `pli-low` should unblock compliant Ant-only CSF seed-0 test-only submission while preserving the account, partition, GPU, 12-hour, wandb, and Ant-only constraints.

## Branch/worktree

- Main branch/worktree: `codex/main` at `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`
- Candidate branch/worktree: `codex/fullness` at `/scratch/gpfs/EHAZAN/jl5824/misl-fullness`
- Candidate branch/worktree: `codex/recent` at `/scratch/gpfs/EHAZAN/jl5824/misl-recent`

## Code changes

- `scripts/check_replay_slurm_access.py`: default required QOS is now `pli-low`; added `--output_json`.
- `scripts/check_replay_slurm_script.py`: candidate script contract now requires `#SBATCH --qos=pli-low`.
- `scripts/check_replay_submission_ready.py`, `scripts/check_replay_wallclock.py`, and `scripts/report_replay_goal_status.py`: readiness, wall-clock, and status reporting now use `pli-low`.
- `scripts/pretrain_*.slurm` helpers in the main worktree and both candidate worktrees: `jl5824` default `SUBMIT_QOS` changed to `pli-low`.
- `/scratch/gpfs/EHAZAN/jl5824/misl-fullness/scripts/pretrain_csf_ant_fullness.slurm`: dedicated candidate script now requests `#SBATCH --qos=pli-low`.
- `/scratch/gpfs/EHAZAN/jl5824/misl-recent/scripts/pretrain_csf_ant_recent.slurm`: dedicated candidate script now requests `#SBATCH --qos=pli-low`.
- Focused tests for access, script contract, readiness, wall-clock, submit guard, and goal status were updated to the `pli-low` contract.

## Exact commands

```bash
uv run python -m unittest tests.test_slurm_access tests.test_slurm_script_check tests.test_submission_ready tests.test_replay_wallclock tests.test_submit_replay_candidate
uv run python -m unittest discover -s tests
uv run python scripts/check_replay_slurm_access.py --output_json results/test_runs/slurm_access_check.json
uv run python scripts/check_replay_slurm_script.py /scratch/gpfs/EHAZAN/jl5824/misl-fullness/scripts/pretrain_csf_ant_fullness.slurm /scratch/gpfs/EHAZAN/jl5824/misl-recent/scripts/pretrain_csf_ant_recent.slurm --output_json results/test_runs/replay_candidate_script_check.json
uv run python scripts/check_replay_submission_ready.py /scratch/gpfs/EHAZAN/jl5824/misl-fullness/scripts/pretrain_csf_ant_fullness.slurm /scratch/gpfs/EHAZAN/jl5824/misl-recent/scripts/pretrain_csf_ant_recent.slurm --output_json results/test_runs/replay_submission_ready.json
uv run python -m unittest tests.test_goal_status_report tests.test_slurm_access tests.test_slurm_script_check tests.test_submission_ready tests.test_replay_wallclock tests.test_submit_replay_candidate
uv run python scripts/report_replay_goal_status.py --output_json results/test_runs/replay_goal_status.json || true
uv run python -m unittest discover -s tests
```

## SLURM job IDs

- None. This chat stopped before `sbatch --test-only` or real candidate submission.

## Results directories

- Guardrail outputs:
  - `results/test_runs/slurm_access_check.json`
  - `results/test_runs/replay_candidate_script_check.json`
  - `results/test_runs/replay_submission_ready.json`
  - `results/test_runs/replay_goal_status.json`
- Planned candidate results after submission:
  - `/scratch/gpfs/EHAZAN/jl5824/misl-fullness/results/experiments/csf_ant_replay_fullness_60m_<job_id>`
  - `/scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_<job_id>`

## SLURM logs

- None generated in this chat.
- Planned candidate logs:
  - `/scratch/gpfs/EHAZAN/jl5824/misl-fullness/results/slurm_logs/csf_ant_replay_fullness_<job_id>_0.out`
  - `/scratch/gpfs/EHAZAN/jl5824/misl-fullness/results/slurm_logs/csf_ant_replay_fullness_<job_id>_0.err`
  - `/scratch/gpfs/EHAZAN/jl5824/misl-recent/results/slurm_logs/csf_ant_replay_recent_<job_id>_0.out`
  - `/scratch/gpfs/EHAZAN/jl5824/misl-recent/results/slurm_logs/csf_ant_replay_recent_<job_id>_0.err`

## Wandb offline directories and sync status

- No new candidate wandb directories yet.
- Required future runs must use offline mode with entity `joshua-lin` and project `misl-in-jax`.

## Metric table

| Run | Seed(s) | Step | `evaluation/pretraining.num_unique_states` | AUC | 95% step | Wall clock |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Baseline `ant_halfcheetah_60m_6677654` CSF Ant | 0 | 60,000,000 | 2856.0 | 139,997,800,000 | 26,900,000 | 06:53:59 SLURM elapsed |
| Fullness candidate | 0 | Pending | Pending | Pending | Pending | Pending |
| Recent candidate | 0 | Pending | Pending | Pending | Pending | Pending |

## Wall-clock comparison against baseline

Pending candidate SLURM results. The scripts remain capped at `12:00:00`, and wall-clock acceptance must be checked with `scripts/check_replay_wallclock.py` after a completed candidate job.

## Decision

Helper update complete. Live access and script readiness now pass for `eladgroup`/`pli`/`pli-low`, and full unittest verification passed (`103` tests). The next chat should start at `sbatch --test-only` for one selected seed-0 candidate, then submit and monitor if test-only succeeds.
