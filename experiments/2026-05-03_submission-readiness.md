# 2026-05-03 Submission Readiness

## Hypothesis

Before any future candidate submission, a single readiness command should combine live SLURM access evidence with dedicated-script contract checks and explicitly say whether submission is allowed.

## Branch/worktree

- Branch: `codex/main`
- Worktree: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`

## Code changes

- `scripts/check_replay_submission_ready.py`: combines `sacctmgr` QOS access checks with dedicated script checks and emits blockers plus next actions.
- `tests/test_submission_ready.py`: verifies that missing QOS access blocks submission, script-contract failures block submission, and a clean report lists `sbatch --test-only` next commands.

## Exact commands

```bash
uv run python -m unittest tests.test_submission_ready
uv run python scripts/check_replay_submission_ready.py \
  /scratch/gpfs/EHAZAN/jl5824/misl-fullness/scripts/pretrain_csf_ant_fullness.slurm \
  /scratch/gpfs/EHAZAN/jl5824/misl-recent/scripts/pretrain_csf_ant_recent.slurm \
  --output_json results/test_runs/replay_submission_ready.json
```

The second command currently exits `1` by design because live `eladgroup` QOS access is still missing; the saved JSON report records `ready_to_submit=false`.

## SLURM job IDs

- None.

## Results directories

- Readiness report: `results/test_runs/replay_submission_ready.json`

## SLURM logs

- None.

## Wandb offline directories and sync status

- None.

## Metric table

| Check area | Result | Evidence |
| --- | --- | --- |
| Dedicated script contracts | pass | Both fullness and recent scripts pass all script checks |
| Live account/QOS access | fail | `eladgroup` exposes `pli-low`, required `pli-short` |
| Ready to submit | false | `results/test_runs/replay_submission_ready.json` |

## Wall-clock comparison against baseline

Not applicable. This is a non-submitting readiness check.

## Decision

Do not submit yet. The only readiness blocker reported by the tool is `slurm_qos_access`; once `eladgroup` exposes `pli-short`, rerun this check and then run `sbatch --test-only` on the selected candidate script before real submission.
