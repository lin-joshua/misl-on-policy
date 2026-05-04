# 2026-05-03 Submit Guard

## Hypothesis

Once SLURM access is fixed, the final submission step should still be guarded so a real candidate job cannot be launched unless readiness passes and `sbatch --test-only` succeeds first.

## Branch/worktree

- Branch: `codex/main`
- Worktree: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`

## Code changes

- `scripts/submit_replay_candidate.py`: checks combined readiness for one candidate script, refuses to run `sbatch` if not ready, runs `sbatch --test-only` before real submission, and only submits when `--submit` is explicitly passed.
- `tests/test_submit_replay_candidate.py`: verifies no `sbatch` call when readiness fails, test-only-only behavior by default, real submission after successful test-only, and blocking real submission after failed test-only.

## Exact commands

```bash
uv run python -m unittest tests.test_submit_replay_candidate
uv run python scripts/submit_replay_candidate.py \
  /scratch/gpfs/EHAZAN/jl5824/misl-recent/scripts/pretrain_csf_ant_recent.slurm \
  --output_json results/test_runs/replay_submit_guard_recent.json
```

The second command currently exits `1` by design because readiness is blocked; the saved JSON shows `reason=not_ready`, `test_only=null`, and `submission=null`, confirming no `sbatch` command was run.

## SLURM job IDs

- None.

## Results directories

- Submit-guard output: `results/test_runs/replay_submit_guard_recent.json`

## SLURM logs

- None.

## Wandb offline directories and sync status

- None.

## Metric table

| Script | Readiness | Test-only | Submission | Reason |
| --- | --- | --- | --- | --- |
| `pretrain_csf_ant_recent.slurm` | false | not run | not run | `slurm_qos_access` blocker |

## Wall-clock comparison against baseline

Not applicable. This is a non-submitting guardrail.

## Decision

Use this script only after `results/test_runs/replay_submission_ready.json` reports `ready_to_submit=true`. The command still does not complete the goal because no compliant candidate run has been submitted or measured.
