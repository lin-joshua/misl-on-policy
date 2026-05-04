# 2026-05-03 Wandb Sync Helper

## Hypothesis

After compliant candidate jobs finish, wandb offline sync should be repeatable and auditable rather than reconstructed manually from `find` commands.

## Branch/worktree

- Branch: `codex/main`
- Worktree: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`

## Code changes

- `scripts/sync_replay_wandb.py`: discovers `wandb/offline-run-*` directories, reads nearby `wandb_run.json` metadata, emits dry-run sync commands by default, and runs `uv run wandb sync` only when `--sync` is explicitly passed.
- `tests/test_wandb_sync.py`: covers metadata extraction, dry-run behavior, successful sync result recording, and failed sync result recording.

## Exact commands

```bash
uv run python -m unittest tests.test_wandb_sync
uv run python scripts/sync_replay_wandb.py \
  results/experiments/ant_halfcheetah_60m_6677654/runs/ant/csf/seed_0 \
  --output_json results/test_runs/ant_csf_baseline_wandb_dry_run.json
```

## SLURM job IDs

- None.

## Results directories

- Dry-run output: `results/test_runs/ant_csf_baseline_wandb_dry_run.json`

## SLURM logs

- None.

## Wandb offline directories and sync status

- Baseline dry-run discovered: `results/experiments/ant_halfcheetah_60m_6677654/runs/ant/csf/seed_0/wandb/offline-run-20260407_173905-78ok2urs`
- Sync status: dry run only; no network sync performed.

## Metric table

| Root | Offline runs | Sync requested | Status |
| --- | ---: | --- | --- |
| `results/experiments/ant_halfcheetah_60m_6677654/runs/ant/csf/seed_0` | 1 | false | dry run |

## Wall-clock comparison against baseline

Not applicable. This is a wandb post-processing helper.

## Decision

After future compliant candidate runs finish, run this helper on the candidate experiment root first without `--sync`, then rerun with `--sync` from a networked login node and record the resulting wandb links in the detailed experiment note.
