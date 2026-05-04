# 2026-05-03 SLURM Access Check

## Hypothesis

Before submitting another candidate job, the workflow should check the actual `sacctmgr` association for `eladgroup` and fail fast if the required `pli-short` QOS is not available. This avoids repeating non-compliant jobs that start with `QOS=pli-low`.

## Branch/worktree

- Branch: `codex/main`
- Worktree: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`

## Code changes

- `scripts/check_replay_slurm_access.py`: checks whether the current user has the required QOS on the required account.
- `tests/test_slurm_access.py`: covers parsing `sacctmgr -p` output, matching the required account/QOS, and accepting `ALL`.

## Exact commands

```bash
uv run python -m unittest tests.test_slurm_access
uv run python scripts/check_replay_slurm_access.py > results/test_runs/slurm_access_check.json
```

The second command currently exits `1` by design because `pli-short` is not available on `eladgroup` for this user.

The live check was rerun after the main-worktree full-suite verification and still reports `ok=false`:

```bash
uv run python scripts/check_replay_slurm_access.py > results/test_runs/slurm_access_check.json
```

It was rerun again after the candidate-script audit and still reports `ok=false`; the output path above contains the latest result.

## SLURM job IDs

- None.

## Results directories

- Access-check output: `results/test_runs/slurm_access_check.json`

## SLURM logs

- None.

## Wandb offline directories and sync status

- None.

## Metric table

| Account | Required QOS | Observed QOS | OK |
| --- | --- | --- | --- |
| `eladgroup` | `pli-short` | `pli-low` | false |

## Wall-clock comparison against baseline

Not applicable.

## Decision

Run this check before any future real candidate submission. Do not submit the required 60M Ant CSF jobs until it reports `ok=true`, unless the user changes the account/QOS constraint.
