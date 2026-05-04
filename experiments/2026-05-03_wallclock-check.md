# 2026-05-03 Wall-Clock Check

## Hypothesis

The wall-clock hard gate should be checked from `sacct` output with the same rigor as metric gates, including elapsed time, completion state, exit code, and the required SLURM account/partition/QOS for candidate jobs.

## Branch/worktree

- Branch: `codex/main`
- Worktree: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`

## Code changes

- `scripts/check_replay_wallclock.py`: parses `sacct -P` output, extracts primary job rows, converts elapsed time to seconds, verifies completion and exit code, enforces the 12-hour limit, and optionally enforces account `eladgroup`, partition `pli`, and QOS `pli-short`.
- `tests/test_replay_wallclock.py`: covers elapsed parsing, primary-row selection, passing goal resources, timeout/long elapsed rejection, wrong-resource rejection, and baseline wall-clock-only checks.

## Exact commands

```bash
uv run python -m unittest tests.test_replay_wallclock
uv run python scripts/check_replay_wallclock.py \
  --job_id 6677654_0 \
  --skip_resource_contract \
  --output_json results/test_runs/ant_csf_baseline_wallclock.json
uv run python scripts/check_replay_wallclock.py \
  --job_id 6802326_0 \
  --output_json results/test_runs/ant_csf_6802326_wallclock_reject.json
```

The `6802326_0` command exits `1` by design because that existing artifact timed out and violates the current resource contract.

## SLURM job IDs

- Baseline reference checked: `6677654_0`
- Non-candidate rejection checked: `6802326_0`

## Results directories

- Baseline wall-clock report: `results/test_runs/ant_csf_baseline_wallclock.json`
- Non-candidate rejection report: `results/test_runs/ant_csf_6802326_wallclock_reject.json`

## SLURM logs

- None.

## Wandb offline directories and sync status

- None.

## Metric table

| Job | State | Account | Partition | QOS | Elapsed | Limit | Resource contract | OK |
| --- | --- | --- | --- | --- | ---: | ---: | --- | --- |
| `6677654_0` | `COMPLETED` | `ehazan` | `ailab` | `gpu-short` | 24,839s | 43,200s | skipped for baseline reference | true |
| `6802326_0` | `TIMEOUT` | `ehazan` | `gputest` | `gpu-test` | 625s | 43,200s | required `eladgroup`/`pli`/`pli-short` | false |

## Wall-clock comparison against baseline

The canonical baseline elapsed time is `06:53:59` (`24,839s`), which is under the 12-hour hard limit. Future candidate reports should be checked without `--skip_resource_contract` and must pass completion, exit code, 12-hour elapsed, and resource-contract checks.

## Decision

Use this checker after each future candidate job completes and record its JSON in the detailed experiment note. This does not complete the goal because no compliant candidate job has completed.
