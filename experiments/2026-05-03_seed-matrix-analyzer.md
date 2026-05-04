# 2026-05-03 Seed Matrix Analyzer

## Hypothesis

The final seed-confirmation step should be mechanical: after a candidate has seed `0,1,2` outputs, one command should compute per-seed gates, aggregate final coverage, sample-efficiency gates, and the external evidence still required before acceptance.

## Branch/worktree

- Branch: `codex/main`
- Worktree: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`

## Code changes

- `scripts/analyze_ant_csf_replay_seeds.py`: aggregates Ant CSF replay candidate metrics across required seeds `0,1,2`, reuses the single-run analyzer and artifact-contract checks, and reports aggregate metric gates without treating them as complete acceptance until `sacct` and wandb evidence are supplied.
- `tests/test_replay_seed_analysis.py`: covers passing three-seed metric gates, missing-seed rejection, and one bad seed blocking final coverage.

## Exact commands

```bash
uv run python -m unittest tests.test_replay_seed_analysis
uv run python scripts/analyze_ant_csf_replay_seeds.py \
  --candidate_root results/experiments/ant_halfcheetah_60m_6802326 \
  --output_json results/test_runs/ant_csf_6802326_seed_matrix.json
```

## SLURM job IDs

- None.

## Results directories

- Seed-matrix rejection output: `results/test_runs/ant_csf_6802326_seed_matrix.json`

## SLURM logs

- None.

## Wandb offline directories and sync status

- None.

## Metric table

| Artifact | Required seeds | Present usable seeds | Final mean | Final gate | Sample-efficiency gate | Decision |
| --- | --- | ---: | ---: | --- | --- | --- |
| `ant_halfcheetah_60m_6802326` | `0,1,2` | 0 | n/a | false | false | Reject; seed 0 is incomplete/non-compliant and seeds 1/2 are missing |

Baseline thresholds recorded by the report:

- Baseline final coverage: `2856.0`
- 95% final threshold: `2713.2`
- 110% final improvement threshold: `3141.6`
- Sample-efficiency first-95% step gate: `22,865,000`

## Wall-clock comparison against baseline

Not applicable for `6802326`; it is not a valid candidate. The seed analyzer explicitly lists `sacct` elapsed wall-clock, wandb sync links, and monitoring evidence as external evidence still required for future acceptance.

## Decision

Use this script for the required seed `0,1,2` confirmation after a compliant candidate has completed. This does not complete the goal because no compliant candidate seed matrix exists yet.
