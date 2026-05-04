# 2026-05-03 Monitor Tool

## Hypothesis

Once a compliant Ant CSF replay job can start, monitoring should be mechanical and repeatable: check scheduler state, stale/missing CSV outputs, failed evals, NaNs, error patterns in logs, and abnormal throughput before waiting for the next monitoring interval.

## Branch/worktree

- Branch: `codex/main`
- Worktree: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`

## Code changes

- `scripts/monitor_ant_csf_replay.py`: inspects a `runs/ant/csf/seed_<seed>` directory for `eval.csv`, `train.csv`, log patterns, stale outputs, non-finite CSV fields, derived throughput, and optional `squeue`/`sacct` status.
- `tests/test_replay_monitor.py`: covers progress/throughput reporting, missing outputs, non-finite fields, low-throughput warnings, and log error-pattern detection.

## Exact commands

```bash
uv run python -m unittest tests.test_replay_monitor
uv run python scripts/monitor_ant_csf_replay.py \
  --run_dir results/experiments/ant_halfcheetah_60m_6677654/runs/ant/csf/seed_0 \
  --target_step=60000000 \
  --log_path results/slurm_logs/ant_halfcheetah_60m_6677654.err \
  --log_path results/slurm_logs/ant_halfcheetah_60m_6677654.out \
  --output_json results/test_runs/ant_csf_baseline_monitor.json
uv run python -m unittest discover -s tests
```

## SLURM job IDs

- None. This is monitor tooling only.

## Results directories

- Baseline monitor self-check: `results/test_runs/ant_csf_baseline_monitor.json`

## SLURM logs

- Baseline self-check inspected:
  - `results/slurm_logs/ant_halfcheetah_60m_6677654.err`
  - `results/slurm_logs/ant_halfcheetah_60m_6677654.out`

## Wandb offline directories and sync status

- None.

## Metric table

Baseline monitor self-check:

| Run | Eval state | Train state | Last step | Derived steps/s | Problems |
| --- | --- | --- | ---: | ---: | --- |
| `ant_halfcheetah_60m_6677654` Ant CSF seed 0 | complete | complete | 60,000,000 | 2419.30 | none |

## Wall-clock comparison against baseline

The monitor derives steps per second from `train.csv` and can include `sacct` output when `--job_id` is provided. For the baseline self-check it reported `time/total_time=24,800.5s` and no log error patterns.

## Decision

Use this script during the required post-start monitoring cadence once a compliant candidate job exists. Focused tests passed, and the main-worktree full unittest suite passed with CPU-selected JAX (`76` tests):

```bash
env -u JAX_PLATFORMS -u CUDA_VISIBLE_DEVICES JAX_PLATFORM_NAME=cpu uv run python -m unittest discover -s tests
```

This does not complete the goal because the required 60M Ant candidate run is still blocked on SLURM QOS.
