# 2026-05-04 SLURM QOS Root Cause

## Hypothesis

The failed `eladgroup` submissions were caused by the user's SLURM association not exposing the `pli-short` QOS under the `eladgroup` account, despite the candidate scripts requesting the goal-required account, partition, and QOS.

## Branch/worktree

- Branch: `codex/main`
- Worktree: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`

## Code changes

- Documentation only.

## Exact commands

```bash
sacctmgr -p show assoc where user=$USER format=Cluster,Account,User,Partition,QOS,DefaultQOS
squeue -u $USER -o '%.18i %.9P %.40j %.8u %.2t %.10M %.10l %.20R'
```

## SLURM job IDs

- No new jobs.
- Previous non-compliant attempts were canceled before start because effective QOS was `pli-low`.

## Results directories

- Latest readiness evidence: `results/test_runs/replay_submission_ready.json`
- Latest compact status: `results/test_runs/replay_goal_status.json`

## SLURM logs

- None for this diagnosis.

## Wandb offline directories and sync status

- None for this diagnosis.

## Metric table

Current association table:

| Account | Available QOS | Goal-required QOS | Works for goal |
| --- | --- | --- | --- |
| `eladgroup` | `pli-low` | `pli-short` | false |
| `hazan_intern` | `pli-low` | `pli-short` | false |
| `ehazan` | `gpu-long,gpu-medium,gpu-short,gpu-test,medium,short,test,vlong` | `pli-short` under `eladgroup` | false unless goal changes |

## Wall-clock comparison against baseline

Not applicable. No candidate job was submitted.

## Decision

The issue is not a script mismatch. The candidate scripts request `--account=eladgroup --partition=pli --qos=pli-short`, but `sacctmgr` shows that user `jl5824` has only `pli-low` under `eladgroup`. A compliant run requires either adding `pli-short` to the `eladgroup` association or an explicit goal change allowing a different account/QOS.
