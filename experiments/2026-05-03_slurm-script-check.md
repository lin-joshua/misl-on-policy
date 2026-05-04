# 2026-05-03 SLURM Script Check

## Hypothesis

Dedicated candidate submission scripts should be mechanically checked before any real `sbatch` submission so a future run cannot drift from the hard Ant-only CSF, `eladgroup`/`pli-short`, GPU, 12-hour, and offline wandb requirements.

## Branch/worktree

- Branch: `codex/main`
- Worktree: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`
- Checked candidate scripts:
  - `/scratch/gpfs/EHAZAN/jl5824/misl-fullness/scripts/pretrain_csf_ant_fullness.slurm`
  - `/scratch/gpfs/EHAZAN/jl5824/misl-recent/scripts/pretrain_csf_ant_recent.slurm`

## Code changes

- `scripts/check_replay_slurm_script.py`: parses `#SBATCH` directives and checks dedicated Ant CSF replay script contents against the hard goal constraints.
- `tests/test_slurm_script_check.py`: covers directive parsing, acceptance of a compliant seed-0 Ant CSF script, and rejection of wrong QOS, broader suite, wrong wandb entity, and time requests over 12 hours.

## Exact commands

```bash
uv run python -m unittest tests.test_slurm_script_check
uv run python scripts/check_replay_slurm_script.py \
  /scratch/gpfs/EHAZAN/jl5824/misl-fullness/scripts/pretrain_csf_ant_fullness.slurm \
  /scratch/gpfs/EHAZAN/jl5824/misl-recent/scripts/pretrain_csf_ant_recent.slurm \
  --output_json results/test_runs/replay_candidate_script_check.json
```

## SLURM job IDs

- None.

## Results directories

- Script-check output: `results/test_runs/replay_candidate_script_check.json`

## SLURM logs

- None.

## Wandb offline directories and sync status

- None.

## Metric table

| Script | Account | Partition | QOS | GPU | Constraint | Time | Scope | Wandb | OK |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `pretrain_csf_ant_fullness.slurm` | `eladgroup` | `pli` | `pli-short` | `gpu:1` | `gpu80` | `12:00:00` | Ant-only CSF seed 0, 60M | `joshua-lin/misl-in-jax`, offline | true |
| `pretrain_csf_ant_recent.slurm` | `eladgroup` | `pli` | `pli-short` | `gpu:1` | `gpu80` | `12:00:00` | Ant-only CSF seed 0, 60M | `joshua-lin/misl-in-jax`, offline | true |

## Wall-clock comparison against baseline

Not applicable. This is a pre-submit script validator; no GPU run was launched.

## Decision

Use this checker before submitting either candidate script after the `pli-short` account blocker is resolved. It confirms the scripts are ready, but it does not satisfy the experiment gates because no compliant 60M candidate run has completed.
