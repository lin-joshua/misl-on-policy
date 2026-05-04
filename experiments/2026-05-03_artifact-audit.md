# 2026-05-03 Artifact Audit

## Hypothesis

Before running more GPU work, existing Ant CSF artifacts may already show whether any replay-buffer candidate clears the baseline gate or whether the current candidates remain blocked on new compliant SLURM runs.

## Branch/worktree

- Branch: `codex/main`
- Worktree: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`
- Related candidate worktrees:
  - `codex/fullness` at `/scratch/gpfs/EHAZAN/jl5824/misl-fullness`
  - `codex/recent` at `/scratch/gpfs/EHAZAN/jl5824/misl-recent`

## Code changes

- Documentation only in this worktree.
- `codex/fullness` and `codex/recent` contain isolated implementation candidates; neither has been merged into `codex/main`.

## Exact commands

```bash
find results/experiments -path '*/runs/ant/csf/seed_0/eval.csv' | sort
python - <<'PY'
import csv, json
from pathlib import Path
import numpy as np

metric = 'evaluation/pretraining.num_unique_states'
base_eval = Path('results/experiments/ant_halfcheetah_60m_6677654/runs/ant/csf/seed_0/eval.csv')
base_rows = list(csv.DictReader(base_eval.open()))
base_steps = np.array([int(float(r['step'])) for r in base_rows])
base_vals = np.array([float(r[metric]) for r in base_rows])
base_final = float(base_vals[-1])
threshold_90 = 0.90 * base_final
threshold_95 = 0.95 * base_final
base_first_95 = int(base_steps[np.flatnonzero(base_vals >= threshold_95)[0]])
print(f'baseline_final={base_final} threshold90={threshold_90} threshold95={threshold_95} baseline_first95={base_first_95} sample_eff_gate<={int(0.85 * base_first_95)}')
print('experiment,seed,last_step,final,final_pct_base,auc,first90_base,first95_base,train_total_time,config_replay,train_steps_manifest')
for eval_path in sorted(Path('results/experiments').glob('*/runs/ant/csf/seed_*/eval.csv')):
    exp = eval_path.relative_to('results/experiments').parts[0]
    seed = eval_path.parent.name.replace('seed_', '')
    rows = list(csv.DictReader(eval_path.open()))
    if not rows or metric not in rows[-1]:
        continue
    steps = np.array([int(float(r['step'])) for r in rows])
    vals = np.array([float(r[metric]) for r in rows])
    def first(th):
        idx = np.flatnonzero(vals >= th)
        return int(steps[idx[0]]) if len(idx) else ''
    train_path = eval_path.parent / 'train.csv'
    train_total = ''
    if train_path.exists():
        train_rows = list(csv.DictReader(train_path.open()))
        if train_rows and 'time/total_time' in train_rows[-1]:
            train_total = f"{float(train_rows[-1]['time/total_time']):.1f}"
    config_path = eval_path.parent / 'agent_config.json'
    replay = ''
    if config_path.exists():
        cfg = json.loads(config_path.read_text())
        replay = cfg.get('replay_sampling') or cfg.get('replay_sampler') or ''
    manifest_path = Path('results/experiments') / exp / 'manifest.json'
    train_steps = ''
    if manifest_path.exists():
        train_steps = json.loads(manifest_path.read_text()).get('train_steps', '')
    auc = float(np.trapezoid(vals, steps)) if len(rows) > 1 else 0.0
    print(f'{exp},{seed},{int(steps[-1])},{float(vals[-1])},{float(vals[-1])/base_final:.4f},{auc:.1f},{first(threshold_90)},{first(threshold_95)},{train_total},{replay},{train_steps}')
PY
sacctmgr -p show assoc where user=$USER format=Cluster,Account,User,Partition,QOS,DefaultQOS
squeue -u $USER -o '%.18i %.9P %.40j %.8u %.2t %.10M %.10l %.20R'
```

## SLURM job IDs

- Fullness non-compliant submissions, canceled before start:
  - `7644955`
  - `7644989`
- Recent candidate: no submitted job; only `sbatch --test-only` pseudo jobs were created.
- Existing non-candidate artifact:
  - `6802326`: generic `misl-long` array on account `ehazan`, partition `gputest`, QOS `gpu-test`; `sacct` reports `TIMEOUT` after about ten minutes against a five-minute time limit. This run is not a compliant Ant-only replay-buffer candidate.

## Results directories

- Canonical baseline: `results/experiments/ant_halfcheetah_60m_6677654`
- Other audited artifacts:
  - `results/experiments/ant_halfcheetah_16m_6604578`
  - `results/experiments/ant_halfcheetah_16m_6630910`
  - `results/experiments/ant_halfcheetah_16m_6630926`
  - `results/experiments/ant_halfcheetah_60m_6690360`
  - `results/experiments/ant_halfcheetah_60m_6691631`
  - `results/experiments/ant_halfcheetah_60m_6692069`
  - `results/experiments/ant_halfcheetah_60m_6802326`
  - `results/experiments/ant_halfcheetah_6603139`
  - `results/experiments/gpu_calibration4_6599782`

## SLURM logs

- Baseline logs: `results/slurm_logs/ant_halfcheetah_60m_6677654.out` and `results/slurm_logs/ant_halfcheetah_60m_6677654.err`
- Candidate compliant logs: pending because no compliant `pli-short` run has started.

## Wandb offline directories and sync status

- Baseline has `wandb_run.json` under `results/experiments/ant_halfcheetah_60m_6677654/runs/ant/csf/seed_0/`.
- New candidate offline run directories are pending compliant SLURM execution.
- Sync status for new candidates: not synced.

## Metric table

Canonical baseline:

| Experiment | Seed | Last step | Final coverage | AUC | First 90% baseline final | First 95% baseline final | Train total time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ant_halfcheetah_60m_6677654` | 0 | 60,000,000 | 2856.0 | 139,997,800,000 | 19,100,000 | 26,900,000 | 24,800.5s |

Existing non-baseline artifacts:

| Experiment | Seed | Last step | Final coverage | Final % baseline | First 95% baseline final | Train total time | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `ant_halfcheetah_16m_6604578` | 0 | 16,000,000 | 62.0 | 2.17% | not reached | 20,715.4s | Reject/incomparable |
| `ant_halfcheetah_16m_6630910` | 0 | 16,000,000 | 669.0 | 23.42% | not reached | 19,797.3s | Reject/incomparable |
| `ant_halfcheetah_16m_6630926` | 0 | 16,000,000 | 753.0 | 26.37% | not reached | 19,641.1s | Reject/incomparable |
| `ant_halfcheetah_60m_6690360` | 0 | 800,000 | 4.0 | 0.14% | not reached | 408.7s | Failed/too short |
| `ant_halfcheetah_60m_6691631` | 0 | 1,000,000 | 4.0 | 0.14% | not reached | 474.9s | Failed/too short |
| `ant_halfcheetah_60m_6692069` | 0 | 18,700,000 | 2326.0 | 81.44% | not reached | 7,953.7s | Incomplete and below 95% final gate |
| `ant_halfcheetah_60m_6802326` | 0 | 1,700,000 | 6.0 | 0.21% | not reached | 603.8s | Failed/too short; generic `ehazan`/`gputest` timeout, not a compliant candidate |
| `ant_halfcheetah_6603139` | 0 | 1,000,000 | 12.0 | 0.42% | not reached | 1,410.4s | Smoke/too short |
| `ant_halfcheetah_6603139` | 1 | 1,000,000 | 8.0 | 0.28% | not reached | 1,406.4s | Smoke/too short |
| `ant_halfcheetah_6603139` | 2 | 1,000,000 | 8.0 | 0.28% | not reached | 1,386.9s | Smoke/too short |

The 95% baseline-final coverage threshold is `2713.2`; the sample-efficiency gate is reaching that threshold at or before `22,865,000` environment steps.

The analyzer artifact-contract check also rejects `ant_halfcheetah_60m_6802326`; machine-readable output is saved at `results/test_runs/ant_csf_6802326_contract_reject.json`.

## Wall-clock comparison against baseline

Baseline Ant CSF seed 0:

- `sacct`: `06:53:59`
- `train.csv` final `time/total_time`: `24,800.5s`

No existing non-baseline artifact both reaches the 95% final-coverage gate and completes 60M Ant CSF. No candidate wall-clock comparison can be accepted until a compliant 60M run exists.

## Decision

Existing artifacts do not satisfy the acceptance gate. Continue with isolated candidates only after resolving the required SLURM QOS blocker: `eladgroup` for `jl5824` currently exposes only `pli-low`, while `goal.md` requires `pli-short`.
