# Delta-Representation Rarity Replay

## Hypothesis

For Ant CSF, sample replay batches from `0.75 * uniform + 0.25 * inverse_density(delta_phi_bucket)`, where `delta_phi = phi(s') - phi(s)` is computed by CSF's learned representation network. Buckets are nearest-cosine assignments to 64 fixed random unit prototypes, making the method environment-agnostic and CSF-native.

## Branch/worktree

- Branch: `codex/deltarare`
- Worktree: `/scratch/gpfs/EHAZAN/jl5824/misl-deltarare`

## Code changes

- `utils/datasets.py`: optional cached delta-rarity replay sampler; default uniform sampling is unchanged. Ring-buffer overwrites clear cached bucket membership. Inverse-density weights are capped at `10.0`.
- `agents/csf.py`: public `compute_delta_representations` helper plus disabled-by-default sampler config fields.
- `benchmark/engine.py`: enables the sampler only when CSF config override sets `replay_sampler=delta_repr_rarity`; refreshes cached buckets after warmup every 50,000 env steps using 8,192 active replay indices.
- `main_benchmark.py`: JSON config override CLI for dedicated experiment scripts.
- `slurm/ant_csf_replay_deltarare_60m.sh`: dedicated Ant-only CSF seed-0 60M submission script with offline wandb.

## Exact commands

Local verification and submission:

```bash
uv run python -m unittest discover -s tests
uv run python main_benchmark.py \
  --agents=csf \
  --envs=ant \
  --seeds=0 \
  --train_steps=2 \
  --seed_steps=1 \
  --eval_interval=1 \
  --eval_episodes=1 \
  --save_dir=results/test_runs/smoke_deltarare \
  --agent_config_overrides_json='{"replay_sampler":"delta_repr_rarity","delta_rarity_uniform_mix":0.75,"delta_rarity_num_buckets":64,"delta_rarity_priority_cap":10.0,"delta_rarity_warmup_steps":1,"delta_rarity_refresh_interval":1,"delta_rarity_refresh_batch_size":8}'
uv run python scripts/check_replay_slurm_script.py slurm/ant_csf_replay_deltarare_60m.sh
sbatch --test-only slurm/ant_csf_replay_deltarare_60m.sh
sbatch slurm/ant_csf_replay_deltarare_60m.sh
```

The smoke command is Ant-only CSF rather than the broader AGENTS smoke because `goal.md` and the assigned worker prompt explicitly restrict this experiment to Ant-only CSF.

Verification status:

- `uv run python -m unittest discover -s tests`: passed on CPU, 112 tests, after copying missing ignored texture assets from the main worktree into this worktree.
- Ant-only CSF smoke at `results/test_runs/smoke_deltarare`: passed.
- `uv run python scripts/check_replay_slurm_script.py slurm/ant_csf_replay_deltarare_60m.sh`: passed.
- `sbatch --test-only slurm/ant_csf_replay_deltarare_60m.sh`: passed before submission; after a script-local result-dir variable cleanup, it was re-run and scheduler reported test-only job `7735200` would start at `2026-05-07T02:06:45` on `della-k11g3`.

## SLURM job IDs

- `7735144`: submitted seed 0 on 2026-05-06 after `sbatch --test-only` passed. Latest checked state: `PENDING`, start time `2026-05-06T02:13:32`, reason `(None)`, no run CSVs or SLURM logs yet.
- Final state: cancelled by the 75% matched-baseline watchdog on 2026-05-06.
  - `sacct`: `CANCELLED+`.
  - Start: `2026-05-06T01:09:56`.
  - End: `2026-05-06T02:58:26`.
  - SLURM elapsed: `01:48:30`.
  - Watchdog cancellation point: step `16,600,000`, coverage `841.0`, matched baseline coverage `2412.0`, ratio `0.3487`.

## Results directories

- Seed 0: `results/experiments/ant_csf_deltarare_60m_7735144/runs/ant/csf/seed_0/`
- Local smoke: `results/test_runs/smoke_deltarare/`

## SLURM logs

- `results/slurm_logs/csf_ant_replay_deltarare_7735144_0.out`
- `results/slurm_logs/csf_ant_replay_deltarare_7735144_0.err`
- Initial monitor JSON: `results/experiments/ant_csf_deltarare_60m_7735144/monitor_seed0_initial.json`

## Wandb offline directories and sync status

- Offline run directory: `results/experiments/ant_csf_deltarare_60m_7735144/runs/ant/csf/seed_0/wandb/offline-run-20260506_011012-yy4c14vv`.
- Sync status: not synced. Candidate was cancelled/rejected before completion.

## Metric table

| Metric | Baseline seed 0 | Candidate seed 0 partial | Status |
| --- | ---: | ---: | --- |
| Last eval step | 60,000,000 | 16,600,000 | Cancelled |
| Final/last `evaluation/pretraining.num_unique_states` | 2856.0 | 841.0 | Rejected |
| AUC | 139,997,800,000.0 | 26,428,950,000.0 | Rejected |
| First step to 90% baseline final | 19,100,000 | Not reached | Rejected |
| First step to 95% baseline final | 26,900,000 | Not reached | Rejected |
| SLURM elapsed | TBD | 01:48:30 | Cancelled by watchdog |

Additional partial-run readout:

- Baseline final threshold values: 90% = `2570.4`; 95% = `2713.2`.
- Best observed deltarare coverage was `2483.0` at `16,000,000` steps, below the 90% baseline-final threshold.
- At watchdog cancellation, matched baseline coverage was `2412.0`; deltarare coverage was `841.0`, a `34.9%` matched-baseline ratio.
- The run showed a strong transient peak near `16M` steps, then collapsed quickly enough to trigger the 75% gate by `16.6M`.

Sampler diagnostics to track in `train.csv`: `replay/delta_rarity/bucket_entropy`, `last_uniform_fraction`, `last_rarity_fraction`, `max_bucket_count`, `min_bucket_count`, and `priority_cap_hit_rate`.

## Wall-clock comparison against baseline

Cancelled before completion at `01:48:30` SLURM elapsed and `16.6M` eval steps. Wall-clock was not the rejection driver; behavioral coverage collapsed below the 75% matched-baseline gate.

## Decision

Rejected. Do not prepare seeds `1,2` and do not merge `codex/deltarare` into `codex/main`.

Rationale: deltarare fell below the live 75% matched-baseline gate. At `16.6M` steps it had `841.0` unique states versus matched baseline `2412.0` (`34.9%`). Its transient best of `2483.0` at `16.0M` did not reach the 90% baseline-final threshold and was not sustained.
