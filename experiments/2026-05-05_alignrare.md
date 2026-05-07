# 2026-05-05 Alignrare

## Hypothesis

Prioritize CSF replay transitions that are both uncommon in learned representation/latent bucket space and skill-consistent. Alignment is `dot(phi(s') - phi(s), z)` using CSF's learned representation and the stored latent only. No environment coordinates, task bits, environment names, or benchmark coverage fields are used.

## Branch/worktree

- Branch: `codex/alignrare`
- Worktree: `/scratch/gpfs/EHAZAN/jl5824/misl-alignrare`

## Code changes

- `utils/datasets.py`: opt-in alignment-rarity replay metadata, deterministic `(latent_bucket, delta_phi_bucket)` rarity buckets, clipped positive alignment, uniform/prioritized mixture sampling, all-zero fallback, overwrite cleanup, and replay diagnostics.
- `benchmark/engine.py`: CSF-only config hook and periodic priority refresh from `agent._representation_delta`; sampled replay diagnostics are logged through `train.csv`/wandb.
- `agents/csf.py`: uniform replay remains the default; alignrare config keys are available for overrides.
- `main_benchmark.py`: adds `--agent_config_overrides_json` so dedicated runs can enable CSF replay overrides without changing registry defaults.
- `tests/test_alignment_rarity_replay.py`: focused replay priority and compatibility tests.
- `slurm/ant_csf_replay_alignrare_60m.sh`: Ant-only, CSF-only, seed-0 60M offline-wandb submission script.

Terminal/reset handling: the engine stores `masks = float(not terminated)`. The priority refresh assigns zero priority to transitions with `mask <= 0` so true terminal/reset artifacts are not deliberately oversampled. Time-limit truncations retain mask `1.0`, matching the existing CSF update path and `turn_off_dones=True` default.

## Exact commands

Worktree creation:

```bash
git worktree add -b codex/alignrare /scratch/gpfs/EHAZAN/jl5824/misl-alignrare codex/main
```

Planned local verification:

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
  --save_dir=results/test_runs/smoke_alignrare \
  --agent_config_overrides_json='{"replay_priority":"alignment_rarity"}'
```

Smoke scope note: `AGENTS.md` suggests a broader `csf,metra` and `ant,half_cheetah` smoke, but `goal.md` and the parent assignment require Ant-only and CSF-only for this worker. The planned smoke uses Ant-only CSF and writes under `results/test_runs/`.

Observed local verification:

- `uv run python -m unittest tests.test_alignment_rarity_replay`: passed, 7 tests.
- `uv run python -m unittest tests.test_benchmark_engine.BenchmarkEngineWarmupTest.test_default_schedule_spreads_updates_before_full_collection_round tests.test_alignment_rarity_replay`: passed, 8 tests.
- `uv run python -m unittest discover -s tests`: ran 111 tests and failed with 6 errors unrelated to alignrare replay after the engine-hook regression was fixed: two `agents/csf_ppo.py` CUDA OOM errors, DMC quadruped/humanoid offscreen framebuffer errors, and missing Kitchen/RoboBin texture assets.
- Ant-only CSF smoke passed:
  `uv run python main_benchmark.py --agents=csf --envs=ant --seeds=0 --train_steps=2 --seed_steps=1 --eval_interval=1 --eval_episodes=1 --save_dir=results/test_runs/smoke_alignrare --agent_config_overrides_json='{"replay_priority":"alignment_rarity"}'`

Planned SLURM preflight and submission:

```bash
sbatch --test-only slurm/ant_csf_replay_alignrare_60m.sh
sbatch slurm/ant_csf_replay_alignrare_60m.sh
```

Observed SLURM preflight:

- `uv run python scripts/check_replay_slurm_script.py slurm/ant_csf_replay_alignrare_60m.sh`: passed.
- `sbatch --test-only slurm/ant_csf_replay_alignrare_60m.sh`: accepted, reported `Job 7723612 to start at 2026-05-06T19:58:32 ...`.
- `sbatch slurm/ant_csf_replay_alignrare_60m.sh`: submitted `7723613`.

## SLURM job IDs

- `7723613`: submitted 2026-05-05 after `sbatch --test-only` accepted placement (`Job 7723612 to start at 2026-05-06T19:58:32 ...`).
- Initial monitor state: pending (`7723613_0|csf-ant-replay-alignrare-60m|PENDING|00:00:00|Unknown|Unknown|0:0`).
- Final state: cancelled manually on 2026-05-06 after partial results showed severe coverage collapse.
  - `scontrol show job 7723613`: `JobState=CANCELLED`, `ExitCode=0:15`.
  - Runtime before cancellation: `04:36:42`.
  - Start: `2026-05-05T20:28:54`.
  - End: `2026-05-06T01:05:36`.

## Results directories

- Seed 0: `results/experiments/ant_csf_alignrare_60m_7723613/runs/ant/csf/seed_0`
- Baseline seed 0: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/experiments/ant_halfcheetah_60m_6677654/runs/ant/csf/seed_0/eval.csv`

## Results/slurm logs

- `results/slurm_logs/alignrare_7723613_0.out`
- `results/slurm_logs/alignrare_7723613_0.err`

## Wandb offline directories and sync status

- Offline run directory:
  `results/experiments/ant_csf_alignrare_60m_7723613/runs/ant/csf/seed_0/wandb/offline-run-20260505_202914-7xpdooc5`
- Sync status: not synced. The candidate was cancelled/rejected before completion.

## Metric table

| Run | Step | Final coverage | AUC | First 90% baseline final | First 95% baseline final | SLURM elapsed | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| Baseline seed 0 | 60,000,000 | 2,856.0 | 139,997,800,000.0 | 19,100,000 | 26,900,000 | TBD | Reference |
| Alignrare seed 0 partial | 25,200,000 | 208.0 | 40,324,200,000.0 | Not reached | Not reached | 04:36:42 | Rejected/cancelled |

Additional partial-run readout:

- Baseline final coverage threshold values: 90% = `2570.4`; 95% = `2713.2`.
- Alignrare best observed coverage was `2435.0` at `18,900,000` steps, below both 90% and 95% baseline-final thresholds.
- At the cancellation-point eval step `25,200,000`, the matched baseline coverage was `2559.0`; alignrare coverage was `208.0`, a deficit of `2351.0`.
- Latest `train.csv` row was at `25,210,000` steps with `time/total_time=16577.1859` seconds. Replay diagnostics on that row showed `training/replay/alignrare_uniform_fraction=0.76171875`, `training/replay/alignrare_prioritized_fraction=0.23828125`, and no zero-priority fallback.

## Wall-clock comparison against baseline

Cancelled before completion at `04:36:42` SLURM runtime and about `25.2M` eval steps. Runtime was not the rejection driver; the candidate was stopped because evaluation coverage collapsed from a peak of `2435.0` at `18.9M` steps to `208.0` at `25.2M`, far below matched baseline coverage.

## Monitoring plan

Monitoring found no stderr errors and the run produced `train.csv`, `eval.csv`, skill trajectory plots, and wandb offline artifacts. The issue was behavioral: eval coverage sharply deteriorated during training.

Initial monitor artifact: `results/experiments/ant_csf_alignrare_60m_7723613/monitor_seed0_initial.json`.

## Decision

Rejected. Do not prepare seeds `1,2` and do not merge `codex/alignrare` into `codex/main`.

Rationale: alignrare did not reach 90% or 95% of the matched baseline final coverage before cancellation, and by `25.2M` steps it had collapsed to `208.0` unique states versus matched baseline `2559.0`. This is a severe CSF regression despite the intended 75% uniform replay mixture.
