# SF Disagreement Replay

## Hypothesis

CSF's successor-feature critic is a two-head ensemble. Disagreement across heads can proxy under-trained state, skill, action regions without using Ant coordinates, coverage fields, task bits, or environment-specific logic. This candidate samples replay batches from `0.75 * uniform + 0.25 * capped_disagreement_priority`.

Priority definition: current CSF `sf_state` parameters evaluate stored `(observation, latent z, action)` tuples from sampled replay rows. The scalar priority is `std(dot(SF_head, z))` across SF ensemble heads. Target SF parameters, sampled policy actions, Ant coordinates, and environment info fields are not used.

## Branch/worktree

- Branch: `codex/sfdisagree`
- Worktree: `/scratch/gpfs/EHAZAN/jl5824/misl-sfdisagree`

## Code changes

- `utils/datasets.py`: optional capped priority storage, uniform-priority mixture sampling, sampled index return, overwrite priority reset, and priority diagnostics.
- `agents/csf.py`: current-SF Q-head disagreement priority estimator plus opt-in replay priority config defaults that preserve uniform replay.
- `benchmark/engine.py`: CSF-only replay priority enablement and sampled-batch priority refresh after updates.
- `main_benchmark.py`: JSON agent config override CLI pass-through to the existing `RunConfig.agent_config_overrides`.
- `tests/test_replay_buffer_priority.py`: focused replay priority tests.
- `slurm/ant_csf_replay_sfdisagree_60m.sh`: dedicated seed-0 Ant-only CSF 60M script.

## Exact commands

```bash
git worktree add -b codex/sfdisagree /scratch/gpfs/EHAZAN/jl5824/misl-sfdisagree codex/main
uv run python -m unittest tests/test_replay_buffer_priority.py
CUDA_VISIBLE_DEVICES='' MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python -m unittest discover -s tests
CUDA_VISIBLE_DEVICES='' MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python main_benchmark.py --agents=csf --envs=ant --seeds=0 --train_steps=2 --seed_steps=1 --eval_interval=1 --eval_episodes=1 --save_dir=results/test_runs/smoke_sfdisagree --agent_config_overrides_json='{"batch_size":1,"replay_priority_mode":"sf_disagreement","replay_priority_uniform_prob":0.75,"replay_priority_cap":10.0,"replay_priority_epsilon":1e-6,"replay_priority_initial":1.0,"replay_priority_update_period":1}'
CUDA_VISIBLE_DEVICES='' MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python main_benchmark.py --agents=csf --envs=ant --seeds=0 --train_steps=2 --seed_steps=1 --eval_interval=1 --eval_episodes=1 --save_dir=results/test_runs/smoke_sfdisagree_period16 --agent_config_overrides_json='{"batch_size":1,"replay_priority_mode":"sf_disagreement","replay_priority_uniform_prob":0.75,"replay_priority_cap":10.0,"replay_priority_epsilon":1e-6,"replay_priority_initial":1.0,"replay_priority_update_period":16}'
CUDA_VISIBLE_DEVICES='' MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false uv run python main_benchmark.py --agents=csf --envs=ant --seeds=0 --train_steps=2 --seed_steps=1 --eval_interval=1 --eval_episodes=1 --save_dir=results/test_runs/smoke_sfdisagree_period64 --agent_config_overrides_json='{"batch_size":1,"replay_priority_mode":"sf_disagreement","replay_priority_uniform_prob":0.75,"replay_priority_cap":10.0,"replay_priority_epsilon":1e-6,"replay_priority_initial":1.0,"replay_priority_update_period":64}'
uv run python scripts/check_replay_slurm_script.py slurm/ant_csf_replay_sfdisagree_60m.sh
sbatch --test-only slurm/ant_csf_replay_sfdisagree_60m.sh
sbatch slurm/ant_csf_replay_sfdisagree_60m.sh
```

Smoke note: `goal.md` requires Ant-only scope while the repo AGENTS smoke includes Ant and HalfCheetah with CSF and METRA. For this branch, the local smoke is intentionally Ant-only CSF to obey the current experiment scope.

## SLURM job IDs

- `7735665`: submitted 2026-05-05 from `slurm/ant_csf_replay_sfdisagree_60m.sh`; cancelled during monitoring because it could not meet the 12h wall-clock gate.
- `7753120`: revised periodic-refresh job submitted 2026-05-06 from `slurm/ant_csf_replay_sfdisagree_60m.sh`; cancelled after first monitor because projected runtime was borderline and replay diagnostics were absent from train log rows.
- `7776507`: second revised periodic-refresh job submitted 2026-05-06 from `slurm/ant_csf_replay_sfdisagree_60m.sh`.
  - Final state: `TIMEOUT`.
  - Start: `2026-05-06T23:35:05`.
  - End: `2026-05-07T11:40:15`.
  - SLURM elapsed: `12:05:10`.

## Results

- Candidate attempt 1: `results/experiments/ant_csf_sfdisagree_60m_7735665`.
- Revised candidate attempt 2: `results/experiments/ant_csf_sfdisagree_60m_7753120`.
- Revised candidate attempt 3: `results/experiments/ant_csf_sfdisagree_60m_7776507`.
- Baseline: `results/experiments/ant_halfcheetah_60m_6677654/runs/ant/csf/seed_0/eval.csv`.

## SLURM logs

- Attempt 1: `results/slurm_logs/csf_ant_replay_sfdisagree_7735665_0.out`.
- Attempt 1: `results/slurm_logs/csf_ant_replay_sfdisagree_7735665_0.err`.
- Revised: pending, expected under `results/slurm_logs/csf_ant_replay_sfdisagree_7753120_0.out`.
- Revised: pending, expected under `results/slurm_logs/csf_ant_replay_sfdisagree_7753120_0.err`.
- Second revised: pending, expected under `results/slurm_logs/csf_ant_replay_sfdisagree_7776507_0.out`.
- Second revised: pending, expected under `results/slurm_logs/csf_ant_replay_sfdisagree_7776507_0.err`.

## Wandb offline

- Attempt 1: `results/experiments/ant_csf_sfdisagree_60m_7735665/runs/ant/csf/seed_0/wandb/offline-run-20260506_060545-islblr3e`, synced to `https://wandb.ai/joshua-lin/misl-in-jax/runs/islblr3e`.
- Attempt 2: `results/experiments/ant_csf_sfdisagree_60m_7753120/runs/ant/csf/seed_0/wandb/offline-run-20260506_140616-t0b8ul5m`, synced to `https://wandb.ai/joshua-lin/misl-in-jax/runs/t0b8ul5m`.
- Attempt 3: `results/experiments/ant_csf_sfdisagree_60m_7776507/runs/ant/csf/seed_0/wandb/offline-run-20260506_233523-94fylkj6`, synced to `https://wandb.ai/joshua-lin/misl-in-jax/runs/94fylkj6`.
- Entity: `joshua-lin`
- Project: `misl-in-jax`
- Sync status: synced.

## Metric table

| Metric | Baseline seed 0 | Attempt 3 seed 0 |
| --- | ---: | ---: |
| Last eval step | 60,000,000 | 47,400,000 |
| Final/last `evaluation/pretraining.num_unique_states` | 2856.0 | 13.0 |
| AUC | 139,997,800,000.0 | 43,663,450,000.0 |
| First 90% baseline final step | 19,100,000 | Not reached |
| First 95% baseline final step | 26,900,000 | Not reached |
| SLURM elapsed | TBD | 12:05:10 |
| Final `time/total_time` | TBD | 43,486.4293 sec |
| Throughput | TBD | 1090 env steps/s from `train.csv` |

Additional attempt-3 readout:

- Best observed coverage was `2470.0` at `16,700,000` steps, below the 90% baseline-final threshold `2570.4`.
- The run timed out before reaching 60M and ended with `13.0` unique states at `47.4M`.
- Matched baseline coverage at `47.4M` was `2491.0`, so final observed ratio was `0.52%`.

## Wall-clock comparison

Attempt 3 exceeded the 12h hard gate and timed out at `12:05:10`, while reaching only `47.4M` eval steps. It also failed the coverage gate, so it is rejected on both wall-clock and behavior.

## Monitoring

After submission, monitor every 15 minutes during the first runtime hour, then every 30 minutes until completion or failure. Check `squeue`, `sacct`, SLURM logs, stale/missing `train.csv` or `eval.csv`, non-finite CSV values, failed evals, runtime errors, throughput, and abnormal slowdowns.

Attempt 1 monitoring at ~7h55m runtime:

- SLURM: `7735665_0` running on `della-k17g2`.
- Progress: train step `17,270,000`, eval step `17,200,000`.
- Monitor output: no NaNs, no stale CSVs, no log error patterns.
- Throughput: ~`606.5` env steps/s, with `time/total_time=28473.13s` at `17.27M`.
- Baseline comparison: canonical seed 0 finished `60M` at `time/total_time=24800.52s`.
- Action: cancelled `7735665` because it had already exceeded baseline wall-clock at under one-third progress and could not finish under the 12h hard gate.

Debug action: changed the candidate from refreshing sampled-batch SF priorities every update to every 16 updates. This keeps the same 0.75 uniform / 0.25 capped current-SF disagreement sampler but reduces the extra SF inference overhead.

Attempt 2 first monitor at ~15m runtime:

- SLURM: `7753120_0` running on `della-k11g1`.
- Progress: train step `1,220,000`, eval step `1,200,000`.
- Monitor output: no NaNs, no stale CSVs, no log error patterns.
- Throughput: ~`1423.3` env steps/s, with `time/total_time=857.19s` at `1.22M`.
- Diagnostics issue: no replay diagnostic columns in `train.csv` because the periodic priority refresh did not align with every log row.
- Action: cancelled `7753120`; changed refresh cadence to every 64 updates and changed training logging to include the latest replay priority diagnostics on every train log row once available.

## Local validation

- Focused replay/CLI tests: passed.
- Full suite: passed with `CUDA_VISIBLE_DEVICES='' MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false`, `114 tests in 145.059s`.
- Revised full suite: passed with `CUDA_VISIBLE_DEVICES='' MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false`, `114 tests in 118.667s`.
- Second revised full suite: passed with `CUDA_VISIBLE_DEVICES='' MUJOCO_GL=egl XLA_PYTHON_CLIENT_PREALLOCATE=false`, `114 tests in 126.146s`.
- Smoke: passed under `results/test_runs/smoke_sfdisagree`; intentionally Ant-only CSF because `goal.md` supersedes the broader AGENTS smoke for this experiment.
- Revised smoke: passed under `results/test_runs/smoke_sfdisagree_period16`.
- Second revised smoke: passed under `results/test_runs/smoke_sfdisagree_period64`.
- SLURM script checker: passed.
- `sbatch --test-only`: passed; scheduler predicted job `7735664` start at `2026-05-07T03:30:50` on `della-k12g2`.
- Revised `sbatch --test-only`: passed; scheduler predicted job `7753106` start at `2026-05-07T15:00:28` on `della-k11g1`.
- Second revised `sbatch --test-only`: passed; scheduler predicted job `7776506` start at `2026-05-07T23:58:58` on `della-k18g3`.

## Decision

Rejected. Do not prepare seeds `1,2` and do not merge `codex/sfdisagree` into `codex/main`.

Rationale: attempt 1 was too slow, attempt 2 lacked useful logged diagnostics and still projected near the wall-clock limit, and attempt 3 timed out at `12:05:10` with final observed coverage `13.0` at `47.4M` steps. The method produced a transient coverage peak but collapsed badly and failed the hard wall-clock gate.
