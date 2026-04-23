# MISL Pretraining Benchmark

This repository is a minimal JAX/Flax benchmark for comparing unsupervised pretraining agents on the state-coverage suite from the CSF paper and follow-up MISL work.

The public entrypoint is `main_benchmark.py`. It runs a matrix of `(agent, environment, seed)` jobs, writes per-run `eval.csv` files, aggregates the results across seeds, and generates the coverage plots automatically.

## Scope

Supported benchmark environments:

- `ant`
- `half_cheetah`
- `quadruped`
- `humanoid`
- `kitchen`
- `robobin`

Supported agents:

- `csf`
- `metra`
- `fql`
- `ifql`
- `iql`
- `ppo` (on-policy, currently for vector-observation MuJoCo environments such as `ant` and `half_cheetah`)
- `rebrac`
- `sac`

Default benchmark run:

- agents: `csf,metra`
- suite: all six environments
- seeds: `0,1,2`

The benchmark now uses the vendored custom CSF environment stack for all six benchmark environments. There is no runtime dependency on a sibling `contrastive-successor-features` checkout.

## Installation

The repo is pinned to Python 3.12.

```bash
uv sync
uv sync --extra dev
```

## Running Benchmarks

Run the default benchmark:

```bash
uv run python main_benchmark.py
```

This is equivalent to:

```bash
uv run python main_benchmark.py \
  --agents=csf,metra \
  --envs=ant,half_cheetah,quadruped,humanoid,kitchen,robobin \
  --seeds=0,1,2
```

Run a subset of agents and environments:

```bash
uv run python main_benchmark.py \
  --agents=csf,metra,fql \
  --envs=ant,humanoid,kitchen \
  --seeds=0,1,2
```

Run PPO on the MuJoCo state environments with the dedicated on-policy runner:

```bash
uv run python main_ppo.py \
  --envs=ant,half_cheetah \
  --seeds=0,1,2
```

Run benchmark jobs in parallel on one host:

```bash
uv run python main_benchmark.py \
  --launcher=local \
  --max_concurrent_runs=2 \
  --agents=csf,metra \
  --envs=ant,half_cheetah \
  --seeds=0,1
```

Pin local workers to specific GPUs:

```bash
uv run python main_benchmark.py \
  --launcher=local \
  --max_concurrent_runs=4 \
  --devices=0,1 \
  --agents=csf,metra \
  --envs=ant,half_cheetah \
  --seeds=0,1
```

Use an environment suite:

```bash
uv run python main_benchmark.py \
  --suite=locomotion \
  --agents=csf,metra
```

Run a quick smoke benchmark:

```bash
uv run python main_benchmark.py \
  --agents=csf,metra \
  --envs=ant,half_cheetah \
  --seeds=0,1 \
  --train_steps=2 \
  --seed_steps=1 \
  --eval_interval=1 \
  --eval_episodes=1
```

Enable Weights & Biases logging for the benchmark runs:

```bash
uv run python main_benchmark.py \
  --agents=csf,metra \
  --envs=ant,half_cheetah \
  --seeds=0,1 \
  --train_steps=2 \
  --seed_steps=1 \
  --eval_interval=1 \
  --eval_episodes=1 \
  --wandb \
  --wandb_project=misl-working \
  --wandb_entity=alexa-princeton
```

`wandb` logging is optional. CSV logs under each run directory remain the canonical inputs for aggregation and plotting.

Re-aggregate and redraw plots from an existing benchmark directory:

```bash
uv run python main_benchmark.py \
  --plot_only \
  --save_dir=results/experiments/defaults_YYYYMMDD_HHMMSS
```

`--plot_only` reads the saved benchmark manifest and job matrix, writes partial aggregate CSVs and plots for completed runs, and exits non-zero if any expected runs are missing, empty, or incomplete.

Resume an existing benchmark directory without rerunning completed jobs:

```bash
uv run python main_benchmark.py \
  --save_dir=results/experiments/defaults_YYYYMMDD_HHMMSS \
  --skip_existing
```

Submit a SLURM job array:

```bash
uv run python main_benchmark.py \
  --launcher=slurm \
  --submit_only \
  --max_concurrent_runs=8 \
  --slurm_partition=gpu \
  --slurm_time=04:00:00 \
  --slurm_cpus_per_task=4 \
  --slurm_gpus_per_task=1 \
  --agents=csf,metra \
  --envs=ant,half_cheetah \
  --seeds=0,1,2
```

After the array finishes, collect outputs and redraw plots with `--plot_only`.

Use the provided SLURM array script for the default Princeton cluster setup:

```bash
sbatch scripts/pretrain_default_array.sh
```

Run the dedicated Ant and HalfCheetah sweep end-to-end:

```bash
uv sync
uv sync --extra dev
uv run python utils/precompute_state_normalizer_presets.py \
  --envs=ant,half_cheetah \
  --overwrite
sbatch scripts/pretrain_ant_halfcheetah_array.sh
```

The short/medium/long Ant/HalfCheetah SLURM launchers now dispatch PPO runs through `main_ppo.py` and keep the off-policy agents on `main_benchmark.py`.

The dedicated launcher is GPU-only. It exports `JAX_PLATFORMS=cuda`, uses EGL for headless MuJoCo rendering, and exits immediately if JAX does not see a GPU backend.

When the array finishes, redraw aggregate CSVs and plots from the saved manifest:

```bash
uv run python main_benchmark.py \
  --plot_only \
  --save_dir=results/experiments/ant_halfcheetah_<slurm_array_job_id>
```

The launcher writes cluster logs to `results/slurm_logs/ant_halfcheetah_<slurm_job_id>.out` and `.err`.

For this sweep the runtime path is:

1. Generate or refresh the state-normalizer presets for `ant` and `half_cheetah`.
2. Submit `scripts/pretrain_ant_halfcheetah_array.sh`, which launches one `(agent, env, seed)` per SLURM array task.
3. Each run auto-loads `presets/state_normalizers/<env>.npz`, writes the resolved stats to `observation_normalizer.json`, then trains through `main_benchmark.py`.
4. Re-run `main_benchmark.py --plot_only` on the saved benchmark directory after the array completes.

## CSF-PPO Ablations

`csf_ppo` keeps a single agent id. The replay and warm-start ablations are exposed through the existing `agent_config_overrides` plumbing used by the launcher/job materialization path.

Example override bundles:

```python
replay_only = {
    'aux_replay_mode': 'uniform',
    'aux_replay_min_size': 4096,
    'aux_repr_updates_per_rollout': 1,
    'aux_sf_updates_per_rollout': 1,
}

replay_with_coverage_priority = {
    **replay_only,
    'aux_replay_mode': 'coverage_priority',
    'aux_replay_priority_alpha': 0.5,
    'aux_replay_priority_epsilon': 1.0,
}

replay_with_warm_start = {
    **replay_only,
    'warm_start_steps': 20_000,
    'warm_start_policy': 'random',
}

replay_warm_start_large_aux_schedule = {
    **replay_with_warm_start,
    'aux_repr_updates_per_rollout': 4,
    'aux_sf_updates_per_rollout': 4,
    'aux_replay_batch_size': 512,
}
```

With `aux_replay_mode='none'`, CSF-PPO keeps the original rollout-only joint `repr`/`sf`/PPO update path. With `aux_replay_mode='uniform'` or `'coverage_priority'`, PPO remains on-policy while `repr` and `sf` train exclusively from the auxiliary replay buffer.

## CLI

Public flags:

- `--agents`
- `--suite`
- `--envs`
- `--seeds`
- `--train_steps`
- `--seed_steps`
- `--eval_interval`
- `--eval_episodes`
- `--save_dir`
- `--skip_existing`
- `--plot_only`
- `--launcher`
- `--max_concurrent_runs`
- `--devices`
- `--submit_only`
- `--slurm_partition`
- `--slurm_time`
- `--slurm_cpus_per_task`
- `--slurm_gpus_per_task`
- `--slurm_account`
- `--slurm_mem`
- `--wandb`
- `--wandb_project`
- `--wandb_entity`
- `--wandb_group`
- `--wandb_tags`
- `--wandb_mode`

`--envs` overrides `--suite`.

If `--save_dir` is omitted, the benchmark is written under `results/benchmark_<timestamp>`.

## Benchmark Defaults

The registry in `benchmark/registry.py` owns the benchmark configuration.

Environment defaults:

- `ant`: custom CSF MuJoCo state observations, 200-step episodes
- `half_cheetah`: custom CSF MuJoCo state observations, 200-step episodes
- `quadruped`: image observations, `frame_stack=3`, `encoder=impala_small`, 200-step episodes
- `humanoid`: image observations, `frame_stack=3`, `encoder=impala_small`, 200-step episodes
- `kitchen`: image observations, `frame_stack=3`, `encoder=impala_small`, 50-step episodes
- `robobin`: image observations, `frame_stack=3`, `encoder=impala_small`, 200-step episodes

Default latent dimensions:

- CSF: `ant=2`, `half_cheetah=2`, `quadruped=4`, `humanoid=8`, `kitchen=4`, `robobin=9`
- METRA: `ant=2`, `half_cheetah=16`, `quadruped=4`, `humanoid=2`, `kitchen=24`, `robobin=9`

Non-latent agents ignore the latent-dimension defaults.

State-normalizer defaults:

- `ant` and `half_cheetah` automatically load `presets/state_normalizers/<env>.npz`
- image environments keep raw pixel observations unchanged

CSF and METRA defaults now follow the paper-style online update ratios, applied continuously during training rather than in one burst after each collection round:

- `ant` and `half_cheetah`: 8 trajectories per round, 200-step horizon, 1600 environment steps per round, 50 gradient updates per round
- `quadruped` and `humanoid`: 1600 environment steps per round, 200 gradient updates per round
- `kitchen`: 400 environment steps per round, 100 gradient updates per round
- `robobin`: 2000 environment steps per round, 100 gradient updates per round

Benchmark collection/evaluation workers use Gymnasium's async vector backend by default when `parallel_workers > 1`.

CSF and METRA network defaults:

- `repr`, `pi`, and value/SF MLPs use width `1024`
- the default stack is one hidden layer plus output
- activations match the paper defaults: `relu` for representation/value networks and `tanh` for the actor

## Metrics

Per-run evaluation logs:

- `evaluation/pretraining.num_trajectories`
- `evaluation/pretraining.avg_trajectory_length`
- `evaluation/pretraining.num_states`
- `evaluation/pretraining.num_unique_states`
- `evaluation/pretraining.success_rate` for RoboBin
- `evaluation/pretraining.kitchen.<task_name>`
- `evaluation/pretraining.kitchen.total_completed_tasks`

Coverage semantics:

- `ant`, `quadruped`, `humanoid`: floor-binned 2D coverage over `(x, y)`
- `half_cheetah`: floor-binned 1D coverage over `x`
- `kitchen`: per-task completion coverage
- `robobin`: rounded 9D state coverage plus success rate

Primary plotted metric by environment:

- locomotion and RoboBin: raw `evaluation/pretraining.num_unique_states`
- Kitchen: raw `evaluation/pretraining.kitchen.total_completed_tasks`

RoboBin also gets a success-rate subplot.

## Outputs

Each benchmark directory contains:

- `manifest.json`
- `job_matrix.json`
- `launcher_state.json`
- `runs/<env>/<agent>/seed_<seed>/run_config.json`
- `runs/<env>/<agent>/seed_<seed>/agent_config.json`
- `runs/<env>/<agent>/seed_<seed>/observation_normalizer.json`
- `runs/<env>/<agent>/seed_<seed>/train.csv`
- `runs/<env>/<agent>/seed_<seed>/eval.csv`
- `runs/<env>/<agent>/seed_<seed>/wandb_run.json` when `--wandb` is enabled
- `runs/<env>/<agent>/seed_<seed>/launcher.stdout.log`
- `runs/<env>/<agent>/seed_<seed>/launcher.stderr.log`
- `aggregate/coverage_curves.csv`
- `aggregate/final_metrics.csv`
- `plots/<env>__coverage.png`
- `plots/benchmark_grid.png`
- `plots/state_coverage_vs_env_steps.png`

SLURM submissions additionally materialize:

- `slurm_array_jobs.json`
- `slurm_array_runner.py`
- `slurm_logs/slurm-<job>_<task>.out`
- `slurm_logs/slurm-<job>_<task>.err`

`coverage_curves.csv` stores the mean and standard deviation over seeds at each logged evaluation step.

## Testing

Run the test suite with:

```bash
uv run python -m unittest discover -s tests
```

The test suite covers:

- registry defaults
- env construction for all six benchmark envs
- metric aggregation
- a small end-to-end `main_benchmark.py` smoke run with automatic plotting
