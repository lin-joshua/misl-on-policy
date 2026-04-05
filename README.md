# MISL Pretraining Benchmark

This repository is a minimal JAX/Flax benchmark for comparing unsupervised pretraining agents on the state-coverage suite from the CSF paper and follow-up MISL work.

The public entrypoint is [`main_benchmark.py`](/Users/joshualin/Projects/misl-in-jax/main_benchmark.py). It runs a matrix of `(agent, environment, seed)` jobs, writes per-run `eval.csv` files, aggregates the results across seeds, and generates the coverage plots automatically.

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
- `rebrac`
- `sac`

Default benchmark run:

- agents: `csf,metra`
- suite: all six environments
- seeds: `0,1,2`

The environment code for Kitchen and RoboBin is vendored into this repo. There is no longer a dependency on a sibling `contrastive-successor-features` checkout.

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

Re-aggregate and redraw plots from an existing benchmark directory:

```bash
uv run python main_benchmark.py \
  --plot_only \
  --save_dir=results/benchmark_YYYYMMDD_HHMMSS
```

`--plot_only` reads the saved benchmark manifest and job matrix, writes partial aggregate CSVs and plots for completed runs, and exits non-zero if any expected runs are missing, empty, or incomplete.

Resume an existing benchmark directory without rerunning completed jobs:

```bash
uv run python main_benchmark.py \
  --save_dir=results/benchmark_YYYYMMDD_HHMMSS \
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
sbatch scripts/pretrain/slurm_default_benchmark_array.sh
```

The script at [`scripts/pretrain/slurm_default_benchmark_array.sh`](/Users/joshualin/Projects/misl-in-jax/scripts/pretrain/slurm_default_benchmark_array.sh):

- uses one array task per `(env, agent, seed)` run, which is a better fit than one large multi-GPU job because the 36 runs are independent and each run uses one GPU
- submits `#SBATCH --array=0-35%8`, so at most eight runs are active at once
- writes benchmark outputs under `results/benchmark_default_slurm_<array_job_id>/`
- writes scheduler logs under `logs/slurm/`
- prints the exact `--plot_only` collect command in task `0`'s SLURM log

`#SBATCH --cpus-per-task`, `#SBATCH --gres=gpu:1`, and `#SBATCH --time` apply to each array task, not to the array as a whole.

The checked-in script is cluster-specific and currently assumes:

- account: `eladgroup`
- partition: `pli`
- `4` CPUs per task
- `1` GPU per task
- wall time: `24:00:00`
- working directory: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`

Adjust those `#SBATCH` lines before submission if your cluster or allocation differs.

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

`--envs` overrides `--suite`.

If `--save_dir` is omitted, the benchmark is written under `results/benchmark_<timestamp>`.

## Benchmark Defaults

The registry in [`benchmark/registry.py`](/Users/joshualin/Projects/misl-in-jax/benchmark/registry.py) owns the benchmark configuration.

Environment defaults:

- `ant`: state observations, 200-step episodes
- `half_cheetah`: state observations, 200-step episodes
- `quadruped`: image observations, `frame_stack=3`, `encoder=impala_small`, 200-step episodes
- `humanoid`: image observations, `frame_stack=3`, `encoder=impala_small`, 200-step episodes
- `kitchen`: image observations, `frame_stack=3`, `encoder=impala_small`, 50-step episodes
- `robobin`: image observations, `frame_stack=3`, `encoder=impala_small`, 200-step episodes

Default latent dimensions:

- CSF: `ant=2`, `half_cheetah=2`, `quadruped=4`, `humanoid=8`, `kitchen=4`, `robobin=9`
- METRA: `ant=2`, `half_cheetah=16`, `quadruped=4`, `humanoid=2`, `kitchen=24`, `robobin=9`

Non-latent agents ignore the latent-dimension defaults.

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
- `runs/<env>/<agent>/seed_<seed>/train.csv`
- `runs/<env>/<agent>/seed_<seed>/eval.csv`
- `runs/<env>/<agent>/seed_<seed>/launcher.stdout.log`
- `runs/<env>/<agent>/seed_<seed>/launcher.stderr.log`
- `aggregate/coverage_curves.csv`
- `aggregate/final_metrics.csv`
- `plots/<env>__coverage.png`
- `plots/benchmark_grid.png`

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
