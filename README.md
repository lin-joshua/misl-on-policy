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

Resume an existing benchmark directory without rerunning completed jobs:

```bash
uv run python main_benchmark.py \
  --save_dir=results/benchmark_YYYYMMDD_HHMMSS \
  --skip_existing
```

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
- `runs/<env>/<agent>/seed_<seed>/run_config.json`
- `runs/<env>/<agent>/seed_<seed>/agent_config.json`
- `runs/<env>/<agent>/seed_<seed>/train.csv`
- `runs/<env>/<agent>/seed_<seed>/eval.csv`
- `aggregate/coverage_curves.csv`
- `aggregate/final_metrics.csv`
- `plots/<env>__coverage.png`
- `plots/benchmark_grid.png`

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
