# AGENTS.md

## Repo Summary

This repository is a benchmark-only JAX/Flax codebase for comparing unsupervised pretraining algorithms on the CSF-style state-coverage suite.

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

The public runtime entrypoint is [`main_benchmark.py`](./main_benchmark.py).

## Current Canonical Entry Point

Use `main_benchmark.py` for all documented runs.

Typical setup:

```bash
uv sync
uv sync --extra dev
```

Typical smoke test:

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

Important status notes:

- The benchmark runner is the only documented entrypoint.
- The repo no longer depends on a sibling `contrastive-successor-features` checkout.
- Kitchen and RoboBin support is vendored into this repo and runs on the pinned Python 3.12 stack via the DM backend.

## High-Level Runtime Flow

`main_benchmark.py` does the following:

1. Resolves the requested agents, environments, and seeds from [`benchmark/registry.py`](./benchmark/registry.py).
2. Writes a benchmark manifest under the chosen results directory.
3. Launches one isolated single-run job per `(agent, env, seed)` through its internal single-run mode.
4. Each run writes `train.csv`, `eval.csv`, and config JSON into `runs/<env>/<agent>/seed_<seed>/`.
5. After the run matrix completes, the benchmark aggregator writes aggregate CSVs and coverage plots.

## File Map

### Top Level

- `main_benchmark.py`: benchmark orchestrator and internal single-run launcher
- `README.md`: user-facing benchmark documentation
- `pyproject.toml`: direct dependencies and Python version
- `uv.lock`: locked dependency graph

### Benchmark Core

- `benchmark/registry.py`: benchmark agent/env registry and default settings
- `benchmark/engine.py`: single-run training loop
- `benchmark/aggregate.py`: seed aggregation over `eval.csv`
- `benchmark/plotting.py`: per-env and combined benchmark plots

### Agents

- `agents/__init__.py`: agent registry
- `agents/csf.py`
- `agents/metra.py`
- `agents/fql.py`
- `agents/ifql.py`
- `agents/iql.py`
- `agents/rebrac.py`
- `agents/sac.py`

### Environments

- `envs/online_env_utils.py`: benchmark environment factory
- `envs/env_utils.py`: `EpisodeMonitor` and `FrameStackWrapper`
- `envs/custom_dmc_tasks/`: vendored DMC wrappers for Quadruped and Humanoid
- `envs/lexa/`: local Kitchen and RoboBin adapters
- `envs/mujoco/`: remaining MuJoCo helpers and assets used by the benchmark suite
- `d4rl/kitchen/`: vendored Kitchen stack
- `lexa_envs/`: vendored benchmark wrappers
- `metaworld/`: vendored minimal MetaWorld subset used by RoboBin

### Shared Utilities

- `utils/datasets.py`: replay buffer
- `utils/evaluation.py`: eval rollouts and scalar extraction
- `utils/flax_utils.py`: train-state and checkpoint helpers
- `utils/networks.py`: shared policy/value modules
- `utils/encoders.py`: image encoders
- `utils/pretraining_metrics.py`: env-specific coverage/task metrics
- `utils/log_utils.py`: CSV logger

## What To Read First

For orientation:

1. `README.md`
2. `main_benchmark.py`
3. `benchmark/registry.py`
4. `benchmark/engine.py`
5. `envs/online_env_utils.py`
6. `utils/pretraining_metrics.py`
7. `utils/evaluation.py`

If you care about a specific algorithm, read the target agent file after `benchmark/engine.py`.

## Benchmark Contracts

### Agent Contract

Every benchmarkable agent must expose:

- `create(seed, example_batch, config)`
- `update(batch)`
- `sample_actions(observations, latents=None, seed=None, temperature=1.0)`

Latent agents additionally expose:

- `sample_latents(batch_size, seed)`

Every supported agent declares:

- `uses_latents`
- `needs_next_actions`

The benchmark engine uses those flags to decide:

- whether replay transitions include `latents`
- whether sampled batches include `next_actions`
- whether per-episode latents are sampled during training and evaluation

### Environment Contract

Every benchmark environment must emit standardized per-step coverage info:

- `coordinates`
- `next_coordinates`
- `coverage_coords`

Coverage semantics are defined in [`utils/pretraining_metrics.py`](./utils/pretraining_metrics.py):

- `ant`, `quadruped`, `humanoid`: floor-binned `(x, y)` coverage
- `half_cheetah`: floor-binned `x` coverage
- `kitchen`: per-task completion coverage
- `robobin`: rounded 9D coverage plus success rate

## Benchmark Defaults

The registry owns the benchmark defaults.

Important built-in defaults:

- default agents: `csf,metra`
- default suite: all six benchmark environments
- image envs automatically use `frame_stack=3` and `encoder=impala_small`
- CSF and METRA latent dimensions are set per environment in the registry

## Verification

Run the full test suite with:

```bash
uv run python -m unittest discover -s tests
```

Good smoke benchmark:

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

## Repo Conventions

- Use `uv` for installs and execution.
- Prefer extending the benchmark registry over adding ad hoc CLI branches.
- Keep the runnable surface benchmark-focused.
- Preserve the standardized coverage info contract for any new benchmark env.
- Ensure that all smoke/test runs generate results located in `results/test_runs/`. 
