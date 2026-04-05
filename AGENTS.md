# AGENTS.md

## Repo Summary

This repository is a compact JAX/Flax research codebase for reinforcement learning on:

- OGBench online tasks
- OGBench offline datasets
- Minari-backed D4RL compatibility tasks

The paper-facing algorithm is Flow Q-Learning (FQL), and the currently verified runnable trainer in this checkout is `main_online.py`. That trainer now supports a generic online path across the supported agents instead of being hard-wired to CSF.

The dependency source of truth is:

- `pyproject.toml`
- `uv.lock`

`requirements.txt` is an exported compatibility file, not the primary dependency spec.

The environment is pinned to Python 3.12.

## Current Canonical Entry Point

Use `main_online.py` for runnable training in this checkout.

Typical setup:

```bash
uv sync
uv sync --extra dev
```

Typical smoke test:

```bash
uv run python main_online.py \
  --enable_wandb=0 \
  --env_name=online-ant-v0 \
  --train_steps=2 \
  --seed_steps=1 \
  --log_interval=1 \
  --eval_interval=1000 \
  --save_interval=1000 \
  --eval_episodes=1 \
  --video_episodes=0
```

Important status note:

- `README.md` is accurate that `main_online.py` is the verified entrypoint.
- The long command lists in `README.md` still refer to a historical `main.py` interface.
- There is no `main.py` in this checkout.

If you are building new functionality, treat `main_online.py` as current and `README`'s `main.py` examples as historical reference only.

## High-Level Runtime Flow

`main_online.py` does the following:

1. Defines absl flags and loads an agent config file with `ml_collections.config_flags.DEFINE_config_file`.
2. Creates an experiment directory and optionally starts W&B.
3. Builds `env`, `eval_env`, and `render_env` with `envs.online_env_utils.make_online_env`.
4. Builds an example transition and uses it to allocate a replay buffer.
5. Instantiates an agent from the registry in `agents/__init__.py`.
6. Runs an online RL loop:
   - random exploration until `seed_steps`
   - policy action sampling after seeding
   - `env.step`
   - replay insertion
   - minibatch sampling
   - `agent.update`
7. Periodically logs training metrics.
8. Periodically evaluates, renders videos, and logs coverage figures.
9. Periodically checkpoints agent parameters as pickle files.

## Generic Online Trainer Contract

`main_online.py` is the canonical generic online trainer for these agents:

- `csf`
- `metra`
- `fql`
- `ifql`
- `iql`
- `rebrac`
- `sac`

The current generic trainer contract is:

- every supported agent must expose `create(seed, example_batch, config)`
- every supported agent must expose `update(batch)`
- every supported agent must expose `sample_actions(observations, latents=None, seed=None, temperature=1.0)`
- latent agents additionally expose `sample_latents(batch_size, seed)`
- every supported agent declares two class-level capability flags:
  - `uses_latents`
  - `needs_next_actions`

The trainer uses those capability flags to:

- decide whether replay transitions include `latents`
- decide whether sampled batches include `next_actions`
- decide whether exploration and evaluation sample per-episode latents
- decide how coverage visualization is colored

Important boundaries:

- `main_online.py` still defaults to `--agent=agents/csf.py`
- `qrl.py` remains out of scope for the generic online trainer
- `README.md` still contains historical `main.py` commands; they are not the current runtime path

## File Map

### Top Level

- `README.md`: project overview, installation, smoke tests, historical reproduction commands
- `main_online.py`: current runnable training loop
- `pyproject.toml`: direct dependencies, Python version, ruff config
- `uv.lock`: locked dependency graph
- `requirements.txt`: exported requirements file
- `LICENSE`: license
- `assets/fql.png`: README figure

### Agents

- `agents/__init__.py`: agent registry used by `main_online.py`
- `agents/csf.py`: Contrastive Successor Features agent; default runtime path
- `agents/fql.py`: Flow Q-Learning implementation from the paper
- `agents/ifql.py`: implicit flow variant of IQL / IDQL
- `agents/iql.py`: Implicit Q-Learning
- `agents/rebrac.py`: ReBRAC / TD3+BC-style baseline
- `agents/sac.py`: Soft Actor-Critic
- `agents/metra.py`: METRA agent implementation, registered in the generic online trainer
- `agents/qrl.py`: Quasimetric RL implementation, present but not part of the generic online trainer

### Environments

- `envs/online_env_utils.py`: online environment creation, coverage wrappers, camera/render config
- `envs/env_utils.py`: `EpisodeMonitor`, `FrameStackWrapper`, offline env/dataset helper
- `envs/minari_utils.py`: Minari-backed D4RL compatibility loader

### Shared Utilities

- `utils/flax_utils.py`: `ModuleDict`, custom `TrainState`, checkpoint save/restore
- `utils/networks.py`: actor/value modules, goal-conditioned variants, flow vector field
- `utils/encoders.py`: IMPALA visual encoders and goal-conditioning helper
- `utils/datasets.py`: immutable dataset wrapper and mutable replay buffer
- `utils/evaluation.py`: evaluation loop, metric flattening, render collection
- `utils/log_utils.py`: W&B setup, CSV logging, video assembly, coverage visualization

### Cluster Launchers

- `submitit/submit_to_slurm_csf.py`
- `submitit/submit_to_slurm_visual_csf.py`

These are cluster-specific sweep launchers for CSF. They are research artifacts, not generic infra.

## What To Read First

For orientation:

1. `README.md`
2. `main_online.py`
3. `agents/csf.py`
4. `envs/online_env_utils.py`
5. `utils/flax_utils.py`
6. `utils/networks.py`
7. `utils/datasets.py`
8. `utils/evaluation.py`
9. `utils/log_utils.py`

If you care specifically about the paper algorithm, read `agents/fql.py` next.

If you are modifying a baseline, read the target agent file after `main_online.py`.

## Shared Architectural Patterns

### Config Loading

Agent config files are Python files with `get_config()` returning an `ml_collections.ConfigDict`.

`main_online.py` loads one config file via:

- `--agent=agents/csf.py`
- `--agent=agents/fql.py`
- etc.

Nested config overrides are passed as flags such as:

- `--agent.alpha=10`
- `--agent.encoder=impala_small`

### Core Model Abstractions

`utils/flax_utils.py` is central.

- `ModuleDict`: bundles named Flax modules into one callable tree
- `TrainState`: custom train state with `apply_loss_fn`, gradient stats, and `select(name)` helper
- `save_agent` / `restore_agent`: pickle-based checkpointing of full agent state dicts

All agents follow the same broad pattern:

- hold `rng`
- hold `network` as a `TrainState`
- hold frozen config
- declare `uses_latents` and `needs_next_actions`
- implement loss functions
- implement `update`
- implement `sample_actions`
- implement `create`

### Shared Network Primitives

`utils/networks.py` contains the reusable neural building blocks:

- `MLP`
- `Actor`
- `Value`
- `GCActor`
- `GCValue`
- `ActorVectorField`
- `LogParam`

Important distinctions:

- `Actor` is a standard Gaussian actor
- `GCActor` and `GCValue` are goal-conditioned / latent-conditioned
- `ActorVectorField` is the flow-matching primitive used by FQL and IFQL

### Visual Encoders

`utils/encoders.py` provides IMPALA-style CNN encoders:

- `impala`
- `impala_debug`
- `impala_small`
- `impala_large`

For visual tasks, the established recipe is:

- `--agent.encoder=impala_small`
- `--p_aug=0.5`
- `--frame_stack=3`

## Environment and Dataset Details

### Online Environments

`envs/online_env_utils.py` currently supports online env names matched by string patterns:

- names containing `humanoid`
- names containing `ant`
- names containing `cube`

It imports OGBench modules at runtime:

- `ogbench.online_locomotion`
- `ogbench.locomaze`
- `ogbench.manipspace`

Behavior by env family:

- ant/humanoid: use `render_mode='rgb_array'`, `camera_name='back'`
- ant: also sets `terminate_when_unhealthy=False`
- cube visual envs: set image size, defaulting to 64x64 unless overridden
- cube envs: disable `visualize_info`

### Coverage Tracking

Coverage is important in this repo.

`CoverageWrapper` extracts coordinates from `info` and stores them under `coverage_coords`.

Current regexes:

- locomotion: `.*position`
- cube: `.*privileged/block_\d+_pos.*`

`EpisodeMonitor` then:

- accumulates rewards and lengths
- stores total timesteps
- computes `state_coverage` by counting unique rounded coverage coordinates
- adds `normalized_return` when the wrapped env exposes `get_normalized_score`

`coord_rounding_decimals` directly affects the logged coverage metric.

### Frame Stacking

`FrameStackWrapper` concatenates frames along the last axis.

This affects:

- observation shape
- encoder input channel count
- any code that assumes raw image channel count

### Offline Dataset Helpers

`envs/env_utils.make_env_and_datasets` supports offline paths, but there is no top-level offline trainer script in this checkout.

Supported offline sources:

- OGBench `singletask` environments via `ogbench.make_env_and_datasets`
- Minari-backed antmaze compatibility tasks
- Minari-backed adroit compatibility tasks

`envs/minari_utils.py` does the following:

- maps legacy D4RL-style names to Minari dataset IDs
- downloads datasets on first use
- flattens dict observations when needed
- wraps envs with normalized-score support when metadata exists
- converts episodes into the repo's transition format

Important data behavior:

- AntMaze rewards are shifted by `-1.0`
- offline helper clips actions into `[-1 + eps, 1 - eps]`

## Replay Buffer and Batching

`utils/datasets.py` provides both immutable datasets and the mutable replay buffer.

Key behaviors:

- replay buffers are allocated from an example transition structure
- minibatches are sampled with NumPy random indexing
- image augmentation is optional and only applied when `p_aug` is set
- augmentation is random crop with edge padding
- `return_next_actions` is enabled by the trainer only for agents whose class sets `needs_next_actions=True`

If you change replay fields, keep the example transition, replay storage, and sampled batch consumers aligned.

## Evaluation, Logging, and Artifacts

### Evaluation

`utils/evaluation.py` runs evaluation rollouts and optionally video rollouts.

Important details:

- it wraps `agent.sample_actions` with RNG splitting
- latent agents sample per-episode latents during evaluation when `agent.uses_latents` is true
- it collects scalar stats from the final `info` dict of each eval episode
- it collects raw trajectory data for coverage visualization
- it renders via `render_env`, optionally setting simulator state from `qpos` and `qvel`

### Coverage Visualization

`utils/log_utils.get_coverage_fig` colors trajectories by latent when latents are present.

For non-latent agents it falls back to a fixed neutral trajectory color, so coverage logging is safe across the supported generic online agents.

### W&B and CSV Logging

`main_online.py` writes into:

- `<save_dir>/<wandb_run_group>/<exp_name>/flags.json`
- `<save_dir>/<wandb_run_group>/<exp_name>/train.csv`
- `<save_dir>/<wandb_run_group>/<exp_name>/eval.csv`
- `<save_dir>/<wandb_run_group>/<exp_name>/params_<step>.pkl`

Important logging details:

- `save_dir` is always extended with `wandb_run_group` and `exp_name`
- W&B is enabled by default
- W&B mode defaults to `offline`
- `CsvLogger` fixes the CSV header on the first write and excludes W&B media objects

If you add new metrics after the first write, they will not appear in the CSV header automatically.

### Checkpoints

`restore_agent` expects:

- `restore_path` to be a glob resolving to exactly one directory
- `restore_epoch` to specify the checkpoint suffix

It then loads:

- `params_<restore_epoch>.pkl`

## Current Agent Wiring Status

This is the current runtime status:

- `csf`: supported by the generic online trainer
- `metra`: supported by the generic online trainer
- `fql`: supported by the generic online trainer
- `ifql`: supported by the generic online trainer
- `iql`: supported by the generic online trainer
- `rebrac`: supported by the generic online trainer via `needs_next_actions=True` and internal actor scheduling
- `sac`: supported by the generic online trainer
- `qrl`: implemented in-tree but not part of the generic online trainer

If you are adding another online agent, align it with the generic contract rather than adding new `agent_name` branches in the trainer.

## Modification Guidance

### If You Are Changing an Existing Agent

Prefer to keep the change inside the target agent file plus shared utilities it directly depends on.

Typical scope:

- algorithm losses in `agents/<name>.py`
- shared network changes in `utils/networks.py`
- encoder changes in `utils/encoders.py`

### If You Are Adding a New Agent to the Online Trainer

Before claiming it works, verify all of these:

- `create` signature matches the trainer
- capability flags are correct
- replay buffer schema matches agent batch needs
- action sampling path is correct
- evaluation path is correct
- coverage plotting is supported for both latent and non-latent trajectories
- any target-network or extra-batch-field needs are wired

### If You Are Building Offline Training

Do not assume a missing `main.py` exists elsewhere.

The likely starting point is:

- `envs.env_utils.make_env_and_datasets`
- one or more existing agent files
- a new top-level trainer script

### If You Are Touching Submitit Scripts

Treat them as hard-coded research launchers.

They currently:

- assume specific Princeton-style cluster hostnames
- set cluster-specific paths, accounts, and environment variables
- invoke `main_online.py`
- include destructive `rm -rf` of log directories inside the job command

Do not generalize from them without checking the target cluster environment.

## Recommended Verification Strategy

There are no formal tests in this repository right now.

Use small smoke tests after meaningful changes.

Good default verification for training-loop changes:

```bash
uv run python main_online.py \
  --enable_wandb=0 \
  --env_name=online-ant-v0 \
  --train_steps=2 \
  --seed_steps=1 \
  --log_interval=1 \
  --eval_interval=1000 \
  --save_interval=1000 \
  --eval_episodes=1 \
  --video_episodes=0
```

Good default verification for visual-path changes:

```bash
uv run python main_online.py \
  --enable_wandb=0 \
  --env_name=visual-cube-single-singletask-task1-v0 \
  --train_steps=2 \
  --seed_steps=1 \
  --log_interval=1 \
  --eval_interval=1000 \
  --save_interval=1000 \
  --eval_episodes=1 \
  --video_episodes=0 \
  --frame_stack=3 \
  --p_aug=0.5 \
  --agent.encoder=impala_small
```

If you change capability-gated behavior, rerun at least one latent eval-enabled smoke test and one non-latent eval-enabled smoke test so coverage plotting and evaluation both stay generic.

## Small Repo Conventions

- Use `uv` for installs and execution.
- Keep changes surgical; this is a small research repo, not a framework.
- Prefer existing shared modules over adding parallel abstractions.
- Preserve JAX/Flax patterns already used here.
- Do not assume README paper commands are directly runnable in this checkout.
- Verify runtime claims with smoke tests, not just imports.
