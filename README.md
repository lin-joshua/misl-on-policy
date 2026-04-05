<div align="center">

<div id="user-content-toc" style="margin-bottom: 50px">
  <ul align="center" style="list-style: none;">
    <summary>
      <h1>Flow Q-Learning</h1>
      <br>
      <h2><a href="https://arxiv.org/abs/2502.02538">Paper</a> &emsp; <a href="https://seohong.me/projects/fql/">Project page</a></h2>
    </summary>
  </ul>
</div>

<img src="assets/fql.png" width="80%">

</div>

## Overview

This repository is a compact JAX/Flax RL codebase centered on the generic online trainer
[`main_online.py`](./main_online.py).

The verified runnable path in this checkout is online pretraining with:

- CSF
- METRA
- FQL
- IFQL
- IQL
- ReBRAC
- SAC

The trainer supports both the current OGBench online environments and the legacy pretraining
environment names used to reproduce the coverage-style unsupervised pretraining metrics from
`../contrastive-successor-features/`.

## Current Status

- Canonical entrypoint: `uv run python main_online.py`
- Dependency source of truth: `pyproject.toml` and `uv.lock`
- Python version: 3.12
- `requirements.txt` is an exported compatibility file, not the primary dependency spec
- The historical `main.py` interface is not present in this checkout
- Pretraining evaluation now logs batch-level `evaluation/pretraining.*` metrics in `eval.csv`

## Installation

Install the locked runtime environment:

```bash
uv sync
```

Install the development tools as well:

```bash
uv sync --extra dev
```

## Environment Support

### OGBench online environments

The current trainer supports the OGBench online families handled by
[`envs/online_env_utils.py`](./envs/online_env_utils.py):

- `online-ant-v0`
- `online-humanoid-v0`
- cube / visual cube environments such as `cube-single-singletask-task1-v0` and `visual-cube-single-singletask-task1-v0`

### Legacy CSF pretraining environments

These names were added to reproduce the sibling CSF pretraining metric semantics:

- Runnable in the pinned environment:
  - `legacy-ant-v0`
  - `legacy-half-cheetah-v0`
  - `legacy-dmc-humanoid-v0`
  - `legacy-dmc-quadruped-v0`
- Wired but dependency-gated:
  - `legacy-kitchen-v0`
  - `legacy-robobin-image-v0`

`legacy-kitchen-v0` and `legacy-robobin-image-v0` rely on the sibling checkout
`../contrastive-successor-features/lexa` plus older runtime dependencies such as `mujoco_py`.
If those dependencies are not available, the environment constructor raises a clear `ImportError`.

## Pretraining Metrics

Evaluation now computes pretraining metrics over the full batch of evaluation trajectories instead
of averaging the old per-episode `state_coverage` number.

Public metric keys:

- `evaluation/pretraining.num_trajectories`
- `evaluation/pretraining.avg_trajectory_length`
- `evaluation/pretraining.num_states`
- `evaluation/pretraining.num_unique_states`
- `evaluation/pretraining.success_rate` for RoboBin
- `evaluation/pretraining.kitchen.<task_name>`
- `evaluation/pretraining.kitchen.total_completed_tasks`

Environment-specific coverage semantics:

- `online-ant-v0`, `online-humanoid-v0`, `legacy-ant-v0`, `legacy-dmc-humanoid-v0`, `legacy-dmc-quadruped-v0`:
  floor-binned 2D state coverage over `(x, y)`
- `legacy-half-cheetah-v0`:
  floor-binned 1D state coverage over `x`
- cube environments:
  rounded coverage over concatenated privileged block positions
- `legacy-kitchen-v0`:
  task completion coverage over the six kitchen subtasks
- `legacy-robobin-image-v0`:
  9D rounded-state coverage plus success rate

The old CSF metric names such as `MjNumUniqueCoords` and `KitchenOverall` are preserved only as an
internal alias map for notebook-side comparisons. The trainer logs the repo-local names above.

## Running Pretraining

### Smoke tests

State-based locomotion smoke:

```bash
uv run python main_online.py \
  --enable_wandb=0 \
  --agent=agents/csf.py \
  --env_name=online-ant-v0 \
  --train_steps=2 \
  --seed_steps=1 \
  --log_interval=1 \
  --eval_interval=1000 \
  --save_interval=1000 \
  --eval_episodes=1 \
  --video_episodes=0
```

Visual environment smoke:

```bash
uv run python main_online.py \
  --enable_wandb=0 \
  --agent=agents/csf.py \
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

Legacy CSF-style smoke:

```bash
uv run python main_online.py \
  --enable_wandb=0 \
  --agent=agents/csf.py \
  --env_name=legacy-ant-v0 \
  --train_steps=2 \
  --seed_steps=1 \
  --log_interval=1 \
  --eval_interval=2 \
  --save_interval=1000 \
  --eval_episodes=2 \
  --video_episodes=0
```

### Generic launcher

All supported algorithms use the same trainer. The main change is the config file passed to
`--agent`.

```bash
uv run python main_online.py \
  --agent=agents/csf.py \
  --enable_wandb=0 \
  --wandb_run_group=pretrain \
  --env_name=legacy-ant-v0 \
  --seed=0 \
  --train_steps=1000000 \
  --seed_steps=10000 \
  --log_interval=10000 \
  --eval_interval=100000 \
  --save_interval=100000 \
  --eval_episodes=48 \
  --video_episodes=0
```

Supported agent config files:

- `agents/csf.py`
- `agents/metra.py`
- `agents/fql.py`
- `agents/ifql.py`
- `agents/iql.py`
- `agents/rebrac.py`
- `agents/sac.py`

Latent methods:

- CSF and METRA sample one latent per episode automatically during training and evaluation
- Use `--agent.latent_dim=...` when you want to match a specific benchmark setup

Visual methods:

- For OGBench visual tasks, use `--frame_stack=3 --p_aug=0.5 --agent.encoder=impala_small`
- For the legacy DMC image environments, the current benchmark scripts use `--frame_stack=3 --agent.encoder=impala_small`

### Example commands by algorithm

CSF:

```bash
uv run python main_online.py \
  --agent=agents/csf.py \
  --enable_wandb=0 \
  --wandb_run_group=csf_ant \
  --env_name=legacy-ant-v0 \
  --seed=0 \
  --train_steps=1000000 \
  --seed_steps=10000 \
  --log_interval=10000 \
  --eval_interval=100000 \
  --save_interval=100000 \
  --eval_episodes=48 \
  --video_episodes=0
```

METRA:

```bash
uv run python main_online.py \
  --agent=agents/metra.py \
  --enable_wandb=0 \
  --wandb_run_group=metra_ant \
  --env_name=legacy-ant-v0 \
  --seed=0 \
  --train_steps=1000000 \
  --seed_steps=10000 \
  --log_interval=10000 \
  --eval_interval=100000 \
  --save_interval=100000 \
  --eval_episodes=48 \
  --video_episodes=0
```

FQL:

```bash
uv run python main_online.py \
  --agent=agents/fql.py \
  --enable_wandb=0 \
  --wandb_run_group=fql_ant \
  --env_name=legacy-ant-v0 \
  --seed=0 \
  --train_steps=1000000 \
  --seed_steps=10000 \
  --log_interval=10000 \
  --eval_interval=100000 \
  --save_interval=100000 \
  --eval_episodes=48 \
  --video_episodes=0
```

IFQL:

```bash
uv run python main_online.py \
  --agent=agents/ifql.py \
  --enable_wandb=0 \
  --wandb_run_group=ifql_ant \
  --env_name=legacy-ant-v0 \
  --seed=0 \
  --train_steps=1000000 \
  --seed_steps=10000 \
  --log_interval=10000 \
  --eval_interval=100000 \
  --save_interval=100000 \
  --eval_episodes=48 \
  --video_episodes=0
```

IQL:

```bash
uv run python main_online.py \
  --agent=agents/iql.py \
  --enable_wandb=0 \
  --wandb_run_group=iql_ant \
  --env_name=legacy-ant-v0 \
  --seed=0 \
  --train_steps=1000000 \
  --seed_steps=10000 \
  --log_interval=10000 \
  --eval_interval=100000 \
  --save_interval=100000 \
  --eval_episodes=48 \
  --video_episodes=0
```

ReBRAC:

```bash
uv run python main_online.py \
  --agent=agents/rebrac.py \
  --enable_wandb=0 \
  --wandb_run_group=rebrac_ant \
  --env_name=legacy-ant-v0 \
  --seed=0 \
  --train_steps=1000000 \
  --seed_steps=10000 \
  --log_interval=10000 \
  --eval_interval=100000 \
  --save_interval=100000 \
  --eval_episodes=48 \
  --video_episodes=0
```

SAC:

```bash
uv run python main_online.py \
  --agent=agents/sac.py \
  --enable_wandb=0 \
  --wandb_run_group=sac_ant \
  --env_name=legacy-ant-v0 \
  --seed=0 \
  --train_steps=1000000 \
  --seed_steps=10000 \
  --log_interval=10000 \
  --eval_interval=100000 \
  --save_interval=100000 \
  --eval_episodes=48 \
  --video_episodes=0
```

### Exact CSF preset scripts

The repository now includes CSF-style launcher scripts under [`scripts/pretrain/csf`](./scripts/pretrain/csf):

- `bash scripts/pretrain/csf/csf_ant.sh 0`
- `bash scripts/pretrain/csf/csf_half_cheetah.sh 0`
- `bash scripts/pretrain/csf/csf_humanoid.sh 0`
- `bash scripts/pretrain/csf/csf_quadruped.sh 0`
- `bash scripts/pretrain/csf/csf_kitchen.sh 0`
- `bash scripts/pretrain/csf/csf_robobin.sh 0`

These scripts mirror the intended pretraining setup:

- `train_steps=1000000`
- `eval_episodes=48`
- `video_episodes=0`
- task-specific latent dimension and encoder overrides where needed

Kitchen and RoboBin presets are included for completeness, but they still require the sibling
legacy stack and its missing runtime dependencies to be installed locally.

## Evaluating Pretraining

Evaluation is built into the training loop and runs every `--eval_interval` steps.

Artifacts are written to:

- `exp/<wandb_run_group>/<exp_name>/flags.json`
- `exp/<wandb_run_group>/<exp_name>/train.csv`
- `exp/<wandb_run_group>/<exp_name>/eval.csv`
- `exp/<wandb_run_group>/<exp_name>/params_<step>.pkl`

`eval.csv` contains both episode-level metrics from the environment and the new
`evaluation/pretraining.*` metrics computed from the full evaluation trajectory set.

If `--visualize_coverage=1`, the trainer also logs an environment-specific coverage figure:

- 2D trajectory plots for XY locomotion coverage
- 1D trajectory plots for HalfCheetah coverage
- bar plots for Kitchen task completion
- PCA fallback for higher-dimensional cube state coverage

If `--video_episodes > 0`, the trainer logs rendered rollouts as W&B video artifacts.

There is currently no standalone eval-only entrypoint. To continue from a checkpoint while keeping
evaluation enabled, resume with:

```bash
uv run python main_online.py \
  --agent=agents/csf.py \
  --env_name=legacy-ant-v0 \
  --restore_path=exp/MISL/<exp_name> \
  --restore_epoch=100000 \
  --train_steps=200000 \
  --eval_interval=100000
```

## Legacy Support

Legacy support in this repo currently means:

- exact-style pretraining metric aggregation compatible with the sibling CSF experiments
- standardized per-step `coordinates` and `next_coordinates` logging
- runnable legacy env names for Ant, HalfCheetah, DMC Humanoid, and DMC Quadruped
- vendored compatibility wrappers for the sibling DMC / lexa environment code
- explicit placeholders for Kitchen and RoboBin that fail clearly when the old dependencies are absent

If your goal is only to benchmark pretraining on the current OGBench tasks, you can ignore the
legacy env names entirely and use the OGBench environments directly. If your goal is to compare
against the original CSF pretraining experiments, keep the legacy metric logic and env-name
surface, because that is what preserves the old coverage semantics.

## Offline RL Note

This checkout still contains offline dataset helpers under `envs/env_utils.py` and
`envs/minari_utils.py`, but the verified runnable trainer in this repository is
[`main_online.py`](./main_online.py).
