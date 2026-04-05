#!/usr/bin/env bash
set -euo pipefail

seed="${1:-0}"

# Requires the sibling lexa kitchen stack with mujoco_py/cv2 available locally.
uv run python main_online.py \
  --agent=agents/csf.py \
  --enable_wandb=0 \
  --wandb_run_group=csf_kitchen \
  --env_name=legacy-kitchen-v0 \
  --seed="${seed}" \
  --train_steps=1000000 \
  --seed_steps=1000 \
  --log_interval=10000 \
  --eval_interval=100000 \
  --save_interval=100000 \
  --eval_episodes=48 \
  --video_episodes=0 \
  --frame_stack=3 \
  --agent.latent_dim=4 \
  --agent.encoder=impala_small

