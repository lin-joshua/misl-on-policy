#!/bin/bash
#SBATCH --job-name=csf-ant-replay-latbal-60m
#SBATCH --account=eladgroup
#SBATCH --partition=pli
#SBATCH --qos=pli-low
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --array=0-0
#SBATCH --output=results/slurm_logs/csf_ant_replay_latbal_%A_%a.out
#SBATCH --error=results/slurm_logs/csf_ant_replay_latbal_%A_%a.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=jl5824@princeton.edu

set -euo pipefail

SEEDS=(0)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"
RESULT_DIR="results/experiments/ant_csf_replay_latbal_60m_${SLURM_JOB_ID}"

mkdir -p results/slurm_logs "${RESULT_DIR}"

export JAX_PLATFORMS=cuda
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl
export WANDB_MODE=offline

uv run python scripts/require_jax_gpu.py
uv run python main_benchmark.py \
  --agents=csf \
  --envs=ant \
  --seeds="${SEED}" \
  --train_steps=60000000 \
  --seed_steps=10000 \
  --eval_interval=100000 \
  --eval_episodes=48 \
  --save_dir="${RESULT_DIR}" \
  --wandb \
  --wandb_entity=joshua-lin \
  --wandb_project=misl-in-jax \
  --wandb_mode=offline \
  --wandb_tags=latbal,replay,ant,csf,60m \
  --csf_latent_balanced_replay \
  --csf_latent_replay_uniform_prob=0.75 \
  --csf_latent_replay_num_buckets=32 \
  --csf_latent_replay_prototype_seed=0
