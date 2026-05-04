#!/bin/bash
#SBATCH --job-name=csf-ant-replay-recent-12h
#SBATCH --account=eladgroup
#SBATCH --partition=pli
#SBATCH --qos=pli-low
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --array=0-0
#SBATCH --output=results/slurm_logs/csf_ant_replay_recent_%A_%a.out
#SBATCH --error=results/slurm_logs/csf_ant_replay_recent_%A_%a.err

set -euo pipefail

REPO_ROOT="/scratch/gpfs/EHAZAN/jl5824/misl-recent"
cd "${REPO_ROOT}"

SEEDS=(0)
SEED="${SEEDS[${SLURM_ARRAY_TASK_ID}]}"
RESULTS_DIR="${REPO_ROOT}/results/experiments/csf_ant_replay_recent_60m_${SLURM_ARRAY_JOB_ID}"

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_PLATFORMS=cuda
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export WANDB_MODE=offline
export WANDB_ENTITY=joshua-lin
export WANDB_PROJECT=misl-in-jax

if [ -f /usr/share/glvnd/egl_vendor.d/10_nvidia.json ]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
fi

mkdir -p "${RESULTS_DIR}" results/slurm_logs

uv run python scripts/require_jax_gpu.py
uv run python scripts/run_csf_ant_recent.py \
  --seed="${SEED}" \
  --train_steps=60000000 \
  --seed_steps=10000 \
  --eval_interval=100000 \
  --eval_episodes=48 \
  --save_dir="${RESULTS_DIR}" \
  --recent_replay_fraction=0.25 \
  --recent_replay_window=100000 \
  --wandb \
  --wandb_entity=joshua-lin \
  --wandb_project=misl-in-jax \
  --wandb_group="csf_ant_replay_recent_60m_${SLURM_ARRAY_JOB_ID}" \
  --wandb_tags=slurm,ant,csf,replay,recent,60m \
  --wandb_mode=offline
