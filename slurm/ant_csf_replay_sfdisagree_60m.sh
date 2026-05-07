#!/bin/bash
#SBATCH --job-name=csf-ant-replay-sfdisagree-60m
#SBATCH --account=eladgroup
#SBATCH --partition=pli
#SBATCH --qos=pli-low
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --cpus-per-task=8
#SBATCH --time=12:00:00
#SBATCH --array=0-0
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=jl5824@princeton.edu
#SBATCH --output=results/slurm_logs/csf_ant_replay_sfdisagree_%A_%a.out
#SBATCH --error=results/slurm_logs/csf_ant_replay_sfdisagree_%A_%a.err

set -euo pipefail

cd /scratch/gpfs/EHAZAN/jl5824/misl-sfdisagree

mkdir -p results/slurm_logs

export XLA_PYTHON_CLIENT_PREALLOCATE=false
export MUJOCO_GL=egl
export WANDB_MODE=offline

SEEDS=(0)
SEED="${SEEDS[$SLURM_ARRAY_TASK_ID]}"
JOB_ROOT="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID}}"
SAVE_DIR="results/experiments/ant_csf_sfdisagree_60m_${JOB_ROOT}"
AGENT_CONFIG_OVERRIDES='{"replay_priority_mode":"sf_disagreement","replay_priority_uniform_prob":0.75,"replay_priority_cap":10.0,"replay_priority_epsilon":1e-6,"replay_priority_initial":1.0,"replay_priority_update_period":64}'

uv run python scripts/require_jax_gpu.py
uv run python main_benchmark.py \
  --agents=csf \
  --envs=ant \
  --seeds="${SEED}" \
  --train_steps=60000000 \
  --seed_steps=10000 \
  --eval_interval=100000 \
  --eval_episodes=48 \
  --save_dir="${SAVE_DIR}" \
  --wandb \
  --wandb_entity=joshua-lin \
  --wandb_project=misl-in-jax \
  --wandb_mode=offline \
  --wandb_tags=sfdisagree,replay,ant \
  --agent_config_overrides_json="${AGENT_CONFIG_OVERRIDES}"
