#!/bin/bash
#SBATCH --account=knorman
#SBATCH --job-name=long_misl
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH -e slurms/%j.err
#SBATCH -o slurms/%j.out
#SBATCH --no-requeue

# Usage examples:
#   CSF ant: sbatch run_misl_online.slurm
#   CSF humanoid: ENV_NAME=online-humanoid-v0 sbatch run_misl_online.slurm
#   Resume CSF: RESTORE_PATH=/path/to/run RESTORE_EPOCH=1000000 sbatch run_misl_online.slurm
#   Resume W&B explicitly: WANDB_RUN_ID=<runid> WANDB_RESUME=allow sbatch run_misl_online.slurm
#   PPO ant: AGENT=ppo sbatch run_misl_online.slurm
#   PPO humanoid custom steps: AGENT=ppo ENV_NAME=online-humanoid-v0 TRAIN_STEPS=2000000 sbatch run_misl_online.slurm

set -euo pipefail

# Paths
PROJECT_DIR=/scratch/gpfs/KNORMAN/aw1907/misl-in-jax
VENV_PATH=/scratch/gpfs/KNORMAN/aw1907/venvs/misl-in-jax
MUJOCO_DIR=/scratch/gpfs/KNORMAN/aw1907/mujoco/mujoco210

cd "$PROJECT_DIR"
mkdir -p slurms

source "$VENV_PATH/bin/activate"

# Runtime env
export MUJOCO_PY_MUJOCO_PATH="$MUJOCO_DIR"
export LD_LIBRARY_PATH="$MUJOCO_DIR/bin:/usr/lib/nvidia:${LD_LIBRARY_PATH:-}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export XLA_FLAGS=--xla_gpu_triton_gemm_any=true

# Configurable args
AGENT=${AGENT:-csf}                     # csf or ppo
ENV_NAME=${ENV_NAME:-ant-public-repo}     # ant-public-repo or online-humanoid-v0
SEED=${SEED:-0}
TRAIN_STEPS=${TRAIN_STEPS:-30_000_000}
SAVE_ROOT=${SAVE_ROOT:-/scratch/gpfs/KNORMAN/aw1907/exp/misl}
WANDB_MODE=${WANDB_MODE:-offline}
ENABLE_WANDB=${ENABLE_WANDB:-1}

# Common logging/eval settings
EVAL_EPISODES=${EVAL_EPISODES:-48}
EVAL_INTERVAL=${EVAL_INTERVAL:-100000}
LOG_INTERVAL=${LOG_INTERVAL:-10000}
SAVE_INTERVAL=${SAVE_INTERVAL:-100000}
VIDEO_EPISODES=${VIDEO_EPISODES:-0}
RESTORE_PATH=${RESTORE_PATH:-}
RESTORE_EPOCH=${RESTORE_EPOCH:-}
WANDB_RUN_ID=${WANDB_RUN_ID:-}
WANDB_RESUME=${WANDB_RESUME:-allow}
SEED_STEPS=${SEED_STEPS:-}

if [[ -z "$SEED_STEPS" ]]; then
  if [[ -n "$RESTORE_PATH" ]]; then
    SEED_STEPS=0
  else
    SEED_STEPS=10000
  fi
fi

if [[ ! -d "$MUJOCO_DIR" ]]; then
  echo "Missing MuJoCo dir: $MUJOCO_DIR"
  exit 1
fi

echo "Job $SLURM_JOB_ID on $(hostname) at $(date)"
echo "Agent=$AGENT Env=$ENV_NAME Seed=$SEED TrainSteps=$TRAIN_STEPS"
if [[ -n "$RESTORE_PATH" ]]; then
  echo "RestorePath=$RESTORE_PATH RestoreEpoch=${RESTORE_EPOCH:-auto}"
fi
if [[ -n "$WANDB_RUN_ID" ]]; then
  echo "WandbRunId=$WANDB_RUN_ID WandbResume=$WANDB_RESUME"
fi

if [[ "$AGENT" == "csf" ]]; then
  # Paper-guided defaults:
  # - ant: latent_dim=2
  # - humanoid: latent_dim=8
  if [[ "$ENV_NAME" == *"humanoid"* ]]; then
    LATENT_DIM=${LATENT_DIM:-8}
    UPDATES_PER_ROUND=${UPDATES_PER_ROUND:-200}
  else
    LATENT_DIM=${LATENT_DIM:-2}
    UPDATES_PER_ROUND=${UPDATES_PER_ROUND:-50}
  fi
  NUM_WORKERS=${NUM_WORKERS:-1}  # paper says 8, public repo uses 1....
  COLLECTION_HORIZON=${COLLECTION_HORIZON:-200}
  TRAJECTORIES_PER_ROUND=${TRAJECTORIES_PER_ROUND:-8}
  EVAL_EPISODES=${EVAL_EPISODES:-48}
  EXTRA_RESTORE_ARGS=()
  if [[ -n "$RESTORE_PATH" ]]; then
    if [[ -z "$RESTORE_EPOCH" ]]; then
      echo "RESTORE_EPOCH is required when RESTORE_PATH is set."
      exit 1
    fi
    EXTRA_RESTORE_ARGS+=(--restore_path="$RESTORE_PATH")
    EXTRA_RESTORE_ARGS+=(--restore_epoch="$RESTORE_EPOCH")
  fi
  EXTRA_WANDB_ARGS=()
  if [[ -n "$WANDB_RUN_ID" ]]; then
    EXTRA_WANDB_ARGS+=(--wandb_run_id="$WANDB_RUN_ID")
    EXTRA_WANDB_ARGS+=(--wandb_resume="$WANDB_RESUME")
  fi

  python -u main_online_csf_parallel.py \
    --enable_wandb="$ENABLE_WANDB" \
    --wandb_mode="$WANDB_MODE" \
    --env_name="$ENV_NAME" \
    --seed_steps="$SEED_STEPS" \
    --train_steps="$TRAIN_STEPS" \
    --seed="$SEED" \
    --save_dir="$SAVE_ROOT" \
    --log_interval="$LOG_INTERVAL" \
    --eval_interval="$EVAL_INTERVAL" \
    --save_interval="$SAVE_INTERVAL" \
    --eval_episodes="$EVAL_EPISODES" \
    --video_episodes="$VIDEO_EPISODES" \
    --num_workers="$NUM_WORKERS" \
    --collection_horizon="$COLLECTION_HORIZON" \
    --trajectories_per_round="$TRAJECTORIES_PER_ROUND" \
    --updates_per_round="$UPDATES_PER_ROUND" \
    --agent=agents/csf.py \
    --agent.lr=1e-4 \
    --agent.logsumexp_coef=5 \
    --agent.latent_dim="$LATENT_DIM" \
    --agent.repr_hidden_dims='(1024,)' \
    --agent.sf_hidden_dims='(1024,)' \
    --agent.actor_hidden_dims='(1024,)' \
    --agent.repr_layer_norm=False \
    --agent.sf_layer_norm=False \
    --agent.actor_layer_norm=False \
    "${EXTRA_RESTORE_ARGS[@]}" \
    "${EXTRA_WANDB_ARGS[@]}"

elif [[ "$AGENT" == "ppo" ]]; then
  ROLLOUT_STEPS=${ROLLOUT_STEPS:-2048}
  NUM_EPOCHS=${NUM_EPOCHS:-10}

  python -u main_online_ppo.py \
    --enable_wandb="$ENABLE_WANDB" \
    --wandb_mode="$WANDB_MODE" \
    --env_name="$ENV_NAME" \
    --train_steps="$TRAIN_STEPS" \
    --seed="$SEED" \
    --save_dir="$SAVE_ROOT" \
    --log_interval="$LOG_INTERVAL" \
    --eval_interval="$EVAL_INTERVAL" \
    --save_interval="$SAVE_INTERVAL" \
    --eval_episodes="$EVAL_EPISODES" \
    --video_episodes="$VIDEO_EPISODES" \
    --rollout_steps="$ROLLOUT_STEPS" \
    --num_epochs="$NUM_EPOCHS" \
    --visualize_coverage=0 \
    --agent=agents/ppo.py

else
  echo "Unsupported AGENT=$AGENT (use csf or ppo)"
  exit 1
fi

echo "Finished at $(date)"
