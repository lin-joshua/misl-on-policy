#!/bin/bash
# One array task per (env, agent, seed) run lets SLURM schedule and retry the
# jobs independently while keeping each run on a single GPU.
#SBATCH --job-name=csf-ablations
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --constraint=gpu80
#SBATCH --time=4:00:00
#SBATCH --output=results/slurm_logs/test_%A_%a.out
#SBATCH --error=results/slurm_logs/test_%A_%a.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --array=3,7%8

set -euo pipefail

USER_NETID="${USER:-$(id -un)}"
SCRIPT_PATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/$(basename "${BASH_SOURCE[0]}")"

case "${USER_NETID}" in
  jl5824)
    SUBMIT_ACCOUNT="ehazan"
    SUBMIT_PARTITION="ailab"
    SUBMIT_QOS="gpu-short"
    MAIL_NETID="jl5824"
    REPO_DIR="/scratch/gpfs/EHAZAN/jl5824/misl-ablations"
    ;;
  aw1907)
    SUBMIT_ACCOUNT="knorman"
    SUBMIT_PARTITION=""
    SUBMIT_QOS=""
    MAIL_NETID="aw1907"
    REPO_DIR="/scratch/gpfs/KNORMAN/aw1907/misl-in-jax"
    ;;
  *)
    SUBMIT_ACCOUNT="${SLURM_ACCOUNT:-}"
    SUBMIT_PARTITION="${SLURM_PARTITION:-}"
    SUBMIT_QOS="${SLURM_QOS:-}"
    MAIL_NETID="${SLURM_MAIL_USER:-${USER_NETID}}"
    REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
    ;;
esac

if [[ -z "${SLURM_JOB_ID:-}" && -z "${SLURM_ARRAY_JOB_ID:-}" ]]; then
  mkdir -p "${REPO_DIR}/results/slurm_logs"
  SBATCH_ARGS=(
    "--account=${SUBMIT_ACCOUNT}"
    "--chdir=${REPO_DIR}"
    "--output=${REPO_DIR}/results/slurm_logs/test_%A_%a.out"
    "--error=${REPO_DIR}/results/slurm_logs/test_%A_%a.err"
    "--mail-user=${MAIL_NETID}@princeton.edu"
  )
  if [[ -n "${SUBMIT_PARTITION}" ]]; then
    SBATCH_ARGS+=("--partition=${SUBMIT_PARTITION}")
  fi
  if [[ -n "${SUBMIT_QOS}" ]]; then
    SBATCH_ARGS+=("--qos=${SUBMIT_QOS}")
  fi
  exec sbatch "${SBATCH_ARGS[@]}" "${SCRIPT_PATH}" "$@"
fi

cd "${REPO_DIR}"
ARRAY_THROTTLE=8

# Require CUDA-backed JAX rather than silently falling back to CPU.
export JAX_PLATFORMS=cuda
# Avoid grabbing most of GPU memory up front; this keeps cuBLAS initialization reliable.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
# Use EGL for MuJoCo/DM Control image rendering on headless GPU nodes.
# Pin GLVND to NVIDIA's EGL ICD when available so Mesa does not probe
# inaccessible /dev/dri/card* render nodes and spam stderr.
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export EGL_DEVICE_ID="${EGL_DEVICE_ID:-0}"
NVIDIA_EGL_VENDOR_JSON="${NVIDIA_EGL_VENDOR_JSON:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}"
if [[ -f "${NVIDIA_EGL_VENDOR_JSON}" ]]; then
  export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-${NVIDIA_EGL_VENDOR_JSON}}"
fi

AGENTS=(csf metra ppo csf_ppo)
ENVS=(ant half_cheetah)
SEEDS=(0)

TRAIN_STEPS=64000000
SEED_STEPS=10000
EVAL_INTERVAL=100000
EVAL_EPISODES=48

AGENTS_CSV="csf,metra,ppo,csf_ppo"
ENVS_CSV="ant,half_cheetah"
SEEDS_CSV="0"

CSFPPO_LR="${CSFPPO_LR:-3e-4}"
CSFPPO_OBSERVATION_NORMALIZER_MODE="${CSFPPO_OBSERVATION_NORMALIZER_MODE:-online}"
CSFPPO_ROLLOUT_HORIZON="${CSFPPO_ROLLOUT_HORIZON:-200}"
CSFPPO_NUM_SKILL_ROLLOUTS="${CSFPPO_NUM_SKILL_ROLLOUTS:-128}"
CSFPPO_SAMPLE_NEW_Z="${CSFPPO_SAMPLE_NEW_Z:-1}"
CSFPPO_NUM_NEGATIVE_Z="${CSFPPO_NUM_NEGATIVE_Z:-256}"
CSFPPO_LOGSUMEXP_COEF="${CSFPPO_LOGSUMEXP_COEF:-5.0}"
CSFPPO_NUM_MINIBATCHES="${CSFPPO_NUM_MINIBATCHES:-16}"
CSFPPO_UPDATE_EPOCHS="${CSFPPO_UPDATE_EPOCHS:-3}"
CSFPPO_TARGET_KL="${CSFPPO_TARGET_KL:-0.01}"
CSFPPO_REPR_UPDATE_EPOCHS="${CSFPPO_REPR_UPDATE_EPOCHS:-${CSFPPO_UPDATE_EPOCHS}}"
CSFPPO_REPR_EXTRA_UPDATES="${CSFPPO_REPR_EXTRA_UPDATES:-0}"
CSFPPO_AUX_REPLAY_MODE="${CSFPPO_AUX_REPLAY_MODE:-none}"
CSFPPO_AUX_REPLAY_SIZE="${CSFPPO_AUX_REPLAY_SIZE:-100000}"
CSFPPO_AUX_REPLAY_BATCH_SIZE="${CSFPPO_AUX_REPLAY_BATCH_SIZE:-256}"
CSFPPO_AUX_REPLAY_MIN_SIZE="${CSFPPO_AUX_REPLAY_MIN_SIZE:-4096}"
CSFPPO_AUX_REPLAY_PRIORITY_ALPHA="${CSFPPO_AUX_REPLAY_PRIORITY_ALPHA:-0.5}"
CSFPPO_AUX_REPLAY_PRIORITY_EPSILON="${CSFPPO_AUX_REPLAY_PRIORITY_EPSILON:-1.0}"
CSFPPO_AUX_REPR_UPDATES_PER_ROLLOUT="${CSFPPO_AUX_REPR_UPDATES_PER_ROLLOUT:-0}"
CSFPPO_AUX_SF_UPDATES_PER_ROLLOUT="${CSFPPO_AUX_SF_UPDATES_PER_ROLLOUT:-0}"
CSFPPO_WARM_START_STEPS="${CSFPPO_WARM_START_STEPS:-0}"
CSFPPO_WARM_START_POLICY="${CSFPPO_WARM_START_POLICY:-random}"
CSFPPO_TAU="${CSFPPO_TAU:-0.005}"
CSFPPO_REPR_LR="${CSFPPO_REPR_LR:-3e-4}"
CSFPPO_SF_LR="${CSFPPO_SF_LR:-3e-4}"
CSFPPO_NORMALIZE_REWARDS="${CSFPPO_NORMALIZE_REWARDS:-1}"
CSFPPO_USE_CSF_SKILL_TREATMENT="${CSFPPO_USE_CSF_SKILL_TREATMENT:-1}"
CSFPPO_ENT_COEF="${CSFPPO_ENT_COEF:-0.0}"
CSFPPO_USE_CSF_ENTROPY_BONUS="${CSFPPO_USE_CSF_ENTROPY_BONUS:-1}"
CSFPPO_TARGET_ENTROPY_MULTIPLIER="${CSFPPO_TARGET_ENTROPY_MULTIPLIER:-0.5}"
CSFPPO_REPR_HIDDEN_DIMS="${CSFPPO_REPR_HIDDEN_DIMS:-1024,1024}"
CSFPPO_SF_HIDDEN_DIMS="${CSFPPO_SF_HIDDEN_DIMS:-1024,1024}"
CSFPPO_ACTOR_HIDDEN_DIMS="${CSFPPO_ACTOR_HIDDEN_DIMS:-128,128}"
CSFPPO_VALUE_HIDDEN_DIMS="${CSFPPO_VALUE_HIDDEN_DIMS:-64,64}"
CSFPPO_ANT_LEGACY_REWARD_OVERRIDE="${CSFPPO_ANT_LEGACY_REWARD_OVERRIDE:-0}"
CSFPPO_RESET_POSITION_NOISE_BASE_SCALE="${CSFPPO_RESET_POSITION_NOISE_BASE_SCALE:-0.1}"
CSFPPO_RESET_POSITION_NOISE_TARGET_SCALE="${CSFPPO_RESET_POSITION_NOISE_TARGET_SCALE:-0.1}"
CSFPPO_RESET_POSITION_NOISE_TARGET_STEP="${CSFPPO_RESET_POSITION_NOISE_TARGET_STEP:-10000000}"

NUM_AGENTS=${#AGENTS[@]}
NUM_ENVS=${#ENVS[@]}
NUM_SEEDS=${#SEEDS[@]}
TOTAL_RUNS=$((NUM_AGENTS * NUM_ENVS * NUM_SEEDS))

TASK_ID="${SLURM_ARRAY_TASK_ID:?Expected SLURM_ARRAY_TASK_ID to be set.}"
if (( TASK_ID < 0 || TASK_ID >= TOTAL_RUNS )); then
  echo "Invalid task index ${TASK_ID}; expected 0..$((TOTAL_RUNS - 1))." >&2
  exit 1
fi

BENCHMARK_DIR="${REPO_DIR}/results/experiments/ant_halfcheetah_60m_${SLURM_ARRAY_JOB_ID}"
WANDB_ENABLED="${WANDB_ENABLED:-1}"
WANDB_PROJECT="${WANDB_PROJECT:-misl-working}"
WANDB_ENTITY="${WANDB_ENTITY:-alexa-princeton}"
WANDB_GROUP="${WANDB_GROUP:-$(basename "${BENCHMARK_DIR}")}"
WANDB_TAGS="${WANDB_TAGS:-slurm,ant_halfcheetah,60m}"
WANDB_MODE="${WANDB_MODE:-offline}"
mkdir -p "${BENCHMARK_DIR}"

echo "Validating JAX GPU backend"
uv run python scripts/require_jax_gpu.py

if [[ "${TASK_ID}" == "0" ]]; then
  export BENCHMARK_DIR AGENTS_CSV ENVS_CSV SEEDS_CSV
  export TRAIN_STEPS SEED_STEPS EVAL_INTERVAL EVAL_EPISODES ARRAY_THROTTLE
  export SLURM_ARRAY_JOB_ID SLURM_JOB_PARTITION SLURM_CPUS_PER_TASK
  export WANDB_ENABLED WANDB_PROJECT WANDB_ENTITY WANDB_GROUP WANDB_TAGS WANDB_MODE

  uv run python - <<'PY'
from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path

from benchmark import launchers

benchmark_dir = Path(os.environ['BENCHMARK_DIR'])
agent_ids = os.environ['AGENTS_CSV'].split(',')
env_ids = os.environ['ENVS_CSV'].split(',')
seeds = [int(item) for item in os.environ['SEEDS_CSV'].split(',')]

manifest = {
    'created_at': datetime.now().isoformat(),
    'benchmark_dir': str(benchmark_dir),
    'agents': agent_ids,
    'envs': env_ids,
    'seeds': seeds,
    'suite': 'ant_halfcheetah_60m',
    'train_steps': int(os.environ['TRAIN_STEPS']),
    'seed_steps': int(os.environ['SEED_STEPS']),
    'eval_interval': int(os.environ['EVAL_INTERVAL']),
    'eval_episodes': int(os.environ['EVAL_EPISODES']),
    'wandb': {
        'enabled': os.environ['WANDB_ENABLED'].lower() not in {'0', 'false', 'no', 'off'},
        'project': os.environ['WANDB_PROJECT'],
        'entity': os.environ['WANDB_ENTITY'] or None,
        'group': os.environ['WANDB_GROUP'],
        'tags': [tag.strip() for tag in os.environ['WANDB_TAGS'].split(',') if tag.strip()],
        'mode': os.environ['WANDB_MODE'],
    },
}
launchers.write_manifest(benchmark_dir, manifest)
jobs = launchers.materialize_jobs(
    benchmark_dir,
    env_ids=env_ids,
    agent_ids=agent_ids,
    seeds=seeds,
    train_steps=manifest['train_steps'],
    seed_steps=manifest['seed_steps'],
    eval_interval=manifest['eval_interval'],
    eval_episodes=manifest['eval_episodes'],
    wandb_enabled=manifest['wandb']['enabled'],
    wandb_project=manifest['wandb']['project'],
    wandb_entity=manifest['wandb']['entity'],
    wandb_group=manifest['wandb']['group'],
    wandb_mode=manifest['wandb']['mode'],
    wandb_tags=tuple(manifest['wandb']['tags']),
)

job_matrix_path = benchmark_dir / launchers.JOB_MATRIX_NAME
(benchmark_dir / launchers.SLURM_ARRAY_JOBS_NAME).write_text(job_matrix_path.read_text())
launchers.write_launcher_state(
    benchmark_dir,
    {
        'launcher': 'slurm',
        'submitted_at': datetime.now().isoformat(),
        'job_id': os.environ['SLURM_ARRAY_JOB_ID'],
        'array_size': len(jobs),
        'max_concurrent_runs': int(os.environ['ARRAY_THROTTLE']),
        'array_jobs_path': str(benchmark_dir / launchers.SLURM_ARRAY_JOBS_NAME),
        'resources': {
            'partition': os.environ.get('SLURM_JOB_PARTITION'),
            'cpus_per_task': int(os.environ['SLURM_CPUS_PER_TASK']),
        },
    },
)
PY

  echo "Benchmark directory: ${BENCHMARK_DIR}"
  echo "After the array completes, collect results with:"
  echo "uv run python main_benchmark.py --plot_only --save_dir=${BENCHMARK_DIR}"
fi

SEED_INDEX=$((TASK_ID % NUM_SEEDS))
TMP_INDEX=$((TASK_ID / NUM_SEEDS))
AGENT_INDEX=$((TMP_INDEX % NUM_AGENTS))
ENV_INDEX=$((TMP_INDEX / NUM_AGENTS))

AGENT_ID="${AGENTS[$AGENT_INDEX]}"
ENV_ID="${ENVS[$ENV_INDEX]}"
SEED="${SEEDS[$SEED_INDEX]}"

RUN_DIR="${BENCHMARK_DIR}/runs/${ENV_ID}/${AGENT_ID}/seed_${SEED}"
mkdir -p "${RUN_DIR}"

export RUN_DIR AGENT_ID ENV_ID SEED TRAIN_STEPS SEED_STEPS EVAL_INTERVAL EVAL_EPISODES
export WANDB_ENABLED WANDB_PROJECT WANDB_ENTITY WANDB_GROUP WANDB_TAGS WANDB_MODE
export CSFPPO_LR CSFPPO_OBSERVATION_NORMALIZER_MODE CSFPPO_ROLLOUT_HORIZON
export CSFPPO_NUM_SKILL_ROLLOUTS CSFPPO_SAMPLE_NEW_Z CSFPPO_NUM_NEGATIVE_Z CSFPPO_LOGSUMEXP_COEF
export CSFPPO_NUM_MINIBATCHES CSFPPO_UPDATE_EPOCHS CSFPPO_TARGET_KL
export CSFPPO_REPR_UPDATE_EPOCHS CSFPPO_REPR_EXTRA_UPDATES
export CSFPPO_AUX_REPLAY_MODE CSFPPO_AUX_REPLAY_SIZE CSFPPO_AUX_REPLAY_BATCH_SIZE CSFPPO_AUX_REPLAY_MIN_SIZE
export CSFPPO_AUX_REPLAY_PRIORITY_ALPHA CSFPPO_AUX_REPLAY_PRIORITY_EPSILON
export CSFPPO_AUX_REPR_UPDATES_PER_ROLLOUT CSFPPO_AUX_SF_UPDATES_PER_ROLLOUT
export CSFPPO_WARM_START_STEPS CSFPPO_WARM_START_POLICY
export CSFPPO_TAU CSFPPO_REPR_LR CSFPPO_SF_LR
export CSFPPO_NORMALIZE_REWARDS CSFPPO_USE_CSF_SKILL_TREATMENT
export CSFPPO_ENT_COEF
export CSFPPO_USE_CSF_ENTROPY_BONUS CSFPPO_TARGET_ENTROPY_MULTIPLIER
export CSFPPO_REPR_HIDDEN_DIMS CSFPPO_SF_HIDDEN_DIMS CSFPPO_ACTOR_HIDDEN_DIMS
export CSFPPO_VALUE_HIDDEN_DIMS CSFPPO_ANT_LEGACY_REWARD_OVERRIDE
export CSFPPO_RESET_POSITION_NOISE_BASE_SCALE CSFPPO_RESET_POSITION_NOISE_TARGET_SCALE
export CSFPPO_RESET_POSITION_NOISE_TARGET_STEP
RUN_CONFIG_PATH="$(
  uv run python - <<'PY'
from __future__ import annotations

import json
import os
from pathlib import Path

from benchmark.engine import RunConfig


def parse_bool(raw_value: str) -> bool:
    return raw_value.lower() not in {'0', 'false', 'no', 'off'}


def parse_hidden_dims(raw_value: str) -> tuple[int, ...]:
    return tuple(int(item) for item in raw_value.split(',') if item.strip())


def parse_optional_float(raw_value: str):
    raw_value = raw_value.strip()
    if raw_value == '' or raw_value.lower() in {'none', 'null'}:
        return None
    return float(raw_value)


run_dir = Path(os.environ['RUN_DIR'])
agent_config_overrides = None
if os.environ['AGENT_ID'] == 'csf_ppo':
    agent_config_overrides = {
        'lr': float(os.environ['CSFPPO_LR']),
        'observation_normalizer_mode': os.environ['CSFPPO_OBSERVATION_NORMALIZER_MODE'],
        'rollout_horizon': int(os.environ['CSFPPO_ROLLOUT_HORIZON']),
        'num_skill_rollouts': int(os.environ['CSFPPO_NUM_SKILL_ROLLOUTS']),
        'sample_new_z': parse_bool(os.environ['CSFPPO_SAMPLE_NEW_Z']),
        'num_negative_z': int(os.environ['CSFPPO_NUM_NEGATIVE_Z']),
        'logsumexp_coef': float(os.environ['CSFPPO_LOGSUMEXP_COEF']),
        'num_minibatches': int(os.environ['CSFPPO_NUM_MINIBATCHES']),
        'update_epochs': int(os.environ['CSFPPO_UPDATE_EPOCHS']),
        'target_kl': parse_optional_float(os.environ['CSFPPO_TARGET_KL']),
        'repr_update_epochs': int(os.environ['CSFPPO_REPR_UPDATE_EPOCHS']),
        'repr_extra_updates': int(os.environ['CSFPPO_REPR_EXTRA_UPDATES']),
        'aux_replay_mode': os.environ['CSFPPO_AUX_REPLAY_MODE'],
        'aux_replay_size': int(os.environ['CSFPPO_AUX_REPLAY_SIZE']),
        'aux_replay_batch_size': int(os.environ['CSFPPO_AUX_REPLAY_BATCH_SIZE']),
        'aux_replay_min_size': int(os.environ['CSFPPO_AUX_REPLAY_MIN_SIZE']),
        'aux_replay_priority_alpha': float(os.environ['CSFPPO_AUX_REPLAY_PRIORITY_ALPHA']),
        'aux_replay_priority_epsilon': float(os.environ['CSFPPO_AUX_REPLAY_PRIORITY_EPSILON']),
        'aux_repr_updates_per_rollout': int(os.environ['CSFPPO_AUX_REPR_UPDATES_PER_ROLLOUT']),
        'aux_sf_updates_per_rollout': int(os.environ['CSFPPO_AUX_SF_UPDATES_PER_ROLLOUT']),
        'warm_start_steps': int(os.environ['CSFPPO_WARM_START_STEPS']),
        'warm_start_policy': os.environ['CSFPPO_WARM_START_POLICY'],
        'tau': float(os.environ['CSFPPO_TAU']),
        'repr_lr': float(os.environ['CSFPPO_REPR_LR']),
        'sf_lr': float(os.environ['CSFPPO_SF_LR']),
        'normalize_rewards': parse_bool(os.environ['CSFPPO_NORMALIZE_REWARDS']),
        'use_csf_skill_treatment': parse_bool(os.environ['CSFPPO_USE_CSF_SKILL_TREATMENT']),
        'ent_coef': float(os.environ['CSFPPO_ENT_COEF']),
        'use_csf_entropy_bonus': parse_bool(os.environ['CSFPPO_USE_CSF_ENTROPY_BONUS']),
        'target_entropy_multiplier': float(os.environ['CSFPPO_TARGET_ENTROPY_MULTIPLIER']),
        'repr_hidden_dims': parse_hidden_dims(os.environ['CSFPPO_REPR_HIDDEN_DIMS']),
        'sf_hidden_dims': parse_hidden_dims(os.environ['CSFPPO_SF_HIDDEN_DIMS']),
        'actor_hidden_dims': parse_hidden_dims(os.environ['CSFPPO_ACTOR_HIDDEN_DIMS']),
        'value_hidden_dims': parse_hidden_dims(os.environ['CSFPPO_VALUE_HIDDEN_DIMS']),
        'ant_legacy_reward_override': parse_bool(os.environ['CSFPPO_ANT_LEGACY_REWARD_OVERRIDE']),
        'reset_position_noise_base_scale': float(os.environ['CSFPPO_RESET_POSITION_NOISE_BASE_SCALE']),
        'reset_position_noise_target_scale': float(os.environ['CSFPPO_RESET_POSITION_NOISE_TARGET_SCALE']),
        'reset_position_noise_target_step': float(os.environ['CSFPPO_RESET_POSITION_NOISE_TARGET_STEP']),
    }

run_config = RunConfig(
    agent_id=os.environ['AGENT_ID'],
    env_id=os.environ['ENV_ID'],
    seed=int(os.environ['SEED']),
    run_dir=str(run_dir),
    train_steps=int(os.environ['TRAIN_STEPS']),
    seed_steps=int(os.environ['SEED_STEPS']),
    eval_interval=int(os.environ['EVAL_INTERVAL']),
    eval_episodes=int(os.environ['EVAL_EPISODES']),
    wandb_enabled=os.environ['WANDB_ENABLED'].lower() not in {'0', 'false', 'no', 'off'},
    wandb_project=os.environ['WANDB_PROJECT'],
    wandb_entity=os.environ['WANDB_ENTITY'] or None,
    wandb_group=os.environ['WANDB_GROUP'],
    wandb_name=f"{os.environ['ENV_ID']}-{os.environ['AGENT_ID']}-seed{os.environ['SEED']}",
    wandb_tags=tuple(tag.strip() for tag in os.environ['WANDB_TAGS'].split(',') if tag.strip()),
    wandb_mode=os.environ['WANDB_MODE'],
    agent_config_overrides=agent_config_overrides,
)
run_config_path = run_dir / 'run_config.request.json'
run_config_path.write_text(json.dumps(run_config.__dict__, indent=2))
print(run_config_path)
PY
)"

echo "Running ${ENV_ID}/${AGENT_ID}/seed_${SEED}"
MAIN_SCRIPT="main_benchmark.py"
if [[ "${AGENT_ID}" == "ppo" ]]; then
  MAIN_SCRIPT="main_ppo.py"
fi

uv run python "${MAIN_SCRIPT}" \
  --_mode single_run \
  --_run_config_path="${RUN_CONFIG_PATH}"
