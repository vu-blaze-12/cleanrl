#!/bin/bash
# Run ppo_continuous_action no-advnorm/no-gradclip MuJoCo sweep via make_sweep_sbatch.py
# Usage: ./scripts/run_ppo_mujoco_0.8_scale_no_advnorm_no_gradclip_sweep.sh [extra args...]
#        sbatch scripts/run_ppo_mujoco_0.8_scale_no_advnorm_no_gradclip_sweep.sh [extra args...]
# Example:
#   ./scripts/run_ppo_mujoco_0.8_scale_no_advnorm_no_gradclip_sweep.sh --partition sapphire

#SBATCH --job-name=ppo_mujoco_noadv_noclip_launch
#SBATCH --output=logs/ppo_mujoco_noadv_noclip_launch_%j.out
#SBATCH --error=logs/ppo_mujoco_noadv_noclip_launch_%j.err
#SBATCH --time=0:10:00
#SBATCH --partition=shared
#SBATCH --mem=2G

set -euo pipefail
mkdir -p logs
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_DIR}"

CONDA_SH="${CONDA_SH:-/n/sw/Mambaforge-23.11.0-0/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-cleanrl}"
PARTITION="${PARTITION:-sapphire}"
ACCOUNT="${ACCOUNT:-}"
GRES="${GRES:-}"
GPUS_PER_NODE="${GPUS_PER_NODE:-}"
MAX_PARALLEL_JOBS="${MAX_PARALLEL_JOBS:-0}"
PYTHON_EXE="${PYTHON_EXE:-python}"
SWEEP_YAML="${SWEEP_YAML:-sweep_configs/ppo_mujoco_0.8_scale_no_advnorm_no_gradclip.yaml}"
if [[ -n "${GENERATOR_PYTHON:-}" ]]; then
  :
elif command -v python >/dev/null 2>&1; then
  GENERATOR_PYTHON="python"
elif [[ -x ".venv/bin/python" ]]; then
  GENERATOR_PYTHON=".venv/bin/python"
else
  GENERATOR_PYTHON="python3"
fi

CLUSTER_USER="${SLURM_JOB_USER:-${USER:-viraj}}"
CLUSTER_LAB_DIR="/n/netscratch/kdbrantley_lab/Lab"
if [[ -n "${SWEEP_BASE:-}" ]]; then
  :
elif [[ -d "${CLUSTER_LAB_DIR}" && -w "${CLUSTER_LAB_DIR}" ]]; then
  SWEEP_BASE="${CLUSTER_LAB_DIR}/${CLUSTER_USER}"
else
  SWEEP_BASE="${REPO_DIR}/sweep_local"
fi
SWEEP_OUT_DIR="${SWEEP_OUT_DIR:-${SWEEP_BASE}/cleanrl_output}"
WANDB_OFFLINE_DIR="${WANDB_OFFLINE_DIR:-${SWEEP_BASE}/wandb}"
TENSORBOARD_DIR="${TENSORBOARD_DIR:-${SWEEP_BASE}/tensorboard}"

if [[ -f "${CONDA_SH}" ]]; then
  source "${CONDA_SH}"
  conda activate "${CONDA_ENV}"
else
  echo "WARNING: conda activation script not found at ${CONDA_SH}; using current Python environment." >&2
fi

exec "${GENERATOR_PYTHON}" sweep_configs/make_sweep_sbatch.py \
  --sweep_yaml "${SWEEP_YAML}" \
  --partition "${PARTITION}" \
  --account "${ACCOUNT}" \
  --gres "${GRES}" \
  --gpus_per_node "${GPUS_PER_NODE}" \
  --max_parallel_jobs "${MAX_PARALLEL_JOBS}" \
  --out_dir "${SWEEP_OUT_DIR}" \
  --wandb_offline_dir "${WANDB_OFFLINE_DIR}" \
  --tensorboard_dir "${TENSORBOARD_DIR}" \
  --conda_sh "${CONDA_SH}" \
  --conda_env "${CONDA_ENV}" \
  --python_exe "${PYTHON_EXE}" \
  "$@"
