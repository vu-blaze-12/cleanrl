#!/bin/bash
# Analyze PPO MuJoCo sweep results from W&B on a CPU Slurm node.
# Usage:
#   PARTITION=shared CONDA_ENV=/path/to/env ENTITY=<wandb_entity> ./scripts/run_ppo_mujoco_analysis_cpu.sh
#   ./scripts/run_ppo_mujoco_analysis_cpu.sh --entity <wandb_entity> --refresh

#SBATCH --job-name=ppo_mujoco_analysis
#SBATCH --output=logs/ppo_mujoco_analysis_%j.out
#SBATCH --error=logs/ppo_mujoco_analysis_%j.err
#SBATCH --time=2:00:00
#SBATCH --partition=shared
#SBATCH --mem=16G
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4

set -euo pipefail
if [[ -n "${SLURM_JOB_ID:-}" && -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  REPO_DIR="${SLURM_SUBMIT_DIR}"
else
  REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi
cd "${REPO_DIR}"
mkdir -p logs

CONDA_SH="${CONDA_SH:-/n/sw/Mambaforge-23.11.0-0/etc/profile.d/conda.sh}"
CONDA_ENV="${CONDA_ENV:-cleanrl}"
PARTITION="${PARTITION:-shared}"
ACCOUNT="${ACCOUNT:-}"
MEM="${MEM:-16G}"
TIME_LIMIT="${TIME_LIMIT:-2:00:00}"
CPUS_PER_TASK="${CPUS_PER_TASK:-4}"
PYTHON_EXE="${PYTHON_EXE:-python}"
ENTITY="${ENTITY:-}"
PROJECT="${PROJECT:-ppo_mujoco_0.8_scale_no_advnorm_no_gradclip}"

if [[ -f "${CONDA_SH}" ]]; then
  source "${CONDA_SH}"
  conda activate "${CONDA_ENV}"
else
  echo "ERROR: conda activation script not found at ${CONDA_SH}" >&2
  exit 1
fi

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
  sbatch_args=(
    --partition "${PARTITION}"
    --mem "${MEM}"
    --time "${TIME_LIMIT}"
    --cpus-per-task "${CPUS_PER_TASK}"
  )
  if [[ -n "${ACCOUNT}" ]]; then
    sbatch_args+=(--account "${ACCOUNT}")
  fi
  exec sbatch "${sbatch_args[@]}" "$0" "$@"
fi

exec "${PYTHON_EXE}" analysis/ppo_mujoco_analysis.py \
  --entity "${ENTITY}" \
  --project "${PROJECT}" \
  "$@"
