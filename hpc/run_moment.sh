#!/usr/bin/env bash
#SBATCH --job-name=imubfm_moment
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:1
#SBATCH --output=/home/singh.vishwa/imubfm/logs/moment_%j.out
#SBATCH --error=/home/singh.vishwa/imubfm/logs/moment_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=singh.vishwa@northeastern.edu

set -euo pipefail

PROJECT_DIR="/home/singh.vishwa/imubfm"
ENV_NAME="/scratch/singh.vishwa/envs/imubfm"
RESULTS_DIR="${PROJECT_DIR}/benchmarking/hpc_results"
EVAL_TYPES="${EVAL_TYPES:-linear_probe ft_full ft_head_only ft_last_block}"

mkdir -p "${PROJECT_DIR}/logs" "${RESULTS_DIR}"

echo "==> Job started at $(date)"
echo "    Node: $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

module purge
for _mod in anaconda3/2024.06 miniconda3/25.9.1 miniconda3/24.11.1 anaconda3 miniconda3; do
  module load "${_mod}" 2>/dev/null && break
done
command -v conda &>/dev/null || { echo "ERROR: conda not found"; exit 1; }

eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME}"
export PYTHONNOUSERSITE=1

cd "${PROJECT_DIR}"

# Compute nodes have no outbound internet, so MOMENT can't download weights
# here. Pre-populate this cache from the login node (or rsync it from a
# machine that already has it), then force offline mode so from_pretrained
# never attempts a network call and just reads the local cache.
export HF_HOME="/scratch/singh.vishwa/.cache/huggingface"
export HF_HUB_OFFLINE=1
mkdir -p "${HF_HOME}"

export WANDB_MODE=offline
python -m benchmarking.run_benchmark \
  --config benchmarking/config.yaml \
  --models moment moment_scratch \
  --device cuda \
  --downstream_tasks injury_vs_healthy task_recognition \
  --eval_types ${EVAL_TYPES} \
  --output "${RESULTS_DIR}" \
  --wandb \
  --wandb_project IMUBFM \
  --wandb_run "moment_${EVAL_TYPES// /_}_${SLURM_JOB_ID}"

echo "==> Job finished at $(date)"
