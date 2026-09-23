#!/usr/bin/env bash
#SBATCH --job-name=imubfm_handcrafted
#SBATCH --partition=short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=/home/singh.vishwa/imubfm/logs/handcrafted_%j.out
#SBATCH --error=/home/singh.vishwa/imubfm/logs/handcrafted_%j.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=singh.vishwa@northeastern.edu

set -euo pipefail

PROJECT_DIR="/home/singh.vishwa/imubfm"
ENV_NAME="/scratch/singh.vishwa/envs/imubfm"
RESULTS_DIR="${PROJECT_DIR}/benchmarking/hpc_results"

mkdir -p "${PROJECT_DIR}/logs" "${RESULTS_DIR}"

echo "==> Job started at $(date)"
echo "    Node: $(hostname)"

module purge
for _mod in anaconda3/2024.06 miniconda3/25.9.1 miniconda3/24.11.1 anaconda3 miniconda3; do
  module load "${_mod}" 2>/dev/null && break
done
command -v conda &>/dev/null || { echo "ERROR: conda not found"; exit 1; }

eval "$(conda shell.bash hook)"
conda activate "${ENV_NAME}"
export PYTHONNOUSERSITE=1

cd "${PROJECT_DIR}"

# Handcrafted (LR baseline) - CPU only, linear_probe only, all regimes
export WANDB_MODE=offline
python -m benchmarking.run_benchmark \
  --config benchmarking/config.yaml \
  --models handcrafted \
  --device cpu \
  --downstream_tasks injury_vs_healthy task_recognition \
  --eval_types linear_probe \
  --output "${RESULTS_DIR}" \
  --wandb \
  --wandb_project IMUBFM \
  --wandb_run "handcrafted_${SLURM_JOB_ID}"

echo "==> Job finished at $(date)"
