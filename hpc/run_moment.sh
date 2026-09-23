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
MODELS="${MODELS:-moment moment_scratch}"
# Optional: restrict to specific regimes (e.g. "full" or "1 3 5 10") so the
# expensive full-shot regime and the cheap few-shot regimes can run as
# separate jobs with separate --time budgets. Leave unset to run every
# regime from config.yaml's few_shot_subjects list in one job.
FEW_SHOT_SUBJECTS="${FEW_SHOT_SUBJECTS:-}"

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

EXTRA_ARGS=()
RUN_NAME="${MODELS// /_}_${EVAL_TYPES// /_}"
if [[ -n "${FEW_SHOT_SUBJECTS}" ]]; then
  EXTRA_ARGS+=(--few_shot_subjects ${FEW_SHOT_SUBJECTS})
  RUN_NAME="${RUN_NAME}_${FEW_SHOT_SUBJECTS// /_}"
fi

export WANDB_MODE=offline
# Unbuffered stdout: without this, print()s only flush once the buffer fills
# or the process exits, so a `tail`/`tail -f` on the .out file shows nothing
# for hours even while the job is genuinely making per-fold progress.
python -u -m benchmarking.run_benchmark \
  --config benchmarking/config.yaml \
  --models ${MODELS} \
  --device cuda \
  --downstream_tasks injury_vs_healthy task_recognition \
  --eval_types ${EVAL_TYPES} \
  --output "${RESULTS_DIR}" \
  --wandb \
  --wandb_project IMUBFM \
  --wandb_run "${RUN_NAME}_${SLURM_JOB_ID}" \
  "${EXTRA_ARGS[@]}"

echo "==> Job finished at $(date)"
