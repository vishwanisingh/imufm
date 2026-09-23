#!/usr/bin/env bash
# Submits benchmark jobs separately for each model and eval type.
# Run ON the HPC login node: bash ~/imubfm/hpc/submit_all.sh
#
# Flags:
#   --probe-only       submit only linear_probe jobs
#   --ft-full-only     submit only ft_full (all weights updated) jobs
#   --ft-head-only     submit only ft_head_only (frozen encoder, train head) jobs
#   --ft-last-only     submit only ft_last_block (freeze all but last block) jobs
#   --no-probe         skip linear_probe jobs
#   --dry-run          print sbatch commands without submitting
set -euo pipefail

PROJECT_DIR="/home/singh.vishwa/imubfm"
HPC_DIR="${PROJECT_DIR}/hpc"
DRY_RUN=false
DO_PROBE=true
DO_FT_FULL=true
DO_FT_HEAD=true
DO_FT_LAST=true

for arg in "$@"; do
  case "${arg}" in
    --dry-run)       DRY_RUN=true ;;
    --probe-only)    DO_FT_FULL=false; DO_FT_HEAD=false; DO_FT_LAST=false ;;
    --ft-full-only)  DO_PROBE=false;   DO_FT_HEAD=false; DO_FT_LAST=false ;;
    --ft-head-only)  DO_PROBE=false;   DO_FT_FULL=false; DO_FT_LAST=false ;;
    --ft-last-only)  DO_PROBE=false;   DO_FT_FULL=false; DO_FT_HEAD=false ;;
    --no-probe)      DO_PROBE=false ;;
  esac
done

mkdir -p "${PROJECT_DIR}/logs"

[[ "${DRY_RUN}" == true ]] && echo "==> Dry run - nothing will be submitted."

submit() {
  local script="$1" eval_type="$2" time_limit="$3" mem="$4"
  if [[ "${DRY_RUN}" == true ]]; then
    echo "  [dry-run] sbatch --export=EVAL_TYPES=\"${eval_type}\",ALL --time=${time_limit} --mem=${mem} ${script}"
  else
    local job_id
    job_id=$(sbatch \
      --export=EVAL_TYPES="${eval_type}",ALL \
      --time="${time_limit}" \
      --mem="${mem}" \
      --parsable "${script}")
    echo "  Submitted $(basename ${script}) [${eval_type}] → Job ID: ${job_id}"
  fi
}

echo ""
echo "==> Probe jobs  (linear_probe - frozen features, fast)"
if [[ "${DO_PROBE}" == true ]]; then
  submit "${HPC_DIR}/run_sslwearables.sh" "linear_probe" "02:00:00" "32G"
  submit "${HPC_DIR}/run_moment.sh"       "linear_probe" "05:00:00" "64G"
  submit "${HPC_DIR}/run_imagebind.sh"    "linear_probe" "05:00:00" "64G"
  submit "${HPC_DIR}/run_unimts.sh"       "linear_probe" "02:00:00" "64G"
  # Handcrafted LR baseline - CPU only, submits directly (no EVAL_TYPES override needed)
  if [[ "${DRY_RUN}" == true ]]; then
    echo "  [dry-run] sbatch ${HPC_DIR}/run_handcrafted.sh"
  else
    hc_id=$(sbatch --parsable "${HPC_DIR}/run_handcrafted.sh")
    echo "  Submitted run_handcrafted.sh → Job ID: ${hc_id}"
  fi
fi

echo ""
echo "==> ft_full jobs  (all weights - most expensive; full regime dominates)"
if [[ "${DO_FT_FULL}" == true ]]; then
  submit "${HPC_DIR}/run_sslwearables.sh" "ft_full" "08:00:00" "32G"
  submit "${HPC_DIR}/run_moment.sh"       "ft_full" "08:00:00" "64G"
  submit "${HPC_DIR}/run_imagebind.sh"    "ft_full" "08:00:00" "64G"
  submit "${HPC_DIR}/run_unimts.sh"       "ft_full" "08:00:00" "64G"
fi

echo ""
echo "==> ft_head_only jobs  (frozen encoder - similar to probe speed)"
if [[ "${DO_FT_HEAD}" == true ]]; then
  submit "${HPC_DIR}/run_sslwearables.sh" "ft_head_only" "04:00:00" "32G"
  submit "${HPC_DIR}/run_moment.sh"       "ft_head_only" "08:00:00" "64G"
  submit "${HPC_DIR}/run_imagebind.sh"    "ft_head_only" "08:00:00" "64G"
  submit "${HPC_DIR}/run_unimts.sh"       "ft_head_only" "05:00:00" "64G"
fi

echo ""
echo "==> ft_last_block jobs  (one block unfrozen - moderate)"
if [[ "${DO_FT_LAST}" == true ]]; then
  submit "${HPC_DIR}/run_sslwearables.sh" "ft_last_block" "07:00:00" "32G"
  submit "${HPC_DIR}/run_moment.sh"       "ft_last_block" "08:00:00" "64G"
  submit "${HPC_DIR}/run_imagebind.sh"    "ft_last_block" "08:00:00" "64G"
  submit "${HPC_DIR}/run_unimts.sh"       "ft_last_block" "08:00:00" "64G"
fi

echo ""
echo "==> Monitor with:  squeue -u singh.vishwa"
echo "    Logs in:       ${PROJECT_DIR}/logs/"
echo "    Results in:    ${PROJECT_DIR}/benchmarking/hpc_results/"
