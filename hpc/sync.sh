#!/usr/bin/env bash
# Syncs local IMUBFM project to Explorer HPC via rsync.
# Run from your local machine: bash hpc/sync.sh
#
# First time (uploads code + full dataset):   bash hpc/sync.sh
# Subsequent runs (code only, skip storage):  bash hpc/sync.sh --no-data
set -euo pipefail

HPC_USER="singh.vishwa"
HPC_HOST="xfer.discovery.neu.edu"
REMOTE_BASE="/home/${HPC_USER}"
# HPC_USER="vs552"
# # HPC_HOST="erisxdl6.research.partners.org"
# REMOTE_BASE="scratch"

REMOTE_DIR="${REMOTE_BASE}/imubfm"
LOCAL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

SKIP_DATA=false
if [[ "${1:-}" == "--no-data" ]]; then
  SKIP_DATA=true
fi

echo "==> Syncing ${LOCAL_DIR}"
echo "     to  ${HPC_USER}@${HPC_HOST}:${REMOTE_DIR}"
if [[ "${SKIP_DATA}" == true ]]; then
  echo "    (skipping storage/ — code-only sync)"
else
  echo "    (including storage/ — first-time upload may take a while)"
fi

ssh "${HPC_USER}@${HPC_HOST}" "mkdir -p ${REMOTE_DIR}"

EXCLUDES=(
  --exclude='.git/'
  --exclude='__pycache__/'
  --exclude='*.pyc'
  --exclude='*.egg-info/'
  --exclude='.venv/'
  --exclude='venv/'
  --exclude='env/'
  --exclude='.env'
  --exclude='wandb/'
  --exclude='*.log'
  --exclude='benchmarking/hpc_results/'
)

if [[ "${SKIP_DATA}" == true ]]; then
  EXCLUDES+=(--exclude='storage/')
fi

rsync -avz --progress "${EXCLUDES[@]}" \
  "${LOCAL_DIR}/" \
  "${HPC_USER}@${HPC_HOST}:${REMOTE_DIR}/"

echo ""
echo "==> Sync complete."
echo "    Log in:  ssh ${HPC_USER}@login.explorer.northeastern.edu"
echo "    Project: ${REMOTE_DIR}"
