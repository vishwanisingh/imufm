#!/usr/bin/env bash
# Sets up the conda environment on Explorer HPC.
# Run ON the HPC after syncing: bash ~/imubfm/hpc/setup_env.sh
# Or from local: ssh singh.vishwa@login.explorer.northeastern.edu "bash /home/singh.vishwa/imubfm/hpc/setup_env.sh"
set -euo pipefail

ENV_NAME="/scratch/singh.vishwa/envs/imubfm"
REMOTE_DIR="/home/singh.vishwa/imubfm"
CUDA_VERSION="cu121"  # Explorer has cuda/12.3.0 — cu121 wheels are compatible

# Load anaconda/conda module — auto-discover whatever version is available
module purge
_load_conda() {
  # Try common module names on Northeastern Explorer/Discovery
  local candidates=(
    anaconda3/2024.06
    miniconda3/25.9.1 miniconda3/24.11.1
    anaconda3 miniconda3
  )
  for mod in "${candidates[@]}"; do
    if module load "${mod}" 2>/dev/null; then
      echo "==> Loaded module: ${mod}"
      return 0
    fi
  done
  return 1
}

if ! _load_conda; then
  if command -v conda &>/dev/null; then
    echo "==> conda found in PATH (no module needed)"
  else
    echo "ERROR: Could not find a conda module. Run 'module avail anaconda' on the"
    echo "       HPC to find the correct name, then set it in this script."
    exit 1
  fi
fi

# Initialize conda for this non-interactive shell (fixes 'source activate' failures)
eval "$(conda shell.bash hook)"
export PYTHONNOUSERSITE=1

# Create env if it doesn't already exist
if conda env list | grep -qF "${ENV_NAME}"; then
  echo "==> Conda env at '${ENV_NAME}' already exists, skipping creation."
else
  echo "==> Creating conda env at '${ENV_NAME}' (Python 3.10)..."
  conda create -y -p "${ENV_NAME}" python=3.10
fi

conda activate "${ENV_NAME}"

# Verify we are actually inside the env before installing anything
ACTIVE_ENV=$(conda info --json | python -c "import sys,json; print(json.load(sys.stdin)['active_prefix'])")
if [[ "${ACTIVE_ENV}" != "${ENV_NAME}" ]]; then
  echo "ERROR: conda activate failed — active env is '${ACTIVE_ENV}', expected '${ENV_NAME}'"
  exit 1
fi
echo "==> Active env: ${ACTIVE_ENV} (Python $(python --version))"

echo "==> Installing PyTorch (CUDA ${CUDA_VERSION})..."
pip install --upgrade pip
pip install torch torchvision torchaudio \
  --index-url "https://download.pytorch.org/whl/${CUDA_VERSION}"

echo "==> Installing core requirements..."
# Install numpy first with an explicit version that has Python 3.10/3.12 wheels
pip install "numpy>=1.26"

# requirements.txt is frozen from a local dev machine on a different CUDA
# version (currently cu13x) — installing it as-is would drag in mismatched
# nvidia-* runtime libs (e.g. nvidia-nvjitlink-cu13) on top of the cu121
# torch just installed above, breaking `import torch` with a missing
# libnvJitLink.so.12. Strip torch/torchvision/torchaudio/nvidia-* pins so
# the cu121 build from the previous step is left untouched.
grep -vE '^(torch==|torchvision==|torchaudio==|nvidia-)' "${REMOTE_DIR}/requirements.txt" \
  > /tmp/imubfm_requirements_no_cuda.txt
pip install -r /tmp/imubfm_requirements_no_cuda.txt

echo "==> Installing extra adapter dependencies..."
pip install momentfm          # MOMENT adapter
pip install wandb             # W&B logging
pip install scikit-learn      # probes / evaluation

echo "==> Installing IMUBFM package (editable)..."
cd "${REMOTE_DIR}"
pip install -e ".[dev]"

# UniMTS: install from the bundled submodule if present
UNIMTS_DIR="${REMOTE_DIR}/benchmarking/external/UniMTS"
if [[ -f "${UNIMTS_DIR}/setup.py" || -f "${UNIMTS_DIR}/pyproject.toml" ]]; then
  echo "==> Installing UniMTS from submodule..."
  pip install -e "${UNIMTS_DIR}" 2>/dev/null || true
else
  echo "WARN: UniMTS submodule not found at ${UNIMTS_DIR}."
  echo "      Run 'git submodule update --init' locally, then re-sync."
fi

echo ""
echo "==> Setup complete."
echo "    Activate with:  conda activate ${ENV_NAME}"
echo ""
echo "NOTE: ImageBind requires a separate install step (it has no pip package)."
echo "      After activating the env, run:"
echo "        pip install git+https://github.com/facebookresearch/ImageBind.git"
