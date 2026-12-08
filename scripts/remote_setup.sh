#!/usr/bin/env bash
# Idempotent remote setup script for manas@10.68.98.4.
# Uses /mnt/sdb1/aaai_rlvr_llc/conda_envs/rlvr_llc (Python 3.11) and installs
# the package editable without clobbering pre-installed CUDA wheels.

set -euo pipefail

SKIP_GPU_CHECK=0
WITH_DEPS=0
for arg in "$@"; do
    case "${arg}" in
        --skip-gpu-check)
            SKIP_GPU_CHECK=1
            ;;
        --with-deps)
            WITH_DEPS=1
            ;;
        *)
            echo "Unknown argument: ${arg}" >&2
            exit 2
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Inherit /mnt/sdb1 mount, prefix, cache, GPU mask, and disk space guards
# shellcheck source=scripts/env_vars.sh
source "${SCRIPT_DIR}/env_vars.sh"

echo "=== Disk Usage Audit (/ vs /mnt/sdb1) ==="
df -h / /mnt/sdb1

if [[ "${SKIP_GPU_CHECK}" -eq 0 ]]; then
    echo "=== GPU Audit (CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER}, CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}) ==="
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "ERROR: nvidia-smi not found. Pass --skip-gpu-check to bypass." >&2
        exit 1
    fi
    nvidia-smi --query-gpu=index,name,memory.total,compute_cap --format=csv,noheader
    echo "NOTE: GPU 1 (RTX 3070, sm_86 / 8.6) is supported (bf16=True, seen as cuda:0 under CUDA_VISIBLE_DEVICES=1); GPU 0 & 2 (GTX 1080, sm_61 / 6.1) are UNSUPPORTED by torch 2.15.0+cu132."
fi

MINIFORGE_DIR="${MINIFORGE_DIR:-$HOME/miniforge3}"
CONDA_SH="${MINIFORGE_DIR}/etc/profile.d/conda.sh"
if [[ ! -f "${CONDA_SH}" ]]; then
    echo "ERROR: Miniforge conda.sh not found at ${CONDA_SH}." >&2
    exit 1
fi

# shellcheck disable=SC1090
set +u
source "${CONDA_SH}"
set -u

echo "=== Provisioning Conda Environment (${AAAI_CONDA_ENV_DIR}) ==="
if [[ ! -d "${AAAI_CONDA_ENV_DIR}/conda-meta" ]]; then
    conda create -y -p "${AAAI_CONDA_ENV_DIR}" python=3.11 pip
else
    echo "Reusing existing conda environment at ${AAAI_CONDA_ENV_DIR}"
fi

set +u
conda activate "${AAAI_CONDA_ENV_DIR}"
set -u

PYTHON_BIN="$(command -v python)"
PIP_BIN="$(command -v pip)"
PYTHON_CANON="$(realpath -m -- "${PYTHON_BIN}")"
PIP_CANON="$(realpath -m -- "${PIP_BIN}")"

if [[ "${PYTHON_CANON}" != /mnt/sdb1/* || "${PIP_CANON}" != /mnt/sdb1/* ]]; then
    echo "ERROR: Active python (${PYTHON_CANON}) or pip (${PIP_CANON}) is not under /mnt/sdb1/." >&2
    exit 1
fi

PY_VER="$(python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [[ "${PY_VER}" != "3.11" ]]; then
    echo "ERROR: Expected Python 3.11 in ${AAAI_CONDA_ENV_DIR}, found ${PY_VER}." >&2
    exit 1
fi

echo "=== Installing aaai-rlvr-llc (editable) ==="
if [[ "${WITH_DEPS}" -eq 0 ]] && python -c "import torch, transformers, transformer_lens, devinterp, ruptures" >/dev/null 2>&1; then
    echo "Pre-installed core dependencies detected; installing editable package with --no-deps to preserve CUDA wheels."
    pip install --no-cache-dir --no-deps -e "${REPO_DIR}"
else
    pip install --no-cache-dir -e "${REPO_DIR}"
fi

echo "=== Verifying Core Imports & CUDA Visibility ==="
"${AAAI_CONDA_ENV_DIR}/bin/python" -c "
import aaai_rlvr_llc
import torch
import transformers
import transformer_lens
import devinterp
import ruptures
import datasets
import accelerate
import bitsandbytes
cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None
print(
    'OK',
    'version=' + aaai_rlvr_llc.__version__,
    'torch=' + torch.__version__,
    'cuda=' + str(torch.cuda.is_available()),
    'gpus=' + str(torch.cuda.device_count()),
    'cap=' + str(cap),
)
"
