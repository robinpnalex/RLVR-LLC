#!/usr/bin/env bash
# Environment setup for remote execution on manas@10.68.98.4.
# Redirects ALL conda, HuggingFace, PyTorch, pip, XDG, temp, checkpoint,
# log, and output paths onto /mnt/sdb1/aaai_rlvr_llc (never / or ~/.ssh/config),
# and pins CUDA execution to GPU 1 (RTX 3070, sm_86).

if (return 0 2>/dev/null); then
    _AAAI_SOURCED=1
else
    _AAAI_SOURCED=0
fi

_aaai_fail() {
    echo "ERROR [env_vars.sh]: $*" >&2
    if [[ "${_AAAI_SOURCED}" -eq 1 ]]; then
        return 1
    else
        exit 1
    fi
}

_aaai_canonicalize() {
    local target="$1"
    if command -v realpath >/dev/null 2>&1; then
        realpath -m -- "${target}"
    elif command -v readlink >/dev/null 2>&1; then
        readlink -m -- "${target}"
    elif command -v python3 >/dev/null 2>&1; then
        python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "${target}"
    else
        echo "${target}"
    fi
}

if [[ ! -d "/mnt/sdb1" ]]; then
    _aaai_fail "/mnt/sdb1 does not exist. Refusing to write onto /." || return 1
fi

_aaai_root_dev="$(df -P / | awk 'NR==2 {print $1}')"
_aaai_sdb1_dev="$(df -P /mnt/sdb1 | awk 'NR==2 {print $1}')"
if [[ -z "${_aaai_sdb1_dev}" || "${_aaai_sdb1_dev}" == "${_aaai_root_dev}" ]]; then
    _aaai_fail "/mnt/sdb1 is not mounted on a separate block device from / (${_aaai_sdb1_dev:-unknown})." || return 1
fi

_aaai_raw_root="${AAAI_REMOTE_ROOT:-/mnt/sdb1/aaai_rlvr_llc}"
_aaai_resolved_root="$(_aaai_canonicalize "${_aaai_raw_root}")"

if [[ "${_aaai_resolved_root}" != /mnt/sdb1/* ]]; then
    _aaai_fail "AAAI_REMOTE_ROOT (${_aaai_resolved_root}) must reside strictly under /mnt/sdb1/." || return 1
fi

export AAAI_REMOTE_ROOT="${_aaai_resolved_root}"
export AAAI_REPO_DIR="${AAAI_REMOTE_ROOT}/repo"
export AAAI_CONDA_ENV_NAME="rlvr_llc"
export AAAI_CONDA_ENV_DIR="${AAAI_REMOTE_ROOT}/conda_envs/${AAAI_CONDA_ENV_NAME}"
export CONDA_ENVS_DIRS="${AAAI_REMOTE_ROOT}/conda_envs"
export CONDA_PKGS_DIRS="${AAAI_REMOTE_ROOT}/conda_pkgs"
export HF_HOME="${AAAI_REMOTE_ROOT}/hf_cache"
export HF_HUB_CACHE="${AAAI_REMOTE_ROOT}/hf_cache/hub"
export TRANSFORMERS_CACHE="${AAAI_REMOTE_ROOT}/hf_cache/transformers"
export HF_DATASETS_CACHE="${AAAI_REMOTE_ROOT}/hf_cache/datasets"
export TORCH_HOME="${AAAI_REMOTE_ROOT}/torch_cache"
export PIP_CACHE_DIR="${AAAI_REMOTE_ROOT}/pip_cache"
export XDG_CACHE_HOME="${AAAI_REMOTE_ROOT}/xdg_cache"
export TMPDIR="${AAAI_REMOTE_ROOT}/tmp"
export TEMP="${TMPDIR}"
export TMP="${TMPDIR}"
export AAAI_CHECKPOINT_DIR="${AAAI_REMOTE_ROOT}/checkpoints"
export AAAI_LOG_DIR="${AAAI_REMOTE_ROOT}/logs"
export AAAI_OUTPUT_DIR="${AAAI_REMOTE_ROOT}/outputs"

# Pin GPU scheduling strictly to GPU 1 (RTX 3070 sm_86; GTX 1080 sm_61 on 0/2 is unsupported)
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=1

# Verify every exported directory resolves strictly under /mnt/sdb1/
for _aaai_var in \
    AAAI_REMOTE_ROOT \
    AAAI_REPO_DIR \
    AAAI_CONDA_ENV_DIR \
    CONDA_ENVS_DIRS \
    CONDA_PKGS_DIRS \
    HF_HOME \
    HF_HUB_CACHE \
    TRANSFORMERS_CACHE \
    HF_DATASETS_CACHE \
    TORCH_HOME \
    PIP_CACHE_DIR \
    XDG_CACHE_HOME \
    TMPDIR \
    TEMP \
    TMP \
    AAAI_CHECKPOINT_DIR \
    AAAI_LOG_DIR \
    AAAI_OUTPUT_DIR; do
    eval "_aaai_val=\"\${${_aaai_var}}\""
    _aaai_canon="$(_aaai_canonicalize "${_aaai_val}")"
    if [[ "${_aaai_canon}" != /mnt/sdb1/* ]]; then
        _aaai_fail "Variable ${_aaai_var} (${_aaai_canon}) resolves outside /mnt/sdb1/." || return 1
    fi
done

# Disk space checks (KB from df -Pk)
_aaai_min_free_gb="${AAAI_MIN_REMOTE_FREE_GB:-20}"
_aaai_sdb1_avail_kb="$(df -Pk /mnt/sdb1 | awk 'NR==2 {print $4}')"
_aaai_sdb1_avail_gb=$(( _aaai_sdb1_avail_kb / 1024 / 1024 ))
if [[ "${_aaai_sdb1_avail_gb}" -lt "${_aaai_min_free_gb}" ]]; then
    _aaai_fail "/mnt/sdb1 free space (${_aaai_sdb1_avail_gb} GB) is below required ${_aaai_min_free_gb} GB." || return 1
fi

_aaai_root_pct="$(df -P / | awk 'NR==2 {gsub("%","",$5); print $5}')"
_aaai_root_avail_kb="$(df -Pk / | awk 'NR==2 {print $4}')"
_aaai_root_avail_gb=$(( _aaai_root_avail_kb / 1024 / 1024 ))
if [[ "${_aaai_root_pct:-0}" -ge 95 || "${_aaai_root_avail_gb:-0}" -lt 5 ]]; then
    echo "WARNING [env_vars.sh]: / is at ${_aaai_root_pct}% usage (${_aaai_root_avail_gb} GB free). Never write caches or checkpoints to /." >&2
fi

mkdir -p \
    "${CONDA_ENVS_DIRS}" \
    "${CONDA_PKGS_DIRS}" \
    "${HF_HOME}" \
    "${HF_HUB_CACHE}" \
    "${TRANSFORMERS_CACHE}" \
    "${HF_DATASETS_CACHE}" \
    "${TORCH_HOME}" \
    "${PIP_CACHE_DIR}" \
    "${XDG_CACHE_HOME}" \
    "${TMPDIR}" \
    "${AAAI_CHECKPOINT_DIR}" \
    "${AAAI_LOG_DIR}" \
    "${AAAI_OUTPUT_DIR}" || {
    _aaai_fail "Failed to create storage directories under ${AAAI_REMOTE_ROOT}." || return 1
}

unset -f _aaai_fail _aaai_canonicalize
unset _AAAI_SOURCED _aaai_root_dev _aaai_sdb1_dev _aaai_raw_root _aaai_resolved_root \
      _aaai_var _aaai_val _aaai_canon _aaai_min_free_gb _aaai_sdb1_avail_kb \
      _aaai_sdb1_avail_gb _aaai_root_pct _aaai_root_avail_kb _aaai_root_avail_gb
