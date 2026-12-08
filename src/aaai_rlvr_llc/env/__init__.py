"""Remote environment, storage path, and GPU precision/device guards."""

from aaai_rlvr_llc.env.guards import (
    ALLOWED_REMOTE_PREFIX,
    DEFAULT_REQUIRED_REMOTE_ENV_VARS,
    MIN_SUPPORTED_COMPUTE_CAPABILITY,
    GpuDeviceInfo,
    assert_not_ssh_config,
    assert_supported_gpu,
    check_disk_space,
    inspect_cuda_devices,
    recommend_device,
    select_torch_dtype,
    validate_cuda_device,
    validate_cuda_env_vars,
    validate_remote_env_vars,
    validate_remote_path,
)
from aaai_rlvr_llc.env.paths import (
    DEFAULT_REMOTE_ROOT,
    RuntimePaths,
    resolve_runtime_paths,
)

__all__ = [
    "ALLOWED_REMOTE_PREFIX",
    "DEFAULT_REMOTE_ROOT",
    "DEFAULT_REQUIRED_REMOTE_ENV_VARS",
    "MIN_SUPPORTED_COMPUTE_CAPABILITY",
    "GpuDeviceInfo",
    "RuntimePaths",
    "assert_not_ssh_config",
    "assert_supported_gpu",
    "check_disk_space",
    "inspect_cuda_devices",
    "recommend_device",
    "resolve_runtime_paths",
    "select_torch_dtype",
    "validate_cuda_device",
    "validate_cuda_env_vars",
    "validate_remote_env_vars",
    "validate_remote_path",
]
