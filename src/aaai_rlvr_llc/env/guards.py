"""Storage path, SSH config, disk space, and CUDA device/dtype guards.

Enforces two critical operational invariants for remote execution on ``manas``:
1. All remote code, conda environments, HuggingFace/Torch caches, temp files,
   and checkpoints must resolve strictly inside ``/mnt/sdb1`` (never ``/``,
   ``/tmp``, or ``~/.ssh/config``).
2. GPU workloads must target supported Ampere+ hardware (GPU 1 RTX 3070
   ``sm_86``) and reject unsupported Pascal ``sm_61`` devices (GPU 0 & GPU 2
   GTX 1080) under ``torch 2.15.0+cu132``.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import TYPE_CHECKING, Mapping, Sequence

if TYPE_CHECKING:
    import torch

ALLOWED_REMOTE_PREFIX = Path("/mnt/sdb1")
MIN_SUPPORTED_COMPUTE_CAPABILITY: tuple[int, int] = (7, 0)
SUPPORTED_CUDA_VISIBLE_DEVICES: tuple[str, ...] = ("1",)

DEFAULT_REQUIRED_REMOTE_ENV_VARS: tuple[str, ...] = (
    "AAAI_REMOTE_ROOT",
    "CONDA_ENVS_DIRS",
    "CONDA_PKGS_DIRS",
    "HF_HOME",
    "HF_HUB_CACHE",
    "TRANSFORMERS_CACHE",
    "HF_DATASETS_CACHE",
    "TORCH_HOME",
    "PIP_CACHE_DIR",
    "TMPDIR",
)

_MULTI_PATH_ENV_VARS: frozenset[str] = frozenset({"CONDA_ENVS_DIRS", "CONDA_PKGS_DIRS"})


@dataclass(frozen=True)
class GpuDeviceInfo:
    """Metadata describing an inspected CUDA device."""

    index: int
    name: str
    total_memory_gb: float
    compute_capability: tuple[int, int]
    supports_bf16: bool
    supports_fp16: bool
    is_supported: bool = True


def _expand_with_home(path: Path | str, home_dir: Path | str | None = None) -> Path:
    """Expand leading ``~`` using ``home_dir`` when supplied, rejecting empty paths."""
    raw = str(path)
    if not raw.strip():
        raise ValueError("Path cannot be empty or whitespace-only.")
    base_home = Path(home_dir).expanduser() if home_dir is not None else Path.home()
    if raw == "~":
        return base_home
    if raw.startswith("~/") or raw.startswith("~" + os.sep):
        return base_home / raw[2:]
    return Path(raw).expanduser()


def assert_not_ssh_config(
    path: Path | str,
    *,
    home_dir: Path | str | None = None,
) -> Path:
    """Reject any path targeting ``~/.ssh`` or ``~/.ssh/config`` (including symlinks)."""
    if isinstance(path, str) and not path.strip():
        raise ValueError("Path cannot be empty or whitespace-only.")
    expanded = _expand_with_home(path, home_dir=home_dir)
    resolved = expanded.resolve(strict=False)

    base_home = Path(home_dir).expanduser() if home_dir is not None else Path.home()
    ssh_dir_raw = base_home / ".ssh"
    ssh_dir_resolved = ssh_dir_raw.resolve(strict=False)
    ssh_config_raw = ssh_dir_raw / "config"
    ssh_config_resolved = ssh_config_raw.resolve(strict=False)

    forbidden_exact = {ssh_dir_raw, ssh_dir_resolved, ssh_config_raw, ssh_config_resolved}
    if expanded in forbidden_exact or resolved in forbidden_exact:
        raise ValueError(
            f"Refusing path {path!r}: touches protected SSH path ({ssh_config_raw})."
        )
    if (
        expanded.is_relative_to(ssh_dir_raw)
        or resolved.is_relative_to(ssh_dir_raw)
        or resolved.is_relative_to(ssh_dir_resolved)
    ):
        raise ValueError(
            f"Refusing path {path!r}: resolves inside protected SSH directory ({ssh_dir_raw})."
        )
    return resolved


def validate_remote_path(
    path: Path | str,
    *,
    allowed_root: Path | str = ALLOWED_REMOTE_PREFIX,
    home_dir: Path | str | None = None,
    name: str = "remote path",
) -> Path:
    """Verify ``path`` resolves inside ``allowed_root`` (``/mnt/sdb1`` by default).

    Handles symlinks such as ``~/storage -> /mnt/sdb1`` while rejecting:
    - empty/whitespace-only strings (preventing silent CWD fallback),
    - fake non-symlink ``~/storage`` directories residing on ``/`` or ``/tmp``,
    - path-prefix lookalikes such as ``/mnt/sdb1_fake``,
    - parent traversals like ``/mnt/sdb1/../../tmp``,
    - ``~/.ssh/config`` and symlinks pointing to it.
    """
    resolved = assert_not_ssh_config(path, home_dir=home_dir)
    allowed_expanded = _expand_with_home(allowed_root, home_dir=home_dir)
    allowed_resolved = allowed_expanded.resolve(strict=False)

    if resolved == Path("/"):
        raise ValueError(f"{name} ({path!r}) cannot point to root '/'.")
    if not resolved.is_relative_to(allowed_resolved):
        raise ValueError(
            f"{name} ({path!r} -> {resolved}) must reside under {allowed_resolved}."
        )
    return resolved


def validate_cuda_env_vars(
    env: Mapping[str, str] | None = None,
    *,
    allowed_visible_devices: Sequence[str] = SUPPORTED_CUDA_VISIBLE_DEVICES,
) -> tuple[str, str]:
    """Validate that CUDA masking pins execution to supported GPU(s) via PCI bus order."""
    env_map = os.environ if env is None else env
    order = env_map.get("CUDA_DEVICE_ORDER", "").strip()
    if order != "PCI_BUS_ID":
        raise ValueError(
            f"CUDA_DEVICE_ORDER must be 'PCI_BUS_ID' (got {order!r}) so GPU 1 (RTX 3070) is deterministically selected."
        )

    visible = env_map.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible:
        raise ValueError(
            "CUDA_VISIBLE_DEVICES must be explicitly set (e.g. '1') to avoid scheduling onto unsupported sm_61 GPUs (0, 2)."
        )

    tokens = [tok.strip() for tok in visible.split(",") if tok.strip()]
    allowed_set = {str(dev).strip() for dev in allowed_visible_devices}
    disallowed = [tok for tok in tokens if tok not in allowed_set]
    if not tokens or disallowed:
        raise ValueError(
            f"CUDA_VISIBLE_DEVICES={visible!r} exposes unsupported GPU(s) {disallowed}; "
            f"allowed PCI device(s): {sorted(allowed_set)}."
        )
    return order, visible


def _validate_optional_cuda_env(env: Mapping[str, str] | None) -> None:
    """Validate CUDA_DEVICE_ORDER and CUDA_VISIBLE_DEVICES when present in env or os.environ."""
    env_to_check = os.environ if env is None else env
    has_order = "CUDA_DEVICE_ORDER" in env_to_check
    order = env_to_check.get("CUDA_DEVICE_ORDER", "").strip()
    if has_order and order != "PCI_BUS_ID":
        raise ValueError(
            f"CUDA_DEVICE_ORDER must be 'PCI_BUS_ID' (got {order!r}) so GPU 1 (RTX 3070) is deterministically selected."
        )

    if "CUDA_VISIBLE_DEVICES" in env_to_check:
        visible = env_to_check.get("CUDA_VISIBLE_DEVICES", "").strip()
        if not visible:
            raise ValueError(
                "CUDA_VISIBLE_DEVICES is set but empty; set CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=1."
            )
        if order != "PCI_BUS_ID":
            raise ValueError(
                "CUDA_VISIBLE_DEVICES requires CUDA_DEVICE_ORDER='PCI_BUS_ID' "
                "(FASTEST_FIRST or unset ordering can map device 1 to GTX 1080 sm_61)."
            )
        tokens = [tok.strip() for tok in visible.split(",") if tok.strip()]
        if not tokens:
            raise ValueError("CUDA_VISIBLE_DEVICES contains no valid device indices.")
        bad = [tok for tok in tokens if tok in {"0", "2"}]
        if bad:
            raise ValueError(
                f"CUDA_VISIBLE_DEVICES={visible!r} targets unsupported GTX 1080 sm_61 GPU(s) {bad}. "
                "Use CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES=1 (RTX 3070 sm_86)."
            )


def validate_remote_env_vars(
    env: Mapping[str, str] | None = None,
    *,
    allowed_root: Path | str = ALLOWED_REMOTE_PREFIX,
    required_vars: Sequence[str] = DEFAULT_REQUIRED_REMOTE_ENV_VARS,
    home_dir: Path | str | None = None,
    require_cuda_mask: bool = True,
) -> dict[str, Path]:
    """Validate all required remote storage env vars (and optionally CUDA masking)."""
    env_map = os.environ if env is None else env
    validated: dict[str, Path] = {}

    for var in required_vars:
        raw_val = env_map.get(var, "").strip()
        if not raw_val:
            raise ValueError(f"Missing or empty remote environment variable: {var}")
        if var in _MULTI_PATH_ENV_VARS:
            entries = [part for part in raw_val.split(os.pathsep) if part.strip()]
            if not entries:
                raise ValueError(f"Environment variable {var} has no valid path entries.")
            resolved_entries = [
                validate_remote_path(
                    entry,
                    allowed_root=allowed_root,
                    home_dir=home_dir,
                    name=var,
                )
                for entry in entries
            ]
            validated[var] = resolved_entries[0]
        else:
            validated[var] = validate_remote_path(
                raw_val,
                allowed_root=allowed_root,
                home_dir=home_dir,
                name=var,
            )

    if require_cuda_mask:
        validate_cuda_env_vars(env_map)

    return validated


def check_disk_space(
    path: Path | str,
    min_free_gb: float = 10.0,
) -> tuple[float, float]:
    """Return ``(free_gb, total_gb)`` for ``path`` and raise if below ``min_free_gb``."""
    target = Path(path).expanduser().resolve(strict=False)
    probe = target
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    usage = shutil.disk_usage(probe)
    gib = float(1024**3)
    free_gb = usage.free / gib
    total_gb = usage.total / gib
    if free_gb < min_free_gb:
        raise ValueError(
            f"Insufficient disk space at {probe} (for {target}): "
            f"{free_gb:.2f} GiB free < required {min_free_gb:.2f} GiB."
        )
    return free_gb, total_gb


def inspect_cuda_devices() -> list[GpuDeviceInfo]:
    """Inspect visible CUDA devices without failing when CUDA is unavailable."""
    import torch

    if not torch.cuda.is_available():
        return []

    devices: list[GpuDeviceInfo] = []
    count = torch.cuda.device_count()
    for idx in range(count):
        props = torch.cuda.get_device_properties(idx)
        cap = torch.cuda.get_device_capability(idx)
        devices.append(
            GpuDeviceInfo(
                index=idx,
                name=str(props.name),
                total_memory_gb=float(props.total_memory) / float(1024**3),
                compute_capability=(int(cap[0]), int(cap[1])),
                supports_bf16=cap >= (8, 0),
                supports_fp16=cap >= (5, 3),
                is_supported=cap >= MIN_SUPPORTED_COMPUTE_CAPABILITY,
            )
        )
    return devices


def assert_supported_gpu(
    compute_capability: tuple[int, int] | None = None,
    *,
    device_index: int | None = None,
    cuda_available: bool | None = None,
    env: Mapping[str, str] | None = None,
    allow_cpu: bool = True,
) -> tuple[int, int] | None:
    """Validate that the selected CUDA device is supported (rejects ``sm_61``).

    Returns the validated ``(major, minor)`` compute capability on CUDA, or
    ``None`` when running on CPU with ``allow_cpu=True``.
    """
    _validate_optional_cuda_env(env)

    if cuda_available is None:
        if compute_capability is not None:
            is_cuda = True
        else:
            import torch

            is_cuda = bool(torch.cuda.is_available())
    else:
        is_cuda = bool(cuda_available)

    if not is_cuda:
        if allow_cpu:
            return None
        raise ValueError("No supported CUDA device is available.")

    if compute_capability is None:
        import torch

        count = torch.cuda.device_count()
        if count <= 0:
            if allow_cpu:
                return None
            raise ValueError("CUDA reported available, but device_count() is 0.")
        idx = 0 if device_index is None else int(device_index)
        if idx < 0 or idx >= count:
            raise ValueError(
                f"CUDA device_index={idx} out of range for device_count={count}."
            )
        cap = torch.cuda.get_device_capability(idx)
        cap_tuple = (int(cap[0]), int(cap[1]))
    else:
        cap_tuple = (int(compute_capability[0]), int(compute_capability[1]))

    if cap_tuple < MIN_SUPPORTED_COMPUTE_CAPABILITY:
        raise ValueError(
            f"Unsupported CUDA compute capability sm_{cap_tuple[0]}{cap_tuple[1]} {cap_tuple}: "
            "GTX 1080 (sm_61) is unsupported by torch 2.15.0+cu132. "
            "Schedule onto GPU 1 (RTX 3070, sm_86) with CUDA_VISIBLE_DEVICES=1 or use CPU."
        )
    return cap_tuple


validate_cuda_device = assert_supported_gpu


def select_torch_dtype(
    requested: str | "torch.dtype" = "auto",
    *,
    device_index: int | None = None,
    compute_capability: tuple[int, int] | None = None,
    cuda_available: bool | None = None,
    env: Mapping[str, str] | None = None,
) -> "torch.dtype":
    """Select a safe ``torch.dtype`` for the target device.

    - CPU (``cuda_available=False``): ``"auto"`` or ``"fp32"`` -> ``torch.float32``;
      ``"bf16"`` or ``"fp16"`` raises ``ValueError``.
    - Supported CUDA (``sm_86`` RTX 3070): ``"auto"`` -> ``torch.bfloat16``;
      ``"bf16"``, ``"fp16"``, ``"fp32"`` are honored.
    - Unsupported CUDA (``sm_61`` GTX 1080): raises ``ValueError``.
    """
    import torch

    if isinstance(requested, torch.dtype):
        dtype_map = {
            torch.bfloat16: "bf16",
            torch.float16: "fp16",
            torch.float32: "fp32",
        }
        if requested not in dtype_map:
            raise ValueError(f"Unsupported torch.dtype requested: {requested!r}")
        norm = dtype_map[requested]
    else:
        key = str(requested).strip().lower()
        alias_map = {
            "auto": "auto",
            "bf16": "bf16",
            "bfloat16": "bf16",
            "fp16": "fp16",
            "float16": "fp16",
            "fp32": "fp32",
            "float32": "fp32",
        }
        if key not in alias_map:
            raise ValueError(f"Unknown dtype specification: {requested!r}")
        norm = alias_map[key]

    cap = assert_supported_gpu(
        compute_capability=compute_capability,
        device_index=device_index,
        cuda_available=cuda_available,
        env=env,
        allow_cpu=True,
    )

    if cap is None:
        if norm in {"auto", "fp32"}:
            return torch.float32
        raise ValueError(
            f"Requested precision {norm!r} is not supported on CPU; use 'auto' or 'fp32'."
        )

    if norm == "auto":
        return torch.bfloat16 if cap >= (8, 0) else torch.float32

    if norm == "bf16":
        if cap < (8, 0):
            raise ValueError(
                f"bfloat16 requires compute capability >= (8, 0), got {cap}."
            )
        if compute_capability is None and hasattr(torch.cuda, "is_bf16_supported"):
            idx = 0 if device_index is None else int(device_index)
            with torch.cuda.device(idx):
                if not torch.cuda.is_bf16_supported():
                    raise ValueError(
                        f"CUDA device {idx} reports is_bf16_supported() == False."
                    )
        return torch.bfloat16

    if norm == "fp16":
        return torch.float16

    return torch.float32


def recommend_device(
    prefer_bf16: bool = True,
    *,
    env: Mapping[str, str] | None = None,
) -> str:
    """Return ``'cuda:<idx>'`` for the best supported GPU, or ``'cpu'`` if no CUDA exists.

    Raises ``ValueError`` if CUDA devices are present but all are unsupported
    (e.g. ``sm_61`` GTX 1080) or if ``env`` / ``os.environ`` violates GPU pinning.
    """
    _validate_optional_cuda_env(env)

    devices = inspect_cuda_devices()
    if not devices:
        return "cpu"

    supported = [
        dev for dev in devices if dev.compute_capability >= MIN_SUPPORTED_COMPUTE_CAPABILITY
    ]
    if not supported:
        caps = [dev.compute_capability for dev in devices]
        raise ValueError(
            f"All detected CUDA devices {caps} are below minimum supported compute capability "
            f"{MIN_SUPPORTED_COMPUTE_CAPABILITY} (GTX 1080 sm_61 is unsupported by torch 2.15.0+cu132)."
        )

    if prefer_bf16:
        bf16_devs = [dev for dev in supported if dev.supports_bf16]
        pool = bf16_devs if bf16_devs else supported
    else:
        pool = supported

    best = max(pool, key=lambda d: (d.compute_capability, d.total_memory_gb, -d.index))
    return f"cuda:{best.index}"
