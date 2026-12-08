"""Runtime path resolution separating local repo artifacts from ``/mnt/sdb1`` storage."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Literal, Mapping

from aaai_rlvr_llc.env.guards import (
    ALLOWED_REMOTE_PREFIX,
    assert_not_ssh_config,
    validate_remote_path,
)

DEFAULT_REMOTE_ROOT = Path("/mnt/sdb1/aaai_rlvr_llc")


def _expand_path(value: Path | str, home_dir: Path | str | None = None) -> Path:
    raw = str(value)
    if not raw.strip():
        raise ValueError("Path cannot be empty or whitespace-only.")
    base_home = Path(home_dir).expanduser() if home_dir is not None else Path.home()
    if raw == "~":
        return base_home
    if raw.startswith("~/") or raw.startswith("~" + os.sep):
        return base_home / raw[2:]
    return Path(raw).expanduser()


@dataclass(frozen=True)
class RuntimePaths:
    """Resolved runtime paths for local CPU execution or remote ``/mnt/sdb1`` compute."""

    mode: Literal["local", "remote"]
    repo_root: Path
    artifacts_dir: Path
    storage_root: Path
    conda_envs_dir: Path
    conda_pkgs_dir: Path
    hf_home: Path
    hf_hub_cache: Path
    transformers_cache: Path
    hf_datasets_cache: Path
    torch_home: Path
    pip_cache_dir: Path
    tmp_dir: Path
    checkpoints_dir: Path
    logs_dir: Path
    outputs_dir: Path
    allowed_remote_root: Path = ALLOWED_REMOTE_PREFIX
    xdg_cache_dir: Path | None = None

    @property
    def effective_xdg_cache_dir(self) -> Path:
        return self.xdg_cache_dir if self.xdg_cache_dir is not None else self.storage_root / "xdg_cache"

    @property
    def conda_env_dir(self) -> Path:
        return self.conda_envs_dir / "rlvr_llc"

    @property
    def preregistration_path(self) -> Path:
        return self.artifacts_dir / "preregistration.json"

    @property
    def results_dir(self) -> Path:
        return self.artifacts_dir / "results"

    @property
    def failure_cases_dir(self) -> Path:
        return self.artifacts_dir / "failure_cases"

    @property
    def checkpoint_manifest_path(self) -> Path:
        return self.checkpoints_dir / "manifest.json"

    def validate(self, home_dir: Path | str | None = None) -> None:
        """Validate SSH safety for all paths and ``/mnt/sdb1`` confinement in remote mode."""
        all_paths = (
            self.repo_root,
            self.artifacts_dir,
            self.storage_root,
            self.conda_envs_dir,
            self.conda_pkgs_dir,
            self.hf_home,
            self.hf_hub_cache,
            self.transformers_cache,
            self.hf_datasets_cache,
            self.torch_home,
            self.pip_cache_dir,
            self.effective_xdg_cache_dir,
            self.tmp_dir,
            self.checkpoints_dir,
            self.logs_dir,
            self.outputs_dir,
        )
        for p in all_paths:
            assert_not_ssh_config(p, home_dir=home_dir)

        if self.mode == "remote":
            remote_paths = {
                "storage_root": self.storage_root,
                "conda_envs_dir": self.conda_envs_dir,
                "conda_pkgs_dir": self.conda_pkgs_dir,
                "hf_home": self.hf_home,
                "hf_hub_cache": self.hf_hub_cache,
                "transformers_cache": self.transformers_cache,
                "hf_datasets_cache": self.hf_datasets_cache,
                "torch_home": self.torch_home,
                "pip_cache_dir": self.pip_cache_dir,
                "xdg_cache_dir": self.effective_xdg_cache_dir,
                "tmp_dir": self.tmp_dir,
                "checkpoints_dir": self.checkpoints_dir,
                "logs_dir": self.logs_dir,
                "outputs_dir": self.outputs_dir,
            }
            for name, p in remote_paths.items():
                validate_remote_path(
                    p,
                    allowed_root=self.allowed_remote_root,
                    home_dir=home_dir,
                    name=name,
                )

    def ensure_dirs(self, home_dir: Path | str | None = None) -> None:
        """Validate paths and create all required directories."""
        self.validate(home_dir=home_dir)
        for directory in (
            self.artifacts_dir,
            self.results_dir,
            self.failure_cases_dir,
            self.storage_root,
            self.conda_envs_dir,
            self.conda_pkgs_dir,
            self.hf_home,
            self.hf_hub_cache,
            self.transformers_cache,
            self.hf_datasets_cache,
            self.torch_home,
            self.pip_cache_dir,
            self.effective_xdg_cache_dir,
            self.tmp_dir,
            self.checkpoints_dir,
            self.logs_dir,
            self.outputs_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def to_env_dict(self) -> dict[str, str]:
        """Export environment variable dictionary matching ``scripts/env_vars.sh``."""
        env_dict: dict[str, str] = {
            "CONDA_ENVS_DIRS": str(self.conda_envs_dir),
            "CONDA_PKGS_DIRS": str(self.conda_pkgs_dir),
            "HF_HOME": str(self.hf_home),
            "HF_HUB_CACHE": str(self.hf_hub_cache),
            "TRANSFORMERS_CACHE": str(self.transformers_cache),
            "HF_DATASETS_CACHE": str(self.hf_datasets_cache),
            "TORCH_HOME": str(self.torch_home),
            "PIP_CACHE_DIR": str(self.pip_cache_dir),
            "XDG_CACHE_HOME": str(self.effective_xdg_cache_dir),
            "TMPDIR": str(self.tmp_dir),
            "TEMP": str(self.tmp_dir),
            "TMP": str(self.tmp_dir),
            "AAAI_CHECKPOINT_DIR": str(self.checkpoints_dir),
            "AAAI_LOG_DIR": str(self.logs_dir),
            "AAAI_OUTPUT_DIR": str(self.outputs_dir),
        }
        if self.mode == "remote":
            env_dict["AAAI_REMOTE_ROOT"] = str(self.storage_root)
            env_dict["AAAI_CONDA_ENV_DIR"] = str(self.conda_env_dir)
            env_dict["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            env_dict["CUDA_VISIBLE_DEVICES"] = "1"
        return env_dict


def resolve_runtime_paths(
    repo_root: Path | str | None = None,
    remote_root: Path | str | None = None,
    mode: Literal["auto", "local", "remote"] = "auto",
    artifacts_dir: Path | str | None = None,
    env: Mapping[str, str] | None = None,
    allowed_remote_root: Path | str = ALLOWED_REMOTE_PREFIX,
    home_dir: Path | str | None = None,
) -> RuntimePaths:
    """Resolve and validate ``RuntimePaths`` for local or remote ``/mnt/sdb1`` runs."""
    env_map = os.environ if env is None else env

    if repo_root is not None and not str(repo_root).strip():
        raise ValueError("repo_root cannot be empty or whitespace-only.")
    if remote_root is not None and not str(remote_root).strip():
        raise ValueError("remote_root cannot be empty or whitespace-only.")
    if artifacts_dir is not None and not str(artifacts_dir).strip():
        raise ValueError("artifacts_dir cannot be empty or whitespace-only.")
    if not str(allowed_remote_root).strip():
        raise ValueError("allowed_remote_root cannot be empty or whitespace-only.")

    resolved_repo_root = (
        _expand_path(repo_root, home_dir=home_dir).resolve(strict=False)
        if repo_root is not None
        else Path(__file__).resolve().parents[3]
    )
    assert_not_ssh_config(resolved_repo_root, home_dir=home_dir)

    allowed_resolved = _expand_path(allowed_remote_root, home_dir=home_dir).resolve(strict=False)
    env_remote_root = env_map.get("AAAI_REMOTE_ROOT", "").strip()

    if mode == "auto":
        if remote_root is not None or env_remote_root or allowed_resolved.exists():
            effective_mode: Literal["local", "remote"] = "remote"
        else:
            effective_mode = "local"
    elif mode in {"local", "remote"}:
        effective_mode = mode
    else:
        raise ValueError(f"Unsupported runtime mode: {mode!r}")

    resolved_artifacts = (
        _expand_path(artifacts_dir, home_dir=home_dir).resolve(strict=False)
        if artifacts_dir is not None
        else (resolved_repo_root / "artifacts")
    )

    def _resolve_multi_path(var_name: str, default_path: Path, *, check_remote: bool) -> Path:
        raw = env_map.get(var_name, "").strip()
        if not raw:
            return default_path
        segments = raw.split(os.pathsep)
        resolved_entries: list[Path] = []
        for segment in segments:
            cleaned = segment.strip()
            if not cleaned:
                raise ValueError(
                    f"Environment variable {var_name} ({raw!r}) contains an empty path segment."
                )
            resolved_entry = _expand_path(cleaned, home_dir=home_dir).resolve(strict=False)
            assert_not_ssh_config(resolved_entry, home_dir=home_dir)
            if check_remote:
                validate_remote_path(
                    resolved_entry,
                    allowed_root=allowed_resolved,
                    home_dir=home_dir,
                    name=var_name,
                )
            resolved_entries.append(resolved_entry)
        return resolved_entries[0]

    def _pick(var_name: str, default_path: Path) -> Path:
        if var_name in {"CONDA_ENVS_DIRS", "CONDA_PKGS_DIRS"}:
            return _resolve_multi_path(
                var_name,
                default_path,
                check_remote=(effective_mode == "remote"),
            )
        raw = env_map.get(var_name, "").strip()
        if not raw:
            return default_path
        return _expand_path(raw, home_dir=home_dir).resolve(strict=False)

    if effective_mode == "remote":
        raw_storage = remote_root if remote_root is not None else (env_remote_root or DEFAULT_REMOTE_ROOT)
        storage_root = _expand_path(raw_storage, home_dir=home_dir).resolve(strict=False)
        hf_home = _pick("HF_HOME", storage_root / "hf_cache")
        paths = RuntimePaths(
            mode="remote",
            repo_root=resolved_repo_root,
            artifacts_dir=resolved_artifacts,
            storage_root=storage_root,
            conda_envs_dir=_pick("CONDA_ENVS_DIRS", storage_root / "conda_envs"),
            conda_pkgs_dir=_pick("CONDA_PKGS_DIRS", storage_root / "conda_pkgs"),
            hf_home=hf_home,
            hf_hub_cache=_pick("HF_HUB_CACHE", hf_home / "hub"),
            transformers_cache=_pick("TRANSFORMERS_CACHE", hf_home / "transformers"),
            hf_datasets_cache=_pick("HF_DATASETS_CACHE", hf_home / "datasets"),
            torch_home=_pick("TORCH_HOME", storage_root / "torch_cache"),
            pip_cache_dir=_pick("PIP_CACHE_DIR", storage_root / "pip_cache"),
            tmp_dir=_pick("TMPDIR", storage_root / "tmp"),
            checkpoints_dir=_pick("AAAI_CHECKPOINT_DIR", storage_root / "checkpoints"),
            logs_dir=_pick("AAAI_LOG_DIR", storage_root / "logs"),
            outputs_dir=_pick("AAAI_OUTPUT_DIR", storage_root / "outputs"),
            allowed_remote_root=allowed_resolved,
            xdg_cache_dir=_pick("XDG_CACHE_HOME", storage_root / "xdg_cache"),
        )
    else:
        storage_root = resolved_artifacts / "local_store"
        # Always validate multi-path conda env vars for SSH/malformed segments even in local mode.
        _resolve_multi_path("CONDA_ENVS_DIRS", storage_root / "conda_envs", check_remote=False)
        _resolve_multi_path("CONDA_PKGS_DIRS", storage_root / "conda_pkgs", check_remote=False)
        hf_home = storage_root / "hf_cache"
        paths = RuntimePaths(
            mode="local",
            repo_root=resolved_repo_root,
            artifacts_dir=resolved_artifacts,
            storage_root=storage_root,
            conda_envs_dir=storage_root / "conda_envs",
            conda_pkgs_dir=storage_root / "conda_pkgs",
            hf_home=hf_home,
            hf_hub_cache=hf_home / "hub",
            transformers_cache=hf_home / "transformers",
            hf_datasets_cache=hf_home / "datasets",
            torch_home=storage_root / "torch_cache",
            pip_cache_dir=storage_root / "pip_cache",
            tmp_dir=storage_root / "tmp",
            checkpoints_dir=storage_root / "checkpoints",
            logs_dir=storage_root / "logs",
            outputs_dir=storage_root / "outputs",
            allowed_remote_root=allowed_resolved,
            xdg_cache_dir=storage_root / "xdg_cache",
        )

    paths.validate(home_dir=home_dir)
    return paths
