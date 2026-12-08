"""Shared pytest fixtures, smoke configs, CLI/API helpers, and schema validators.

All helpers in this module are strictly opaque-box:
- They never catch ``ImportError`` or ``FileNotFoundError`` to silently pass/skip.
- They validate outputs strictly against ``PROJECT.md`` interface contracts.
"""

from __future__ import annotations

import importlib
import json
import math
import os
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
SRC_ROOT: Path = PROJECT_ROOT / "src"
SCRIPTS_DIR: Path = PROJECT_ROOT / "scripts"
CONFIGS_DIR: Path = PROJECT_ROOT / "configs"

ALLOWED_SPLITS: frozenset[str] = frozenset(
    {
        "train",
        "calibration",
        "discovery",
        "eval",
        "related",
        "carry",
        "no_carry",
        "contrast",
    }
)
ALLOWED_CONDITIONS: frozenset[str] = frozenset(
    {"original", "prepared", "rlvr", "sft"}
)
ALLOWED_COMPONENT_TYPES: frozenset[str] = frozenset({"head", "mlp"})
ALLOWED_METRIC_TYPES: frozenset[str] = frozenset(
    {"eap", "act_patch", "path_patch", "ablation"}
)
ALLOWED_LLC_OBJECTIVES: frozenset[str] = frozenset({"regret", "nll"})
ALLOWED_LLC_REFINEMENTS: frozenset[str] = frozenset(
    {"whole", "wrLLC", "drLLC", "wdrLLC"}
)


class _ValidatorRegistry(dict[str, Callable[[dict[str, Any]], None]]):
    """Dictionary supporting both key and attribute lookup for validators."""

    def __getattr__(self, name: str) -> Callable[[dict[str, Any]], None]:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


def _is_int(value: Any) -> bool:
    """Return True iff *value* is an integer and not a boolean."""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_num(value: Any) -> bool:
    """Return True iff *value* is a finite int/float and not a boolean."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _is_nonempty_str(value: Any) -> bool:
    """Return True iff *value* is a non-empty string."""
    return isinstance(value, str) and len(value.strip()) > 0


def _assert_required_keys(
    mapping: dict[str, Any], required: set[str], label: str
) -> None:
    """Assert *mapping* is a dict containing all *required* keys."""
    assert isinstance(
        mapping, dict
    ), f"{label} must be a dict, got {type(mapping).__name__}"
    missing = sorted(required - set(mapping.keys()))
    assert not missing, f"{label} missing required keys: {missing}"


def _normalize_record_value(value: Any) -> Any:
    """Convert numpy/pandas scalar or array values into native Python types."""
    if hasattr(value, "tolist") and not isinstance(value, (bytes, str)):
        return value.tolist()
    if hasattr(value, "item") and not isinstance(value, (bytes, str)):
        return value.item()
    return value


# ---------------------------------------------------------------------------
# Path & Layout Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def project_root() -> Path:
    """Return the repository root path (``/home/robinalex/Documents/AAAI``)."""
    return PROJECT_ROOT


@pytest.fixture
def src_root(project_root: Path) -> Path:
    """Return the ``src`` directory path under the repository root."""
    return project_root / "src"


@pytest.fixture
def scripts_dir(project_root: Path) -> Path:
    """Return the ``scripts`` directory path under the repository root."""
    return project_root / "scripts"


@pytest.fixture
def configs_dir(project_root: Path) -> Path:
    """Return the ``configs`` directory path under the repository root."""
    return project_root / "configs"


@pytest.fixture
def e2e_workspace(tmp_path: Path) -> dict[str, Path]:
    """Create isolated workspace dirs mimicking remote ``/mnt/sdb1/aaai_rlvr_llc``.

    Returns a dictionary of paths with keys:
    ``root``, ``remote_root``, ``repo``, ``conda_envs``, ``conda_pkgs``,
    ``hf_cache``, ``checkpoints``, ``logs``, ``outputs``, ``data``,
    ``artifacts``, ``results``, ``failure_cases``, and ``preregistration``.
    """
    remote_root = tmp_path / "mnt_sdb1" / "aaai_rlvr_llc"
    artifacts_dir = tmp_path / "artifacts"

    dirs: dict[str, Path] = {
        "root": tmp_path,
        "remote_root": remote_root,
        "repo": remote_root / "repo",
        "conda_envs": remote_root / "conda_envs",
        "conda_pkgs": remote_root / "conda_pkgs",
        "hf_cache": remote_root / "hf_cache",
        "checkpoints": remote_root / "checkpoints",
        "logs": remote_root / "logs",
        "outputs": remote_root / "outputs",
        "data": tmp_path / "data",
        "artifacts": artifacts_dir,
        "results": artifacts_dir / "results",
        "failure_cases": artifacts_dir / "failure_cases",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)

    paths = dict(dirs)
    paths["preregistration"] = artifacts_dir / "preregistration.json"
    return paths


# ---------------------------------------------------------------------------
# Deterministic Smoke Configs Fixture
# ---------------------------------------------------------------------------


@pytest.fixture
def smoke_configs(
    tmp_path: Path, e2e_workspace: dict[str, Path]
) -> dict[str, Path]:
    """Write deterministic CPU/small-GPU YAML smoke configs into ``tmp_path``.

    Keys returned:
    - ``phase0_pilot.yaml``
    - ``pretrained_grpo.yaml``
    - ``pretrained_sft.yaml``
    - ``causal_patching.yaml``
    - ``llc_sgld.yaml``
    """
    config_dir = tmp_path / "smoke_configs"
    config_dir.mkdir(parents=True, exist_ok=True)

    shared_paths = {
        "remote_root": str(e2e_workspace["remote_root"]),
        "hf_cache_dir": str(e2e_workspace["hf_cache"]),
        "data_dir": str(e2e_workspace["data"]),
        "checkpoints_dir": str(e2e_workspace["checkpoints"]),
        "manifest_path": str(e2e_workspace["checkpoints"] / "manifest.json"),
        "logs_dir": str(e2e_workspace["logs"]),
        "outputs_dir": str(e2e_workspace["outputs"]),
        "artifacts_dir": str(e2e_workspace["artifacts"]),
        "results_dir": str(e2e_workspace["results"]),
        "failure_cases_dir": str(e2e_workspace["failure_cases"]),
        "preregistration_path": str(e2e_workspace["preregistration"]),
    }

    configs: dict[str, dict[str, Any]] = {
        "phase0_pilot.yaml": {
            "seed": 42,
            "seeds": [42, 43, 44],
            "device": "cpu",
            "dtype": "float32",
            "paths": shared_paths,
            "task": {
                "name": "toy_algebraic_base_addition",
                "base": 7,
                "num_digits": 2,
                "train_size": 64,
                "calibration_size": 24,
                "discovery_size": 24,
                "eval_size": 24,
                "related_size": 24,
                "contrast_size": 16,
            },
            "model": {
                "type": "toy_transformer",
                "d_model": 32,
                "n_layers": 2,
                "n_heads": 2,
                "d_head": 16,
                "d_mlp": 64,
                "vocab_size": 64,
                "max_seq_len": 32,
            },
            "training": {
                "sft_steps": 6,
                "rlvr_steps": 8,
                "batch_size": 8,
                "group_size": 4,
                "lr": 1.0e-3,
                "checkpoint_interval_steps": 4,
                "num_runs_per_condition": 3,
                "fallback_mode": False,
            },
            "sgld": {
                "num_chains": 4,
                "num_burnin_steps": 10,
                "num_draws": 20,
                "gamma_grid": [10, 50, 200],
                "nll": {
                    "lr": 1.0e-4,
                    "n_beta": 30.0,
                    "gamma": 50.0,
                    "num_chains": 4,
                    "burnin": 10,
                    "draws": 20,
                },
                "regret": {
                    "lr": 1.0e-4,
                    "n_beta": 50.0,
                    "gamma": 50.0,
                    "num_chains": 4,
                    "burnin": 10,
                    "draws": 20,
                },
                "nbeta0_separation_threshold": 0.05,
                "max_chain_cv": 0.5,
            },
            "preregistration": {
                "matching_window_checkpoints": 1,
                "max_candidate_components": 4,
                "change_point_rule": {
                    "llc": {
                        "method": "zscore_delta",
                        "statistic": "llc_mean",
                        "threshold": 1.5,
                        "min_delta": 0.1,
                        "persistence_steps": 1,
                    },
                    "causal": {
                        "method": "zscore_delta",
                        "statistic": "effect_mean",
                        "threshold": 1.5,
                        "min_delta": 0.05,
                        "persistence_steps": 1,
                    },
                },
            },
        },
        "pretrained_grpo.yaml": {
            "seed": 42,
            "seeds": [42, 43, 44],
            "condition": "rlvr",
            "device": "cpu",
            "dtype": "float32",
            "paths": shared_paths,
            "model": {
                "name_or_path": "tiny_smoke_transformer",
                "tier": "135M-500M",
                "d_model": 32,
                "n_layers": 2,
                "n_heads": 2,
                "d_head": 16,
                "d_mlp": 64,
                "vocab_size": 64,
                "max_seq_len": 32,
                "use_toy_smoke_backbone": True,
            },
            "task": {
                "name": "unfamiliar_base_addition",
                "base": 7,
                "num_digits": 2,
                "related_base": 10,
            },
            "calibration": {
                "min_mixed_reward_fraction": 0.1,
                "group_size": 4,
                "brief_sft_prep_steps": 4,
            },
            "training": {
                "num_runs_per_condition": 3,
                "max_steps": 12,
                "batch_size": 8,
                "group_size": 4,
                "lr": 5.0e-4,
                "kl_coef": 0.05,
                "checkpoint_interval_steps": 4,
                "supplemental_near_change_interval": 2,
            },
        },
        "pretrained_sft.yaml": {
            "seed": 42,
            "seeds": [42, 43, 44],
            "condition": "sft",
            "device": "cpu",
            "dtype": "float32",
            "paths": shared_paths,
            "model": {
                "name_or_path": "tiny_smoke_transformer",
                "tier": "135M-500M",
                "d_model": 32,
                "n_layers": 2,
                "n_heads": 2,
                "d_head": 16,
                "d_mlp": 64,
                "vocab_size": 64,
                "max_seq_len": 32,
                "use_toy_smoke_backbone": True,
            },
            "task": {
                "name": "unfamiliar_base_addition",
                "base": 7,
                "num_digits": 2,
                "related_base": 10,
            },
            "training": {
                "num_runs_per_condition": 3,
                "max_steps": 12,
                "batch_size": 8,
                "lr": 5.0e-4,
                "checkpoint_interval_steps": 4,
                "supplemental_near_change_interval": 2,
            },
        },
        "causal_patching.yaml": {
            "seed": 42,
            "seeds": [42, 43, 44],
            "device": "cpu",
            "dtype": "float32",
            "paths": shared_paths,
            "screening": {
                "method": "eap",
                "split": "discovery",
                "component_types": ["head", "mlp"],
                "max_candidate_components": 4,
            },
            "interventions": {
                "eval_split": "eval",
                "contrast_split": "contrast",
                "related_split": "related",
                "metric_types": ["act_patch", "path_patch", "ablation"],
                "replacement_types": ["mean_ablation", "symmetric_contrast"],
                "num_random_controls": 2,
                "bootstrap_samples": 20,
            },
        },
        "llc_sgld.yaml": {
            "seed": 42,
            "seeds": [42, 43, 44],
            "device": "cpu",
            "dtype": "float32",
            "paths": shared_paths,
            "objectives": ["regret", "nll"],
            "refinements": ["whole", "wrLLC", "drLLC", "wdrLLC"],
            "data_slices": ["train", "related", "carry", "no_carry"],
            "sgld": {
                "num_chains": 4,
                "num_burnin_steps": 10,
                "num_draws": 20,
                "num_steps_bw_draws": 1,
                "batch_size": 8,
                "gamma_grid": [10, 50, 200],
                "nll": {
                    "lr": 1.0e-4,
                    "n_beta": 30.0,
                    "gamma": 50.0,
                    "num_chains": 4,
                    "burnin": 10,
                    "draws": 20,
                },
                "regret": {
                    "lr": 1.0e-4,
                    "n_beta": 50.0,
                    "gamma": 50.0,
                    "num_chains": 4,
                    "burnin": 10,
                    "draws": 20,
                },
                "nbeta0_separation_threshold": 0.05,
                "max_chain_cv": 0.5,
            },
        },
    }

    written: dict[str, Path] = {}
    for filename, payload in configs.items():
        cfg_path = config_dir / filename
        cfg_path.write_text(
            yaml.safe_dump(payload, sort_keys=False), encoding="utf-8"
        )
        written[filename] = cfg_path
    return written


# ---------------------------------------------------------------------------
# Opaque-Box CLI & API Invocation Helpers
# ---------------------------------------------------------------------------


def run_cli(
    script_name: str,
    args: list[str],
    env_overrides: dict[str, str] | None = None,
    expect_success: bool = True,
    cwd: Path | None = None,
    timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    """Execute ``scripts/<script_name>`` with ``PYTHONPATH=src`` and check exit code.

    Fails loudly if the script is missing or exits contrary to *expect_success*.
    """
    script_path = SCRIPTS_DIR / script_name
    assert script_path.is_file(), f"Missing CLI script: {script_path}"

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    src_str = str(SRC_ROOT)
    env["PYTHONPATH"] = (
        f"{src_str}{os.pathsep}{existing_pp}" if existing_pp else src_str
    )
    if env_overrides:
        for key, value in env_overrides.items():
            env[key] = str(value)

    cmd = [sys.executable, str(script_path), *[str(arg) for arg in args]]
    proc = subprocess.run(
        cmd,
        env=env,
        cwd=str(cwd if cwd is not None else PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )

    if expect_success:
        assert proc.returncode == 0, (
            f"CLI script '{script_name}' failed (returncode={proc.returncode}).\n"
            f"Command: {cmd}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}"
        )
    else:
        assert proc.returncode != 0, (
            f"CLI script '{script_name}' unexpectedly exited 0 when failure was expected.\n"
            f"Command: {cmd}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}"
        )
    return proc


def import_pkg(subpackage: str) -> ModuleType:
    """Import ``aaai_rlvr_llc.<subpackage>`` without swallowing ``ImportError``."""
    src_str = str(SRC_ROOT)
    if src_str not in sys.path:
        sys.path.insert(0, src_str)

    if subpackage in ("", "aaai_rlvr_llc"):
        module_name = "aaai_rlvr_llc"
    elif subpackage.startswith("aaai_rlvr_llc."):
        module_name = subpackage
    else:
        module_name = f"aaai_rlvr_llc.{subpackage}"
    return importlib.import_module(module_name)


def read_records(path: Path) -> list[dict[str, Any]]:
    """Read non-empty ``.jsonl`` or ``.parquet`` records into a list of dicts."""
    target = Path(path)
    assert target.is_file(), f"Records file does not exist: {target}"
    assert target.stat().st_size > 0, f"Records file is empty: {target}"

    suffix = target.suffix.lower()
    if suffix == ".jsonl":
        records: list[dict[str, Any]] = []
        for idx, line in enumerate(
            target.read_text(encoding="utf-8").splitlines(), start=1
        ):
            stripped = line.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            assert isinstance(
                item, dict
            ), f"Line {idx} in {target} must be a JSON object, got {type(item).__name__}"
            records.append(item)
        assert records, f"JSONL file {target} contained zero records"
        return records

    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore[import-untyped]

            table = pq.read_table(target)
            raw_records = table.to_pylist()
        except ImportError:
            import pandas as pd  # type: ignore[import-untyped]

            df = pd.read_parquet(target)
            raw_records = df.to_dict(orient="records")

        records = [
            {k: _normalize_record_value(v) for k, v in row.items()}
            for row in raw_records
        ]
        assert records, f"Parquet file {target} contained zero records"
        return records

    raise ValueError(
        f"Unsupported records extension '{target.suffix}' for {target}; "
        "expected '.jsonl' or '.parquet'"
    )


def read_json(path: Path) -> dict[str, Any]:
    """Read and validate an existing non-empty JSON object file."""
    target = Path(path)
    assert target.is_file(), f"JSON file does not exist: {target}"
    assert target.stat().st_size > 0, f"JSON file is empty: {target}"
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert isinstance(
        payload, dict
    ), f"JSON file {target} must contain an object, got {type(payload).__name__}"
    return payload


def read_yaml(path: Path) -> dict[str, Any]:
    """Read and validate an existing non-empty YAML mapping file."""
    target = Path(path)
    assert target.is_file(), f"YAML file does not exist: {target}"
    assert target.stat().st_size > 0, f"YAML file is empty: {target}"
    payload = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert isinstance(
        payload, dict
    ), f"YAML file {target} must contain a mapping, got {type(payload).__name__}"
    return payload


# ---------------------------------------------------------------------------
# Strict PROJECT.md § Interface Contracts Schema Validators
# ---------------------------------------------------------------------------


def assert_dataset_record(rec: dict[str, Any]) -> None:
    """Validate a ``DatasetSplit`` record against ``PROJECT.md``."""
    required = {
        "id",
        "split",
        "prompt",
        "canonical_answer",
        "base",
        "has_carry",
        "num_digits",
        "contrast_pair_id",
        "corrupted_prompt",
        "corrupted_answer",
    }
    _assert_required_keys(rec, required, "DatasetSplit record")

    rec_id = rec["id"]
    assert (
        (_is_int(rec_id) or _is_nonempty_str(rec_id))
    ), f"DatasetSplit.id must be non-empty str or int, got {rec_id!r}"
    assert (
        rec["split"] in ALLOWED_SPLITS
    ), f"Invalid DatasetSplit.split {rec['split']!r}; expected one of {sorted(ALLOWED_SPLITS)}"
    assert _is_nonempty_str(
        rec["prompt"]
    ), f"DatasetSplit.prompt must be non-empty str, got {rec['prompt']!r}"
    assert _is_nonempty_str(
        rec["canonical_answer"]
    ), f"DatasetSplit.canonical_answer must be non-empty str, got {rec['canonical_answer']!r}"
    assert (
        _is_int(rec["base"]) and rec["base"] >= 2
    ), f"DatasetSplit.base must be int >= 2, got {rec['base']!r}"
    assert isinstance(
        rec["has_carry"], bool
    ), f"DatasetSplit.has_carry must be bool, got {rec['has_carry']!r}"
    assert (
        _is_int(rec["num_digits"]) and rec["num_digits"] >= 1
    ), f"DatasetSplit.num_digits must be int >= 1, got {rec['num_digits']!r}"

    for opt_key in ("contrast_pair_id", "corrupted_prompt", "corrupted_answer"):
        opt_val = rec[opt_key]
        assert opt_val is None or isinstance(
            opt_val, str
        ), f"DatasetSplit.{opt_key} must be str | None, got {opt_val!r}"

    if rec["split"] == "contrast":
        for req_contrast_key in (
            "contrast_pair_id",
            "corrupted_prompt",
            "corrupted_answer",
        ):
            assert _is_nonempty_str(
                rec[req_contrast_key]
            ), f"Contrast record missing non-empty '{req_contrast_key}': {rec!r}"


def assert_preregistration_schema(obj: dict[str, Any]) -> None:
    """Validate ``preregistration.json`` against ``PROJECT.md``."""
    required = {
        "locked_at_utc",
        "change_point_rule",
        "matching_window_checkpoints",
        "sgld_calibration",
        "budgets",
    }
    _assert_required_keys(obj, required, "preregistration")

    locked_at = obj["locked_at_utc"]
    assert _is_nonempty_str(
        locked_at
    ), f"locked_at_utc must be ISO8601 str, got {locked_at!r}"
    try:
        datetime.fromisoformat(locked_at.replace("Z", "+00:00"))
    except ValueError as exc:
        raise AssertionError(
            f"locked_at_utc is not valid ISO8601: {locked_at!r}"
        ) from exc

    cp_rules = obj["change_point_rule"]
    _assert_required_keys(cp_rules, {"llc", "causal"}, "change_point_rule")
    for branch in ("llc", "causal"):
        rule = cp_rules[branch]
        _assert_required_keys(
            rule,
            {"method", "statistic", "threshold", "min_delta", "persistence_steps"},
            f"change_point_rule.{branch}",
        )
        assert _is_nonempty_str(rule["method"]), f"{branch}.method invalid"
        assert _is_nonempty_str(rule["statistic"]), f"{branch}.statistic invalid"
        assert _is_num(rule["threshold"]), f"{branch}.threshold must be finite num"
        assert (
            _is_num(rule["min_delta"]) and rule["min_delta"] >= 0
        ), f"{branch}.min_delta must be >= 0"
        assert (
            _is_int(rule["persistence_steps"]) and rule["persistence_steps"] >= 1
        ), f"{branch}.persistence_steps must be int >= 1"

    window = obj["matching_window_checkpoints"]
    assert (
        _is_int(window) and window >= 0
    ), f"matching_window_checkpoints must be int >= 0, got {window!r}"

    sgld_cal = obj["sgld_calibration"]
    _assert_required_keys(
        sgld_cal,
        {"nll", "regret", "nbeta0_separation_threshold", "max_chain_cv"},
        "sgld_calibration",
    )
    for objective in ("nll", "regret"):
        cfg = sgld_cal[objective]
        _assert_required_keys(
            cfg,
            {"lr", "n_beta", "gamma", "num_chains", "burnin", "draws"},
            f"sgld_calibration.{objective}",
        )
        assert _is_num(cfg["lr"]) and cfg["lr"] > 0, f"{objective}.lr must be > 0"
        assert (
            _is_num(cfg["n_beta"]) and cfg["n_beta"] > 0
        ), f"{objective}.n_beta must be > 0"
        assert (
            _is_num(cfg["gamma"]) and cfg["gamma"] > 0
        ), f"{objective}.gamma must be > 0"
        assert (
            _is_int(cfg["num_chains"]) and cfg["num_chains"] >= 1
        ), f"{objective}.num_chains must be int >= 1"
        assert (
            _is_int(cfg["burnin"]) and cfg["burnin"] >= 0
        ), f"{objective}.burnin must be int >= 0"
        assert (
            _is_int(cfg["draws"]) and cfg["draws"] >= 1
        ), f"{objective}.draws must be int >= 1"

    assert (
        _is_num(sgld_cal["nbeta0_separation_threshold"])
        and sgld_cal["nbeta0_separation_threshold"] >= 0
    ), "nbeta0_separation_threshold must be >= 0"
    assert (
        _is_num(sgld_cal["max_chain_cv"]) and sgld_cal["max_chain_cv"] > 0
    ), "max_chain_cv must be > 0"

    budgets = obj["budgets"]
    _assert_required_keys(
        budgets,
        {
            "num_runs_per_condition",
            "checkpoint_interval_steps",
            "max_candidate_components",
        },
        "budgets",
    )
    assert (
        _is_int(budgets["num_runs_per_condition"])
        and budgets["num_runs_per_condition"] >= 3
    ), f"budgets.num_runs_per_condition must be >= 3, got {budgets['num_runs_per_condition']!r}"
    assert (
        _is_int(budgets["checkpoint_interval_steps"])
        and budgets["checkpoint_interval_steps"] >= 1
    ), "budgets.checkpoint_interval_steps must be int >= 1"
    assert (
        _is_int(budgets["max_candidate_components"])
        and budgets["max_candidate_components"] >= 1
    ), "budgets.max_candidate_components must be int >= 1"


def assert_manifest_entry(entry: dict[str, Any]) -> None:
    """Validate a checkpoint ``manifest.json`` entry against ``PROJECT.md``."""
    required = {
        "run_id",
        "condition",
        "seed",
        "step",
        "tokens_seen",
        "eval_acc",
        "eval_reward",
        "checkpoint_path",
        "is_supplemental_near_change",
    }
    _assert_required_keys(entry, required, "manifest entry")

    assert _is_nonempty_str(entry["run_id"]), "manifest.run_id must be non-empty str"
    assert (
        entry["condition"] in ALLOWED_CONDITIONS
    ), f"Invalid manifest.condition {entry['condition']!r}"
    assert _is_int(entry["seed"]), f"manifest.seed must be int, got {entry['seed']!r}"
    assert (
        _is_int(entry["step"]) and entry["step"] >= 0
    ), f"manifest.step must be int >= 0, got {entry['step']!r}"
    assert (
        _is_int(entry["tokens_seen"]) and entry["tokens_seen"] >= 0
    ), f"manifest.tokens_seen must be int >= 0, got {entry['tokens_seen']!r}"
    assert (
        _is_num(entry["eval_acc"]) and 0.0 <= float(entry["eval_acc"]) <= 1.0
    ), f"manifest.eval_acc must be in [0, 1], got {entry['eval_acc']!r}"
    assert (
        _is_num(entry["eval_reward"]) and 0.0 <= float(entry["eval_reward"]) <= 1.0
    ), f"manifest.eval_reward must be in [0, 1], got {entry['eval_reward']!r}"
    assert _is_nonempty_str(
        entry["checkpoint_path"]
    ), "manifest.checkpoint_path must be non-empty str"
    assert isinstance(
        entry["is_supplemental_near_change"], bool
    ), "manifest.is_supplemental_near_change must be bool"


def assert_causal_record(rec: dict[str, Any]) -> None:
    """Validate a ``causal_results`` record against ``PROJECT.md``."""
    required = {
        "run_id",
        "condition",
        "seed",
        "step",
        "split",
        "component_id",
        "component_type",
        "metric_type",
        "replacement_type",
        "effect_mean",
        "effect_ci_low",
        "effect_ci_high",
        "is_random_control",
        "change_detected",
    }
    _assert_required_keys(rec, required, "causal_results record")

    assert _is_nonempty_str(rec["run_id"]), "causal.run_id must be non-empty str"
    assert (
        rec["condition"] in ALLOWED_CONDITIONS
    ), f"Invalid causal.condition {rec['condition']!r}"
    assert _is_int(rec["seed"]), f"causal.seed must be int, got {rec['seed']!r}"
    assert (
        _is_int(rec["step"]) and rec["step"] >= 0
    ), f"causal.step must be int >= 0, got {rec['step']!r}"
    assert _is_nonempty_str(rec["split"]), "causal.split must be non-empty str"
    assert _is_nonempty_str(
        rec["component_id"]
    ), "causal.component_id must be non-empty str"
    assert (
        rec["component_type"] in ALLOWED_COMPONENT_TYPES
    ), f"Invalid causal.component_type {rec['component_type']!r}"
    assert (
        rec["metric_type"] in ALLOWED_METRIC_TYPES
    ), f"Invalid causal.metric_type {rec['metric_type']!r}"
    assert _is_nonempty_str(
        rec["replacement_type"]
    ), "causal.replacement_type must be non-empty str"

    assert _is_num(rec["effect_mean"]), "causal.effect_mean must be finite num"
    assert _is_num(rec["effect_ci_low"]), "causal.effect_ci_low must be finite num"
    assert _is_num(rec["effect_ci_high"]), "causal.effect_ci_high must be finite num"
    assert (
        float(rec["effect_ci_low"])
        <= float(rec["effect_mean"])
        <= float(rec["effect_ci_high"])
    ), (
        f"Causal CI ordering violated: low={rec['effect_ci_low']}, "
        f"mean={rec['effect_mean']}, high={rec['effect_ci_high']}"
    )
    assert isinstance(
        rec["is_random_control"], bool
    ), "causal.is_random_control must be bool"
    assert isinstance(
        rec["change_detected"], bool
    ), "causal.change_detected must be bool"


def assert_llc_record(rec: dict[str, Any]) -> None:
    """Validate an ``llc_results`` record against ``PROJECT.md``."""
    required = {
        "run_id",
        "condition",
        "seed",
        "step",
        "objective",
        "refinement",
        "component_id",
        "data_slice",
        "llc_mean",
        "llc_std",
        "per_chain_llc",
        "nbeta0_passed",
        "stationarity_passed",
        "gamma_sweep_consistent",
        "conclusive",
        "change_detected",
    }
    _assert_required_keys(rec, required, "llc_results record")

    assert _is_nonempty_str(rec["run_id"]), "llc.run_id must be non-empty str"
    assert (
        rec["condition"] in ALLOWED_CONDITIONS
    ), f"Invalid llc.condition {rec['condition']!r}"
    assert _is_int(rec["seed"]), f"llc.seed must be int, got {rec['seed']!r}"
    assert (
        _is_int(rec["step"]) and rec["step"] >= 0
    ), f"llc.step must be int >= 0, got {rec['step']!r}"
    assert (
        rec["objective"] in ALLOWED_LLC_OBJECTIVES
    ), f"Invalid llc.objective {rec['objective']!r}"
    assert (
        rec["refinement"] in ALLOWED_LLC_REFINEMENTS
    ), f"Invalid llc.refinement {rec['refinement']!r}"

    comp_id = rec["component_id"]
    if rec["refinement"] in {"wrLLC", "wdrLLC"}:
        assert _is_nonempty_str(
            comp_id
        ), f"llc.component_id must be non-empty str for {rec['refinement']}"
    else:
        assert comp_id is None or isinstance(
            comp_id, str
        ), f"llc.component_id must be str | None, got {comp_id!r}"

    assert _is_nonempty_str(
        rec["data_slice"]
    ), "llc.data_slice must be non-empty str"
    assert _is_num(rec["llc_mean"]), f"llc.llc_mean must be finite num, got {rec['llc_mean']!r}"
    assert (
        _is_num(rec["llc_std"]) and float(rec["llc_std"]) >= 0.0
    ), f"llc.llc_std must be finite >= 0, got {rec['llc_std']!r}"

    chains = rec["per_chain_llc"]
    assert (
        isinstance(chains, list) and len(chains) >= 1
    ), f"llc.per_chain_llc must be non-empty list[float], got {chains!r}"
    assert all(
        _is_num(val) for val in chains
    ), f"llc.per_chain_llc must contain only finite numbers, got {chains!r}"

    for bool_field in (
        "nbeta0_passed",
        "stationarity_passed",
        "gamma_sweep_consistent",
        "conclusive",
        "change_detected",
    ):
        assert isinstance(
            rec[bool_field], bool
        ), f"llc.{bool_field} must be bool, got {rec[bool_field]!r}"

    if not (
        rec["nbeta0_passed"]
        and rec["stationarity_passed"]
        and rec["gamma_sweep_consistent"]
    ):
        assert (
            not rec["conclusive"]
        ), "llc.conclusive must be False whenever any stability check failed"


# ---------------------------------------------------------------------------
# Fixture Wrappers for Helpers & Validators
# ---------------------------------------------------------------------------


@pytest.fixture
def cli_runner() -> Callable[..., subprocess.CompletedProcess[str]]:
    """Return the opaque-box ``run_cli`` helper function."""
    return run_cli


@pytest.fixture
def pkg_importer() -> Callable[[str], ModuleType]:
    """Return the ``import_pkg`` helper function."""
    return import_pkg


@pytest.fixture
def schema_validators() -> _ValidatorRegistry:
    """Return a registry of all strict ``PROJECT.md`` schema validator functions."""
    return _ValidatorRegistry(
        {
            "assert_dataset_record": assert_dataset_record,
            "assert_preregistration_schema": assert_preregistration_schema,
            "assert_manifest_entry": assert_manifest_entry,
            "assert_causal_record": assert_causal_record,
            "assert_llc_record": assert_llc_record,
            "dataset_record": assert_dataset_record,
            "preregistration": assert_preregistration_schema,
            "manifest_entry": assert_manifest_entry,
            "causal_record": assert_causal_record,
            "llc_record": assert_llc_record,
        }
    )
