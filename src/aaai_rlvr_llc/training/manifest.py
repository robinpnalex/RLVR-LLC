"""Checkpoint manifest validation, SHA-256 integrity hashing, and atomic R/W."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

ALLOWED_MANIFEST_CONDITIONS: tuple[str, ...] = (
    "original",
    "prepared",
    "rlvr",
    "sft",
)

_REQUIRED_ENTRY_FIELDS: tuple[str, ...] = (
    "run_id",
    "condition",
    "seed",
    "step",
    "tokens_seen",
    "eval_acc",
    "eval_reward",
    "checkpoint_path",
    "is_supplemental_near_change",
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def compute_file_sha256(path: str | Path) -> str:
    """Compute lowercase 64-char hex SHA-256 digest of a file's bytes."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Checkpoint file does not exist: {file_path}")
    if not file_path.is_file():
        raise ValueError(f"Checkpoint path must be a regular file, got: {file_path}")

    hasher = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def compute_canonical_sha256(payload: Mapping[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest using sorted-key JSON serialization."""
    serialized = json.dumps(dict(payload), sort_keys=True).encode("utf-8")
    return hashlib.sha256(serialized).hexdigest()


def extract_manifest_entries(
    manifest_or_entries: Sequence[Mapping[str, Any]] | Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Normalize either a manifest dict or an entry list into ``list[dict]``."""
    if isinstance(manifest_or_entries, Mapping):
        raw_entries = manifest_or_entries.get(
            "entries", manifest_or_entries.get("checkpoints")
        )
        if not isinstance(raw_entries, Sequence) or isinstance(
            raw_entries, (str, bytes)
        ):
            raise ValueError("Manifest dict must contain a sequence 'entries' field.")
    elif isinstance(manifest_or_entries, Sequence) and not isinstance(
        manifest_or_entries, (str, bytes)
    ):
        raw_entries = manifest_or_entries
    else:
        raise ValueError(
            f"Expected manifest entries sequence or dict, got {type(manifest_or_entries).__name__}."
        )

    entries: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_entries):
        if not isinstance(item, Mapping):
            raise ValueError(
                f"Manifest entry {idx} must be a mapping, got {type(item).__name__}."
            )
        entries.append(dict(item))
    return entries


def validate_manifest(
    manifest_or_entries: Sequence[Mapping[str, Any]] | Mapping[str, Any],
    *,
    min_seeds_per_condition: int = 3,
    verify_files_exist: bool = True,
) -> None:
    """Validate checkpoint manifest entries, disk files, branching parents, and monotonicity."""
    entries = extract_manifest_entries(manifest_or_entries)
    if not entries:
        raise ValueError("Manifest entries list cannot be empty.")

    by_run_id: dict[str, list[dict[str, Any]]] = {}
    seeds_by_condition: dict[str, set[int]] = {}
    prepared_paths: set[Path] = set()
    branched_parents: set[Path] = set()

    for idx, entry in enumerate(entries):
        missing = [k for k in _REQUIRED_ENTRY_FIELDS if k not in entry]
        if missing:
            raise ValueError(f"Manifest entry {idx} missing required fields: {missing}")

        run_id = entry["run_id"]
        if not isinstance(run_id, str) or not run_id.strip():
            raise ValueError(f"Manifest entry {idx} has invalid run_id: {run_id!r}")

        condition = entry["condition"]
        if condition not in ALLOWED_MANIFEST_CONDITIONS:
            raise ValueError(
                f"Manifest entry {idx} has invalid condition {condition!r}; "
                f"expected one of {ALLOWED_MANIFEST_CONDITIONS}."
            )

        seed = entry["seed"]
        if not _is_strict_int(seed):
            raise ValueError(f"Manifest entry {idx} seed must be int, got {seed!r}")

        step = entry["step"]
        if not _is_strict_int(step) or step < 0:
            raise ValueError(
                f"Manifest entry {idx} step must be int >= 0, got {step!r}"
            )

        tokens_seen = entry["tokens_seen"]
        if not _is_strict_int(tokens_seen) or tokens_seen < 0:
            raise ValueError(
                f"Manifest entry {idx} tokens_seen must be int >= 0, got {tokens_seen!r}"
            )

        eval_acc = entry["eval_acc"]
        if not _is_finite_real(eval_acc) or not (0.0 <= float(eval_acc) <= 1.0):
            raise ValueError(
                f"Manifest entry {idx} eval_acc must lie in [0, 1], got {eval_acc!r}"
            )

        eval_reward = entry["eval_reward"]
        if not _is_finite_real(eval_reward) or not (0.0 <= float(eval_reward) <= 1.0):
            raise ValueError(
                f"Manifest entry {idx} eval_reward must lie in [0, 1], got {eval_reward!r}"
            )

        is_supp = entry["is_supplemental_near_change"]
        if not isinstance(is_supp, bool):
            raise ValueError(
                f"Manifest entry {idx} is_supplemental_near_change must be bool, got {is_supp!r}"
            )

        ckpt_raw = entry["checkpoint_path"]
        if not isinstance(ckpt_raw, str) or not ckpt_raw.strip():
            raise ValueError(
                f"Manifest entry {idx} checkpoint_path must be a non-empty string."
            )
        ckpt_path = Path(ckpt_raw)
        if verify_files_exist:
            if not ckpt_path.exists() or not ckpt_path.is_file():
                raise ValueError(
                    f"Manifest entry {idx} checkpoint_path does not exist as a file: {ckpt_path}"
                )
            if ckpt_path.stat().st_size <= 0:
                raise ValueError(
                    f"Manifest entry {idx} checkpoint_path is empty (0 bytes): {ckpt_path}"
                )

        resolved_ckpt = ckpt_path.resolve(strict=False)
        if condition == "prepared":
            prepared_paths.add(resolved_ckpt)

        if condition in ("rlvr", "sft"):
            seeds_by_condition.setdefault(condition, set()).add(seed)
            parent_raw = entry.get("parent_checkpoint_path")
            if parent_raw is not None:
                if not isinstance(parent_raw, str) or not parent_raw.strip():
                    raise ValueError(
                        f"Manifest entry {idx} parent_checkpoint_path must be non-empty string when set."
                    )
                branched_parents.add(Path(parent_raw).resolve(strict=False))

        by_run_id.setdefault(run_id, []).append(entry)

    # Check shared prepared parent consistency
    if len(prepared_paths) > 1:
        raise ValueError(
            f"Multiple distinct prepared checkpoints found in manifest: {sorted(map(str, prepared_paths))}"
        )
    if len(branched_parents) > 1:
        raise ValueError(
            f"RLVR and SFT runs must branch from an identical prepared checkpoint; "
            f"found distinct parents: {sorted(map(str, branched_parents))}"
        )
    if prepared_paths and branched_parents and prepared_paths != branched_parents:
        raise ValueError(
            f"Branched parent_checkpoint_path {sorted(map(str, branched_parents))} "
            f"does not match prepared checkpoint {sorted(map(str, prepared_paths))}."
        )

    # Check >= 3 seeds per branched condition present
    for cond in ("rlvr", "sft"):
        if cond in seeds_by_condition and len(seeds_by_condition[cond]) < min_seeds_per_condition:
            raise ValueError(
                f"Condition {cond!r} requires >= {min_seeds_per_condition} independent seeds, "
                f"got {sorted(seeds_by_condition[cond])}."
            )

    # Check per-run step and tokens_seen monotonicity
    for run_id, run_entries in by_run_id.items():
        prev_step: int | None = None
        prev_tokens: int | None = None
        for entry in run_entries:
            cur_step = int(entry["step"])
            cur_tokens = int(entry["tokens_seen"])
            if prev_step is not None and cur_step <= prev_step:
                raise ValueError(
                    f"Non-monotonic step for run_id={run_id!r}: {cur_step} after {prev_step}."
                )
            if prev_tokens is not None and cur_tokens < prev_tokens:
                raise ValueError(
                    f"Decreasing tokens_seen for run_id={run_id!r}: {cur_tokens} after {prev_tokens}."
                )
            prev_step = cur_step
            prev_tokens = cur_tokens


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load a ``manifest.json`` file from disk."""
    manifest_path = Path(path)
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Manifest JSON at {manifest_path} must be an object.")
    return payload


def save_manifest_atomic(path: str | Path, manifest_data: Mapping[str, Any]) -> Path:
    """Atomically write ``manifest.json`` via temp file + ``os.replace``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(f".{out_path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(
        json.dumps(dict(manifest_data), indent=2, sort_keys=False),
        encoding="utf-8",
    )
    os.replace(tmp_path, out_path)
    return out_path
