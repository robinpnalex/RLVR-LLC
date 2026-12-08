"""Typed dataset record schema, validation, and JSONL serialization."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Mapping, Optional, Sequence

VALID_SPLITS: tuple[str, ...] = (
    "train",
    "calibration",
    "discovery",
    "eval",
    "related",
    "carry",
    "no_carry",
    "contrast",
)

DISJOINT_PRIMARY_SPLITS: tuple[str, ...] = (
    "train",
    "calibration",
    "discovery",
    "eval",
)

KNOWN_TASK_FAMILIES: tuple[str, ...] = (
    "toy_base_add",
    "toy_mod_algebra",
    "unfamiliar_base_add",
    "single_digit_add",
    "carry_bit",
    "base10_add",
    "unfamiliar_base_sub",
)

CANONICAL_ANSWER_PATTERN = re.compile(r"^Answer: (0|[1-9][0-9]*)$")

_REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "split",
    "task_family",
    "prompt",
    "canonical_answer",
    "base",
    "has_carry",
    "num_digits",
    "operand_a",
    "operand_b",
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_canonical_answer_str(answer: Any, base: int, *, field_name: str) -> None:
    if not isinstance(answer, str):
        raise ValueError(f"{field_name} must be a str, got {type(answer).__name__}.")
    match = CANONICAL_ANSWER_PATTERN.fullmatch(answer)
    if match is None:
        raise ValueError(
            f"{field_name} ({answer!r}) must match 'Answer: <digits>' without leading zeros."
        )
    digits = match.group(1)
    for ch in digits:
        if int(ch) >= base:
            raise ValueError(
                f"{field_name} ({answer!r}) contains digit {ch!r} >= base {base}."
            )


@dataclass(frozen=False)
class ArithmeticExample:
    """Single deterministic verifiable arithmetic/algebraic record."""

    id: str
    split: str
    task_family: str
    prompt: str
    canonical_answer: str
    base: int
    has_carry: bool
    num_digits: int
    operand_a: int
    operand_b: int
    contrast_pair_id: Optional[str] = None
    corrupted_prompt: Optional[str] = None
    corrupted_answer: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.metadata is None:
            self.metadata = {}
        self.validate()

    def validate(self) -> None:
        """Enforce strict field types, base invariants, and contrast consistency."""
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError(f"id must be a non-empty str, got {self.id!r}.")
        if not isinstance(self.task_family, str) or not self.task_family.strip():
            raise ValueError(
                f"task_family must be a non-empty str, got {self.task_family!r}."
            )
        if self.split not in VALID_SPLITS:
            raise ValueError(
                f"Invalid split {self.split!r}; expected one of {VALID_SPLITS}."
            )
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be a non-empty str.")
        if not _is_strict_int(self.base) or not (2 <= self.base <= 10):
            raise ValueError(f"base must be an int in [2, 10], got {self.base!r}.")
        if not _is_strict_int(self.num_digits) or self.num_digits < 1:
            raise ValueError(
                f"num_digits must be an int >= 1, got {self.num_digits!r}."
            )
        if not isinstance(self.has_carry, bool):
            raise ValueError(
                f"has_carry must be a bool, got {type(self.has_carry).__name__}."
            )
        if not _is_strict_int(self.operand_a) or self.operand_a < 0:
            raise ValueError(
                f"operand_a must be a non-negative int, got {self.operand_a!r}."
            )
        if not _is_strict_int(self.operand_b) or self.operand_b < 0:
            raise ValueError(
                f"operand_b must be a non-negative int, got {self.operand_b!r}."
            )

        _validate_canonical_answer_str(
            self.canonical_answer, self.base, field_name="canonical_answer"
        )

        if self.contrast_pair_id is not None:
            if not isinstance(self.contrast_pair_id, str) or not self.contrast_pair_id.strip():
                raise ValueError(
                    f"contrast_pair_id must be a non-empty str when provided, got {self.contrast_pair_id!r}."
                )

        has_corrupted_prompt = self.corrupted_prompt is not None
        has_corrupted_answer = self.corrupted_answer is not None

        if self.split == "contrast":
            if not (self.contrast_pair_id and has_corrupted_prompt and has_corrupted_answer):
                raise ValueError(
                    "Contrast split examples require contrast_pair_id, corrupted_prompt, and corrupted_answer."
                )

        if has_corrupted_prompt != has_corrupted_answer:
            raise ValueError(
                "corrupted_prompt and corrupted_answer must either both be set or both be None."
            )

        if has_corrupted_prompt and has_corrupted_answer:
            if not self.contrast_pair_id:
                raise ValueError(
                    "contrast_pair_id is required when corrupted_prompt/corrupted_answer are set."
                )
            if not isinstance(self.corrupted_prompt, str) or not self.corrupted_prompt.strip():
                raise ValueError("corrupted_prompt must be a non-empty str.")
            if self.corrupted_prompt == self.prompt:
                raise ValueError("corrupted_prompt must differ from prompt.")
            _validate_canonical_answer_str(
                self.corrupted_answer, self.base, field_name="corrupted_answer"
            )
            if self.corrupted_answer == self.canonical_answer:
                raise ValueError("corrupted_answer must differ from canonical_answer.")

        if not isinstance(self.metadata, dict):
            raise ValueError(
                f"metadata must be a dict, got {type(self.metadata).__name__}."
            )

    def problem_key(self) -> tuple[int, int, int, str]:
        """Return canonical deduplication key ``(base, operand_a, operand_b, task_family)``."""
        return canonical_problem_key(self)

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "split": self.split,
            "task_family": self.task_family,
            "prompt": self.prompt,
            "canonical_answer": self.canonical_answer,
            "base": self.base,
            "has_carry": self.has_carry,
            "num_digits": self.num_digits,
            "operand_a": self.operand_a,
            "operand_b": self.operand_b,
            "contrast_pair_id": self.contrast_pair_id,
            "corrupted_prompt": self.corrupted_prompt,
            "corrupted_answer": self.corrupted_answer,
            "metadata": copy.deepcopy(self.metadata),
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ArithmeticExample":
        """Deserialize and validate an ``ArithmeticExample`` from a mapping."""
        if not isinstance(raw, Mapping):
            raise ValueError(f"Expected mapping for ArithmeticExample, got {type(raw).__name__}.")
        missing = [field_name for field_name in _REQUIRED_FIELDS if field_name not in raw]
        if missing:
            raise ValueError(f"Missing required ArithmeticExample fields: {missing}")

        metadata_raw = raw.get("metadata")
        metadata = {} if metadata_raw is None else copy.deepcopy(metadata_raw)
        return cls(
            id=raw["id"],
            split=raw["split"],
            task_family=raw["task_family"],
            prompt=raw["prompt"],
            canonical_answer=raw["canonical_answer"],
            base=raw["base"],
            has_carry=raw["has_carry"],
            num_digits=raw["num_digits"],
            operand_a=raw["operand_a"],
            operand_b=raw["operand_b"],
            contrast_pair_id=raw.get("contrast_pair_id"),
            corrupted_prompt=raw.get("corrupted_prompt"),
            corrupted_answer=raw.get("corrupted_answer"),
            metadata=metadata,
        )


def canonical_problem_key(example: ArithmeticExample) -> tuple[int, int, int, str]:
    """Return ``(base, operand_a, operand_b, task_family)`` for split-disjointness checks."""
    return (example.base, example.operand_a, example.operand_b, example.task_family)


def save_examples_jsonl(
    examples: Sequence[ArithmeticExample],
    path: str | Path,
) -> Path:
    """Validate and write examples as UTF-8 JSON Lines."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for ex in examples:
            ex.validate()
            handle.write(json.dumps(ex.to_dict(), sort_keys=True, ensure_ascii=False))
            handle.write("\n")
    return out_path


def load_examples_jsonl(path: str | Path) -> list[ArithmeticExample]:
    """Load and validate ``ArithmeticExample`` records from a JSONL file."""
    in_path = Path(path)
    examples: list[ArithmeticExample] = []
    with in_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {in_path} at line {line_no}: {exc}"
                ) from exc
            try:
                examples.append(ArithmeticExample.from_dict(payload))
            except ValueError as exc:
                raise ValueError(
                    f"Invalid ArithmeticExample in {in_path} at line {line_no}: {exc}"
                ) from exc
    return examples


def assert_disjoint_splits(
    splits: Mapping[str, Sequence[ArithmeticExample]],
    split_names: Sequence[str] = DISJOINT_PRIMARY_SPLITS,
) -> None:
    """Verify zero problem-key, id, or prompt leakage across the requested splits."""
    seen_keys: dict[tuple[int, int, int, str], str] = {}
    seen_ids: dict[str, str] = {}
    seen_prompts: dict[tuple[str, str], str] = {}

    for split_name in split_names:
        if split_name not in splits:
            continue
        for ex in splits[split_name]:
            key = canonical_problem_key(ex)
            if key in seen_keys:
                prev = seen_keys[key]
                raise ValueError(
                    f"Split overlap detected for problem key {key}: "
                    f"found in both {prev!r} and {split_name!r}."
                )
            seen_keys[key] = split_name

            if ex.id in seen_ids:
                prev = seen_ids[ex.id]
                raise ValueError(
                    f"Duplicate example id {ex.id!r} across splits {prev!r} and {split_name!r}."
                )
            seen_ids[ex.id] = split_name

            prompt_key = (ex.task_family, ex.prompt)
            if prompt_key in seen_prompts:
                prev = seen_prompts[prompt_key]
                raise ValueError(
                    f"Duplicate prompt {prompt_key!r} across splits {prev!r} and {split_name!r}."
                )
            seen_prompts[prompt_key] = split_name
