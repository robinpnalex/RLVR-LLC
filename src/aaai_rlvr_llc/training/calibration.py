"""GRPO mixed-reward calibration, unique-format checks, and model-tier validation."""

from __future__ import annotations

import math
import re
from typing import Any, Mapping, Sequence

from aaai_rlvr_llc.data.verifier import extract_canonical_answer

_SIZE_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*([BMbm])\b")
_MIN_TIER_MILLIONS = 135.0
_MAX_TIER_MILLIONS = 500.0


def _is_finite_real(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def evaluate_grpo_calibration(
    rewards_per_group: Sequence[Sequence[float]],
    *,
    min_mixed_reward_fraction: float,
) -> dict[str, Any]:
    """Evaluate GRPO calibration group reward diversity and SFT-prep necessity.

    A prompt group is considered mixed if ``max(group) - min(group) > 1e-8``.
    """
    if isinstance(rewards_per_group, (str, bytes)) or not isinstance(
        rewards_per_group, Sequence
    ):
        raise ValueError("rewards_per_group must be a non-empty sequence of groups.")
    if len(rewards_per_group) == 0:
        raise ValueError("rewards_per_group cannot be empty.")

    if not _is_finite_real(min_mixed_reward_fraction):
        raise ValueError(
            f"min_mixed_reward_fraction must be a finite float, got {min_mixed_reward_fraction!r}."
        )
    threshold = float(min_mixed_reward_fraction)
    if not (0.0 <= threshold <= 1.0):
        raise ValueError(
            f"min_mixed_reward_fraction must lie in [0.0, 1.0], got {threshold!r}."
        )

    num_mixed = 0
    all_rewards: list[float] = []
    for idx, group in enumerate(rewards_per_group):
        if isinstance(group, (str, bytes)) or not isinstance(group, Sequence):
            raise ValueError(f"Group {idx} must be a sequence of numeric rewards.")
        if len(group) == 0:
            raise ValueError(f"Group {idx} cannot be empty.")
        vals: list[float] = []
        for val in group:
            if not _is_finite_real(val):
                raise ValueError(
                    f"Group {idx} contains non-finite or non-numeric reward {val!r}."
                )
            vals.append(float(val))
        if (max(vals) - min(vals)) > 1e-8:
            num_mixed += 1
        all_rewards.extend(vals)

    num_groups = len(rewards_per_group)
    mixed_group_fraction = float(num_mixed / num_groups)
    mean_reward = float(sum(all_rewards) / len(all_rewards))
    zero_variance = bool(num_mixed == 0)
    needs_sft_prep = bool(mixed_group_fraction < threshold)
    room_for_improvement = float(max(0.0, min(1.0, 1.0 - mean_reward)))

    return {
        "mixed_group_fraction": mixed_group_fraction,
        "needs_sft_prep": needs_sft_prep,
        "mean_reward": mean_reward,
        "zero_variance": zero_variance,
        "room_for_improvement": room_for_improvement,
        "num_groups": num_groups,
        "num_mixed_groups": num_mixed,
    }


def _parse_sizes_in_millions(text: str) -> list[float]:
    sizes: list[float] = []
    for num_str, unit in _SIZE_TOKEN_RE.findall(text):
        num = float(num_str)
        if unit.upper() == "B":
            sizes.append(num * 1000.0)
        else:
            sizes.append(num)
    return sizes


def validate_model_tier(model_cfg: Mapping[str, Any]) -> None:
    """Enforce the 135M-500M open-weight tier unless ``use_toy_smoke_backbone=True``."""
    if not isinstance(model_cfg, Mapping):
        raise ValueError(
            f"model_cfg must be a mapping, got {type(model_cfg).__name__}."
        )

    if bool(model_cfg.get("use_toy_smoke_backbone", False)):
        for dim_key in ("d_model", "n_layers", "n_heads", "vocab_size", "max_seq_len"):
            if dim_key in model_cfg:
                val = model_cfg[dim_key]
                if not isinstance(val, int) or isinstance(val, bool) or val <= 0:
                    raise ValueError(
                        f"Toy smoke backbone {dim_key} must be a positive int, got {val!r}."
                    )
        return

    name_or_path = str(model_cfg.get("name_or_path", "")).strip()
    tier = str(model_cfg.get("tier", "")).strip()
    if not name_or_path and not tier:
        raise ValueError(
            "Pretrained model config must specify 'name_or_path' and/or 'tier' in 135M-500M."
        )

    explicit_verified = False
    if "num_parameters" in model_cfg and model_cfg["num_parameters"] is not None:
        raw_params = model_cfg["num_parameters"]
        if not _is_finite_real(raw_params):
            raise ValueError(f"Invalid num_parameters: {raw_params!r}.")
        millions = float(raw_params) / 1e6
        if not (_MIN_TIER_MILLIONS <= millions <= _MAX_TIER_MILLIONS):
            raise ValueError(
                f"Model num_parameters={raw_params} ({millions:.1f}M) is outside the 135M-500M tier."
            )
        explicit_verified = True

    if "param_count_millions" in model_cfg and model_cfg["param_count_millions"] is not None:
        raw_m = model_cfg["param_count_millions"]
        if not _is_finite_real(raw_m):
            raise ValueError(f"Invalid param_count_millions: {raw_m!r}.")
        millions = float(raw_m)
        if not (_MIN_TIER_MILLIONS <= millions <= _MAX_TIER_MILLIONS):
            raise ValueError(
                f"Model param_count_millions={millions:.1f}M is outside the 135M-500M tier."
            )
        explicit_verified = True

    name_sizes = _parse_sizes_in_millions(name_or_path)
    for size_m in name_sizes:
        if not (_MIN_TIER_MILLIONS <= size_m <= _MAX_TIER_MILLIONS):
            raise ValueError(
                f"Model {name_or_path!r} indicates {size_m:.1f}M parameters, outside 135M-500M tier."
            )

    tier_sizes = _parse_sizes_in_millions(tier)
    for size_m in tier_sizes:
        if not (_MIN_TIER_MILLIONS <= size_m <= _MAX_TIER_MILLIONS):
            raise ValueError(
                f"Model tier {tier!r} indicates {size_m:.1f}M parameters, outside 135M-500M tier."
            )

    if not explicit_verified and not name_sizes and not tier_sizes:
        raise ValueError(
            f"Cannot verify 135M-500M tier from name_or_path={name_or_path!r}, tier={tier!r}."
        )


def verify_unique_answer_format(examples: Sequence[Any]) -> bool:
    """Verify every example uses strict ``'Answer: <digits>'`` and prompts map uniquely."""
    if not examples:
        return False

    seen_prompt_answers: dict[tuple[str, str], str] = {}
    for ex in examples:
        if isinstance(ex, Mapping):
            prompt = ex.get("prompt")
            canonical_answer = ex.get("canonical_answer")
            task_family = str(ex.get("task_family", ""))
        else:
            prompt = getattr(ex, "prompt", None)
            canonical_answer = getattr(ex, "canonical_answer", None)
            task_family = str(getattr(ex, "task_family", ""))

        if not isinstance(prompt, str) or not prompt.strip():
            return False
        if not isinstance(canonical_answer, str):
            return False

        extracted = extract_canonical_answer(
            canonical_answer, allow_reasoning_prefix=False
        )
        if extracted is None or extracted != canonical_answer.strip():
            return False

        key = (task_family, prompt)
        if key in seen_prompt_answers and seen_prompt_answers[key] != extracted:
            return False
        seen_prompt_answers[key] = extracted

    return True
