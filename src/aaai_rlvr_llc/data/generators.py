"""Deterministic dataset generators for Phase 0 pilot and Phases 1-4 tasks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
from typing import Any, Mapping, Optional, Sequence

from aaai_rlvr_llc.data.schema import (
    VALID_SPLITS,
    ArithmeticExample,
    assert_disjoint_splits,
    load_examples_jsonl,
    save_examples_jsonl,
)

_ENUMERATION_THRESHOLD = 20_000


def to_base(value: int, base: int) -> str:
    """Convert non-negative integer ``value`` into an unpadded base-``base`` digit string."""
    if not isinstance(base, int) or isinstance(base, bool) or not (2 <= base <= 10):
        raise ValueError(f"base must be an int in [2, 10], got {base!r}.")
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"value must be a non-negative int, got {value!r}.")
    if value == 0:
        return "0"
    digits: list[str] = []
    cur = value
    while cur > 0:
        digits.append(str(cur % base))
        cur //= base
    digits.reverse()
    return "".join(digits)


def from_base(text: str, base: int) -> int:
    """Parse an unpadded/standard base-``base`` digit string strictly."""
    if not isinstance(base, int) or isinstance(base, bool) or not (2 <= base <= 10):
        raise ValueError(f"base must be an int in [2, 10], got {base!r}.")
    if not isinstance(text, str) or not text:
        raise ValueError(f"text must be a non-empty digit string, got {text!r}.")
    total = 0
    for ch in text:
        if not ("0" <= ch <= "9"):
            raise ValueError(f"Invalid digit {ch!r} in base-{base} string {text!r}.")
        d = ord(ch) - ord("0")
        if d >= base:
            raise ValueError(f"Digit {d} >= base {base} in string {text!r}.")
        total = total * base + d
    return total


def _digits_lsd(value: int, base: int, width: int) -> list[int]:
    digits: list[int] = []
    cur = value
    for _ in range(width):
        digits.append(cur % base)
        cur //= base
    while cur > 0:
        digits.append(cur % base)
        cur //= base
    return digits


def _from_digits_lsd(digits: Sequence[int], base: int) -> int:
    value = 0
    mult = 1
    for d in digits:
        value += d * mult
        mult *= base
    return value


def carry_positions(a: int, b: int, base: int) -> list[int]:
    """Return LSD-indexed column positions where addition ``a + b`` in ``base`` carries."""
    if not (2 <= base <= 10):
        raise ValueError(f"base must be in [2, 10], got {base!r}.")
    if a < 0 or b < 0:
        raise ValueError("Operands must be non-negative.")
    width = max(len(to_base(a, base)), len(to_base(b, base)), 1)
    da = _digits_lsd(a, base, width)
    db = _digits_lsd(b, base, width)
    positions: list[int] = []
    carry = 0
    for pos in range(width):
        col_sum = da[pos] + db[pos] + carry
        if col_sum >= base:
            positions.append(pos)
            carry = col_sum // base
        else:
            carry = 0
    return positions


def has_carry(a: int, b: int, base: int) -> bool:
    """Return True iff addition ``a + b`` in ``base`` triggers at least one carry."""
    return bool(carry_positions(a, b, base))


def borrow_positions(a: int, b: int, base: int) -> list[int]:
    """Return LSD-indexed column positions where subtraction ``a - b`` (``a >= b``) borrows."""
    if not (2 <= base <= 10):
        raise ValueError(f"base must be in [2, 10], got {base!r}.")
    if a < 0 or b < 0 or a < b:
        raise ValueError(f"Expected a >= b >= 0, got a={a}, b={b}.")
    width = max(len(to_base(a, base)), len(to_base(b, base)), 1)
    da = _digits_lsd(a, base, width)
    db = _digits_lsd(b, base, width)
    positions: list[int] = []
    borrow = 0
    for pos in range(width):
        diff = da[pos] - db[pos] - borrow
        if diff < 0:
            positions.append(pos)
            borrow = 1
        else:
            borrow = 0
    return positions


def has_borrow(a: int, b: int, base: int) -> bool:
    """Return True iff subtraction ``a - b`` in ``base`` triggers at least one borrow."""
    return bool(borrow_positions(a, b, base))


def _operand_bounds(base: int, num_digits: int) -> tuple[int, int]:
    if num_digits < 1:
        raise ValueError(f"num_digits must be >= 1, got {num_digits}.")
    if num_digits == 1:
        return 0, base - 1
    return base ** (num_digits - 1), (base**num_digits) - 1


def count_addition_pair_capacities(base: int, num_digits: int) -> dict[str, int]:
    """Exact closed-form counts of ordered ``num_digits`` base-``base`` addition pairs."""
    if not (2 <= base <= 10):
        raise ValueError(f"base must be in [2, 10], got {base!r}.")
    if num_digits < 1:
        raise ValueError(f"num_digits must be >= 1, got {num_digits!r}.")
    if num_digits == 1:
        total = base * base
        no_carry = (base * (base + 1)) // 2
    else:
        per_operand = (base - 1) * (base ** (num_digits - 1))
        total = per_operand * per_operand
        leading_no_carry = ((base - 2) * (base - 1)) // 2
        lower_no_carry = (base * (base + 1)) // 2
        no_carry = leading_no_carry * (lower_no_carry ** (num_digits - 1))
    carry = total - no_carry
    return {"total": total, "carry": carry, "no_carry": no_carry}


def _default_modulus(base: int, num_digits: int, modulus: Optional[int]) -> int:
    if modulus is not None:
        if modulus < 2:
            raise ValueError(f"modulus must be >= 2, got {modulus}.")
        return modulus
    return (base**num_digits) - 1 if num_digits >= 2 else base


def _format_prompt_and_answer(
    task_family: str,
    base: int,
    operand_a: int,
    operand_b: int,
    *,
    modulus: Optional[int] = None,
) -> tuple[str, str, bool, dict[str, Any]]:
    a_str = to_base(operand_a, base)
    b_str = to_base(operand_b, base)

    if task_family in {"toy_base_add", "unfamiliar_base_add", "single_digit_add", "base10_add"}:
        c_pos = carry_positions(operand_a, operand_b, base)
        prompt = f"In base {base}, compute {a_str} + {b_str}. Output only 'Answer: <digits>'."
        answer = f"Answer: {to_base(operand_a + operand_b, base)}"
        return prompt, answer, bool(c_pos), {"carry_positions": c_pos}

    if task_family == "toy_mod_algebra":
        if modulus is None or modulus < 2:
            raise ValueError(f"toy_mod_algebra requires modulus >= 2, got {modulus!r}.")
        c_pos = carry_positions(operand_a, operand_b, base)
        mod_str = to_base(modulus, base)
        raw_sum = operand_a + operand_b
        prompt = (
            f"In base {base}, compute ({a_str} + {b_str}) mod {mod_str}. "
            "Output only 'Answer: <digits>'."
        )
        answer = f"Answer: {to_base(raw_sum % modulus, base)}"
        return (
            prompt,
            answer,
            bool(c_pos),
            {"modulus": modulus, "raw_sum": raw_sum, "carry_positions": c_pos},
        )

    if task_family == "carry_bit":
        c_pos = carry_positions(operand_a, operand_b, base)
        c_flag = bool(c_pos)
        prompt = (
            f"In base {base}, does {a_str} + {b_str} produce any carry? "
            "Output 1 for yes or 0 for no as 'Answer: <digits>'."
        )
        answer = "Answer: 1" if c_flag else "Answer: 0"
        return prompt, answer, c_flag, {"carry_positions": c_pos}

    if task_family == "unfamiliar_base_sub":
        b_pos = borrow_positions(operand_a, operand_b, base)
        prompt = f"In base {base}, compute {a_str} - {b_str}. Output only 'Answer: <digits>'."
        answer = f"Answer: {to_base(operand_a - operand_b, base)}"
        return (
            prompt,
            answer,
            bool(b_pos),
            {"borrow_positions": b_pos, "is_borrow": True},
        )

    raise ValueError(f"Unsupported task_family: {task_family!r}")


@dataclass(frozen=True)
class ContrastPerturbation:
    """Single-digit width-preserving contrast counterfactual for an example."""

    corrupted_a: int
    corrupted_b: int
    corrupted_prompt: str
    corrupted_answer: str
    contrast_pair_id: str
    flipped_operand: str
    flipped_pos_lsd: int
    old_digit: int
    new_digit: int
    carry_toggled: bool
    corrupted_has_carry: bool


def build_contrast_perturbation(
    task_family: str,
    base: int,
    operand_a: int,
    operand_b: int,
    num_digits: int,
    rng: random.Random,
    *,
    require_carry_toggle: bool = False,
    modulus: Optional[int] = None,
    pair_id_prefix: Optional[str] = None,
) -> Optional[ContrastPerturbation]:
    """Construct a deterministic single-digit contrast perturbation preserving digit width."""
    clean_prompt, clean_answer, clean_has_carry, _ = _format_prompt_and_answer(
        task_family, base, operand_a, operand_b, modulus=modulus
    )
    da = _digits_lsd(operand_a, base, num_digits)
    db = _digits_lsd(operand_b, base, num_digits)

    toggle_candidates: list[tuple[str, int, int, int, int, int, str, str, bool]] = []
    shift_candidates: list[tuple[str, int, int, int, int, int, str, str, bool]] = []

    for op_name in ("a", "b"):
        digits = da if op_name == "a" else db
        for pos in range(num_digits):
            old_digit = digits[pos]
            min_digit = 1 if (num_digits >= 2 and pos == num_digits - 1) else 0
            for new_digit in range(min_digit, base):
                if new_digit == old_digit:
                    continue
                if op_name == "a":
                    cand_digits = list(da)
                    cand_digits[pos] = new_digit
                    cand_a = _from_digits_lsd(cand_digits, base)
                    cand_b = operand_b
                else:
                    cand_digits = list(db)
                    cand_digits[pos] = new_digit
                    cand_a = operand_a
                    cand_b = _from_digits_lsd(cand_digits, base)

                if task_family == "unfamiliar_base_sub" and cand_a < cand_b:
                    continue

                c_prompt, c_answer, c_has_carry, _ = _format_prompt_and_answer(
                    task_family, base, cand_a, cand_b, modulus=modulus
                )
                if c_answer == clean_answer or c_prompt == clean_prompt:
                    continue

                entry = (
                    op_name,
                    pos,
                    old_digit,
                    new_digit,
                    cand_a,
                    cand_b,
                    c_prompt,
                    c_answer,
                    c_has_carry,
                )
                if c_has_carry != clean_has_carry:
                    toggle_candidates.append(entry)
                else:
                    shift_candidates.append(entry)

    if toggle_candidates:
        chosen = rng.choice(toggle_candidates)
        carry_toggled = True
    elif require_carry_toggle:
        return None
    elif shift_candidates:
        chosen = rng.choice(shift_candidates)
        carry_toggled = False
    else:
        return None

    op_name, pos, old_digit, new_digit, cand_a, cand_b, c_prompt, c_answer, c_has_carry = chosen
    prefix = pair_id_prefix or f"{task_family}_b{base}_{operand_a}_{operand_b}"
    pair_id = f"cp_{prefix}_{op_name}{pos}_{old_digit}to{new_digit}"
    return ContrastPerturbation(
        corrupted_a=cand_a,
        corrupted_b=cand_b,
        corrupted_prompt=c_prompt,
        corrupted_answer=c_answer,
        contrast_pair_id=pair_id,
        flipped_operand=op_name,
        flipped_pos_lsd=pos,
        old_digit=old_digit,
        new_digit=new_digit,
        carry_toggled=carry_toggled,
        corrupted_has_carry=c_has_carry,
    )


def _sample_no_carry_pair(base: int, num_digits: int, rng: random.Random) -> tuple[int, int]:
    if not (2 <= base <= 10):
        raise ValueError(f"base must be in [2, 10], got {base!r}.")
    if num_digits < 1:
        raise ValueError(f"num_digits must be >= 1, got {num_digits!r}.")
    if num_digits >= 2 and base < 3:
        raise ValueError(
            f"No-carry addition pairs do not exist for base={base} < 3 when num_digits={num_digits} >= 2."
        )
    da: list[int] = []
    db: list[int] = []
    for pos in range(num_digits):
        min_d = 1 if (num_digits >= 2 and pos == num_digits - 1) else 0
        valid_pairs = [
            (x, y)
            for x in range(min_d, base)
            for y in range(min_d, base)
            if x + y < base
        ]
        x, y = rng.choice(valid_pairs)
        da.append(x)
        db.append(y)
    return _from_digits_lsd(da, base), _from_digits_lsd(db, base)


def _sample_single_carry_pair(base: int, num_digits: int, rng: random.Random) -> tuple[int, int]:
    """Constructive fallback guaranteeing a carry pair reducible by one digit flip."""
    if not (2 <= base <= 10):
        raise ValueError(f"base must be in [2, 10], got {base!r}.")
    if num_digits < 1:
        raise ValueError(f"num_digits must be >= 1, got {num_digits!r}.")
    if num_digits >= 2 and base < 3:
        raise ValueError(
            f"Single-carry addition pairs do not exist for base={base} < 3 when num_digits={num_digits} >= 2."
        )
    carry_col = rng.randrange(num_digits)
    da: list[int] = []
    db: list[int] = []
    for pos in range(num_digits):
        min_d = 1 if (num_digits >= 2 and pos == num_digits - 1) else 0
        if pos == carry_col:
            candidates = [
                (x, y)
                for x in range(min_d, base)
                for y in range(min_d, base)
                if x + y >= base and (x > min_d or y > min_d)
            ]
            x, y = rng.choice(candidates)
        elif pos > carry_col:
            max_sum = base - 2
            candidates = [
                (x, y)
                for x in range(min_d, base)
                for y in range(min_d, base)
                if x + y <= max_sum
            ]
            if not candidates:
                candidates = [
                    (x, y)
                    for x in range(min_d, base)
                    for y in range(min_d, base)
                    if x + y < base
                ]
            x, y = rng.choice(candidates)
        else:
            candidates = [
                (x, y)
                for x in range(min_d, base)
                for y in range(min_d, base)
                if x + y < base
            ]
            x, y = rng.choice(candidates)
        da.append(x)
        db.append(y)
    return _from_digits_lsd(da, base), _from_digits_lsd(db, base)


def _split_balanced_counts(total_size: int) -> tuple[int, int]:
    if total_size < 0:
        raise ValueError(f"Split size must be >= 0, got {total_size}.")
    n_carry = total_size // 2
    n_no_carry = total_size - n_carry
    return n_carry, n_no_carry


def _make_example(
    *,
    example_id: str,
    split: str,
    task_family: str,
    base: int,
    num_digits: int,
    operand_a: int,
    operand_b: int,
    rng: random.Random,
    attach_contrast: bool,
    require_carry_toggle: bool,
    modulus: Optional[int] = None,
    extra_metadata: Optional[Mapping[str, Any]] = None,
) -> ArithmeticExample:
    prompt, canonical_answer, flag, meta = _format_prompt_and_answer(
        task_family, base, operand_a, operand_b, modulus=modulus
    )
    if extra_metadata:
        meta.update(extra_metadata)

    contrast_pair_id: Optional[str] = None
    corrupted_prompt: Optional[str] = None
    corrupted_answer: Optional[str] = None

    if attach_contrast:
        perturbation = build_contrast_perturbation(
            task_family,
            base,
            operand_a,
            operand_b,
            num_digits,
            rng,
            require_carry_toggle=require_carry_toggle,
            modulus=modulus,
            pair_id_prefix=example_id,
        )
        if perturbation is None and require_carry_toggle:
            raise ValueError(
                f"Failed to build required carry-toggling contrast perturbation for "
                f"({task_family}, base={base}, a={operand_a}, b={operand_b})."
            )
        if perturbation is not None:
            contrast_pair_id = perturbation.contrast_pair_id
            corrupted_prompt = perturbation.corrupted_prompt
            corrupted_answer = perturbation.corrupted_answer
            meta["contrast"] = {
                "flipped_operand": perturbation.flipped_operand,
                "flipped_pos_lsd": perturbation.flipped_pos_lsd,
                "old_digit": perturbation.old_digit,
                "new_digit": perturbation.new_digit,
                "corrupted_a": perturbation.corrupted_a,
                "corrupted_b": perturbation.corrupted_b,
                "carry_toggled": perturbation.carry_toggled,
                "corrupted_has_carry": perturbation.corrupted_has_carry,
            }

    return ArithmeticExample(
        id=example_id,
        split=split,
        task_family=task_family,
        prompt=prompt,
        canonical_answer=canonical_answer,
        base=base,
        has_carry=flag,
        num_digits=num_digits,
        operand_a=operand_a,
        operand_b=operand_b,
        contrast_pair_id=contrast_pair_id,
        corrupted_prompt=corrupted_prompt,
        corrupted_answer=corrupted_answer,
        metadata=meta,
    )


def _allocate_balanced_addition_splits(
    *,
    rng: random.Random,
    base: int,
    num_digits: int,
    task_family: str,
    split_specs: Sequence[tuple[str, int, int, bool, bool]],
    used_keys: set[tuple[int, int, int, str]],
    modulus: Optional[int] = None,
    id_prefix: str = "",
) -> dict[str, list[ArithmeticExample]]:
    """Allocate disjoint carry/no-carry splits safely on finite or large operand spaces."""
    if num_digits >= 2 and base < 3:
        raise ValueError(
            f"Balanced addition splits require base >= 3 when num_digits >= 2 (got base={base}, num_digits={num_digits})."
        )
    capacities = count_addition_pair_capacities(base, num_digits)
    already_used_carry = sum(
        1 for b_k, a, b, tf in used_keys if b_k == base and tf == task_family and has_carry(a, b, base)
    )
    already_used_no_carry = sum(
        1 for b_k, a, b, tf in used_keys if b_k == base and tf == task_family and not has_carry(a, b, base)
    )

    total_req_carry = sum(spec[1] for spec in split_specs)
    total_req_no_carry = sum(spec[2] for spec in split_specs)

    avail_carry = capacities["carry"] - already_used_carry
    avail_no_carry = capacities["no_carry"] - already_used_no_carry

    if total_req_carry > avail_carry:
        raise ValueError(
            f"Requested {total_req_carry} carry examples for ({task_family}, base={base}, num_digits={num_digits}), "
            f"but only {avail_carry} unused carry pairs exist (total carry capacity={capacities['carry']})."
        )
    if total_req_no_carry > avail_no_carry:
        raise ValueError(
            f"Requested {total_req_no_carry} no_carry examples for ({task_family}, base={base}, num_digits={num_digits}), "
            f"but only {avail_no_carry} unused no_carry pairs exist (total no_carry capacity={capacities['no_carry']})."
        )

    low, high = _operand_bounds(base, num_digits)
    results: dict[str, list[ArithmeticExample]] = {spec[0]: [] for spec in split_specs}

    if capacities["total"] <= _ENUMERATION_THRESHOLD:
        carry_pool: list[tuple[int, int]] = []
        no_carry_pool: list[tuple[int, int]] = []
        for a in range(low, high + 1):
            for b in range(low, high + 1):
                key = (base, a, b, task_family)
                if key in used_keys:
                    continue
                if has_carry(a, b, base):
                    carry_pool.append((a, b))
                else:
                    no_carry_pool.append((a, b))

        rng.shuffle(carry_pool)
        rng.shuffle(no_carry_pool)

        # Allocate splits requiring carry-toggling perturbations (e.g. contrast) first
        # so earlier splits cannot starve toggleable pairs in tight finite spaces.
        ordered_specs = [spec for spec in split_specs if spec[4]] + [
            spec for spec in split_specs if not spec[4]
        ]

        for split_name, n_carry, n_no_carry, attach_contrast, require_toggle in ordered_specs:
            chosen_pairs: list[tuple[int, int]] = []
            if require_toggle:
                toggle_carry: list[tuple[int, int]] = []
                rem_carry: list[tuple[int, int]] = []
                for pair in carry_pool:
                    if len(toggle_carry) < n_carry and (
                        build_contrast_perturbation(
                            task_family,
                            base,
                            pair[0],
                            pair[1],
                            num_digits,
                            random.Random(0),
                            require_carry_toggle=True,
                            modulus=modulus,
                        )
                        is not None
                    ):
                        toggle_carry.append(pair)
                    else:
                        rem_carry.append(pair)
                if len(toggle_carry) < n_carry:
                    raise ValueError(
                        f"Requested {n_carry} carry-toggleable pairs for split {split_name!r}, "
                        f"but only {len(toggle_carry)} exist in (base={base}, num_digits={num_digits})."
                    )
                carry_pool = rem_carry

                toggle_no_carry: list[tuple[int, int]] = []
                rem_no_carry: list[tuple[int, int]] = []
                for pair in no_carry_pool:
                    if len(toggle_no_carry) < n_no_carry and (
                        build_contrast_perturbation(
                            task_family,
                            base,
                            pair[0],
                            pair[1],
                            num_digits,
                            random.Random(0),
                            require_carry_toggle=True,
                            modulus=modulus,
                        )
                        is not None
                    ):
                        toggle_no_carry.append(pair)
                    else:
                        rem_no_carry.append(pair)
                if len(toggle_no_carry) < n_no_carry:
                    raise ValueError(
                        f"Requested {n_no_carry} no_carry-toggleable pairs for split {split_name!r}, "
                        f"but only {len(toggle_no_carry)} exist in (base={base}, num_digits={num_digits})."
                    )
                no_carry_pool = rem_no_carry
                chosen_pairs.extend(toggle_carry)
                chosen_pairs.extend(toggle_no_carry)
            else:
                chosen_pairs.extend(carry_pool[:n_carry])
                carry_pool = carry_pool[n_carry:]
                chosen_pairs.extend(no_carry_pool[:n_no_carry])
                no_carry_pool = no_carry_pool[n_no_carry:]

            rng.shuffle(chosen_pairs)
            for idx, (a, b) in enumerate(chosen_pairs):
                used_keys.add((base, a, b, task_family))
                ex_id = f"{id_prefix}{split_name}_{idx:05d}"
                results[split_name].append(
                    _make_example(
                        example_id=ex_id,
                        split=split_name,
                        task_family=task_family,
                        base=base,
                        num_digits=num_digits,
                        operand_a=a,
                        operand_b=b,
                        rng=rng,
                        attach_contrast=attach_contrast,
                        require_carry_toggle=require_toggle,
                        modulus=modulus,
                    )
                )
        return results

    # Large-universe (> 20,000) constructive + rejection sampling
    for split_name, n_carry, n_no_carry, attach_contrast, require_toggle in split_specs:
        chosen_pairs = []

        # Sample carry pairs
        carry_collected = 0
        attempts = 0
        max_attempts = max(20_000, n_carry * 60)
        while carry_collected < n_carry and attempts < max_attempts:
            attempts += 1
            if require_toggle and attempts > max(500, n_carry * 10):
                a, b = _sample_single_carry_pair(base, num_digits, rng)
            else:
                a = rng.randint(low, high)
                b = rng.randint(low, high)
            if not has_carry(a, b, base):
                continue
            key = (base, a, b, task_family)
            if key in used_keys:
                continue
            if require_toggle and (
                build_contrast_perturbation(
                    task_family,
                    base,
                    a,
                    b,
                    num_digits,
                    random.Random(0),
                    require_carry_toggle=True,
                    modulus=modulus,
                )
                is None
            ):
                continue
            used_keys.add(key)
            chosen_pairs.append((a, b))
            carry_collected += 1

        if carry_collected < n_carry:
            raise ValueError(
                f"Unable to sample {n_carry} unique carry examples for split {split_name!r} "
                f"within {max_attempts} attempts."
            )

        # Sample no_carry pairs constructively
        no_carry_collected = 0
        attempts = 0
        max_nc_attempts = max(20_000, n_no_carry * 60)
        while no_carry_collected < n_no_carry and attempts < max_nc_attempts:
            attempts += 1
            a, b = _sample_no_carry_pair(base, num_digits, rng)
            key = (base, a, b, task_family)
            if key in used_keys:
                continue
            if require_toggle and (
                build_contrast_perturbation(
                    task_family,
                    base,
                    a,
                    b,
                    num_digits,
                    random.Random(0),
                    require_carry_toggle=True,
                    modulus=modulus,
                )
                is None
            ):
                continue
            used_keys.add(key)
            chosen_pairs.append((a, b))
            no_carry_collected += 1

        if no_carry_collected < n_no_carry:
            raise ValueError(
                f"Unable to sample {n_no_carry} unique no_carry examples for split {split_name!r} "
                f"within {max_nc_attempts} attempts."
            )

        rng.shuffle(chosen_pairs)
        for idx, (a, b) in enumerate(chosen_pairs):
            ex_id = f"{id_prefix}{split_name}_{idx:05d}"
            results[split_name].append(
                _make_example(
                    example_id=ex_id,
                    split=split_name,
                    task_family=task_family,
                    base=base,
                    num_digits=num_digits,
                    operand_a=a,
                    operand_b=b,
                    rng=rng,
                    attach_contrast=attach_contrast,
                    require_carry_toggle=require_toggle,
                    modulus=modulus,
                )
            )
    return results


def _sample_single_digit_related(
    *,
    rng: random.Random,
    base: int,
    count: int,
    auto_cap: bool,
    used_keys: set[tuple[int, int, int, str]],
    id_prefix: str = "rel_sd_",
) -> list[ArithmeticExample]:
    if count <= 0:
        return []
    cap = base * base
    if count > cap:
        if auto_cap:
            count = cap
        else:
            raise ValueError(
                f"Requested {count} single_digit_add pairs in base {base}, exceeding max {cap}."
            )
    pool = [
        (a, b)
        for a in range(base)
        for b in range(base)
        if (base, a, b, "single_digit_add") not in used_keys
    ]
    if len(pool) < count:
        raise ValueError(
            f"Only {len(pool)} unused single_digit_add pairs remain in base {base}; requested {count}."
        )
    rng.shuffle(pool)
    out: list[ArithmeticExample] = []
    for idx, (a, b) in enumerate(pool[:count]):
        used_keys.add((base, a, b, "single_digit_add"))
        out.append(
            _make_example(
                example_id=f"{id_prefix}{idx:05d}",
                split="related",
                task_family="single_digit_add",
                base=base,
                num_digits=1,
                operand_a=a,
                operand_b=b,
                rng=rng,
                attach_contrast=False,
                require_carry_toggle=False,
            )
        )
    return out


def _sample_subtraction_related(
    *,
    rng: random.Random,
    base: int,
    num_digits: int,
    count: int,
    used_keys: set[tuple[int, int, int, str]],
    id_prefix: str = "rel_sub_",
) -> list[ArithmeticExample]:
    if count <= 0:
        return []
    low, high = _operand_bounds(base, num_digits)
    width_count = high - low + 1
    max_pairs = (width_count * (width_count + 1)) // 2
    if count > max_pairs:
        raise ValueError(
            f"Requested {count} subtraction pairs for base={base}, num_digits={num_digits}, "
            f"exceeding capacity {max_pairs}."
        )

    out: list[ArithmeticExample] = []
    if max_pairs <= _ENUMERATION_THRESHOLD:
        pool = [
            (a, b)
            for a in range(low, high + 1)
            for b in range(low, a + 1)
            if (base, a, b, "unfamiliar_base_sub") not in used_keys
        ]
        if len(pool) < count:
            raise ValueError(f"Insufficient unused subtraction pairs ({len(pool)} < {count}).")
        rng.shuffle(pool)
        chosen = pool[:count]
        for a, b in chosen:
            used_keys.add((base, a, b, "unfamiliar_base_sub"))
    else:
        chosen = []
        attempts = 0
        max_attempts = max(20_000, count * 60)
        while len(chosen) < count and attempts < max_attempts:
            attempts += 1
            x = rng.randint(low, high)
            y = rng.randint(low, high)
            a, b = (x, y) if x >= y else (y, x)
            key = (base, a, b, "unfamiliar_base_sub")
            if key in used_keys:
                continue
            used_keys.add(key)
            chosen.append((a, b))
        if len(chosen) < count:
            raise ValueError("Unable to sample enough unique subtraction pairs.")

    for idx, (a, b) in enumerate(chosen):
        out.append(
            _make_example(
                example_id=f"{id_prefix}{idx:05d}",
                split="related",
                task_family="unfamiliar_base_sub",
                base=base,
                num_digits=num_digits,
                operand_a=a,
                operand_b=b,
                rng=rng,
                attach_contrast=False,
                require_carry_toggle=False,
            )
        )
    return out


@dataclass(frozen=True)
class Phase0DatasetConfig:
    """Configuration for Phase 0 controlled toy transformer pilot datasets."""

    seed: int = 42
    base: int = 5
    num_digits: int = 3
    task_family: str = "toy_base_add"
    modulus: Optional[int] = None
    train_size: int = 600
    calibration_size: int = 100
    discovery_size: int = 150
    eval_size: int = 200
    carry_size: int = 150
    no_carry_size: int = 150
    contrast_size: int = 150
    related_size: int = 150
    attach_contrast_to_discovery_eval: bool = True


def generate_phase0_dataset(
    config: Optional[Phase0DatasetConfig] = None,
) -> dict[str, list[ArithmeticExample]]:
    """Generate deterministic disjoint splits for the Phase 0 toy pilot."""
    cfg = config or Phase0DatasetConfig()
    if not (3 <= cfg.base <= 10):
        raise ValueError(
            f"Phase0DatasetConfig requires base in [3, 10] for balanced carry/no-carry, got {cfg.base}."
        )
    if cfg.task_family not in {"toy_base_add", "toy_mod_algebra"}:
        raise ValueError(
            f"Phase0 task_family must be 'toy_base_add' or 'toy_mod_algebra', got {cfg.task_family!r}."
        )

    rng = random.Random(cfg.seed)
    modulus = _default_modulus(cfg.base, cfg.num_digits, cfg.modulus) if cfg.task_family == "toy_mod_algebra" else None
    used_keys: set[tuple[int, int, int, str]] = set()

    tr_c, tr_nc = _split_balanced_counts(cfg.train_size)
    cal_c, cal_nc = _split_balanced_counts(cfg.calibration_size)
    dis_c, dis_nc = _split_balanced_counts(cfg.discovery_size)
    ev_c, ev_nc = _split_balanced_counts(cfg.eval_size)
    con_c, con_nc = _split_balanced_counts(cfg.contrast_size)

    split_specs = [
        ("train", tr_c, tr_nc, False, False),
        ("calibration", cal_c, cal_nc, False, False),
        ("discovery", dis_c, dis_nc, cfg.attach_contrast_to_discovery_eval, False),
        ("eval", ev_c, ev_nc, cfg.attach_contrast_to_discovery_eval, False),
        ("carry", cfg.carry_size, 0, False, False),
        ("no_carry", 0, cfg.no_carry_size, False, False),
        ("contrast", con_c, con_nc, True, True),
    ]

    dataset = _allocate_balanced_addition_splits(
        rng=rng,
        base=cfg.base,
        num_digits=cfg.num_digits,
        task_family=cfg.task_family,
        split_specs=split_specs,
        used_keys=used_keys,
        modulus=modulus,
        id_prefix="p0_",
    )

    related_examples: list[ArithmeticExample] = []
    if cfg.related_size > 0:
        n_mod = cfg.related_size // 2
        n_cb = cfg.related_size - n_mod
        rel_family_a = "toy_mod_algebra" if cfg.task_family == "toy_base_add" else "toy_base_add"
        rel_mod = _default_modulus(cfg.base, cfg.num_digits, cfg.modulus) if rel_family_a == "toy_mod_algebra" else None

        if n_mod > 0:
            mc, mnc = _split_balanced_counts(n_mod)
            rel_a = _allocate_balanced_addition_splits(
                rng=rng,
                base=cfg.base,
                num_digits=cfg.num_digits,
                task_family=rel_family_a,
                split_specs=[("related", mc, mnc, False, False)],
                used_keys=used_keys,
                modulus=rel_mod,
                id_prefix="p0_relA_",
            )["related"]
            related_examples.extend(rel_a)

        if n_cb > 0:
            cc, cnc = _split_balanced_counts(n_cb)
            rel_b = _allocate_balanced_addition_splits(
                rng=rng,
                base=cfg.base,
                num_digits=cfg.num_digits,
                task_family="carry_bit",
                split_specs=[("related", cc, cnc, False, False)],
                used_keys=used_keys,
                id_prefix="p0_relCB_",
            )["related"]
            related_examples.extend(rel_b)

    dataset["related"] = related_examples
    assert_disjoint_splits(dataset, VALID_SPLITS)
    return dataset


@dataclass(frozen=True)
class PretrainedDatasetConfig:
    """Configuration for Phases 1-4 unfamiliar-base pretrained arithmetic splits."""

    seed: int = 42
    base: int = 7
    num_digits: int = 3
    train_size: int = 2000
    calibration_size: int = 200
    discovery_size: int = 300
    eval_size: int = 400
    carry_size: int = 300
    no_carry_size: int = 300
    contrast_size: int = 300
    related_single_digit_size: int = 49
    auto_cap_single_digit: bool = True
    related_carry_bit_size: int = 200
    related_base10_add_size: int = 200
    related_sub_size: int = 200
    attach_contrast_to_discovery_eval: bool = True

    def __post_init__(self) -> None:
        if (
            not isinstance(self.num_digits, int)
            or isinstance(self.num_digits, bool)
            or self.num_digits < 2
        ):
            raise ValueError(
                f"PretrainedDatasetConfig requires num_digits >= 2 to avoid prompt collisions with single_digit_add, got {self.num_digits!r}."
            )


def generate_pretrained_dataset(
    config: Optional[PretrainedDatasetConfig] = None,
) -> dict[str, list[ArithmeticExample]]:
    """Generate deterministic disjoint splits for Phases 1-4 pretrained experiments."""
    cfg = config or PretrainedDatasetConfig()
    if not (3 <= cfg.base <= 9):
        raise ValueError(
            f"PretrainedDatasetConfig requires unfamiliar base in [3, 9], got {cfg.base}."
        )
    if (
        not isinstance(cfg.num_digits, int)
        or isinstance(cfg.num_digits, bool)
        or cfg.num_digits < 2
    ):
        raise ValueError(
            f"PretrainedDatasetConfig requires num_digits >= 2, got {cfg.num_digits!r}."
        )

    rng = random.Random(cfg.seed)
    used_keys: set[tuple[int, int, int, str]] = set()

    tr_c, tr_nc = _split_balanced_counts(cfg.train_size)
    cal_c, cal_nc = _split_balanced_counts(cfg.calibration_size)
    dis_c, dis_nc = _split_balanced_counts(cfg.discovery_size)
    ev_c, ev_nc = _split_balanced_counts(cfg.eval_size)
    con_c, con_nc = _split_balanced_counts(cfg.contrast_size)

    split_specs = [
        ("train", tr_c, tr_nc, False, False),
        ("calibration", cal_c, cal_nc, False, False),
        ("discovery", dis_c, dis_nc, cfg.attach_contrast_to_discovery_eval, False),
        ("eval", ev_c, ev_nc, cfg.attach_contrast_to_discovery_eval, False),
        ("carry", cfg.carry_size, 0, False, False),
        ("no_carry", 0, cfg.no_carry_size, False, False),
        ("contrast", con_c, con_nc, True, True),
    ]

    dataset = _allocate_balanced_addition_splits(
        rng=rng,
        base=cfg.base,
        num_digits=cfg.num_digits,
        task_family="unfamiliar_base_add",
        split_specs=split_specs,
        used_keys=used_keys,
        id_prefix="pt_",
    )

    related_examples: list[ArithmeticExample] = []
    related_examples.extend(
        _sample_single_digit_related(
            rng=rng,
            base=cfg.base,
            count=cfg.related_single_digit_size,
            auto_cap=cfg.auto_cap_single_digit,
            used_keys=used_keys,
            id_prefix="pt_rel_sd_",
        )
    )

    if cfg.related_carry_bit_size > 0:
        cb_c, cb_nc = _split_balanced_counts(cfg.related_carry_bit_size)
        related_examples.extend(
            _allocate_balanced_addition_splits(
                rng=rng,
                base=cfg.base,
                num_digits=cfg.num_digits,
                task_family="carry_bit",
                split_specs=[("related", cb_c, cb_nc, False, False)],
                used_keys=used_keys,
                id_prefix="pt_rel_cb_",
            )["related"]
        )

    if cfg.related_base10_add_size > 0:
        b10_c, b10_nc = _split_balanced_counts(cfg.related_base10_add_size)
        related_examples.extend(
            _allocate_balanced_addition_splits(
                rng=rng,
                base=10,
                num_digits=cfg.num_digits,
                task_family="base10_add",
                split_specs=[("related", b10_c, b10_nc, False, False)],
                used_keys=used_keys,
                id_prefix="pt_rel_b10_",
            )["related"]
        )

    related_examples.extend(
        _sample_subtraction_related(
            rng=rng,
            base=cfg.base,
            num_digits=cfg.num_digits,
            count=cfg.related_sub_size,
            used_keys=used_keys,
            id_prefix="pt_rel_sub_",
        )
    )

    dataset["related"] = related_examples
    assert_disjoint_splits(dataset, VALID_SPLITS)
    return dataset


def save_dataset_splits(
    splits: Mapping[str, Sequence[ArithmeticExample]],
    output_dir: str | Path,
    *,
    config: Any = None,
) -> Path:
    """Persist all dataset splits as ``<split>.jsonl`` alongside ``manifest.json``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert_disjoint_splits(splits, VALID_SPLITS)

    counts: dict[str, int] = {}
    for split_name, records in splits.items():
        if split_name not in VALID_SPLITS:
            raise ValueError(f"Unknown split name: {split_name!r}")
        save_examples_jsonl(records, out_dir / f"{split_name}.jsonl")
        counts[split_name] = len(records)

    manifest = {
        "counts": counts,
        "total_examples": sum(counts.values()),
        "config": asdict(config) if config is not None else None,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return out_dir


def load_dataset_splits(
    input_dir: str | Path,
    splits: Optional[Sequence[str]] = None,
) -> dict[str, list[ArithmeticExample]]:
    """Reload and validate saved dataset splits from ``input_dir``."""
    in_dir = Path(input_dir)
    target_splits = tuple(splits) if splits is not None else VALID_SPLITS
    loaded: dict[str, list[ArithmeticExample]] = {}
    for split_name in target_splits:
        file_path = in_dir / f"{split_name}.jsonl"
        if file_path.exists():
            loaded[split_name] = load_examples_jsonl(file_path)
    assert_disjoint_splits(loaded, tuple(loaded.keys()))
    return loaded
