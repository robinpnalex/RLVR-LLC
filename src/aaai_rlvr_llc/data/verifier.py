"""Strict verifiable-reward matcher and EOS-aware sequence log-prob / regret helpers."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Literal, Sequence

if TYPE_CHECKING:
    import torch

CANONICAL_PREFIX = "Answer: "
_STRICT_ANSWER_RE = re.compile(r"^Answer: (0|-?[1-9][0-9]*)$")
_END_ANCHORED_LINE_RE = re.compile(r"(?:^|\n)Answer: (0|-?[1-9][0-9]*)$")
_ANY_ANSWER_TAG_RE = re.compile(r"Answer:")


def extract_canonical_answer(
    generated_text: str,
    *,
    allow_reasoning_prefix: bool = False,
) -> str | None:
    """Extract canonical ``'Answer: <digits>'`` or return ``None`` if invalid.

    In strict mode (default), the entire outer-whitespace-stripped string must
    match ``^Answer: (0|-?[1-9][0-9]*)$`` with zero leading reasoning, leading zeros,
    ``-0``, or trailing garbage. When ``allow_reasoning_prefix=True``, ``'Answer:'``
    must appear exactly once and terminate at the end of the stripped text.
    """
    if not isinstance(generated_text, str):
        raise TypeError(
            f"generated_text must be a str, got {type(generated_text).__name__}."
        )
    text = generated_text.strip()
    if not text:
        return None

    if len(_ANY_ANSWER_TAG_RE.findall(text)) != 1:
        return None

    if allow_reasoning_prefix:
        match = _END_ANCHORED_LINE_RE.search(text)
    else:
        match = _STRICT_ANSWER_RE.fullmatch(text)

    if match is None:
        return None
    return f"{CANONICAL_PREFIX}{match.group(1)}"


def verify_answer(
    generated_text: str,
    canonical_answer: str,
    *,
    terminated: bool = True,
    allow_reasoning_prefix: bool = False,
) -> float:
    """Return ``1.0`` iff ``terminated`` is True and extracted answer matches ``canonical_answer``."""
    expected = extract_canonical_answer(canonical_answer, allow_reasoning_prefix=False)
    if expected is None:
        raise ValueError(f"Invalid canonical_answer format: {canonical_answer!r}")

    if not terminated:
        return 0.0

    extracted = extract_canonical_answer(
        generated_text,
        allow_reasoning_prefix=allow_reasoning_prefix,
    )
    return 1.0 if (extracted is not None and extracted == expected) else 0.0


def _validate_contiguous_mask(mask: "torch.Tensor", name: str) -> tuple["torch.Tensor", "torch.Tensor"]:
    """Validate each row of a 2D boolean mask has one contiguous True span."""
    import torch

    if mask.ndim != 2:
        raise ValueError(f"{name} must be 2D (B, L), got shape {tuple(mask.shape)}.")
    batch_size, _seq_len = mask.shape
    first_indices: list[int] = []
    last_indices: list[int] = []
    for b in range(batch_size):
        ones = torch.nonzero(mask[b], as_tuple=False).squeeze(-1)
        if ones.numel() == 0:
            raise ValueError(f"{name} row {b} has no active tokens.")
        first = int(ones[0].item())
        last = int(ones[-1].item())
        if last - first + 1 != int(ones.numel()):
            raise ValueError(
                f"{name} row {b} is non-contiguous (span [{first}, {last}] has {int(ones.numel())} ones)."
            )
        first_indices.append(first)
        last_indices.append(last)
    return (
        torch.tensor(first_indices, dtype=torch.long, device=mask.device),
        torch.tensor(last_indices, dtype=torch.long, device=mask.device),
    )


def _normalize_prompt_lengths(
    prompt_lengths: "torch.Tensor | Sequence[int] | int",
    batch_size: int,
    device: "torch.device",
) -> "torch.Tensor":
    import torch

    if isinstance(prompt_lengths, int) and not isinstance(prompt_lengths, bool):
        tensor = torch.full((batch_size,), prompt_lengths, dtype=torch.long, device=device)
    elif isinstance(prompt_lengths, torch.Tensor):
        tensor = prompt_lengths.to(device=device, dtype=torch.long)
        if tensor.ndim == 0:
            tensor = tensor.expand(batch_size)
    else:
        tensor = torch.tensor(list(prompt_lengths), dtype=torch.long, device=device)

    if tensor.shape != (batch_size,):
        raise ValueError(
            f"prompt_lengths must have shape ({batch_size},), got {tuple(tensor.shape)}."
        )
    if (tensor < 0).any().item():
        raise ValueError("prompt_lengths cannot contain negative values.")
    return tensor


def _enforce_eos_and_sum(
    log_probs: "torch.Tensor",
    targets: "torch.Tensor",
    active_mask: "torch.Tensor",
    eos_token_id: int,
    vocab_size: int,
) -> "torch.Tensor":
    import torch

    batch_size, _seq_len = targets.shape
    for b in range(batch_size):
        active_idx = torch.nonzero(active_mask[b], as_tuple=False).squeeze(-1)
        if active_idx.numel() == 0:
            raise ValueError(f"Sequence {b} has zero active target positions.")
        last_pos = int(active_idx[-1].item())
        last_tok = int(targets[b, last_pos].item())
        if last_tok != eos_token_id:
            raise ValueError(
                f"Sequence {b} must terminate with eos_token_id={eos_token_id} at its last "
                f"active target position {last_pos}, got token {last_tok}."
            )
        if active_idx.numel() > 1:
            earlier_toks = targets[b, active_idx[:-1]]
            if (earlier_toks == eos_token_id).any().item():
                raise ValueError(
                    f"Sequence {b} contains premature/duplicate eos_token_id={eos_token_id} "
                    "before the last active target position."
                )

    active_targets = targets[active_mask]
    if (active_targets < 0).any().item() or (active_targets >= vocab_size).any().item():
        raise ValueError(
            f"Active target token ids must lie in [0, {vocab_size - 1}]."
        )

    safe_targets = torch.where(active_mask, targets, 0)
    gathered = log_probs.gather(dim=-1, index=safe_targets.unsqueeze(-1)).squeeze(-1)
    return torch.where(active_mask, gathered, 0.0).sum(dim=-1)


def compute_sequence_logprob_with_eos(
    logits: "torch.Tensor",
    target_ids: "torch.Tensor",
    eos_token_id: int,
    attention_mask: "torch.Tensor | None" = None,
    *,
    prompt_lengths: "torch.Tensor | Sequence[int] | int | None" = None,
    target_mask: "torch.Tensor | None" = None,
    logits_are_shifted: bool = False,
) -> "torch.Tensor":
    """Compute differentiable fp32 ``log p_theta(y*(x) + EOS | x)`` for causal LM logits.

    Supports three aligned modes:
    1. Target-only logits (``logits.shape[-2] == target_ids.shape[-1] + 1``,
       ``logits_are_shifted=False``): ``target_ids`` holds answer tokens without EOS,
       and ``eos_token_id`` is scored at ``logits[..., valid_len, eos_token_id]``.
    2. Full-sequence causal LM logits (``logits.shape[-2] == target_ids.shape[-1]``,
       ``logits_are_shifted=False``): shifts ``logits[:, :-1]`` vs ``target_ids[:, 1:]``
       using ``target_mask``, ``prompt_lengths``, or ``-100`` labels, and enforces
       that every sequence terminates cleanly with exactly one ``eos_token_id`` at its
       final active position.
    3. Pre-shifted logits (``logits.shape[-2] == target_ids.shape[-1]``,
       ``logits_are_shifted=True``): scores ``logits`` directly against ``target_ids``
       and enforces a single terminal ``eos_token_id`` at the last active position.
    """
    import torch
    import torch.nn.functional as F

    if not isinstance(eos_token_id, int) or isinstance(eos_token_id, bool):
        raise ValueError(f"eos_token_id must be an int, got {eos_token_id!r}.")
    if logits.ndim not in (2, 3):
        raise ValueError(f"logits must be 2D or 3D, got {logits.ndim}D.")
    if target_ids.ndim != logits.ndim - 1:
        raise ValueError(
            f"target_ids ndim ({target_ids.ndim}) must equal logits ndim - 1 ({logits.ndim - 1})."
        )

    was_1d = logits.ndim == 2
    if was_1d:
        logits_3d = logits.unsqueeze(0)
        targets_2d = target_ids.unsqueeze(0)
        attn_2d = attention_mask.unsqueeze(0) if attention_mask is not None else None
        tmask_2d = target_mask.unsqueeze(0) if target_mask is not None else None
    else:
        logits_3d = logits
        targets_2d = target_ids
        attn_2d = attention_mask
        tmask_2d = target_mask

    batch_size, seq_len, vocab_size = logits_3d.shape
    target_len = targets_2d.shape[1]

    if targets_2d.shape[0] != batch_size:
        raise ValueError(
            f"Batch size mismatch: logits={batch_size}, target_ids={targets_2d.shape[0]}."
        )
    if not (0 <= eos_token_id < vocab_size):
        raise ValueError(
            f"eos_token_id={eos_token_id} out of vocabulary range [0, {vocab_size - 1}]."
        )

    # Upcast bf16/fp16 to fp32 (and preserve fp64) before log_softmax to prevent quantization drift
    compute_dtype = torch.float64 if logits_3d.dtype == torch.float64 else torch.float32
    log_probs_all = F.log_softmax(logits_3d.to(dtype=compute_dtype), dim=-1)

    if seq_len == target_len + 1 and not logits_are_shifted:
        if prompt_lengths is not None or tmask_2d is not None:
            raise ValueError(
                "prompt_lengths and target_mask are not valid in Mode 1 (S == T + 1)."
            )
        targets_long = targets_2d.long()
        if attn_2d is None:
            active = torch.ones((batch_size, target_len), dtype=torch.bool, device=logits_3d.device)
            valid_lens = torch.full(
                (batch_size,), target_len, dtype=torch.long, device=logits_3d.device
            )
        else:
            if attn_2d.shape != (batch_size, target_len):
                raise ValueError(
                    f"attention_mask shape {tuple(attn_2d.shape)} must match target_ids {(batch_size, target_len)}."
                )
            active = attn_2d.bool()
            valid_lens = active.sum(dim=-1)
            positions = torch.arange(target_len, device=logits_3d.device).unsqueeze(0)
            expected_active = positions < valid_lens.unsqueeze(1)
            if not torch.equal(active, expected_active):
                raise ValueError(
                    "Mode 1 attention_mask must be contiguous and right-padded from index 0."
                )
            if target_len > 0 and (valid_lens <= 0).any().item():
                raise ValueError("Mode 1 attention_mask has an empty sequence.")

        active_vals = targets_long[active]
        if (active_vals < 0).any().item() or (active_vals >= vocab_size).any().item():
            raise ValueError(f"target_ids must lie in [0, {vocab_size - 1}].")
        if (active_vals == eos_token_id).any().item():
            raise ValueError(
                "Mode 1 target_ids must exclude eos_token_id (EOS is scored automatically at valid_len)."
            )

        safe_targets = torch.where(active, targets_long, 0)
        token_lp = (
            log_probs_all[:, :target_len, :]
            .gather(dim=-1, index=safe_targets.unsqueeze(-1))
            .squeeze(-1)
        )
        seq_lp = torch.where(active, token_lp, 0.0).sum(dim=-1)
        batch_idx = torch.arange(batch_size, device=logits_3d.device)
        eos_lp = log_probs_all[batch_idx, valid_lens, eos_token_id]
        result = seq_lp + eos_lp

    elif seq_len == target_len and not logits_are_shifted:
        if seq_len < 2:
            raise ValueError("Mode 2 requires sequence length >= 2 for causal shifting.")
        if tmask_2d is not None and prompt_lengths is not None:
            raise ValueError(
                "Specify at most one of target_mask or prompt_lengths, not both."
            )

        shift_log_probs = log_probs_all[:, :-1, :]
        shift_targets = targets_2d[:, 1:].long()
        shift_len = seq_len - 1

        if attn_2d is not None:
            if attn_2d.shape != (batch_size, seq_len):
                raise ValueError(
                    f"attention_mask shape {tuple(attn_2d.shape)} must match {(batch_size, seq_len)}."
                )
            attn_bool = attn_2d.bool()
            attn_shift = attn_bool[:, 1:]
        else:
            attn_bool = None
            attn_shift = None

        if tmask_2d is not None:
            if tmask_2d.shape != (batch_size, seq_len):
                raise ValueError(
                    f"target_mask shape {tuple(tmask_2d.shape)} must match {(batch_size, seq_len)}."
                )
            tmask_bool = tmask_2d.bool()
            _validate_contiguous_mask(tmask_bool, "target_mask")
            active_mask = tmask_bool[:, 1:]
            if attn_shift is not None:
                active_mask = active_mask & attn_shift
        elif prompt_lengths is not None:
            p_lens = _normalize_prompt_lengths(prompt_lengths, batch_size, logits_3d.device)
            if attn_bool is not None:
                first_ones, last_ones = _validate_contiguous_mask(attn_bool, "attention_mask")
            else:
                first_ones = torch.zeros(batch_size, dtype=torch.long, device=logits_3d.device)
                last_ones = torch.full(
                    (batch_size,), seq_len - 1, dtype=torch.long, device=logits_3d.device
                )

            if (p_lens < 1).any().item():
                raise ValueError(
                    "Mode 2 prompt_lengths must be >= 1 so answer tokens are predicted causally."
                )
            start_shift = first_ones + p_lens - 1
            end_shift = last_ones - 1
            if (start_shift > end_shift).any().item():
                raise ValueError(
                    "prompt_lengths leaves zero active answer/EOS tokens before sequence end."
                )
            positions = torch.arange(shift_len, device=logits_3d.device).unsqueeze(0)
            active_mask = (positions >= start_shift.unsqueeze(1)) & (
                positions <= end_shift.unsqueeze(1)
            )
        else:
            active_mask = shift_targets != -100
            if attn_shift is not None:
                active_mask = active_mask & attn_shift

        result = _enforce_eos_and_sum(
            shift_log_probs, shift_targets, active_mask, eos_token_id, vocab_size
        )

    elif seq_len == target_len and logits_are_shifted:
        if tmask_2d is not None and prompt_lengths is not None:
            raise ValueError(
                "Specify at most one of target_mask or prompt_lengths, not both."
            )

        shift_targets = targets_2d.long()
        if attn_2d is not None:
            if attn_2d.shape != (batch_size, seq_len):
                raise ValueError(
                    f"attention_mask shape {tuple(attn_2d.shape)} must match {(batch_size, seq_len)}."
                )
            attn_bool = attn_2d.bool()
        else:
            attn_bool = None

        if tmask_2d is not None:
            if tmask_2d.shape != (batch_size, seq_len):
                raise ValueError(
                    f"target_mask shape {tuple(tmask_2d.shape)} must match {(batch_size, seq_len)}."
                )
            tmask_bool = tmask_2d.bool()
            _validate_contiguous_mask(tmask_bool, "target_mask")
            active_mask = tmask_bool
            if attn_bool is not None:
                active_mask = active_mask & attn_bool
        elif prompt_lengths is not None:
            p_lens = _normalize_prompt_lengths(prompt_lengths, batch_size, logits_3d.device)
            if attn_bool is not None:
                first_ones, last_ones = _validate_contiguous_mask(attn_bool, "attention_mask")
            else:
                first_ones = torch.zeros(batch_size, dtype=torch.long, device=logits_3d.device)
                last_ones = torch.full(
                    (batch_size,), seq_len - 1, dtype=torch.long, device=logits_3d.device
                )
            start_idx = first_ones + p_lens
            if (start_idx > last_ones).any().item():
                raise ValueError(
                    "prompt_lengths leaves zero active answer/EOS tokens in pre-shifted logits."
                )
            positions = torch.arange(seq_len, device=logits_3d.device).unsqueeze(0)
            active_mask = (positions >= start_idx.unsqueeze(1)) & (
                positions <= last_ones.unsqueeze(1)
            )
        else:
            active_mask = shift_targets != -100
            if attn_bool is not None:
                active_mask = active_mask & attn_bool

        result = _enforce_eos_and_sum(
            log_probs_all, shift_targets, active_mask, eos_token_id, vocab_size
        )
    else:
        raise ValueError(
            f"Incompatible logits shape {tuple(logits_3d.shape)} and target_ids shape "
            f"{tuple(targets_2d.shape)} with logits_are_shifted={logits_are_shifted}."
        )

    return result.squeeze(0) if was_1d else result


def _reduce_losses(
    values: "torch.Tensor",
    reduction: Literal["mean", "sum", "none"],
) -> "torch.Tensor":
    if reduction == "none":
        return values
    if reduction == "mean":
        return values.mean()
    if reduction == "sum":
        return values.sum()
    raise ValueError(f"Unsupported reduction {reduction!r}; expected 'mean', 'sum', or 'none'.")


def compute_expected_regret_from_logits(
    logits: "torch.Tensor",
    target_ids: "torch.Tensor",
    eos_token_id: int,
    attention_mask: "torch.Tensor | None" = None,
    *,
    prompt_lengths: "torch.Tensor | Sequence[int] | int | None" = None,
    target_mask: "torch.Tensor | None" = None,
    logits_are_shifted: bool = False,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> "torch.Tensor":
    """Compute ``R(theta) = 1 - p_theta(y*(x) + EOS | x)`` with fp32 stability."""
    import torch

    seq_logprob = compute_sequence_logprob_with_eos(
        logits,
        target_ids,
        eos_token_id,
        attention_mask=attention_mask,
        prompt_lengths=prompt_lengths,
        target_mask=target_mask,
        logits_are_shifted=logits_are_shifted,
    )
    regret = 1.0 - torch.exp(seq_logprob.clamp(max=0.0))
    return _reduce_losses(regret, reduction)


def compute_sequence_nll_from_logits(
    logits: "torch.Tensor",
    target_ids: "torch.Tensor",
    eos_token_id: int,
    attention_mask: "torch.Tensor | None" = None,
    *,
    prompt_lengths: "torch.Tensor | Sequence[int] | int | None" = None,
    target_mask: "torch.Tensor | None" = None,
    logits_are_shifted: bool = False,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> "torch.Tensor":
    """Compute sequence negative log-likelihood ``-log p_theta(y*(x) + EOS | x)``."""
    seq_logprob = compute_sequence_logprob_with_eos(
        logits,
        target_ids,
        eos_token_id,
        attention_mask=attention_mask,
        prompt_lengths=prompt_lengths,
        target_mask=target_mask,
        logits_are_shifted=logits_are_shifted,
    )
    return _reduce_losses(-seq_logprob, reduction)
