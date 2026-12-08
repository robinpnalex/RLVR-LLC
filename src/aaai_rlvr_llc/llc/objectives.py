"""Expected regret R(theta) (with EOS) and sequence NLL objectives for LLC estimation."""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Literal, Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from aaai_rlvr_llc.data.verifier import (
    compute_expected_regret_from_logits,
    compute_sequence_nll_from_logits,
)

_LOGPROB_FP_TOL = 1e-5


def _coerce_logprob_scalar(value: Any, *, name: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a real float, not bool.")
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} tensor must be scalar, got shape {tuple(value.shape)}.")
        val = float(value.detach().item())
    elif isinstance(value, np.ndarray):
        if value.size != 1:
            raise ValueError(f"{name} array must be scalar, got shape {value.shape}.")
        val = float(value.reshape(-1)[0])
    elif isinstance(value, (int, float, np.number)):
        val = float(value)
    else:
        raise ValueError(f"{name} must be numeric, got {type(value).__name__}.")

    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {val!r}.")
    if val > _LOGPROB_FP_TOL:
        raise ValueError(
            f"{name} must be a log-probability <= 0 (tolerance {_LOGPROB_FP_TOL}), got {val!r}."
        )
    return min(0.0, val)


def _coerce_logprob_sequence(tok_logprobs: Any) -> list[float]:
    if tok_logprobs is None or isinstance(tok_logprobs, (str, bytes, Mapping)):
        raise ValueError("tok_logprobs must be a 1D sequence/tensor/array of log-probabilities.")

    if isinstance(tok_logprobs, torch.Tensor):
        if tok_logprobs.ndim != 1:
            raise ValueError(
                f"tok_logprobs tensor must be 1D, got shape {tuple(tok_logprobs.shape)}."
            )
        raw_items: Iterable[Any] = tok_logprobs.detach().cpu().tolist()
    elif isinstance(tok_logprobs, np.ndarray):
        if tok_logprobs.ndim != 1:
            raise ValueError(
                f"tok_logprobs array must be 1D, got shape {tok_logprobs.shape}."
            )
        raw_items = tok_logprobs.tolist()
    else:
        try:
            raw_items = list(tok_logprobs)
        except TypeError as exc:
            raise ValueError(
                f"tok_logprobs must be iterable, got {type(tok_logprobs).__name__}."
            ) from exc

    return [
        _coerce_logprob_scalar(item, name=f"tok_logprobs[{idx}]")
        for idx, item in enumerate(raw_items)
    ]


def _validated_total_logprob(
    tok_logprobs: Sequence[float] | torch.Tensor | np.ndarray,
    *,
    eos_logprob: float | torch.Tensor | np.ndarray | None = None,
    include_eos: bool = True,
) -> float:
    if not isinstance(include_eos, bool):
        raise ValueError(f"include_eos must be bool, got {type(include_eos).__name__}.")

    toks = _coerce_logprob_sequence(tok_logprobs)
    if include_eos:
        if eos_logprob is None:
            raise ValueError("eos_logprob is required when include_eos=True.")
        eos_val = _coerce_logprob_scalar(eos_logprob, name="eos_logprob")
    else:
        if len(toks) == 0:
            raise ValueError("tok_logprobs cannot be empty when include_eos=False.")
        eos_val = 0.0

    total_lp = math.fsum(toks) + eos_val
    return min(0.0, total_lp)


def compute_expected_regret(
    tok_logprobs: Sequence[float] | torch.Tensor | np.ndarray,
    *,
    eos_logprob: float | torch.Tensor | np.ndarray | None = None,
    include_eos: bool = True,
) -> float:
    """Compute scalar Expected Regret ``R(theta; x) = 1 - p_theta(y*(x) | x)`` in ``[0, 1]``.

    When ``include_eos=True`` (default per proposal §3.2), ``eos_logprob`` is included
    in the sequence log-probability sum so improper/unterminated generations are penalized.
    """
    total_lp = _validated_total_logprob(
        tok_logprobs,
        eos_logprob=eos_logprob,
        include_eos=include_eos,
    )
    regret = -math.expm1(total_lp)
    return float(min(1.0, max(0.0, regret)))


def compute_sequence_nll(
    tok_logprobs: Sequence[float] | torch.Tensor | np.ndarray,
    *,
    eos_logprob: float | torch.Tensor | np.ndarray | None = None,
    include_eos: bool = True,
) -> float:
    """Compute scalar sequence NLL ``-log p_theta(y*(x) | x)`` (>= 0)."""
    total_lp = _validated_total_logprob(
        tok_logprobs,
        eos_logprob=eos_logprob,
        include_eos=include_eos,
    )
    return float(max(0.0, -total_lp))


def _assert_finite_logits(logits: torch.Tensor) -> None:
    if not isinstance(logits, torch.Tensor):
        raise ValueError(f"logits must be a torch.Tensor, got {type(logits).__name__}.")
    if not torch.isfinite(logits).all().item():
        raise ValueError("Non-finite logits encountered during LLC objective evaluation.")


def compute_batch_regret_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    eos_token_id: int,
    attention_mask: torch.Tensor | None = None,
    *,
    prompt_lengths: torch.Tensor | Sequence[int] | int | None = None,
    target_mask: torch.Tensor | None = None,
    logits_are_shifted: bool = False,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """Differentiable batch Expected Regret loss delegating to ``data.verifier`` in fp32."""
    _assert_finite_logits(logits)
    return compute_expected_regret_from_logits(
        logits=logits,
        target_ids=target_ids,
        eos_token_id=eos_token_id,
        attention_mask=attention_mask,
        prompt_lengths=prompt_lengths,
        target_mask=target_mask,
        logits_are_shifted=logits_are_shifted,
        reduction=reduction,
    )


def compute_batch_nll_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    eos_token_id: int,
    attention_mask: torch.Tensor | None = None,
    *,
    prompt_lengths: torch.Tensor | Sequence[int] | int | None = None,
    target_mask: torch.Tensor | None = None,
    logits_are_shifted: bool = False,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> torch.Tensor:
    """Differentiable batch sequence NLL loss delegating to ``data.verifier`` in fp32."""
    _assert_finite_logits(logits)
    return compute_sequence_nll_from_logits(
        logits=logits,
        target_ids=target_ids,
        eos_token_id=eos_token_id,
        attention_mask=attention_mask,
        prompt_lengths=prompt_lengths,
        target_mask=target_mask,
        logits_are_shifted=logits_are_shifted,
        reduction=reduction,
    )


class ToyCharTokenizer:
    """Deterministic character-level tokenizer for toy/smoke checkpoints (vocab >= 16)."""

    def __init__(
        self,
        vocab_size: int = 64,
        *,
        pad_token_id: int = 0,
        eos_token_id: int = 1,
        unk_token_id: int = 2,
        char_to_id: Mapping[str, int] | None = None,
    ) -> None:
        if vocab_size < 16:
            raise ValueError(f"vocab_size must be >= 16, got {vocab_size}.")
        self.vocab_size = int(vocab_size)
        self.pad_token_id = int(pad_token_id)
        self.eos_token_id = int(eos_token_id)
        self.unk_token_id = int(unk_token_id)
        self.reserved = {self.pad_token_id, self.eos_token_id, self.unk_token_id}
        self._usable_ids = [idx for idx in range(self.vocab_size) if idx not in self.reserved]
        if not self._usable_ids:
            raise ValueError("No usable non-special token IDs available.")

        if char_to_id is not None:
            self._char_to_id = {str(k): int(v) for k, v in char_to_id.items()}
        else:
            alphabet = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ :+=-.,'?!\n"
            self._char_to_id = {}
            for i, ch in enumerate(alphabet):
                self._char_to_id[ch] = self._usable_ids[i % len(self._usable_ids)]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for ch in text:
            if ch in self._char_to_id:
                tok = self._char_to_id[ch]
            else:
                tok = self._usable_ids[ord(ch) % len(self._usable_ids)]
            if tok == self.eos_token_id:
                tok = self.unk_token_id
            ids.append(tok)
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids


def _extract_prompt_and_answer(record: Any) -> tuple[str, str]:
    if isinstance(record, Mapping):
        prompt = record.get("prompt")
        answer = record.get("canonical_answer")
    else:
        prompt = getattr(record, "prompt", None)
        answer = getattr(record, "canonical_answer", None)
    if not isinstance(prompt, str) or not prompt:
        raise ValueError(f"Record missing non-empty prompt: {record!r}")
    if not isinstance(answer, str) or not answer:
        raise ValueError(f"Record missing non-empty canonical_answer: {record!r}")
    return prompt, answer


def _tokenize_pair(
    tokenizer: Any,
    prompt: str,
    answer: str,
    eos_token_id: int,
    max_seq_len: int | None,
) -> tuple[list[int], list[int]]:
    if hasattr(tokenizer, "encode"):
        try:
            prompt_ids = list(tokenizer.encode(prompt, add_special_tokens=False))
        except TypeError:
            prompt_ids = list(tokenizer.encode(prompt))
        try:
            answer_ids = list(tokenizer.encode(" " + answer if not answer.startswith(" ") else answer, add_special_tokens=False))
        except TypeError:
            answer_ids = list(tokenizer.encode(answer))
    elif callable(tokenizer):
        prompt_ids = list(tokenizer(prompt, add_special_tokens=False)["input_ids"])
        answer_ids = list(tokenizer(answer, add_special_tokens=False)["input_ids"])
    else:
        raise ValueError("Tokenizer must expose .encode(...) or be callable.")

    # Guard against premature EOS inside prompt/answer (enforced by verifier.py Mode 2)
    fallback_tok = 0 if eos_token_id != 0 else 1
    prompt_ids = [t if t != eos_token_id else fallback_tok for t in prompt_ids]
    answer_ids = [t for t in answer_ids if t != eos_token_id]

    if not prompt_ids:
        prompt_ids = [fallback_tok]
    if not answer_ids:
        answer_ids = [fallback_tok]

    if max_seq_len is not None:
        if max_seq_len < 3:
            raise ValueError(f"max_seq_len must be >= 3, got {max_seq_len}.")
        # Ensure at least 1 prompt token + >=1 answer token + 1 EOS fit in max_seq_len
        max_answer = max(1, max_seq_len - 2)
        if len(answer_ids) > max_answer:
            answer_ids = answer_ids[:max_answer]
        max_prompt = max_seq_len - len(answer_ids) - 1
        if len(prompt_ids) > max_prompt:
            prompt_ids = prompt_ids[-max_prompt:]

    return prompt_ids, answer_ids


def encode_examples_to_batches(
    examples: Sequence[Any],
    tokenizer: Any,
    *,
    batch_size: int = 8,
    max_seq_len: int | None = None,
    device: torch.device | str = "cpu",
    eos_token_id: int | None = None,
    pad_token_id: int | None = None,
) -> list[dict[str, torch.Tensor]]:
    """Tokenize ``(prompt, canonical_answer + EOS)`` pairs into padded Mode-2 tensors."""
    if not examples:
        raise ValueError("examples cannot be empty.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    resolved_eos = (
        int(eos_token_id)
        if eos_token_id is not None
        else getattr(tokenizer, "eos_token_id", None)
    )
    if resolved_eos is None or isinstance(resolved_eos, bool):
        raise ValueError("Tokenizer must define a valid integer eos_token_id.")
    resolved_eos = int(resolved_eos)

    resolved_pad = (
        int(pad_token_id)
        if pad_token_id is not None
        else getattr(tokenizer, "pad_token_id", None)
    )
    if resolved_pad is None or isinstance(resolved_pad, bool):
        resolved_pad = resolved_eos
    resolved_pad = int(resolved_pad)

    encoded_rows: list[tuple[list[int], int]] = []
    for rec in examples:
        prompt, answer = _extract_prompt_and_answer(rec)
        p_ids, a_ids = _tokenize_pair(
            tokenizer, prompt, answer, resolved_eos, max_seq_len
        )
        seq = p_ids + a_ids + [resolved_eos]
        encoded_rows.append((seq, len(p_ids)))

    target_device = torch.device(device)
    batches: list[dict[str, torch.Tensor]] = []
    for start in range(0, len(encoded_rows), batch_size):
        chunk = encoded_rows[start : start + batch_size]
        max_len = max(len(seq) for seq, _ in chunk)
        bsz = len(chunk)

        input_ids = torch.full(
            (bsz, max_len), resolved_pad, dtype=torch.long, device=target_device
        )
        attention_mask = torch.zeros(
            (bsz, max_len), dtype=torch.long, device=target_device
        )
        target_ids = torch.full(
            (bsz, max_len), -100, dtype=torch.long, device=target_device
        )
        prompt_lengths = torch.zeros((bsz,), dtype=torch.long, device=target_device)

        for row_idx, (seq, p_len) in enumerate(chunk):
            seq_len = len(seq)
            seq_tensor = torch.tensor(seq, dtype=torch.long, device=target_device)
            input_ids[row_idx, :seq_len] = seq_tensor
            attention_mask[row_idx, :seq_len] = 1
            target_ids[row_idx, p_len:seq_len] = seq_tensor[p_len:]
            prompt_lengths[row_idx] = p_len

        batches.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "target_ids": target_ids,
                "prompt_lengths": prompt_lengths,
            }
        )

    return batches


def _forward_logits(model: nn.Module, batch: Mapping[str, torch.Tensor]) -> torch.Tensor:
    input_ids = batch["input_ids"]
    attention_mask = batch.get("attention_mask")
    try:
        out = model(input_ids=input_ids, attention_mask=attention_mask)
    except TypeError:
        try:
            out = model(input_ids, attention_mask=attention_mask)
        except TypeError:
            out = model(input_ids)
    logits = out.logits if hasattr(out, "logits") else out
    if not isinstance(logits, torch.Tensor):
        raise ValueError(f"Model forward must return Tensor or .logits, got {type(logits).__name__}.")
    return logits


def build_objective_loss_fn(
    batches: Sequence[Mapping[str, torch.Tensor]],
    *,
    objective: Literal["regret", "nll"],
    eos_token_id: int,
    max_eval_batches: int | None = None,
) -> tuple[Callable[[nn.Module], torch.Tensor], Callable[[nn.Module], torch.Tensor]]:
    """Build deterministic ``(step_loss_fn, eval_loss_fn)`` closures for SGLD."""
    if not batches:
        raise ValueError("batches cannot be empty.")
    if objective not in ("regret", "nll"):
        raise ValueError(f"Unsupported objective {objective!r}; expected 'regret' or 'nll'.")

    loss_impl = (
        compute_batch_regret_loss if objective == "regret" else compute_batch_nll_loss
    )
    eval_batches = (
        list(batches[:max_eval_batches])
        if max_eval_batches is not None and max_eval_batches > 0
        else list(batches)
    )
    cursor = {"idx": 0}

    def step_loss_fn(model: nn.Module) -> torch.Tensor:
        batch = batches[cursor["idx"] % len(batches)]
        cursor["idx"] += 1
        logits = _forward_logits(model, batch)
        return loss_impl(
            logits,
            batch["target_ids"],
            eos_token_id=eos_token_id,
            attention_mask=batch.get("attention_mask"),
            prompt_lengths=batch.get("prompt_lengths"),
            logits_are_shifted=False,
            reduction="mean",
        )

    def eval_loss_fn(model: nn.Module) -> torch.Tensor:
        total = None
        for batch in eval_batches:
            logits = _forward_logits(model, batch)
            val = loss_impl(
                logits,
                batch["target_ids"],
                eos_token_id=eos_token_id,
                attention_mask=batch.get("attention_mask"),
                prompt_lengths=batch.get("prompt_lengths"),
                logits_are_shifted=False,
                reduction="mean",
            )
            total = val if total is None else (total + val)
        assert total is not None
        return total / float(len(eval_batches))

    return step_loss_fn, eval_loss_fn


__all__ = [
    "ToyCharTokenizer",
    "build_objective_loss_fn",
    "compute_batch_nll_loss",
    "compute_batch_regret_loss",
    "compute_expected_regret",
    "compute_sequence_nll",
    "encode_examples_to_batches",
]
