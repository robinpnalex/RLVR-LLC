"""Gradient-based Edge Attribution Patching (EAP; Syed et al., 2023) screening."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch

from aaai_rlvr_llc.causal.patching import ModelHookAdapter, bootstrap_ci


def _is_carry_probe(example: Mapping[str, Any]) -> bool:
    meta = example.get("metadata")
    if isinstance(meta, Mapping):
        contrast = meta.get("contrast")
        if isinstance(contrast, Mapping) and "carry_toggled" in contrast:
            return bool(contrast["carry_toggled"])
    return bool(example.get("has_carry", False))


def compute_eap_batch_scores(
    adapter: ModelHookAdapter,
    examples: Sequence[Mapping[str, Any]],
    *,
    component_types: Sequence[str] = ("head", "mlp"),
) -> tuple[dict[str, np.ndarray], list[bool]]:
    """Compute per-example EAP scores ``(act_clean - act_corrupt) * grad_clean`` in fp32."""
    if not examples:
        raise ValueError("Cannot run EAP screening on an empty batch.")

    allowed_types = set(component_types)
    target_cids = [
        cid
        for cid in adapter.all_component_ids
        if adapter.component_type(cid) in allowed_types
    ]
    if not target_cids:
        raise ValueError(f"No model components match component_types={list(component_types)}.")

    batch = adapter.prepare_batch(examples)
    bsz = len(examples)

    # 1. Capture corrupt / baseline activations under no_grad
    with torch.no_grad():
        clean_prompt_acts = adapter.capture_prompt_activations(
            batch.clean_prompt_ids, batch.clean_prompt_mask
        )
        if (
            batch.corrupt_prompt_ids is not None
            and batch.corrupt_prompt_mask is not None
            and bool(batch.has_corrupted_prompt.any().item())
        ):
            paired_corrupt_acts = adapter.capture_prompt_activations(
                batch.corrupt_prompt_ids, batch.corrupt_prompt_mask
            )
        else:
            paired_corrupt_acts = None

        corrupt_acts: dict[str, torch.Tensor] = {}
        has_cp = batch.has_corrupted_prompt.view(bsz, 1, 1)
        mask_f = batch.clean_prompt_mask.float().unsqueeze(-1)
        denom = mask_f.sum().clamp(min=1.0)

        for cid in target_cids:
            c_act = clean_prompt_acts[cid]
            if bsz >= 2:
                fallback = torch.roll(c_act, shifts=-1, dims=0)
            else:
                m = mask_f.to(dtype=c_act.dtype)
                pooled = (c_act * m).sum(dim=(0, 1)) / denom.to(dtype=c_act.dtype)
                fallback = pooled.view(1, 1, -1).expand_as(c_act)

            if paired_corrupt_acts is not None:
                corrupt_acts[cid] = torch.where(has_cp, paired_corrupt_acts[cid], fallback)
            else:
                corrupt_acts[cid] = fallback

    # 2. Clean pass with zero-param-grad + embedding grad hook
    orig_req_grad = {name: p.requires_grad for name, p in adapter.model.named_parameters()}
    clean_acts: dict[str, torch.Tensor] = {}
    grad_store: dict[str, torch.Tensor] = {}
    try:
        for param in adapter.model.parameters():
            param.requires_grad_(False)

        with torch.enable_grad():
            m_clean = adapter.compute_metric(
                batch,
                capture_store=clean_acts,
                enable_embed_grad=True,
                grad_store=grad_store,
            )
            m_clean.sum().backward()
    finally:
        for name, param in adapter.model.named_parameters():
            param.requires_grad_(orig_req_grad[name])

    # 3. Accumulate (act_clean - act_corrupt) * grad_clean over valid prompt tokens
    valid_mask = batch.clean_prompt_mask.float().unsqueeze(-1)
    if (
        batch.corrupt_prompt_mask is not None
        and bool(batch.has_corrupted_prompt.any().item())
    ):
        corrupt_mask_eff = torch.where(
            batch.has_corrupted_prompt.view(bsz, 1, 1),
            batch.corrupt_prompt_mask.float().unsqueeze(-1),
            torch.ones_like(valid_mask),
        )
        valid_mask = valid_mask * corrupt_mask_eff

    scores: dict[str, np.ndarray] = {}
    for cid in target_cids:
        a_clean = clean_acts[cid][:bsz].detach().float()
        a_corrupt = corrupt_acts[cid][:bsz].detach().float()
        if cid not in grad_store:
            g_clean = torch.zeros_like(a_clean)
        else:
            g_raw = grad_store[cid]
            if g_raw.shape[0] == 2 * bsz:
                g_clean = (g_raw[:bsz] + g_raw[bsz:]).float()
            else:
                g_clean = g_raw[:bsz].float()

        per_ex = ((a_clean - a_corrupt) * g_clean * valid_mask).sum(dim=(-1, -2))
        if not torch.isfinite(per_ex).all().item():
            raise FloatingPointError(f"Non-finite EAP attribution score detected for {cid}.")
        scores[cid] = per_ex.detach().cpu().numpy().astype(np.float64)

    carry_flags = [_is_carry_probe(ex) for ex in examples]
    return scores, carry_flags


def run_eap_screening(
    adapter: ModelHookAdapter,
    *,
    examples: Sequence[Mapping[str, Any]],
    split: str,
    component_types: Sequence[str],
    run_id: str,
    condition: str,
    seed: int,
    step: int,
    bootstrap_samples: int = 200,
    batch_size: int = 16,
    rng_seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run EAP screening on ``examples`` (``discovery`` split) across heads and MLPs."""
    if not examples:
        raise ValueError(f"EAP screening split {split!r} cannot be empty.")

    allowed_types = set(component_types)
    target_cids = [
        cid
        for cid in adapter.all_component_ids
        if adapter.component_type(cid) in allowed_types
    ]
    all_scores: dict[str, list[float]] = {cid: [] for cid in target_cids}
    all_carry_flags: list[bool] = []
    has_any_corrupt = any(bool(ex.get("corrupted_prompt")) for ex in examples)
    repl_label = "symmetric_contrast" if has_any_corrupt else "mean_ablation"

    step_bs = max(1, int(batch_size))
    for start in range(0, len(examples), step_bs):
        chunk = examples[start : start + step_bs]
        batch_scores, carry_flags = compute_eap_batch_scores(
            adapter, chunk, component_types=component_types
        )
        all_carry_flags.extend(carry_flags)
        for cid, arr in batch_scores.items():
            all_scores[cid].extend(arr.tolist())

    carry_mask = np.asarray(all_carry_flags, dtype=bool)
    digit_mask = ~carry_mask

    records: list[dict[str, Any]] = []
    digit_scores: dict[str, float] = {}
    carry_scores: dict[str, float] = {}

    for offset, cid in enumerate(target_cids):
        vals = np.asarray(all_scores[cid], dtype=np.float64)
        mean_val, ci_low, ci_high = bootstrap_ci(
            vals,
            num_bootstrap=bootstrap_samples,
            seed=int(rng_seed) + offset,
        )
        digit_scores[cid] = (
            float(np.mean(vals[digit_mask])) if bool(digit_mask.any()) else float(mean_val)
        )
        carry_scores[cid] = (
            float(np.mean(vals[carry_mask])) if bool(carry_mask.any()) else float(mean_val)
        )
        records.append(
            {
                "run_id": str(run_id),
                "condition": str(condition),
                "seed": int(seed),
                "step": int(step),
                "split": str(split),
                "component_id": str(cid),
                "component_type": adapter.component_type(cid),
                "metric_type": "eap",
                "replacement_type": repl_label,
                "effect_mean": float(mean_val),
                "effect_ci_low": float(ci_low),
                "effect_ci_high": float(ci_high),
                "is_random_control": False,
                "change_detected": False,
            }
        )

    probe_summary = {
        "digit_count": int(digit_mask.sum()),
        "carry_count": int(carry_mask.sum()),
        "digit_scores": digit_scores,
        "carry_scores": carry_scores,
    }
    return records, probe_summary


def select_top_k_candidates(
    eap_records: Sequence[Mapping[str, Any]],
    *,
    max_candidate_components: int,
    digit_scores_by_comp: Mapping[str, Sequence[float]] | None = None,
    carry_scores_by_comp: Mapping[str, Sequence[float]] | None = None,
) -> list[str]:
    """Select global top-K candidate components ``<= max_candidate_components``."""
    if max_candidate_components <= 0:
        raise ValueError(
            f"max_candidate_components must be > 0, got {max_candidate_components}."
        )
    if not eap_records:
        raise ValueError("Cannot select candidates from empty EAP records.")

    importance: dict[str, float] = {}
    for rec in eap_records:
        cid = str(rec["component_id"])
        score = abs(float(rec["effect_mean"]))
        importance[cid] = max(importance.get(cid, 0.0), score)

    if digit_scores_by_comp:
        for cid, vals in digit_scores_by_comp.items():
            if vals:
                importance[cid] = max(importance.get(cid, 0.0), max(abs(float(v)) for v in vals))
    if carry_scores_by_comp:
        for cid, vals in carry_scores_by_comp.items():
            if vals:
                importance[cid] = max(importance.get(cid, 0.0), max(abs(float(v)) for v in vals))

    ranked = sorted(importance.keys(), key=lambda cid: (-importance[cid], cid))
    k = min(int(max_candidate_components), len(ranked))
    return ranked[:k]
