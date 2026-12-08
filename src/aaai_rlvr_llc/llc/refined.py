"""Component-refined (wrLLC), data-refined (drLLC), and joint (wdrLLC) validators & runners."""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Literal, Mapping, Sequence

import torch
import torch.nn as nn

from aaai_rlvr_llc.llc.sgld import SGLDResult, run_sgld_chains

ALLOWED_REFINEMENTS: frozenset[str] = frozenset({"whole", "wrLLC", "drLLC", "wdrLLC"})
_COMPONENT_RE = re.compile(r"^L(\d+)\.(H(\d+)|MLP)$")


def validate_refinement_spec(
    *,
    refinement: str,
    component_id: str | None,
    data_slice: str | None,
    valid_components: Sequence[str] | set[str] | frozenset[str] | None = None,
    valid_slices: Sequence[str] | set[str] | frozenset[str] | None = None,
) -> None:
    """Validate ``(refinement, component_id, data_slice)`` consistency."""
    if not isinstance(refinement, str) or refinement not in ALLOWED_REFINEMENTS:
        raise ValueError(
            f"Invalid refinement {refinement!r}; expected one of {sorted(ALLOWED_REFINEMENTS)}."
        )

    if not isinstance(data_slice, str) or not data_slice.strip():
        raise ValueError(f"data_slice must be a non-empty str, got {data_slice!r}.")
    if valid_slices is not None and data_slice not in set(valid_slices):
        raise ValueError(
            f"Unknown data_slice {data_slice!r}; valid slices: {sorted(valid_slices)}."
        )

    if refinement in ("wrLLC", "wdrLLC"):
        if not isinstance(component_id, str) or not component_id.strip():
            raise ValueError(
                f"{refinement} requires a non-empty component_id, got {component_id!r}."
            )
        if valid_components is not None and component_id not in set(valid_components):
            raise ValueError(
                f"Unknown component_id {component_id!r}; valid components: {sorted(valid_components)}."
            )
    else:
        if component_id is not None and component_id != "whole":
            raise ValueError(
                f"{refinement} expects component_id=None (or 'whole'), got {component_id!r}."
            )


def validate_data_slice(
    records: Sequence[Any],
    *,
    min_samples: int = 2,
) -> None:
    """Validate a data slice has at least ``min_samples`` valid records with prompts."""
    if isinstance(min_samples, bool) or not isinstance(min_samples, int) or min_samples < 1:
        raise ValueError(f"min_samples must be int >= 1, got {min_samples!r}.")

    if records is None or isinstance(records, (str, bytes, Mapping)):
        raise ValueError("records must be a sequence of example records.")
    if len(records) < min_samples:
        raise ValueError(
            f"Data slice too small: got {len(records)} samples, require >= {min_samples}."
        )

    for idx, rec in enumerate(records):
        prompt = rec.get("prompt") if isinstance(rec, Mapping) else getattr(rec, "prompt", None)
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"Data slice record[{idx}] missing non-empty 'prompt': {rec!r}.")


def _validate_single_sgld_cfg(cfg: Mapping[str, Any], *, label: str) -> tuple[float, float, float]:
    if not isinstance(cfg, Mapping):
        raise ValueError(f"{label} must be a mapping.")
    for key in ("lr", "n_beta", "gamma"):
        if key not in cfg:
            raise ValueError(f"{label} missing required key {key!r}.")

    vals: dict[str, float] = {}
    for key in ("lr", "n_beta", "gamma"):
        raw = cfg[key]
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"{label}.{key} must be numeric, got {raw!r}.")
        val = float(raw)
        if not math.isfinite(val) or val <= 0.0:
            raise ValueError(f"{label}.{key} must be finite > 0, got {val!r}.")
        vals[key] = val

    if "num_chains" in cfg:
        nc = cfg["num_chains"]
        if isinstance(nc, bool) or not isinstance(nc, int) or nc < 1:
            raise ValueError(f"{label}.num_chains must be int >= 1, got {nc!r}.")
    if "burnin" in cfg:
        bi = cfg["burnin"]
        if isinstance(bi, bool) or not isinstance(bi, int) or bi < 0:
            raise ValueError(f"{label}.burnin must be int >= 0, got {bi!r}.")
    if "draws" in cfg:
        dr = cfg["draws"]
        if isinstance(dr, bool) or not isinstance(dr, int) or dr < 1:
            raise ValueError(f"{label}.draws must be int >= 1, got {dr!r}.")

    return vals["lr"], vals["n_beta"], vals["gamma"]


def validate_sgld_objective_calibration(
    *,
    nll_cfg: Mapping[str, Any],
    regret_cfg: Mapping[str, Any],
    require_separate_calibration: bool = True,
) -> None:
    """Validate NLL and R(theta) SGLD configs and enforce separate calibration."""
    nll_tuple = _validate_single_sgld_cfg(nll_cfg, label="nll_cfg")
    regret_tuple = _validate_single_sgld_cfg(regret_cfg, label="regret_cfg")

    if require_separate_calibration and all(
        math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-15)
        for a, b in zip(nll_tuple, regret_tuple)
    ):
        raise ValueError(
            "nll_cfg and regret_cfg must be separately calibrated (identical lr, n_beta, gamma rejected)."
        )


def _infer_head_count(model: nn.Module) -> int | None:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        for attr in ("n_heads", "num_attention_heads", "num_heads", "n_head"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val > 0:
                return val
    return None


def _infer_kv_head_count(model: nn.Module, n_heads: int) -> int:
    cfg = getattr(model, "config", None)
    if cfg is not None:
        for attr in ("num_key_value_heads", "n_kv_heads"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val > 0:
                return val
    return n_heads


def enumerate_model_components(model: nn.Module) -> list[str]:
    """Enumerate canonical component IDs (``L{l}.H{h}``, ``L{l}.MLP``) for ``model``."""
    param_names = [name for name, _ in model.named_parameters()]
    layer_indices: set[int] = set()
    explicit_heads_by_layer: dict[int, set[int]] = {}
    layer_mlp_present: set[int] = set()

    for name in param_names:
        m = re.search(r"(?:^|\.)(?:blocks|layers|h)\.(\d+)\.", name)
        if m is None:
            continue
        layer_idx = int(m.group(1))
        layer_indices.add(layer_idx)
        hm = re.search(r"(?:attn|self_attn)\.heads\.(\d+)\.", name)
        if hm is not None:
            explicit_heads_by_layer.setdefault(layer_idx, set()).add(int(hm.group(1)))
        if ".mlp." in name:
            layer_mlp_present.add(layer_idx)

    cfg = getattr(model, "config", None)
    if not layer_indices and cfg is not None:
        for attr in ("n_layers", "num_hidden_layers", "num_layers", "n_layer"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and val > 0:
                layer_indices = set(range(val))
                break

    n_heads = _infer_head_count(model)
    components: list[str] = []
    for layer_idx in sorted(layer_indices):
        heads = sorted(explicit_heads_by_layer.get(layer_idx, set()))
        if not heads and n_heads is not None:
            heads = list(range(n_heads))
        elif not heads:
            heads = [0]
        for head_idx in heads:
            components.append(f"L{layer_idx}.H{head_idx}")
        if layer_idx in layer_mlp_present or not layer_mlp_present:
            components.append(f"L{layer_idx}.MLP")

    if not components:
        # Fallback for generic nn.Module
        for idx, (name, _) in enumerate(model.named_parameters()):
            prefix = name.split(".")[0]
            if prefix not in components:
                components.append(prefix)
            if idx > 16:
                break
    return components


def _build_slice_mask(
    shape: tuple[int, ...],
    *,
    dim: int,
    start: int,
    end: int,
    device: torch.device,
) -> torch.Tensor:
    mask = torch.zeros(shape, dtype=torch.float32, device=device)
    slices = [slice(None)] * len(shape)
    slices[dim] = slice(start, end)
    mask[tuple(slices)] = 1.0
    return mask


def resolve_component_targets(
    model: nn.Module,
    component_id: str,
) -> tuple[list[str], dict[str, torch.Tensor] | None]:
    """Resolve ``L{layer}.H{head}`` or ``L{layer}.MLP`` to parameter prefixes and head masks."""
    if not isinstance(component_id, str) or not component_id.strip():
        raise ValueError(f"component_id must be a non-empty str, got {component_id!r}.")

    named_params = list(model.named_parameters())
    match = _COMPONENT_RE.fullmatch(component_id.strip())
    if match is None:
        # Allow direct parameter-prefix fallback for arbitrary nn.Module
        direct = [name for name, _ in named_params if name.startswith(component_id)]
        if direct:
            return [component_id], None
        raise ValueError(
            f"Unsupported component_id {component_id!r}; expected 'L{{layer}}.H{{head}}' or 'L{{layer}}.MLP'."
        )

    layer_idx = int(match.group(1))
    is_mlp = match.group(2) == "MLP"
    head_idx = int(match.group(3)) if not is_mlp else None

    layer_prefixes = (
        f"blocks.{layer_idx}.",
        f"model.layers.{layer_idx}.",
        f"layers.{layer_idx}.",
        f"transformer.h.{layer_idx}.",
        f"transformer.blocks.{layer_idx}.",
    )

    if is_mlp:
        mlp_prefixes: list[str] = []
        for lp in layer_prefixes:
            cand = f"{lp}mlp."
            if any(name.startswith(cand) for name, _ in named_params):
                mlp_prefixes.append(cand)
        if not mlp_prefixes:
            raise ValueError(f"No MLP parameters found for component {component_id!r}.")
        return mlp_prefixes, None

    assert head_idx is not None
    # Case 1: explicit per-head submodules (e.g., blocks.0.attn.heads.0.*)
    explicit_prefixes: list[str] = []
    for lp in layer_prefixes:
        for attn_sub in ("attn", "self_attn"):
            cand = f"{lp}{attn_sub}.heads.{head_idx}."
            if any(name.startswith(cand) for name, _ in named_params):
                explicit_prefixes.append(cand)
    if explicit_prefixes:
        return explicit_prefixes, None

    # Case 2: packed Q/K/V/O attention matrices (ToyCausalLM, HF Llama/Qwen2/GPT2, TransformerLens)
    n_heads = _infer_head_count(model)
    n_kv_heads = _infer_kv_head_count(model, n_heads) if n_heads is not None else None

    matched_prefixes: list[str] = []
    param_masks: dict[str, torch.Tensor] = {}

    for lp in layer_prefixes:
        for attn_sub in ("self_attn", "attn"):
            attn_prefix = f"{lp}{attn_sub}."
            attn_params = [
                (name, param)
                for name, param in named_params
                if name.startswith(attn_prefix)
            ]
            if not attn_params:
                continue

            matched_prefixes.append(attn_prefix)
            # Infer n_heads if model.config wasn't set
            eff_n_heads = n_heads
            if eff_n_heads is None:
                for name, param in attn_params:
                    if name.endswith(("W_Q", "W_K", "W_V", "W_O")) and param.ndim >= 3:
                        eff_n_heads = int(param.shape[0])
                        break
            if eff_n_heads is None or eff_n_heads <= 0:
                eff_n_heads = 1
            if head_idx >= eff_n_heads:
                raise ValueError(
                    f"Head index {head_idx} out of range for model with {eff_n_heads} heads."
                )
            eff_kv_heads = n_kv_heads if n_kv_heads is not None else eff_n_heads
            gqa_group = max(1, eff_n_heads // eff_kv_heads)
            kv_head_idx = head_idx // gqa_group

            for name, param in attn_params:
                leaf = name[len(attn_prefix) :]
                # TransformerLens split tensors: (n_heads, d_model, d_head) or (n_heads, d_head, d_model)
                if leaf in ("W_Q", "W_O", "b_Q"):
                    param_masks[name] = _build_slice_mask(
                        tuple(param.shape), dim=0, start=head_idx, end=head_idx + 1, device=param.device
                    )
                elif leaf in ("W_K", "W_V", "b_K", "b_V"):
                    h_idx = kv_head_idx if param.shape[0] == eff_kv_heads else head_idx
                    param_masks[name] = _build_slice_mask(
                        tuple(param.shape), dim=0, start=h_idx, end=h_idx + 1, device=param.device
                    )
                elif leaf.startswith("q_proj."):
                    if param.ndim >= 1 and param.shape[0] % eff_n_heads == 0:
                        d_h = param.shape[0] // eff_n_heads
                        param_masks[name] = _build_slice_mask(
                            tuple(param.shape),
                            dim=0,
                            start=head_idx * d_h,
                            end=(head_idx + 1) * d_h,
                            device=param.device,
                        )
                elif leaf.startswith(("k_proj.", "v_proj.")):
                    if param.ndim >= 1 and param.shape[0] % eff_kv_heads == 0:
                        d_h = param.shape[0] // eff_kv_heads
                        param_masks[name] = _build_slice_mask(
                            tuple(param.shape),
                            dim=0,
                            start=kv_head_idx * d_h,
                            end=(kv_head_idx + 1) * d_h,
                            device=param.device,
                        )
                elif leaf.startswith("o_proj."):
                    if leaf.endswith(".weight") and param.ndim == 2 and param.shape[1] % eff_n_heads == 0:
                        d_h = param.shape[1] // eff_n_heads
                        param_masks[name] = _build_slice_mask(
                            tuple(param.shape),
                            dim=1,
                            start=head_idx * d_h,
                            end=(head_idx + 1) * d_h,
                            device=param.device,
                        )
                    elif leaf.endswith(".bias"):
                        # Output bias is shared across heads; keep frozen or mask to 0 so sibling heads unaffected
                        param_masks[name] = torch.zeros_like(param, dtype=torch.float32)
                elif leaf.startswith("c_attn.") and param.ndim >= 1 and param.shape[-1] % (3 * eff_n_heads) == 0:
                    # GPT-2 packed QKV: shape (d_model, 3 * d_model) or (3 * d_model,)
                    d_model = param.shape[-1] // 3
                    d_h = d_model // eff_n_heads
                    mask = torch.zeros(tuple(param.shape), dtype=torch.float32, device=param.device)
                    for qkv_offset in (0, d_model, 2 * d_model):
                        start = qkv_offset + head_idx * d_h
                        end = qkv_offset + (head_idx + 1) * d_h
                        if param.ndim == 2:
                            mask[:, start:end] = 1.0
                        else:
                            mask[start:end] = 1.0
                    param_masks[name] = mask
                elif leaf.startswith("c_proj.") and leaf.endswith(".weight") and param.ndim == 2 and param.shape[0] % eff_n_heads == 0:
                    d_h = param.shape[0] // eff_n_heads
                    param_masks[name] = _build_slice_mask(
                        tuple(param.shape),
                        dim=0,
                        start=head_idx * d_h,
                        end=(head_idx + 1) * d_h,
                        device=param.device,
                    )
                elif leaf.startswith("in_proj_") and param.ndim >= 1 and param.shape[0] % (3 * eff_n_heads) == 0:
                    # nn.MultiheadAttention packed QKV: shape (3 * d_model, d_model) or (3 * d_model,)
                    d_model = param.shape[0] // 3
                    d_h = d_model // eff_n_heads
                    mask = torch.zeros(tuple(param.shape), dtype=torch.float32, device=param.device)
                    for qkv_offset in (0, d_model, 2 * d_model):
                        start = qkv_offset + head_idx * d_h
                        end = qkv_offset + (head_idx + 1) * d_h
                        if param.ndim == 2:
                            mask[start:end, :] = 1.0
                        else:
                            mask[start:end] = 1.0
                    param_masks[name] = mask
                elif leaf.startswith("out_proj."):
                    if leaf.endswith(".weight") and param.ndim == 2 and param.shape[1] % eff_n_heads == 0:
                        d_h = param.shape[1] // eff_n_heads
                        param_masks[name] = _build_slice_mask(
                            tuple(param.shape),
                            dim=1,
                            start=head_idx * d_h,
                            end=(head_idx + 1) * d_h,
                            device=param.device,
                        )
                    elif leaf.endswith(".bias"):
                        param_masks[name] = torch.zeros_like(param, dtype=torch.float32)

    if not matched_prefixes:
        raise ValueError(f"No attention parameters found for component {component_id!r}.")
    return matched_prefixes, (param_masks or None)


def run_wrllc_sgld_chains(
    *,
    model: nn.Module,
    loss_fn: Callable[[nn.Module], torch.Tensor],
    target_param_prefixes: Sequence[str],
    lr: float,
    n_beta: float,
    gamma: float,
    num_chains: int,
    burnin: int,
    draws: int,
    num_steps_bw_draws: int = 1,
    seed: int = 42,
    eval_loss_fn: Callable[[nn.Module], torch.Tensor] | None = None,
    param_masks: Mapping[str, torch.Tensor] | None = None,
    backend: Literal["pytorch", "devinterp"] = "pytorch",
    raise_on_divergence: bool = True,
) -> SGLDResult:
    """Run weight-refined SGLD (wrLLC) perturbing ONLY ``V`` while freezing ``W \\ V`` bitwise."""
    if (
        target_param_prefixes is None
        or isinstance(target_param_prefixes, (str, bytes))
        or len(target_param_prefixes) == 0
    ):
        raise ValueError("target_param_prefixes must be a non-empty sequence of strings.")

    prefixes: list[str] = []
    for prefix in target_param_prefixes:
        if not isinstance(prefix, str) or not prefix.strip():
            raise ValueError(f"Invalid parameter prefix {prefix!r}.")
        prefixes.append(prefix)

    active_param_names = {
        name
        for name, _ in model.named_parameters()
        if any(name.startswith(prefix) for prefix in prefixes)
    }
    if not active_param_names:
        raise ValueError(
            f"No model parameters matched target_param_prefixes={prefixes!r}."
        )

    return run_sgld_chains(
        model=model,
        loss_fn=loss_fn,
        lr=lr,
        n_beta=n_beta,
        gamma=gamma,
        num_chains=num_chains,
        burnin=burnin,
        draws=draws,
        num_steps_bw_draws=num_steps_bw_draws,
        seed=seed,
        eval_loss_fn=eval_loss_fn,
        active_param_names=active_param_names,
        param_masks=param_masks,
        backend=backend,
        fallback_to_pytorch=True,
        raise_on_divergence=raise_on_divergence,
    )


__all__ = [
    "ALLOWED_REFINEMENTS",
    "enumerate_model_components",
    "resolve_component_targets",
    "run_wrllc_sgld_chains",
    "validate_data_slice",
    "validate_refinement_spec",
    "validate_sgld_objective_calibration",
]
