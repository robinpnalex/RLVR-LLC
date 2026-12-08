"""Localized SGLD LLC estimator with exact PyTorch backend and devinterp 2.0.1 adapter."""

from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
import statistics
from typing import Any, Callable, Literal, Mapping, Sequence

import torch
import torch.nn as nn


@dataclass(frozen=True)
class SGLDResult:
    """Structured output from multi-chain localized SGLD LLC sampling."""

    llc_mean: float
    llc_std: float
    per_chain_llc: list[float]
    init_loss: float
    active_mean_loss: float
    loss_traces: list[list[float]]
    sampled_losses_per_chain: list[list[float]]
    mean_param_displacement: float
    grad_noise_ratio: float
    diverged: bool
    backend_used: str


def _validate_finite_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a real float, got {type(value).__name__}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return val


def compute_llc_from_losses(
    *,
    init_loss: float,
    sampled_losses: Sequence[float],
    n_beta: float,
) -> float:
    """Compute ``hat_lambda = n_beta * (mean(sampled_losses) - init_loss)`` directly.

    Follows ``devinterp`` 2.0.1 ``n_beta`` semantics without double-multiplying by ``n``
    or ``1 / log(n)``.
    """
    init_val = _validate_finite_float(init_loss, name="init_loss")
    nbeta_val = _validate_finite_float(n_beta, name="n_beta")
    if nbeta_val < 0.0:
        raise ValueError(f"n_beta must be >= 0, got {nbeta_val!r}.")

    if sampled_losses is None or isinstance(sampled_losses, (str, bytes, Mapping)):
        raise ValueError("sampled_losses must be a non-empty sequence of finite floats.")
    losses = [
        _validate_finite_float(item, name=f"sampled_losses[{idx}]")
        for idx, item in enumerate(sampled_losses)
    ]
    if not losses:
        raise ValueError("sampled_losses cannot be empty.")

    mean_loss = math.fsum(losses) / float(len(losses))
    return float(nbeta_val * (mean_loss - init_val))


def analytical_quadratic_llc(
    eigenvalues: Sequence[float],
    *,
    n_beta: float,
    gamma: float,
    lr: float | None = None,
) -> tuple[float, float]:
    """Closed-form ``(expected_loss, expected_llc)`` for ``L(w) = 0.5 * sum_i a_i w_i^2``.

    When ``lr`` is ``None``, returns the continuous-time Gibbs posterior expectation.
    When ``lr`` is given, returns the exact discrete-time AR(1) SGLD stationary expectation.
    """
    nbeta_val = _validate_finite_float(n_beta, name="n_beta")
    gamma_val = _validate_finite_float(gamma, name="gamma")
    if nbeta_val < 0.0:
        raise ValueError(f"n_beta must be >= 0, got {nbeta_val!r}.")
    if gamma_val <= 0.0:
        raise ValueError(f"gamma must be > 0, got {gamma_val!r}.")

    lr_val: float | None = None
    if lr is not None:
        lr_val = _validate_finite_float(lr, name="lr")
        if lr_val <= 0.0:
            raise ValueError(f"lr must be > 0, got {lr_val!r}.")

    eig_vals = [
        _validate_finite_float(a, name=f"eigenvalues[{idx}]")
        for idx, a in enumerate(eigenvalues)
    ]
    if any(a < 0.0 for a in eig_vals):
        raise ValueError("Quadratic eigenvalues must all be >= 0.")

    expected_loss = 0.0
    expected_llc = 0.0
    for a in eig_vals:
        tau = nbeta_val * a + gamma_val
        disc_factor = 1.0
        if lr_val is not None:
            stability = lr_val * tau
            if stability >= 4.0:
                raise ValueError(
                    f"Discrete AR(1) SGLD unstable for eigenvalue {a}: lr*(n_beta*a + gamma)={stability} >= 4."
                )
            disc_factor = 1.0 - 0.25 * stability
        denom = tau * disc_factor
        expected_loss += 0.5 * (a / denom)
        expected_llc += 0.5 * ((nbeta_val * a) / denom)
    return float(expected_loss), float(expected_llc)


def _try_run_devinterp_llc(
    *,
    model: nn.Module,
    devinterp_dataset: Any,
    lr: float,
    n_beta: float,
    gamma: float,
    num_chains: int,
    burnin: int,
    draws: int,
    seed: int,
    active_param_names: set[str] | None,
    param_masks: Mapping[str, torch.Tensor] | None,
) -> SGLDResult | None:
    """Attempt execution via ``devinterp`` 2.0.1 ``llc`` when compatible; else return ``None``."""
    if devinterp_dataset is None or active_param_names is not None or param_masks is not None:
        return None
    try:
        from devinterp.slt.llc import llc as devinterp_llc_fn  # type: ignore[import-not-found]
    except Exception:
        return None

    try:
        sig = inspect.signature(devinterp_llc_fn)
        params = sig.parameters
        kwargs: dict[str, Any] = {
            "lr": lr,
            "num_chains": num_chains,
            "num_burnin_steps": burnin,
            "num_draws": draws,
        }
        if "n_beta" in params:
            kwargs["n_beta"] = n_beta
        elif "nbeta" in params:
            kwargs["nbeta"] = n_beta
        if "localization" in params:
            kwargs["localization"] = gamma
        elif "gamma" in params:
            kwargs["gamma"] = gamma
        if "seed" in params:
            kwargs["seed"] = seed

        result = devinterp_llc_fn(model, devinterp_dataset, **kwargs)
    except Exception:
        return None

    # Extract per-chain / mean LLC from devinterp v2 xarray Dataset/DataTree or dict
    try:
        if isinstance(result, Mapping) and "llc/mean" in result:
            mean_val = float(result["llc/mean"])
            per_chain = [float(x) for x in result.get("llc_per_chain", [mean_val] * num_chains)]
            traces = [list(map(float, tr)) for tr in result.get("loss/trace", [])]
            init_loss = float(result.get("init_loss", 0.0))
        elif hasattr(result, "__getitem__"):
            llc_arr = result["llc"] if "llc" in result else result["llc_mean"]
            per_chain = [float(x) for x in llc_arr.values.reshape(-1).tolist()]
            mean_val = float(math.fsum(per_chain) / len(per_chain))
            traces = []
            if "loss" in result:
                loss_vals = result["loss"].values
                for row in loss_vals:
                    traces.append([float(x) for x in row.reshape(-1).tolist()])
            init_loss = float(result.attrs.get("init_loss", 0.0)) if hasattr(result, "attrs") else 0.0
        else:
            return None

        if not per_chain or not all(math.isfinite(x) for x in per_chain):
            return None
        std_val = float(statistics.pstdev(per_chain)) if len(per_chain) > 1 else 0.0
        post_losses = [x for tr in traces for x in tr[burnin:]] if traces else []
        active_mean = (
            float(math.fsum(post_losses) / len(post_losses))
            if post_losses
            else init_loss + (mean_val / n_beta if n_beta > 0 else 0.0)
        )
        return SGLDResult(
            llc_mean=mean_val,
            llc_std=std_val,
            per_chain_llc=per_chain,
            init_loss=init_loss,
            active_mean_loss=active_mean,
            loss_traces=traces,
            sampled_losses_per_chain=[tr[burnin:] for tr in traces] if traces else [[active_mean] * draws for _ in per_chain],
            mean_param_displacement=0.0,
            grad_noise_ratio=0.0,
            diverged=False,
            backend_used="devinterp",
        )
    except Exception:
        return None


def run_sgld_chains(
    *,
    model: nn.Module,
    loss_fn: Callable[[nn.Module], torch.Tensor],
    lr: float,
    n_beta: float,
    gamma: float,
    num_chains: int,
    burnin: int,
    draws: int,
    num_steps_bw_draws: int = 1,
    seed: int = 42,
    eval_loss_fn: Callable[[nn.Module], torch.Tensor] | None = None,
    active_param_names: set[str] | None = None,
    param_masks: Mapping[str, torch.Tensor] | None = None,
    backend: Literal["pytorch", "devinterp"] = "pytorch",
    devinterp_dataset: Any = None,
    fallback_to_pytorch: bool = True,
    raise_on_divergence: bool = True,
) -> SGLDResult:
    """Run multi-chain localized SGLD around checkpoint ``w*`` and estimate LLC.

    Maintains ``W \\ V`` bitwise untouched when ``active_param_names`` or
    ``param_masks`` restrict the sampled subspace ``V``, and always restores
    ``model`` parameters and ``requires_grad`` flags in a ``try ... finally`` block.
    """
    lr_val = _validate_finite_float(lr, name="lr")
    nbeta_val = _validate_finite_float(n_beta, name="n_beta")
    gamma_val = _validate_finite_float(gamma, name="gamma")
    if lr_val <= 0.0:
        raise ValueError(f"lr must be > 0, got {lr_val!r}.")
    if nbeta_val < 0.0:
        raise ValueError(f"n_beta must be >= 0, got {nbeta_val!r}.")
    if gamma_val <= 0.0:
        raise ValueError(f"gamma must be > 0, got {gamma_val!r}.")

    for int_name, int_val, min_v in (
        ("num_chains", num_chains, 1),
        ("burnin", burnin, 0),
        ("draws", draws, 1),
        ("num_steps_bw_draws", num_steps_bw_draws, 1),
    ):
        if isinstance(int_val, bool) or not isinstance(int_val, int) or int_val < min_v:
            raise ValueError(f"{int_name} must be int >= {min_v}, got {int_val!r}.")

    if backend not in ("pytorch", "devinterp"):
        raise ValueError(f"Unsupported SGLD backend {backend!r}; expected 'pytorch' or 'devinterp'.")

    backend_used = "pytorch"
    if backend == "devinterp":
        di_result = _try_run_devinterp_llc(
            model=model,
            devinterp_dataset=devinterp_dataset,
            lr=lr_val,
            n_beta=nbeta_val,
            gamma=gamma_val,
            num_chains=num_chains,
            burnin=burnin,
            draws=draws,
            seed=seed,
            active_param_names=active_param_names,
            param_masks=param_masks,
        )
        if di_result is not None:
            return di_result
        if not fallback_to_pytorch:
            raise ValueError(
                "devinterp backend unavailable or incompatible with custom loss_fn / parameter masks."
            )
        backend_used = "pytorch_fallback"

    named_params = list(model.named_parameters())
    if not named_params:
        raise ValueError("model has no parameters.")

    orig_requires_grad: dict[str, bool] = {
        name: bool(param.requires_grad) for name, param in named_params
    }
    if active_param_names is None:
        target_names = {name for name, param in named_params if param.requires_grad}
        if not target_names:
            target_names = {name for name, _ in named_params}
    else:
        known_names = {name for name, _ in named_params}
        unknown = set(active_param_names) - known_names
        if unknown:
            raise ValueError(f"Unknown active_param_names: {sorted(unknown)}")
        if not active_param_names:
            raise ValueError("active_param_names cannot be empty.")
        target_names = set(active_param_names)

    # Validate optional element-wise masks
    resolved_masks_bool: dict[str, torch.Tensor] = {}
    resolved_masks_fp32: dict[str, torch.Tensor] = {}
    if param_masks is not None:
        param_lookup = dict(named_params)
        for name, mask in param_masks.items():
            if name not in param_lookup:
                raise ValueError(f"param_masks references unknown parameter {name!r}.")
            p = param_lookup[name]
            if mask.shape != p.shape:
                raise ValueError(
                    f"param_masks[{name!r}] shape {tuple(mask.shape)} != param shape {tuple(p.shape)}."
                )
            mask_bool = mask.to(device=p.device) > 0.5
            resolved_masks_bool[name] = mask_bool
            resolved_masks_fp32[name] = mask_bool.to(dtype=torch.float32)

    # Snapshot ONLY active w* tensors for restoration/tether; frozen W\V are never written!
    active_w_star_orig: dict[str, torch.Tensor] = {}
    active_w_star_fp32: dict[str, torch.Tensor] = {}
    active_params: list[tuple[str, nn.Parameter]] = []
    for name, param in named_params:
        if name in target_names:
            active_params.append((name, param))
            active_w_star_orig[name] = param.detach().clone()
            active_w_star_fp32[name] = param.detach().to(dtype=torch.float32).clone()

    was_training = bool(model.training)
    noise_scale = math.sqrt(lr_val)
    total_steps = burnin + draws * num_steps_bw_draws
    eval_fn = eval_loss_fn if eval_loss_fn is not None else loss_fn

    per_chain_llc: list[float] = []
    loss_traces: list[list[float]] = []
    sampled_losses_per_chain: list[list[float]] = []
    all_draw_losses: list[float] = []
    disp_samples: list[float] = []
    grad_noise_ratios: list[float] = []
    diverged = False
    init_loss_val = 0.0

    try:
        model.eval()
        for name, param in named_params:
            param.requires_grad_(name in target_names)
            param.grad = None

        with torch.no_grad():
            init_loss_tensor = eval_fn(model)
            init_loss_val = float(init_loss_tensor.detach().item())
        if not math.isfinite(init_loss_val):
            raise ValueError(f"Non-finite init_loss encountered: {init_loss_val!r}.")

        for chain_idx in range(num_chains):
            # Reset active parameters to w* before each chain
            with torch.no_grad():
                for name, param in active_params:
                    param.data.copy_(active_w_star_orig[name])
                    param.grad = None

            # Keep fp32 master weights for low-precision models (bf16/fp16)
            v_master: dict[str, torch.Tensor] = {}
            for name, param in active_params:
                if param.dtype in (torch.float16, torch.bfloat16):
                    v_master[name] = active_w_star_fp32[name].clone()
                else:
                    v_master[name] = param.data

            generators: dict[torch.device, torch.Generator] = {}
            for _, param in active_params:
                dev = param.device
                if dev not in generators:
                    gen = torch.Generator(device=dev)
                    gen.manual_seed(int(seed) + 1009 * chain_idx)
                    generators[dev] = gen

            chain_trace: list[float] = []
            chain_draws: list[float] = []

            for step_idx in range(total_steps):
                for _, param in active_params:
                    param.grad = None

                loss_tensor = loss_fn(model)
                loss_val = float(loss_tensor.detach().item())
                if not math.isfinite(loss_val):
                    diverged = True
                    if raise_on_divergence:
                        raise ValueError(
                            f"SGLD loss diverged to {loss_val!r} at chain={chain_idx}, step={step_idx}."
                        )
                    chain_trace.append(float("nan"))
                    break

                loss_tensor.backward()
                chain_trace.append(loss_val)

                step_disp_sq = 0.0
                step_drift_sq = 0.0
                step_noise_sq = 0.0

                with torch.no_grad():
                    for name, param in active_params:
                        v = v_master[name]
                        v_star = active_w_star_fp32[name] if v.dtype == torch.float32 and param.dtype in (torch.float16, torch.bfloat16) else active_w_star_orig[name]
                        if param.grad is not None:
                            grad = param.grad.detach()
                            if not torch.isfinite(grad).all().item():
                                diverged = True
                                if raise_on_divergence:
                                    raise ValueError(
                                        f"Non-finite gradient in {name!r} at chain={chain_idx}, step={step_idx}."
                                    )
                                break
                            grad_cast = grad.to(dtype=v.dtype)
                        else:
                            grad_cast = torch.zeros_like(v)

                        drift = 0.5 * lr_val * (nbeta_val * grad_cast + gamma_val * (v - v_star))
                        noise = noise_scale * torch.randn(
                            v.shape,
                            dtype=v.dtype,
                            device=v.device,
                            generator=generators[param.device],
                        )
                        delta = -drift + noise

                        if name in resolved_masks_bool:
                            mask_b = resolved_masks_bool[name]
                            mask_f = resolved_masks_fp32[name].to(dtype=v.dtype)
                            delta = delta * mask_f
                            drift_eff = drift * mask_f
                            noise_eff = noise * mask_f
                            v.copy_(torch.where(mask_b, v + delta, v_star))
                        else:
                            drift_eff = drift
                            noise_eff = noise
                            v.add_(delta)

                        if param.dtype in (torch.float16, torch.bfloat16):
                            param.data.copy_(v.to(dtype=param.dtype))

                        diff = (v - v_star).float()
                        step_disp_sq += float((diff * diff).sum().item())
                        step_drift_sq += float((drift_eff.float() * drift_eff.float()).sum().item())
                        step_noise_sq += float((noise_eff.float() * noise_eff.float()).sum().item())

                if diverged:
                    break

                disp_samples.append(math.sqrt(step_disp_sq))
                if step_noise_sq > 0.0:
                    grad_noise_ratios.append(math.sqrt(step_drift_sq / step_noise_sq))

                if step_idx >= burnin and ((step_idx - burnin + 1) % num_steps_bw_draws == 0):
                    if eval_loss_fn is None:
                        draw_val = loss_val
                    else:
                        with torch.no_grad():
                            draw_val = float(eval_fn(model).detach().item())
                    if not math.isfinite(draw_val):
                        diverged = True
                        if raise_on_divergence:
                            raise ValueError(
                                f"SGLD eval loss diverged to {draw_val!r} at chain={chain_idx}, step={step_idx}."
                            )
                        break
                    chain_draws.append(draw_val)

            if diverged:
                loss_traces.append(chain_trace)
                sampled_losses_per_chain.append(chain_draws)
                per_chain_llc.append(float("nan"))
                continue

            chain_llc = compute_llc_from_losses(
                init_loss=init_loss_val,
                sampled_losses=chain_draws,
                n_beta=nbeta_val,
            )
            per_chain_llc.append(chain_llc)
            loss_traces.append(chain_trace)
            sampled_losses_per_chain.append(chain_draws)
            all_draw_losses.extend(chain_draws)
    finally:
        with torch.no_grad():
            for name, param in active_params:
                param.data.copy_(active_w_star_orig[name])
            for name, param in named_params:
                param.grad = None
                param.requires_grad_(orig_requires_grad[name])
        model.train(was_training)

    if diverged or not all(math.isfinite(x) for x in per_chain_llc):
        return SGLDResult(
            llc_mean=float("nan"),
            llc_std=float("nan"),
            per_chain_llc=per_chain_llc,
            init_loss=init_loss_val,
            active_mean_loss=float("nan"),
            loss_traces=loss_traces,
            sampled_losses_per_chain=sampled_losses_per_chain,
            mean_param_displacement=float("nan"),
            grad_noise_ratio=float("nan"),
            diverged=True,
            backend_used=backend_used,
        )

    llc_mean = float(math.fsum(per_chain_llc) / len(per_chain_llc))
    llc_std = float(statistics.pstdev(per_chain_llc)) if len(per_chain_llc) > 1 else 0.0
    active_mean_loss = float(math.fsum(all_draw_losses) / len(all_draw_losses))
    mean_disp = float(math.fsum(disp_samples) / len(disp_samples)) if disp_samples else 0.0
    gn_ratio = (
        float(math.fsum(grad_noise_ratios) / len(grad_noise_ratios))
        if grad_noise_ratios
        else 0.0
    )

    return SGLDResult(
        llc_mean=llc_mean,
        llc_std=llc_std,
        per_chain_llc=per_chain_llc,
        init_loss=init_loss_val,
        active_mean_loss=active_mean_loss,
        loss_traces=loss_traces,
        sampled_losses_per_chain=sampled_losses_per_chain,
        mean_param_displacement=mean_disp,
        grad_noise_ratio=gn_ratio,
        diverged=False,
        backend_used=backend_used,
    )


__all__ = [
    "SGLDResult",
    "analytical_quadratic_llc",
    "compute_llc_from_losses",
    "run_sgld_chains",
]
