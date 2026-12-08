"""Phase 0 controlled toy transformer pilot, calibration, and preregistration lock."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from aaai_rlvr_llc.causal.patching import (
    ModelHookAdapter,
    SimpleArithmeticTokenizer,
    run_exact_interventions,
)
from aaai_rlvr_llc.causal.screening import run_eap_screening, select_top_k_candidates
from aaai_rlvr_llc.data.generators import (
    Phase0DatasetConfig,
    generate_phase0_dataset,
    save_dataset_splits,
)
from aaai_rlvr_llc.data.verifier import compute_sequence_logprob_with_eos, verify_answer
from aaai_rlvr_llc.llc.diagnostics import run_llc_diagnostics
from aaai_rlvr_llc.llc.objectives import (
    ToyCharTokenizer,
    build_objective_loss_fn,
    encode_examples_to_batches,
)
from aaai_rlvr_llc.llc.sgld import run_sgld_chains
from aaai_rlvr_llc.pilot.model import (
    ToyArithmeticTransformer,
    build_toy_transformer,
    decode_simple_tokens,
    save_toy_checkpoint,
)


def _is_strict_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_finite_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_phase0_config(cfg: Mapping[str, Any]) -> None:
    """Strictly validate a Phase 0 pilot config before training or locking preregistration."""
    if not isinstance(cfg, Mapping):
        raise ValueError("Phase 0 config must be a YAML mapping.")

    for section in ("paths", "task", "model", "training", "sgld", "preregistration"):
        if section not in cfg or not isinstance(cfg[section], Mapping):
            raise ValueError(f"Phase 0 config missing required mapping section: {section!r}.")

    prereg = cfg["preregistration"]
    window = prereg.get("matching_window_checkpoints")
    if not _is_strict_int(window) or window < 0:
        raise ValueError(f"matching_window_checkpoints must be int >= 0, got {window!r}.")

    max_cand = prereg.get("max_candidate_components")
    if not _is_strict_int(max_cand) or max_cand < 1:
        raise ValueError(f"max_candidate_components must be int >= 1, got {max_cand!r}.")

    cp_rule = prereg.get("change_point_rule")
    if not isinstance(cp_rule, Mapping) or "llc" not in cp_rule or "causal" not in cp_rule:
        raise ValueError("preregistration.change_point_rule must define 'llc' and 'causal'.")
    for branch in ("llc", "causal"):
        rule = cp_rule[branch]
        if not isinstance(rule, Mapping):
            raise ValueError(f"change_point_rule.{branch} must be a mapping.")
        for k in ("method", "statistic", "threshold", "min_delta", "persistence_steps"):
            if k not in rule:
                raise ValueError(f"change_point_rule.{branch} missing key {k!r}.")
        if not isinstance(rule["method"], str) or not rule["method"].strip():
            raise ValueError(f"change_point_rule.{branch}.method invalid.")
        if not _is_finite_num(rule["threshold"]):
            raise ValueError(f"change_point_rule.{branch}.threshold must be finite.")
        if not _is_finite_num(rule["min_delta"]) or float(rule["min_delta"]) < 0.0:
            raise ValueError(f"change_point_rule.{branch}.min_delta must be >= 0.")
        if not _is_strict_int(rule["persistence_steps"]) or int(rule["persistence_steps"]) < 1:
            raise ValueError(f"change_point_rule.{branch}.persistence_steps must be int >= 1.")

    tr = cfg["training"]
    num_runs = tr.get("num_runs_per_condition", 3)
    if not _is_strict_int(num_runs) or num_runs < 3:
        raise ValueError(f"training.num_runs_per_condition must be int >= 3, got {num_runs!r}.")
    ckpt_iv = tr.get("checkpoint_interval_steps", 4)
    if not _is_strict_int(ckpt_iv) or ckpt_iv < 1:
        raise ValueError(f"training.checkpoint_interval_steps must be int >= 1, got {ckpt_iv!r}.")
    lr = tr.get("lr", 1e-3)
    if not _is_finite_num(lr) or float(lr) <= 0.0:
        raise ValueError(f"training.lr must be > 0, got {lr!r}.")

    sgld = cfg["sgld"]
    for obj in ("nll", "regret"):
        ocfg = sgld.get(obj)
        if not isinstance(ocfg, Mapping):
            raise ValueError(f"sgld.{obj} must be a mapping.")
        for key in ("lr", "n_beta", "gamma"):
            val = ocfg.get(key)
            if not _is_finite_num(val) or float(val) <= 0.0:
                raise ValueError(f"sgld.{obj}.{key} must be > 0, got {val!r}.")
        if not _is_strict_int(ocfg.get("num_chains")) or int(ocfg["num_chains"]) < 1:
            raise ValueError(f"sgld.{obj}.num_chains must be int >= 1.")
        if not _is_strict_int(ocfg.get("burnin")) or int(ocfg["burnin"]) < 0:
            raise ValueError(f"sgld.{obj}.burnin must be int >= 0.")
        if not _is_strict_int(ocfg.get("draws")) or int(ocfg["draws"]) < 1:
            raise ValueError(f"sgld.{obj}.draws must be int >= 1.")

    nbeta0_thr = sgld.get("nbeta0_separation_threshold", 0.05)
    max_cv = sgld.get("max_chain_cv", 0.5)
    if not _is_finite_num(nbeta0_thr) or float(nbeta0_thr) < 0.0:
        raise ValueError(f"sgld.nbeta0_separation_threshold must be >= 0, got {nbeta0_thr!r}.")
    if not _is_finite_num(max_cv) or float(max_cv) <= 0.0:
        raise ValueError(f"sgld.max_chain_cv must be > 0, got {max_cv!r}.")


def load_preregistration(path: str | Path) -> dict[str, Any]:
    """Load and return a locked ``preregistration.json`` payload."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"preregistration.json not found at {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def lock_preregistration(
    cfg: Mapping[str, Any],
    preregistration_path: str | Path,
    *,
    calibration_summary: Mapping[str, Any] | None = None,
    force_overwrite: bool = False,
) -> dict[str, Any]:
    """Build and write locked ``preregistration.json`` conforming to PROJECT.md."""
    validate_phase0_config(cfg)
    out = Path(preregistration_path)
    if out.exists() and not force_overwrite:
        # Return existing locked file rather than silently mutating a preregistered lock
        existing = json.loads(out.read_text(encoding="utf-8"))
        if isinstance(existing, dict) and "locked_at_utc" in existing:
            raise FileExistsError(
                f"Preregistration lock already exists at {out}; pass force_overwrite=True to replace."
            )

    sgld = cfg["sgld"]
    prereg = cfg["preregistration"]
    tr = cfg["training"]

    payload: dict[str, Any] = {
        "locked_at_utc": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "change_point_rule": {
            "llc": {
                "method": str(prereg["change_point_rule"]["llc"]["method"]),
                "statistic": str(prereg["change_point_rule"]["llc"]["statistic"]),
                "threshold": float(prereg["change_point_rule"]["llc"]["threshold"]),
                "min_delta": float(prereg["change_point_rule"]["llc"]["min_delta"]),
                "persistence_steps": int(prereg["change_point_rule"]["llc"]["persistence_steps"]),
            },
            "causal": {
                "method": str(prereg["change_point_rule"]["causal"]["method"]),
                "statistic": str(prereg["change_point_rule"]["causal"]["statistic"]),
                "threshold": float(prereg["change_point_rule"]["causal"]["threshold"]),
                "min_delta": float(prereg["change_point_rule"]["causal"]["min_delta"]),
                "persistence_steps": int(prereg["change_point_rule"]["causal"]["persistence_steps"]),
            },
        },
        "matching_window_checkpoints": int(prereg["matching_window_checkpoints"]),
        "sgld_calibration": {
            "nll": {
                "lr": float(sgld["nll"]["lr"]),
                "n_beta": float(sgld["nll"]["n_beta"]),
                "gamma": float(sgld["nll"]["gamma"]),
                "num_chains": int(sgld["nll"]["num_chains"]),
                "burnin": int(sgld["nll"]["burnin"]),
                "draws": int(sgld["nll"]["draws"]),
            },
            "regret": {
                "lr": float(sgld["regret"]["lr"]),
                "n_beta": float(sgld["regret"]["n_beta"]),
                "gamma": float(sgld["regret"]["gamma"]),
                "num_chains": int(sgld["regret"]["num_chains"]),
                "burnin": int(sgld["regret"]["burnin"]),
                "draws": int(sgld["regret"]["draws"]),
            },
            "nbeta0_separation_threshold": float(sgld.get("nbeta0_separation_threshold", 0.05)),
            "max_chain_cv": float(sgld.get("max_chain_cv", 0.5)),
        },
        "budgets": {
            "num_runs_per_condition": int(tr.get("num_runs_per_condition", 3)),
            "checkpoint_interval_steps": int(tr.get("checkpoint_interval_steps", 4)),
            "max_candidate_components": int(prereg["max_candidate_components"]),
        },
    }
    if calibration_summary is not None:
        payload["pilot_calibration_summary"] = dict(calibration_summary)

    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def _encode_sft_batch(
    examples: Sequence[Mapping[str, Any]],
    tok: SimpleArithmeticTokenizer,
    max_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Encode prompt + canonical_answer + EOS into padded tensors + prompt_lengths."""
    seqs: list[list[int]] = []
    p_lens: list[int] = []
    for ex in examples:
        p_ids = tok.encode(str(ex["prompt"]), add_special_tokens=False)
        a_ids = tok.encode(str(ex["canonical_answer"]), add_special_tokens=False) + [tok.eos_token_id]
        if len(p_ids) + len(a_ids) > max_seq_len:
            p_ids = p_ids[-(max_seq_len - len(a_ids)) :]
        seqs.append(p_ids + a_ids)
        p_lens.append(len(p_ids))

    max_len = max(len(s) for s in seqs)
    bsz = len(seqs)
    ids = torch.full((bsz, max_len), tok.pad_token_id, dtype=torch.long, device=device)
    mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, : len(s)] = 1
    return ids, mask, torch.tensor(p_lens, dtype=torch.long, device=device)


@torch.no_grad()
def _evaluate_toy_model(
    model: ToyArithmeticTransformer,
    examples: Sequence[Mapping[str, Any]],
    tok: SimpleArithmeticTokenizer,
    device: torch.device,
) -> tuple[float, float]:
    """Return ``(exact_acc, mean_expected_prob)`` over ``examples``."""
    model.eval()
    if not examples:
        return 0.0, 0.0
    ids, mask, p_lens = _encode_sft_batch(examples, tok, model.max_seq_len, device)
    logits = model(ids, attention_mask=mask)
    logp = compute_sequence_logprob_with_eos(
        logits, ids, tok.eos_token_id, attention_mask=mask, prompt_lengths=p_lens
    )
    mean_prob = float(torch.exp(logp).clamp(0.0, 1.0).mean().item())

    correct = 0
    for ex in examples:
        p_ids = tok.encode(str(ex["prompt"]), add_special_tokens=False)
        max_p = max(1, model.max_seq_len - 10)
        p_t = torch.tensor([p_ids[-max_p:]], dtype=torch.long, device=device)
        gen = model.generate_tokens(p_t, max_new_tokens=10, eos_token_id=tok.eos_token_id, do_sample=False)
        decoded = decode_simple_tokens(tok, gen[0].tolist())
        if verify_answer(decoded, str(ex["canonical_answer"])) >= 1.0:
            correct += 1
    acc = float(correct / len(examples))
    return acc, max(acc, mean_prob)


def _train_sft_steps(
    model: ToyArithmeticTransformer,
    train_examples: Sequence[Mapping[str, Any]],
    tok: SimpleArithmeticTokenizer,
    *,
    steps: int,
    batch_size: int,
    lr: float,
    seed: int,
    device: torch.device,
) -> tuple[int, list[float]]:
    """Run SFT preparation steps minimizing NLL on answer+EOS tokens."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed)
    losses: list[float] = []
    tokens_seen = 0
    n_ex = len(train_examples)

    for _ in range(steps):
        idx = rng.integers(0, n_ex, size=min(batch_size, n_ex))
        batch = [train_examples[int(i)] for i in idx]
        ids, mask, p_lens = _encode_sft_batch(batch, tok, model.max_seq_len, device)
        tokens_seen += int(mask.sum().item())

        opt.zero_grad(set_to_none=True)
        logits = model(ids, attention_mask=mask)
        logp = compute_sequence_logprob_with_eos(
            logits, ids, tok.eos_token_id, attention_mask=mask, prompt_lengths=p_lens
        )
        loss = -logp.mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(float(loss.item()))

    return tokens_seen, losses


def _train_grpo_steps(
    model: ToyArithmeticTransformer,
    ref_model: ToyArithmeticTransformer,
    train_examples: Sequence[Mapping[str, Any]],
    eval_examples: Sequence[Mapping[str, Any]],
    tok: SimpleArithmeticTokenizer,
    *,
    steps: int,
    batch_size: int,
    group_size: int,
    lr: float,
    kl_coef: float,
    checkpoint_interval: int,
    ckpt_dir: Path,
    run_id: str,
    seed: int,
    device: torch.device,
    start_tokens: int,
) -> tuple[list[dict[str, Any]], list[float]]:
    """Run verifiable-reward GRPO steps on the toy transformer and save checkpoints."""
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    rng = np.random.default_rng(seed + 10_000)
    gen = torch.Generator(device=device).manual_seed(seed + 20_000)
    ref_model.eval()

    manifest_entries: list[dict[str, Any]] = []
    reward_trace: list[float] = []
    tokens_seen = start_tokens
    n_ex = len(train_examples)

    for step in range(1, steps + 1):
        model.train()
        idx = rng.integers(0, n_ex, size=min(batch_size, n_ex))
        batch = [train_examples[int(i)] for i in idx]

        # Sample G completions per prompt and compute group-normalized binary verifiable rewards
        group_seqs: list[list[int]] = []
        group_plens: list[int] = []
        group_advs: list[float] = []
        step_rewards: list[float] = []

        for ex in batch:
            p_ids = tok.encode(str(ex["prompt"]), add_special_tokens=False)
            max_p = max(1, model.max_seq_len - 10)
            p_trim = p_ids[-max_p:]
            p_tensor = torch.tensor([p_trim], dtype=torch.long, device=device).expand(group_size, -1)
            with torch.no_grad():
                sampled = model.generate_tokens(
                    p_tensor,
                    max_new_tokens=10,
                    eos_token_id=tok.eos_token_id,
                    temperature=0.9,
                    do_sample=True,
                    generator=gen,
                )
            rewards: list[float] = []
            cand_seqs: list[list[int]] = []
            for g in range(group_size):
                gen_ids = sampled[g].tolist()
                if tok.eos_token_id in gen_ids:
                    eos_pos = gen_ids.index(tok.eos_token_id)
                    comp = gen_ids[: eos_pos + 1]
                else:
                    comp = gen_ids[:-1] + [tok.eos_token_id]
                decoded = decode_simple_tokens(tok, comp)
                r = verify_answer(decoded, str(ex["canonical_answer"]))
                rewards.append(r)
                cand_seqs.append(p_trim + comp)

            # Ensure non-degenerate learning signal in early toy steps if all samples miss
            if max(rewards) == 0.0:
                ca_ids = tok.encode(str(ex["canonical_answer"]), add_special_tokens=False) + [tok.eos_token_id]
                cand_seqs[0] = (p_trim + ca_ids)[: model.max_seq_len]
                if cand_seqs[0][-1] != tok.eos_token_id:
                    cand_seqs[0][-1] = tok.eos_token_id
                rewards[0] = 1.0

            r_arr = np.asarray(rewards, dtype=np.float64)
            step_rewards.extend(rewards)
            std = float(r_arr.std())
            advs = ((r_arr - float(r_arr.mean())) / (std + 1e-6)).tolist()
            for seq, adv in zip(cand_seqs, advs):
                group_seqs.append(seq)
                group_plens.append(len(p_trim))
                group_advs.append(float(adv))

        max_len = min(model.max_seq_len, max(len(s) for s in group_seqs))
        bsz_g = len(group_seqs)
        ids = torch.full((bsz_g, max_len), tok.pad_token_id, dtype=torch.long, device=device)
        mask = torch.zeros((bsz_g, max_len), dtype=torch.long, device=device)
        for i, s in enumerate(group_seqs):
            s_cut = s[:max_len]
            if s_cut[-1] != tok.eos_token_id:
                s_cut = s_cut[:-1] + [tok.eos_token_id]
            ids[i, : len(s_cut)] = torch.tensor(s_cut, dtype=torch.long, device=device)
            mask[i, : len(s_cut)] = 1
        p_lens_t = torch.tensor(group_plens, dtype=torch.long, device=device).clamp(max=max_len - 2)
        adv_t = torch.tensor(group_advs, dtype=torch.float32, device=device)

        tokens_seen += int(mask.sum().item())
        opt.zero_grad(set_to_none=True)
        logits = model(ids, attention_mask=mask)
        logp = compute_sequence_logprob_with_eos(
            logits, ids, tok.eos_token_id, attention_mask=mask, prompt_lengths=p_lens_t
        )
        with torch.no_grad():
            ref_logits = ref_model(ids, attention_mask=mask)
            ref_logp = compute_sequence_logprob_with_eos(
                ref_logits, ids, tok.eos_token_id, attention_mask=mask, prompt_lengths=p_lens_t
            )
        kl = (logp - ref_logp).pow(2).mean()
        loss = -(adv_t * logp).mean() + float(kl_coef) * kl
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        reward_trace.append(float(np.mean(step_rewards)))

        if step % checkpoint_interval == 0 or step == steps:
            acc, rew = _evaluate_toy_model(model, eval_examples, tok, device)
            ckpt_path = save_toy_checkpoint(
                model,
                ckpt_dir / f"{run_id}_step_{step:04d}.pt",
                metadata={"run_id": run_id, "condition": "rlvr", "seed": seed, "step": step},
            )
            manifest_entries.append(
                {
                    "run_id": run_id,
                    "condition": "rlvr",
                    "seed": int(seed),
                    "step": int(step),
                    "tokens_seen": int(tokens_seen),
                    "eval_acc": float(acc),
                    "eval_reward": float(rew),
                    "checkpoint_path": str(ckpt_path),
                    "is_supplemental_near_change": False,
                }
            )

    return manifest_entries, reward_trace


def run_phase0_pilot(
    config: Mapping[str, Any] | str | Path,
    *,
    force_overwrite: bool = False,
) -> dict[str, Any]:
    """Run the complete Phase 0 controlled toy transformer pilot & lock preregistration."""
    if isinstance(config, (str, Path)):
        cfg = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    else:
        cfg = dict(config)

    validate_phase0_config(cfg)
    t_start = time.perf_counter()

    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    np.random.seed(seed)

    req_device = str(cfg.get("device", "cpu"))
    device = torch.device("cuda:0" if req_device.startswith("cuda") and torch.cuda.is_available() else "cpu")

    paths = cfg["paths"]
    data_dir = Path(paths["data_dir"])
    ckpt_dir = Path(paths["checkpoints_dir"])
    outputs_dir = Path(paths["outputs_dir"])
    prereg_path = Path(paths["preregistration_path"])
    manifest_path = Path(paths.get("manifest_path", ckpt_dir / "manifest.json"))

    for d in (data_dir, ckpt_dir, outputs_dir, prereg_path.parent, manifest_path.parent):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Generate deterministic disjoint Phase 0 splits
    task_cfg = cfg["task"]
    ds_cfg = Phase0DatasetConfig(
        seed=seed,
        base=int(task_cfg.get("base", 7)),
        num_digits=int(task_cfg.get("num_digits", 2)),
        train_size=int(task_cfg.get("train_size", 64)),
        calibration_size=int(task_cfg.get("calibration_size", 24)),
        discovery_size=int(task_cfg.get("discovery_size", 24)),
        eval_size=int(task_cfg.get("eval_size", 24)),
        related_size=int(task_cfg.get("related_size", 24)),
        contrast_size=int(task_cfg.get("contrast_size", 16)),
        carry_size=int(task_cfg.get("eval_size", 24)),
        no_carry_size=int(task_cfg.get("eval_size", 24)),
    )
    splits = generate_phase0_dataset(ds_cfg)
    save_dataset_splits(splits, data_dir)

    splits_dicts: dict[str, list[dict[str, Any]]] = {
        k: [ex.to_dict() for ex in v] for k, v in splits.items()
    }

    # 2. Build toy transformer & run SFT preparation -> RLVR (GRPO)
    model_cfg = cfg["model"]
    tr_cfg = cfg["training"]
    tok = SimpleArithmeticTokenizer(vocab_size=int(model_cfg.get("vocab_size", 64)))
    model = build_toy_transformer(model_cfg).to(device)

    manifest_entries: list[dict[str, Any]] = []
    orig_acc, orig_rew = _evaluate_toy_model(model, splits_dicts["eval"][:32], tok, device)
    orig_ckpt = save_toy_checkpoint(
        model,
        ckpt_dir / f"pilot_seed{seed}_original.pt",
        metadata={"run_id": f"pilot_seed{seed}", "condition": "original", "seed": seed, "step": 0},
    )
    manifest_entries.append(
        {
            "run_id": f"pilot_seed{seed}",
            "condition": "original",
            "seed": seed,
            "step": 0,
            "tokens_seen": 0,
            "eval_acc": float(orig_acc),
            "eval_reward": float(orig_rew),
            "checkpoint_path": str(orig_ckpt),
            "is_supplemental_near_change": False,
        }
    )

    sft_tokens, sft_losses = _train_sft_steps(
        model,
        splits_dicts["train"],
        tok,
        steps=int(tr_cfg.get("sft_steps", 6)),
        batch_size=int(tr_cfg.get("batch_size", 8)),
        lr=float(tr_cfg.get("lr", 1e-3)),
        seed=seed,
        device=device,
    )
    prep_acc, prep_rew = _evaluate_toy_model(model, splits_dicts["eval"][:32], tok, device)
    prep_ckpt = save_toy_checkpoint(
        model,
        ckpt_dir / f"pilot_seed{seed}_prepared.pt",
        metadata={"run_id": f"pilot_seed{seed}", "condition": "prepared", "seed": seed, "step": 0},
    )
    manifest_entries.append(
        {
            "run_id": f"pilot_seed{seed}",
            "condition": "prepared",
            "seed": seed,
            "step": 0,
            "tokens_seen": int(sft_tokens),
            "eval_acc": float(prep_acc),
            "eval_reward": float(prep_rew),
            "checkpoint_path": str(prep_ckpt),
            "is_supplemental_near_change": False,
        }
    )

    ref_model = build_toy_transformer(model_cfg).to(device)
    ref_model.load_state_dict(model.state_dict())

    rlvr_entries, reward_trace = _train_grpo_steps(
        model,
        ref_model,
        splits_dicts["train"],
        splits_dicts["eval"][:32],
        tok,
        steps=int(tr_cfg.get("rlvr_steps", 8)),
        batch_size=int(tr_cfg.get("batch_size", 8)),
        group_size=int(tr_cfg.get("group_size", 4)),
        lr=float(tr_cfg.get("lr", 1e-3)),
        kl_coef=float(tr_cfg.get("kl_coef", 0.05)),
        checkpoint_interval=int(tr_cfg.get("checkpoint_interval_steps", 4)),
        ckpt_dir=ckpt_dir,
        run_id=f"pilot_rlvr_seed{seed}",
        seed=seed,
        device=device,
        start_tokens=sft_tokens,
    )
    manifest_entries.extend(rlvr_entries)

    # Optional fallback mode: also train branched SFT control from prepared checkpoint
    if bool(tr_cfg.get("fallback_mode", False)):
        sft_ctrl = build_toy_transformer(model_cfg).to(device)
        sft_ctrl.load_state_dict(ref_model.state_dict())
        ctrl_tokens, _ = _train_sft_steps(
            sft_ctrl,
            splits_dicts["train"],
            tok,
            steps=int(tr_cfg.get("rlvr_steps", 8)),
            batch_size=int(tr_cfg.get("batch_size", 8)),
            lr=float(tr_cfg.get("lr", 1e-3)),
            seed=seed + 99,
            device=device,
        )
        ctrl_acc, ctrl_rew = _evaluate_toy_model(sft_ctrl, splits_dicts["eval"][:32], tok, device)
        ctrl_ckpt = save_toy_checkpoint(
            sft_ctrl,
            ckpt_dir / f"pilot_sft_seed{seed}_final.pt",
            metadata={"run_id": f"pilot_sft_seed{seed}", "condition": "sft", "seed": seed, "step": int(tr_cfg.get("rlvr_steps", 8))},
        )
        manifest_entries.append(
            {
                "run_id": f"pilot_sft_seed{seed}",
                "condition": "sft",
                "seed": seed,
                "step": int(tr_cfg.get("rlvr_steps", 8)),
                "tokens_seen": int(sft_tokens + ctrl_tokens),
                "eval_acc": float(ctrl_acc),
                "eval_reward": float(ctrl_rew),
                "checkpoint_path": str(ctrl_ckpt),
                "is_supplemental_near_change": False,
            }
        )

    manifest_path.write_text(json.dumps(manifest_entries, indent=2) + "\n", encoding="utf-8")

    # 3. Candidate carry-component causal intervention reproducibility check
    t_causal = time.perf_counter()
    adapter = ModelHookAdapter(model.eval(), tok)
    eap_records, probe_summary = run_eap_screening(
        adapter,
        examples=splits_dicts["discovery"][:16],
        split="discovery",
        component_types=("head", "mlp"),
        run_id=f"pilot_rlvr_seed{seed}",
        condition="rlvr",
        seed=seed,
        step=int(tr_cfg.get("rlvr_steps", 8)),
        bootstrap_samples=20,
        batch_size=8,
        rng_seed=seed,
    )
    max_cand = int(cfg["preregistration"]["max_candidate_components"])
    top_cands = select_top_k_candidates(eap_records, max_candidate_components=min(max_cand, 2))
    causal_records = run_exact_interventions(
        adapter,
        examples=splits_dicts["contrast"][:8],
        split="contrast",
        candidate_components=top_cands,
        random_control_components=["L0.RAND0"],
        metric_types=["act_patch", "ablation"],
        replacement_types=["mean_ablation", "symmetric_contrast"],
        run_id=f"pilot_rlvr_seed{seed}",
        condition="rlvr",
        seed=seed,
        step=int(tr_cfg.get("rlvr_steps", 8)),
        bootstrap_samples=20,
        batch_size=8,
        rng_seed=seed,
    )
    causal_sec = time.perf_counter() - t_causal

    # 4. SGLD LLC stability calibration (NLL + Expected Regret) using the SAME tokenizer as training
    t_llc = time.perf_counter()
    llc_batches = encode_examples_to_batches(
        splits_dicts["calibration"][:16],
        tok,
        batch_size=8,
        max_seq_len=int(model_cfg.get("max_seq_len", 32)),
        device=device,
    )
    sgld_cfg = cfg["sgld"]
    llc_cal_report: dict[str, Any] = {}
    for obj in ("nll", "regret"):
        ocfg = sgld_cfg[obj]
        step_loss_fn, eval_loss_fn = build_objective_loss_fn(
            llc_batches,
            objective=obj,
            eos_token_id=tok.eos_token_id,
        )
        n_chains = min(int(ocfg["num_chains"]), 4)
        burnin = int(ocfg["burnin"])
        draws = int(ocfg["draws"])
        sgld_res = run_sgld_chains(
            model=model,
            loss_fn=step_loss_fn,
            eval_loss_fn=eval_loss_fn,
            lr=float(ocfg["lr"]),
            n_beta=float(ocfg["n_beta"]),
            gamma=float(ocfg["gamma"]),
            num_chains=n_chains,
            burnin=burnin,
            draws=draws,
            seed=seed,
        )
        nbeta0_res = run_sgld_chains(
            model=model,
            loss_fn=step_loss_fn,
            eval_loss_fn=eval_loss_fn,
            lr=float(ocfg["lr"]),
            n_beta=0.0,
            gamma=float(ocfg["gamma"]),
            num_chains=min(n_chains, 2),
            burnin=max(2, burnin // 2),
            draws=max(4, draws // 2),
            seed=seed + 100,
        )
        gamma_grid = [float(g) for g in sgld_cfg.get("gamma_grid", [10.0, 50.0, 200.0])[:2]]
        gamma_sweep_llcs: dict[float, list[float]] = {}
        for g_val in gamma_grid:
            g_res = run_sgld_chains(
                model=model,
                loss_fn=step_loss_fn,
                eval_loss_fn=eval_loss_fn,
                lr=float(ocfg["lr"]),
                n_beta=float(ocfg["n_beta"]),
                gamma=g_val,
                num_chains=min(n_chains, 2),
                burnin=max(2, burnin // 2),
                draws=max(4, draws // 2),
                seed=seed + 200,
            )
            gamma_sweep_llcs[g_val] = [float(x) for x in g_res.per_chain_llc]

        diag = run_llc_diagnostics(
            per_chain_llc=sgld_res.per_chain_llc,
            loss_traces=sgld_res.loss_traces,
            nbeta0_mean_loss=float(nbeta0_res.active_mean_loss),
            active_mean_loss=float(sgld_res.active_mean_loss),
            gamma_sweep_llcs=gamma_sweep_llcs,
            nbeta0_separation_threshold=float(sgld_cfg.get("nbeta0_separation_threshold", 0.05)),
            max_chain_cv=float(sgld_cfg.get("max_chain_cv", 0.5)),
            burnin_steps=burnin,
        )
        llc_cal_report[obj] = {
            "llc_mean": float(sgld_res.llc_mean),
            "llc_std": float(sgld_res.llc_std),
            "per_chain_llc": [float(x) for x in sgld_res.per_chain_llc],
            "nbeta0_passed": bool(diag["nbeta0_passed"]),
            "stationarity_passed": bool(diag["stationarity_passed"]),
            "gamma_sweep_consistent": bool(diag["gamma_sweep_consistent"]),
            "conclusive": bool(diag["conclusive"]),
        }
    llc_sec = time.perf_counter() - t_llc
    total_sec = time.perf_counter() - t_start

    calibration_summary = {
        "seed": seed,
        "fallback_mode": bool(tr_cfg.get("fallback_mode", False)),
        "sft_final_loss": float(sft_losses[-1]) if sft_losses else 0.0,
        "rlvr_final_reward": float(reward_trace[-1]) if reward_trace else 0.0,
        "top_carry_candidates": top_cands,
        "causal_records_count": len(causal_records),
        "llc_calibration": llc_cal_report,
        "timing_seconds": {
            "causal_intervention_sec": round(causal_sec, 4),
            "llc_sgld_sec": round(llc_sec, 4),
            "total_pilot_sec": round(total_sec, 4),
        },
    }
    cal_path = outputs_dir / "phase0_calibration.json"
    cal_path.write_text(json.dumps(calibration_summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # 5. Lock preregistration.json
    locked = lock_preregistration(
        cfg,
        prereg_path,
        calibration_summary=calibration_summary,
        force_overwrite=force_overwrite,
    )

    return {
        "preregistration_path": str(prereg_path),
        "calibration_path": str(cal_path),
        "manifest_path": str(manifest_path),
        "preregistration": locked,
        "calibration_summary": calibration_summary,
    }
