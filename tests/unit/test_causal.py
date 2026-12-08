"""Unit tests for Milestone M4: Causal Circuit Analysis Suite."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
import yaml

from aaai_rlvr_llc.causal import (
    ModelHookAdapter,
    SimpleArithmeticTokenizer,
    ToyTransformerBackbone,
    assert_disjoint_discovery_eval,
    bootstrap_ci,
    compute_eap_batch_scores,
    detect_causal_change_points,
    evaluate_reliability_controls,
    load_model_for_causal,
    run_causal_pipeline,
    validate_causal_results,
)


class _MHABlock(nn.Module):
    """Transformer block using PyTorch's ``nn.MultiheadAttention``."""

    def __init__(self, d_model: int, n_heads: int, d_mlp: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_model, num_heads=n_heads, bias=False, batch_first=True
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_mlp),
            nn.GELU(),
            nn.Linear(d_mlp, d_model),
        )

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        h = self.ln1(x)
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device), diagonal=1
        )
        kp_mask = ~attention_mask.bool() if attention_mask is not None else None
        attn_out, _ = self.self_attn(
            h,
            h,
            h,
            key_padding_mask=kp_mask,
            attn_mask=causal_mask,
            need_weights=False,
        )
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x


class _MHAToyModel(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int = 64,
        d_model: int = 16,
        n_layers: int = 2,
        n_heads: int = 2,
        d_mlp: int = 32,
        max_seq_len: int = 32,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [_MHABlock(d_model, n_heads, d_mlp) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        if attention_mask is not None:
            pos_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(
                min=0, max=self.max_seq_len - 1
            )
        else:
            pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
        x = self.tok_emb(input_ids) + self.pos_emb(pos_ids)
        for blk in self.blocks:
            x = blk(x, attention_mask=attention_mask)
        return self.lm_head(self.ln_f(x))


def _make_contrast_examples() -> list[dict[str, Any]]:
    return [
        {
            "id": "ex_carry_1",
            "split": "discovery",
            "prompt": "In base 7, compute 14 + 25. Output only 'Answer: <digits>'.",
            "canonical_answer": "Answer: 42",
            "corrupted_prompt": "In base 7, compute 14 + 21. Output only 'Answer: <digits>'.",
            "corrupted_answer": "Answer: 35",
            "contrast_pair_id": "pair_1",
            "base": 7,
            "has_carry": True,
            "num_digits": 2,
            "metadata": {"contrast": {"carry_toggled": True}},
        },
        {
            "id": "ex_digit_1",
            "split": "discovery",
            "prompt": "In base 7, compute 11 + 22. Output only 'Answer: <digits>'.",
            "canonical_answer": "Answer: 33",
            "corrupted_prompt": "In base 7, compute 12 + 22. Output only 'Answer: <digits>'.",
            "corrupted_answer": "Answer: 34",
            "contrast_pair_id": "pair_2",
            "base": 7,
            "has_carry": False,
            "num_digits": 2,
            "metadata": {"contrast": {"carry_toggled": False}},
        },
    ]


def _assert_eap_matches_finite_diff(model: nn.Module) -> None:
    torch.manual_seed(123)
    model_f64 = copy.deepcopy(model).double().eval()
    tok = SimpleArithmeticTokenizer(vocab_size=64)
    adapter = ModelHookAdapter(model_f64, tok)
    examples = _make_contrast_examples()
    batch = adapter.prepare_batch(examples)

    with torch.no_grad():
        clean_acts = adapter.capture_prompt_activations(
            batch.clean_prompt_ids, batch.clean_prompt_mask
        )
        corrupt_acts = adapter.capture_prompt_activations(
            batch.corrupt_prompt_ids, batch.corrupt_prompt_mask
        )

    eap_scores, carry_flags = compute_eap_batch_scores(adapter, examples)
    assert carry_flags == [True, False]

    eta = 1e-4
    with torch.no_grad():
        for cid in adapter.all_component_ids:
            diff = (clean_acts[cid] - corrupt_acts[cid]) * batch.clean_prompt_mask.unsqueeze(-1)
            if batch.corrupt_prompt_mask is not None:
                diff = diff * batch.corrupt_prompt_mask.unsqueeze(-1)
            m_minus = adapter.compute_metric(batch, alpha_perturbations={cid: (-eta, diff)})
            m_plus = adapter.compute_metric(batch, alpha_perturbations={cid: (eta, diff)})
            fd = ((m_minus - m_plus) / (2.0 * eta)).cpu().numpy()
            assert np.all(np.isfinite(eap_scores[cid]))
            assert np.allclose(eap_scores[cid], fd, atol=1e-3, rtol=1e-2), (
                f"EAP vs FD mismatch for {cid}: eap={eap_scores[cid]} vs fd={fd}"
            )


def test_eap_matches_finite_differences_standard_and_gqa() -> None:
    torch.manual_seed(7)
    standard = ToyTransformerBackbone(
        vocab_size=64, d_model=16, n_layers=2, n_heads=2, d_head=8, d_mlp=32, max_seq_len=32
    )
    _assert_eap_matches_finite_diff(standard)

    gqa = ToyTransformerBackbone(
        vocab_size=64,
        d_model=24,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        d_head=6,
        d_mlp=32,
        max_seq_len=32,
    )
    _assert_eap_matches_finite_diff(gqa)


def test_eap_matches_finite_differences_and_output_equivalence_for_nn_mha() -> None:
    torch.manual_seed(11)
    model = _MHAToyModel(
        vocab_size=64, d_model=16, n_layers=2, n_heads=2, d_mlp=32, max_seq_len=32
    )
    model.eval()
    tok = SimpleArithmeticTokenizer(vocab_size=64)
    adapter = ModelHookAdapter(model, tok)

    ids = torch.randint(0, 64, (2, 10))
    mask = torch.ones((2, 10), dtype=torch.long)
    mask[0, :2] = 0
    with torch.no_grad():
        raw_logits = model(ids, attention_mask=mask)
        with adapter.hook_context():
            hooked_logits = adapter.forward_logits(ids, attention_mask=mask)
    assert torch.allclose(raw_logits, hooked_logits, atol=1e-5)

    _assert_eap_matches_finite_diff(model)


def _build_planted_circuit_model() -> tuple[ToyTransformerBackbone, SimpleArithmeticTokenizer]:
    """Construct a 2-layer transformer with planted L0.H0 -> L1.MLP -> logits circuit and dead L0.H1."""
    tok = SimpleArithmeticTokenizer(vocab_size=64)
    model = ToyTransformerBackbone(
        vocab_size=64, d_model=16, n_layers=2, n_heads=2, d_head=8, d_mlp=32, max_seq_len=32
    )
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()

        for blk in model.blocks:
            blk.ln1.weight.fill_(1.0)
            blk.ln2.weight.fill_(1.0)
        model.ln_f.weight.fill_(1.0)

        d1 = tok.encode("1")[0]
        d2 = tok.encode("2")[0]
        d3 = tok.encode("3")[0]
        d4 = tok.encode("4")[0]
        d5 = tok.encode("5")[0]
        d_dot = tok.encode(".")[0]

        # Clean operands ('2', '3') carry +3 on dim 0; corrupt operand ('1') carries -3 on dim 0
        model.tok_emb.weight[d2, 0] = 3.0
        model.tok_emb.weight[d3, 0] = 3.0
        model.tok_emb.weight[d1, 0] = -3.0
        model.tok_emb.weight[d_dot, 3] = 4.0

        # L0.H0 attends from '.' to operand digits ('2'/'3') and writes to dim 1 (orthogonal to lm_head)
        l0_attn = model.blocks[0].self_attn
        l0_attn.q_proj.weight[0, 3] = 4.0
        l0_attn.k_proj.weight[0, 0] = 2.0
        l0_attn.v_proj.weight[0, 0] = 3.0
        l0_attn.o_proj.weight[1, 0] = 3.0
        # L0.H1 remains identically zero (dead control head)

        # L1.MLP reads dim 1 (from L0.H0) and writes to dim 2 (read by lm_head)
        l1_mlp = model.blocks[1].mlp
        l1_mlp.fc1.weight[0, 1] = 2.0
        l1_mlp.fc1.weight[1, 1] = -2.0
        l1_mlp.fc2.weight[2, 0] = 3.0
        l1_mlp.fc2.weight[2, 1] = -3.0

        # lm_head rewards clean answers ('4', '5') and penalizes corrupt answer ('1') along dim 2
        model.lm_head.weight[d4, 2] = 2.0
        model.lm_head.weight[d5, 2] = 2.0
        model.lm_head.weight[d1, 2] = -2.0

    return model.eval(), tok


def test_planted_circuit_recovery_across_act_path_and_ablation() -> None:
    model, tok = _build_planted_circuit_model()
    adapter = ModelHookAdapter(model, tok)
    examples = [
        {
            "id": "p1",
            "split": "contrast",
            "prompt": "In base 7, compute 2 + 2. Output only 'Answer: <digits>'.",
            "canonical_answer": "Answer: 4",
            "corrupted_prompt": "In base 7, compute 1 + 0. Output only 'Answer: <digits>'.",
            "corrupted_answer": "Answer: 1",
            "contrast_pair_id": "cp1",
            "base": 7,
            "has_carry": False,
            "num_digits": 1,
        },
        {
            "id": "p2",
            "split": "contrast",
            "prompt": "In base 7, compute 2 + 3. Output only 'Answer: <digits>'.",
            "canonical_answer": "Answer: 5",
            "corrupted_prompt": "In base 7, compute 1 + 0. Output only 'Answer: <digits>'.",
            "corrupted_answer": "Answer: 1",
            "contrast_pair_id": "cp2",
            "base": 7,
            "has_carry": False,
            "num_digits": 1,
        },
    ]

    from aaai_rlvr_llc.causal.patching import run_exact_interventions

    records = run_exact_interventions(
        adapter,
        examples=examples,
        split="contrast",
        candidate_components=["L0.H0", "L1.MLP"],
        random_control_components=["L0.H1"],
        metric_types=["act_patch", "path_patch", "ablation"],
        replacement_types=["mean_ablation", "symmetric_contrast"],
        run_id="planted_run",
        condition="rlvr",
        seed=42,
        step=8,
        bootstrap_samples=20,
        rng_seed=42,
    )
    validate_causal_results(
        records,
        require_exact_patching=True,
        require_random_control=True,
        require_multiple_replacements=True,
    )

    h0_sym = [
        r
        for r in records
        if r["component_id"] == "L0.H0" and r["replacement_type"] == "symmetric_contrast"
    ]
    h1_ctrl = [r for r in records if r["component_id"] == "L0.H1"]
    assert {r["metric_type"] for r in h0_sym} == {"act_patch", "path_patch", "ablation"}
    for row in h0_sym:
        assert row["effect_mean"] > 0.1, f"Expected strong positive effect for L0.H0, got {row}"
    for row in h1_ctrl:
        assert abs(row["effect_mean"]) < 1e-5, f"Dead control L0.H1 should be ~0, got {row}"

    ctrl_report = evaluate_reliability_controls(records, disjoint_discovery_eval=True)
    assert ctrl_report["reliability_passed"] is True
    assert ctrl_report["candidate_vs_random_delta"] > 0.1


def test_bootstrap_ci_constant_single_and_invalid_inputs() -> None:
    mean_c, low_c, high_c = bootstrap_ci([0.1, 0.1, 0.1, 0.1], num_bootstrap=50, seed=42)
    assert low_c == mean_c == high_c
    assert math.isclose(mean_c, 0.1, rel_tol=1e-12)

    mean_1, low_1, high_1 = bootstrap_ci([0.42], num_bootstrap=50, seed=42)
    assert (mean_1, low_1, high_1) == (0.42, 0.42, 0.42)

    a = bootstrap_ci([0.1, 0.3, 0.5, 0.7], num_bootstrap=100, seed=99)
    b = bootstrap_ci([0.1, 0.3, 0.5, 0.7], num_bootstrap=100, seed=99)
    assert a == b
    assert a[1] <= a[0] <= a[2]

    with pytest.raises(ValueError):
        bootstrap_ci([])
    with pytest.raises(ValueError):
        bootstrap_ci([0.1, float("nan")])


def test_controls_and_validators() -> None:
    assert_disjoint_discovery_eval(
        discovery_ids={"d1", "d2"},
        eval_ids={"e1", "e2"},
        discovery_prompts={"prompt A"},
        eval_prompts={"prompt B"},
    )
    with pytest.raises(ValueError):
        assert_disjoint_discovery_eval(discovery_ids={"d1", "x"}, eval_ids={"x", "e1"})
    with pytest.raises(ValueError):
        assert_disjoint_discovery_eval(
            discovery_ids={"d1"},
            eval_ids={"e1"},
            discovery_prompts={"same prompt"},
            eval_prompts={"same prompt"},
        )

    valid_cand = {
        "run_id": "rlvr_s42",
        "condition": "rlvr",
        "seed": 42,
        "step": 8,
        "split": "eval",
        "component_id": "L0.H0",
        "component_type": "head",
        "metric_type": "act_patch",
        "replacement_type": "mean_ablation",
        "effect_mean": 0.10,
        "effect_ci_low": 0.05,
        "effect_ci_high": 0.15,
        "is_random_control": False,
        "change_detected": False,
    }
    neg_high_ctrl = {
        **valid_cand,
        "component_id": "L0.RAND0",
        "replacement_type": "symmetric_contrast",
        "effect_mean": -0.25,
        "effect_ci_low": -0.30,
        "effect_ci_high": -0.20,
        "is_random_control": True,
    }
    # Large negative random control noise fails abs-magnitude reliability check
    report = evaluate_reliability_controls([valid_cand, neg_high_ctrl])
    assert report["reliability_passed"] is False

    # Validation negative cases
    with pytest.raises(ValueError):
        validate_causal_results([])
    with pytest.raises(ValueError):
        validate_causal_results([{**valid_cand, "effect_mean": float("inf")}])
    with pytest.raises(ValueError):
        validate_causal_results([{**valid_cand, "effect_ci_low": 0.12}])
    with pytest.raises(ValueError):
        validate_causal_results([{**valid_cand, "component_id": ""}])
    with pytest.raises(ValueError):
        validate_causal_results([{**valid_cand, "component_type": "embed"}])
    with pytest.raises(ValueError):
        validate_causal_results([{**valid_cand, "metric_type": "eap"}], require_exact_patching=True)
    with pytest.raises(ValueError):
        validate_causal_results([valid_cand], require_random_control=True)
    with pytest.raises(ValueError):
        validate_causal_results([valid_cand, {**neg_high_ctrl, "replacement_type": "mean_ablation"}], require_multiple_replacements=True)


def _make_traj(values: list[float], *, comp: str = "L0.H0", is_ctrl: bool = False) -> list[dict[str, Any]]:
    return [
        {
            "run_id": "rlvr_s42",
            "condition": "rlvr",
            "seed": 42,
            "step": (idx + 1) * 4,
            "split": "eval",
            "component_id": comp,
            "component_type": "head",
            "metric_type": "act_patch",
            "replacement_type": "mean_ablation",
            "effect_mean": val,
            "effect_ci_low": val - 0.01,
            "effect_ci_high": val + 0.01,
            "is_random_control": is_ctrl,
            "change_detected": True,
        }
        for idx, val in enumerate(values)
    ]


def test_changepoint_detection_methods_and_edge_cases() -> None:
    rule_default = {
        "method": "zscore_delta",
        "statistic": "effect_mean",
        "threshold": 1.5,
        "min_delta": 0.05,
        "persistence_steps": 1,
    }

    # Works cleanly for T in {2, 3, 4, 5}
    for length in (2, 3, 4, 5):
        vals = [0.10] + [0.45] * (length - 1)
        recs = _make_traj(vals)
        orig = copy.deepcopy(recs)
        out = detect_causal_change_points(recs, rule_default)
        assert recs == orig  # never mutate input
        assert [r["change_detected"] for r in out] == [False, True] + [False] * (length - 2)

    # Persistence >= 2 suppresses transient 1-step spike
    transient = _make_traj([0.10, 0.45, 0.10, 0.10])
    out_trans = detect_causal_change_points(
        transient, {**rule_default, "persistence_steps": 2}
    )
    assert not any(r["change_detected"] for r in out_trans)

    # Flat random control never triggers even under permissive rule
    flat = _make_traj([0.02, 0.02, 0.02, 0.02], comp="L0.RAND", is_ctrl=True)
    perm_rule = {**rule_default, "threshold": 0.0, "min_delta": 0.0, "persistence_steps": 1}
    assert not any(r["change_detected"] for r in detect_causal_change_points(flat, perm_rule))

    # Strict rule suppresses step jump
    strict_rule = {**rule_default, "threshold": 1e9, "min_delta": 1e9, "persistence_steps": 9999}
    step_recs = _make_traj([0.10, 0.45, 0.45, 0.45, 0.45])
    assert not any(r["change_detected"] for r in detect_causal_change_points(step_recs, strict_rule))

    # threshold_delta, pelt, binseg
    for method_cfg in (
        {"method": "threshold_delta", "statistic": "effect_mean", "threshold": 0.2, "min_delta": 0.05, "persistence_steps": 1},
        {"method": "pelt", "statistic": "effect_mean", "threshold": 0.01, "min_delta": 0.05, "persistence_steps": 1},
        {"method": "binseg", "statistic": "effect_mean", "threshold": 0.01, "min_delta": 0.05, "persistence_steps": 1, "n_bkps": 1},
    ):
        out_m = detect_causal_change_points(step_recs, method_cfg)
        assert out_m[1]["change_detected"] is True
        assert out_m[0]["change_detected"] is False

    with pytest.raises(ValueError):
        detect_causal_change_points(step_recs, {**rule_default, "method": "unknown_algo"})


def _stage_synthetic_workspace(tmp_path: Path) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "checkpoints"
    outputs_dir = tmp_path / "outputs"
    data_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    def _ex(eid: str, split: str, a: int, b: int, carry: bool, ca: int, cb: int, cp_id: str | None = None) -> dict[str, Any]:
        rec: dict[str, Any] = {
            "id": eid,
            "split": split,
            "task_family": "unfamiliar_base_add",
            "prompt": f"In base 7, compute {a} + {b}. Output only 'Answer: <digits>'.",
            "canonical_answer": f"Answer: {a + b}",
            "base": 7,
            "has_carry": carry,
            "num_digits": 2,
            "operand_a": a,
            "operand_b": b,
        }
        if cp_id is not None:
            rec["contrast_pair_id"] = cp_id
            rec["corrupted_prompt"] = f"In base 7, compute {ca} + {cb}. Output only 'Answer: <digits>'."
            rec["corrupted_answer"] = f"Answer: {ca + cb}"
            rec["metadata"] = {"contrast": {"carry_toggled": carry}}
        return rec

    splits = {
        "discovery": [
            _ex("disc_1", "discovery", 14, 25, True, 14, 21, "dcp1"),
            _ex("disc_2", "discovery", 11, 22, False, 12, 22, "dcp2"),
        ],
        "eval": [
            _ex("eval_1", "eval", 21, 12, False, 20, 12, "ecp1"),
            _ex("eval_2", "eval", 23, 12, True, 23, 11, "ecp2"),
        ],
        "contrast": [
            _ex("con_1", "contrast", 15, 11, True, 15, 10, "ccp1"),
            _ex("con_2", "contrast", 12, 21, False, 12, 23, "ccp2"),
        ],
        "related": [
            _ex("rel_1", "related", 31, 11, False, 30, 11, "rcp1"),
            _ex("rel_2", "related", 32, 13, True, 32, 10, "rcp2"),
        ],
    }
    for sname, rows in splits.items():
        (data_dir / f"{sname}.jsonl").write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )

    prereg = {
        "locked_at_utc": "2026-12-03T00:00:00Z",
        "change_point_rule": {
            "llc": {
                "method": "zscore_delta",
                "statistic": "llc_mean",
                "threshold": 1.5,
                "min_delta": 0.1,
                "persistence_steps": 1,
            },
            "causal": {
                "method": "zscore_delta",
                "statistic": "effect_mean",
                "threshold": 0.0,
                "min_delta": 0.0,
                "persistence_steps": 1,
            },
        },
        "matching_window_checkpoints": 1,
        "sgld_calibration": {
            "nll": {"lr": 1e-4, "n_beta": 30.0, "gamma": 50.0, "num_chains": 4, "burnin": 5, "draws": 10},
            "regret": {"lr": 1e-4, "n_beta": 50.0, "gamma": 50.0, "num_chains": 4, "burnin": 5, "draws": 10},
            "nbeta0_separation_threshold": 0.05,
            "max_chain_cv": 0.5,
        },
        "budgets": {
            "num_runs_per_condition": 3,
            "checkpoint_interval_steps": 4,
            "max_candidate_components": 3,
        },
    }
    prereg_path = tmp_path / "preregistration.json"
    prereg_path.write_text(json.dumps(prereg, indent=2), encoding="utf-8")

    model_cfg = {
        "vocab_size": 64,
        "d_model": 16,
        "n_layers": 2,
        "n_heads": 2,
        "d_head": 8,
        "d_mlp": 32,
        "max_seq_len": 32,
    }
    manifest_entries: list[dict[str, Any]] = []

    def _save_ckpt(name: str, scale: float) -> str:
        torch.manual_seed(42)
        m = ToyTransformerBackbone(**model_cfg)
        with torch.no_grad():
            for p in m.parameters():
                p.mul_(scale)
        p = ckpt_dir / f"{name}.pt"
        torch.save({"model_state_dict": m.state_dict(), "model_config": model_cfg}, p)
        return str(p)

    manifest_entries.append(
        {
            "run_id": "prep_0",
            "condition": "prepared",
            "seed": 42,
            "step": 0,
            "tokens_seen": 0,
            "eval_acc": 0.2,
            "eval_reward": 0.2,
            "checkpoint_path": _save_ckpt("prepared", 0.5),
            "is_supplemental_near_change": False,
        }
    )
    for cond, base_scale in (("rlvr", 1.0), ("sft", 0.8)):
        run_id = f"{cond}_s42"
        for step, mult in ((0, 0.5), (4, 1.0), (8, 2.2)):
            manifest_entries.append(
                {
                    "run_id": run_id,
                    "condition": cond,
                    "seed": 42,
                    "step": step,
                    "tokens_seen": step * 16,
                    "eval_acc": 0.3 + 0.1 * mult,
                    "eval_reward": 0.3 + 0.1 * mult,
                    "checkpoint_path": _save_ckpt(f"{run_id}_step{step}", base_scale * mult),
                    "is_supplemental_near_change": step == 4,
                }
            )

    manifest_path = ckpt_dir / "manifest.json"
    manifest_path.write_text(json.dumps({"entries": manifest_entries}, indent=2), encoding="utf-8")

    cfg = {
        "seed": 42,
        "seeds": [42, 43, 44],
        "device": "cpu",
        "dtype": "float32",
        "model": model_cfg,
        "paths": {
            "data_dir": str(data_dir),
            "checkpoints_dir": str(ckpt_dir),
            "manifest_path": str(manifest_path),
            "outputs_dir": str(outputs_dir),
            "preregistration_path": str(prereg_path),
        },
        "screening": {
            "method": "eap",
            "split": "discovery",
            "component_types": ["head", "mlp"],
            "max_candidate_components": 4,
            "batch_size": 2,
        },
        "interventions": {
            "eval_split": "eval",
            "contrast_split": "contrast",
            "related_split": "related",
            "metric_types": ["act_patch", "path_patch", "ablation"],
            "replacement_types": ["mean_ablation", "symmetric_contrast"],
            "num_random_controls": 2,
            "bootstrap_samples": 10,
            "batch_size": 2,
        },
    }
    cfg_path = tmp_path / "causal_patching.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path, tmp_path


def test_run_causal_cli_end_to_end_and_determinism(tmp_path: Path) -> None:
    cfg_path, ws = _stage_synthetic_workspace(tmp_path)
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "run_causal.py"
    env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}

    proc1 = subprocess.run(
        [sys.executable, str(script_path), "--config", str(cfg_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc1.returncode == 0, f"STDERR:\n{proc1.stderr}"

    outputs_dir = ws / "outputs"
    jsonl_path = outputs_dir / "causal_results.jsonl"
    parquet_path = outputs_dir / "causal_results.parquet"
    summary_path = outputs_dir / "causal_control_summary.json"
    assert jsonl_path.is_file()
    assert parquet_path.is_file()
    assert summary_path.is_file()

    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    df_pq = pd.read_parquet(parquet_path)
    assert len(df_pq) == len(rows)

    validate_causal_results(
        rows,
        require_exact_patching=True,
        require_random_control=True,
        require_multiple_replacements=True,
    )
    eap_rows = [r for r in rows if r["metric_type"] == "eap"]
    exact_rows = [r for r in rows if r["metric_type"] != "eap"]
    assert {r["component_type"] for r in eap_rows} == {"head", "mlp"}
    assert {r["split"] for r in eap_rows} == {"discovery"}
    assert "discovery" not in {r["split"] for r in exact_rows}
    assert {"eval", "contrast", "related"}.issubset({r["split"] for r in exact_rows})
    assert {"act_patch", "path_patch", "ablation"}.issubset({r["metric_type"] for r in exact_rows})
    assert {"prepared", "rlvr", "sft"}.issubset({r["condition"] for r in rows})

    exact_candidates = {r["component_id"] for r in exact_rows if not r["is_random_control"]}
    assert 1 <= len(exact_candidates) <= 3  # honored prereg max_candidate_components=3 < cfg 4
    assert any(r["change_detected"] for r in rows)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert set(summary["screened_operations"]) >= {"digit", "carry"}
    assert summary["disjoint_discovery_eval"] is True

    # Determinism check
    out_dir_2 = ws / "outputs_repro"
    proc2 = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--config",
            str(cfg_path),
            "--outputs-dir",
            str(out_dir_2),
            "--seed",
            "42",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc2.returncode == 0, f"STDERR:\n{proc2.stderr}"
    assert (out_dir_2 / "causal_results.jsonl").read_text(encoding="utf-8") == jsonl_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "case_name",
    [
        "missing_preregistration",
        "zero_max_candidates",
        "missing_discovery",
        "overlapping_discovery_eval",
        "broken_contrast",
        "zero_random_controls",
        "single_replacement",
    ],
)
def test_run_causal_cli_rejects_invalid_inputs(tmp_path: Path, case_name: str) -> None:
    cfg_path, ws = _stage_synthetic_workspace(tmp_path)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    if case_name == "missing_preregistration":
        (ws / "preregistration.json").unlink()
    elif case_name == "zero_max_candidates":
        cfg["screening"]["max_candidate_components"] = 0
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    elif case_name == "missing_discovery":
        (ws / "data" / "discovery.jsonl").unlink()
    elif case_name == "overlapping_discovery_eval":
        disc_first = (ws / "data" / "discovery.jsonl").read_text(encoding="utf-8").splitlines()[0]
        rec = json.loads(disc_first)
        rec["split"] = "eval"
        eval_p = ws / "data" / "eval.jsonl"
        eval_p.write_text(eval_p.read_text(encoding="utf-8") + json.dumps(rec) + "\n", encoding="utf-8")
    elif case_name == "broken_contrast":
        con_p = ws / "data" / "contrast.jsonl"
        first = json.loads(con_p.read_text(encoding="utf-8").splitlines()[0])
        first["corrupted_prompt"] = None
        con_p.write_text(json.dumps(first) + "\n", encoding="utf-8")
    elif case_name == "zero_random_controls":
        cfg["interventions"]["num_random_controls"] = 0
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    elif case_name == "single_replacement":
        cfg["interventions"]["replacement_types"] = ["mean_ablation"]
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "scripts" / "run_causal.py"
    env = {**os.environ, "PYTHONPATH": str(repo_root / "src")}
    proc = subprocess.run(
        [sys.executable, str(script_path), "--config", str(cfg_path)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0, f"Expected non-zero exit for {case_name}"
