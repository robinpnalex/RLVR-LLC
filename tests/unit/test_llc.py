"""Unit tests for Milestone M5 (Refined LLC estimation, SGLD, diagnostics, change-points, runner)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import torch
import torch.nn as nn

from aaai_rlvr_llc.data.generators import Phase0DatasetConfig, generate_phase0_dataset, save_dataset_splits
from aaai_rlvr_llc.llc import (
    ToyCausalLM,
    analytical_quadratic_llc,
    compute_batch_nll_loss,
    compute_batch_regret_loss,
    compute_expected_regret,
    compute_llc_from_losses,
    compute_sequence_nll,
    detect_llc_change_points,
    resolve_component_targets,
    run_llc_diagnostics,
    run_llc_pipeline,
    run_sgld_chains,
    run_wrllc_sgld_chains,
    validate_data_slice,
    validate_refinement_spec,
    validate_sgld_objective_calibration,
)


def test_expected_regret_includes_eos_and_exact_value() -> None:
    tok_lp = [-0.2, -0.3]
    eos_lp = -0.5
    r_inc = compute_expected_regret(tok_lp, eos_logprob=eos_lp, include_eos=True)
    r_exc = compute_expected_regret(tok_lp, eos_logprob=eos_lp, include_eos=False)
    assert math.isclose(r_inc, 1.0 - math.exp(-1.0), rel_tol=1e-9)
    assert math.isclose(r_exc, 1.0 - math.exp(-0.5), rel_tol=1e-9)
    assert r_inc > r_exc
    assert 0.0 <= r_inc <= 1.0
    assert math.isclose(
        compute_sequence_nll(tok_lp, eos_logprob=eos_lp, include_eos=True),
        1.0,
        rel_tol=1e-9,
    )


def test_expected_regret_bounds_and_invalid_inputs() -> None:
    assert 0.0 <= compute_expected_regret([-25.0, -25.0], eos_logprob=-10.0) <= 1.0
    assert compute_expected_regret([-1e-12], eos_logprob=-1e-12) >= 0.0
    assert compute_expected_regret([], eos_logprob=-0.1, include_eos=True) > 0.0

    with pytest.raises(ValueError):
        compute_expected_regret([-0.1], eos_logprob=None, include_eos=True)
    with pytest.raises(ValueError):
        compute_expected_regret([], eos_logprob=None, include_eos=False)
    with pytest.raises(ValueError):
        compute_expected_regret([float("nan")], eos_logprob=-0.1)
    with pytest.raises(ValueError):
        compute_expected_regret([-0.1], eos_logprob=float("-inf"))
    with pytest.raises(ValueError):
        compute_expected_regret([0.1], eos_logprob=-0.1)


def test_batch_regret_and_nll_differentiability() -> None:
    eos_id = 1
    target_ids = torch.tensor([[3, 4, 5, eos_id]], dtype=torch.long)
    logits = torch.randn(1, 4, 16, requires_grad=True)

    regret = compute_batch_regret_loss(
        logits, target_ids, eos_token_id=eos_id, prompt_lengths=[1]
    )
    nll = compute_batch_nll_loss(
        logits, target_ids, eos_token_id=eos_id, prompt_lengths=[1]
    )
    assert 0.0 <= float(regret.item()) <= 1.0
    assert float(nll.item()) >= 0.0
    assert math.isclose(
        float(regret.item()),
        1.0 - math.exp(-float(nll.item())),
        rel_tol=1e-5,
    )
    regret.backward()
    assert logits.grad is not None and torch.isfinite(logits.grad).all().item()

    bad_logits = logits.detach().clone()
    bad_logits[0, 0, 0] = float("nan")
    with pytest.raises(ValueError):
        compute_batch_regret_loss(bad_logits, target_ids, eos_token_id=eos_id, prompt_lengths=[1])


def test_compute_llc_from_losses_exact_no_double_scaling() -> None:
    val = compute_llc_from_losses(init_loss=0.5, sampled_losses=[0.6, 0.7], n_beta=30.0)
    assert math.isclose(val, 4.5, rel_tol=1e-9)
    assert compute_llc_from_losses(init_loss=0.5, sampled_losses=[0.8, 0.9], n_beta=0.0) == 0.0

    for bad in ([], [0.6, float("nan")], [float("inf")]):
        with pytest.raises(ValueError):
            compute_llc_from_losses(init_loss=0.5, sampled_losses=bad, n_beta=10.0)
    with pytest.raises(ValueError):
        compute_llc_from_losses(init_loss=0.5, sampled_losses=[0.6], n_beta=-1.0)


def test_sgld_matches_analytical_quadratic_theory_and_nbeta0() -> None:
    class QuadModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(4, dtype=torch.float32))

    eigs = [4.0, 2.0, 0.0, 0.0]
    eigs_t = torch.tensor(eigs, dtype=torch.float32)

    def quad_loss(m: nn.Module) -> torch.Tensor:
        return 0.5 * torch.sum(eigs_t * (m.w ** 2))  # type: ignore[attr-defined]

    model = QuadModel()
    lr = 2.0e-3
    n_beta = 40.0
    gamma = 8.0

    res = run_sgld_chains(
        model=model,
        loss_fn=quad_loss,
        lr=lr,
        n_beta=n_beta,
        gamma=gamma,
        num_chains=6,
        burnin=400,
        draws=800,
        seed=123,
    )
    expected_loss, expected_llc = analytical_quadratic_llc(
        eigs, n_beta=n_beta, gamma=gamma, lr=lr
    )
    assert abs(res.llc_mean - expected_llc) < 0.15
    assert abs(res.active_mean_loss - expected_loss) < 0.01

    nb0 = run_sgld_chains(
        model=model,
        loss_fn=quad_loss,
        lr=lr,
        n_beta=0.0,
        gamma=gamma,
        num_chains=4,
        burnin=400,
        draws=600,
        seed=123,
    )
    exp_nb0_loss, exp_nb0_llc = analytical_quadratic_llc(
        eigs, n_beta=0.0, gamma=gamma, lr=lr
    )
    assert exp_nb0_llc == 0.0
    assert abs(nb0.active_mean_loss - exp_nb0_loss) < 0.05
    assert nb0.active_mean_loss > res.active_mean_loss


def test_sgld_restores_initial_weights_and_requires_grad() -> None:
    model = nn.Sequential(nn.Linear(4, 4), nn.ReLU(), nn.Linear(4, 2))
    model[0].weight.requires_grad_(False)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    req_before = {n: p.requires_grad for n, p in model.named_parameters()}
    x = torch.randn(4, 4)
    y = torch.randn(4, 2)

    res = run_sgld_chains(
        model=model,
        loss_fn=lambda m: nn.functional.mse_loss(m(x), y),
        lr=1e-3,
        n_beta=10.0,
        gamma=50.0,
        num_chains=2,
        burnin=5,
        draws=10,
        seed=7,
    )
    assert len(res.per_chain_llc) == 2
    for k, v in before.items():
        assert torch.equal(v, model.state_dict()[k])
    assert {n: p.requires_grad for n, p in model.named_parameters()} == req_before


def test_sgld_bfloat16_runs_with_fp32_master_weights() -> None:
    model = ToyCausalLM(vocab_size=32, d_model=16, n_layers=1, n_heads=2, d_head=8, d_mlp=32, max_seq_len=16)
    model = model.to(dtype=torch.bfloat16)
    inp = torch.randint(3, 30, (2, 8))
    tgt = inp.clone()
    tgt[:, -1] = 1

    res = run_sgld_chains(
        model=model,
        loss_fn=lambda m: compute_batch_nll_loss(m(inp), tgt, eos_token_id=1, prompt_lengths=[3, 3]),
        lr=1e-4,
        n_beta=20.0,
        gamma=50.0,
        num_chains=2,
        burnin=2,
        draws=4,
        seed=11,
    )
    assert math.isfinite(res.llc_mean)
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())


def test_wrllc_freezing_bitwise_non_target_and_head_mask() -> None:
    torch.manual_seed(0)
    seq_model = nn.Sequential(nn.Linear(6, 6), nn.ReLU(), nn.Linear(6, 3))
    frozen_before = {
        k: v.detach().clone()
        for k, v in seq_model.state_dict().items()
        if not k.startswith("0.")
    }
    x = torch.randn(4, 6)
    y = torch.randn(4, 3)

    run_wrllc_sgld_chains(
        model=seq_model,
        loss_fn=lambda m: nn.functional.mse_loss(m(x), y),
        target_param_prefixes=["0."],
        lr=1e-3,
        n_beta=10.0,
        gamma=50.0,
        num_chains=2,
        burnin=2,
        draws=4,
    )
    for k, v in frozen_before.items():
        assert torch.equal(v, seq_model.state_dict()[k])

    # Packed Transformer head mask test: L0.H0 leaves L0.H1 slice bitwise untouched even mid-step
    toy = ToyCausalLM(vocab_size=32, d_model=16, n_layers=2, n_heads=2, d_head=8, d_mlp=32, max_seq_len=16)
    prefixes, masks = resolve_component_targets(toy, "L0.H0")
    assert masks is not None
    q_name = "blocks.0.attn.q_proj.weight"
    assert q_name in masks
    assert float(masks[q_name][:8, :].sum().item()) == 8 * 16
    assert float(masks[q_name][8:, :].sum().item()) == 0.0

    inp = torch.randint(3, 30, (2, 8))
    tgt = inp.clone()
    tgt[:, -1] = 1
    q_h1_before = toy.blocks[0].attn.q_proj.weight[8:, :].detach().clone()

    def checked_loss(m: nn.Module) -> torch.Tensor:
        assert torch.equal(q_h1_before, m.blocks[0].attn.q_proj.weight[8:, :])  # type: ignore[index]
        return compute_batch_nll_loss(m(inp), tgt, eos_token_id=1, prompt_lengths=[3, 3])

    run_wrllc_sgld_chains(
        model=toy,
        loss_fn=checked_loss,
        target_param_prefixes=prefixes,
        param_masks=masks,
        lr=1e-3,
        n_beta=10.0,
        gamma=50.0,
        num_chains=2,
        burnin=2,
        draws=4,
    )


def test_wrllc_rejects_empty_or_unmatched_prefixes() -> None:
    model = nn.Sequential(nn.Linear(4, 2))
    with pytest.raises(ValueError):
        run_wrllc_sgld_chains(
            model=model,
            loss_fn=lambda m: torch.tensor(0.0),
            target_param_prefixes=[],
            lr=1e-3,
            n_beta=10.0,
            gamma=50.0,
            num_chains=2,
            burnin=1,
            draws=2,
        )
    with pytest.raises(ValueError):
        run_wrllc_sgld_chains(
            model=model,
            loss_fn=lambda m: torch.tensor(0.0),
            target_param_prefixes=["nonexistent."],
            lr=1e-3,
            n_beta=10.0,
            gamma=50.0,
            num_chains=2,
            burnin=1,
            draws=2,
        )


def test_refinement_data_slice_and_calibration_validators() -> None:
    validate_refinement_spec(
        refinement="whole", component_id=None, data_slice="train", valid_components={"L0.H0"}
    )
    validate_refinement_spec(
        refinement="wdrLLC", component_id="L0.H0", data_slice="carry", valid_components={"L0.H0"}
    )
    with pytest.raises(ValueError):
        validate_refinement_spec(
            refinement="wrLLC", component_id="", data_slice="train", valid_components={"L0.H0"}
        )
    with pytest.raises(ValueError):
        validate_refinement_spec(
            refinement="wdrLLC", component_id="L0.H0", data_slice="", valid_components={"L0.H0"}
        )

    validate_data_slice([{"prompt": "a"}, {"prompt": "b"}], min_samples=2)
    with pytest.raises(ValueError):
        validate_data_slice([{"prompt": "only_one"}], min_samples=2)

    with pytest.raises(ValueError):
        validate_sgld_objective_calibration(
            nll_cfg={"lr": 1e-4, "n_beta": 30.0, "gamma": 50.0},
            regret_cfg={"lr": 1e-4, "n_beta": 30.0, "gamma": 50.0},
            require_separate_calibration=True,
        )


def test_diagnostics_pass_all_checks() -> None:
    diag = run_llc_diagnostics(
        per_chain_llc=[2.0, 2.05, 1.98, 2.02],
        loss_traces=[[0.9, 0.50, 0.50, 0.50, 0.50] for _ in range(4)],
        nbeta0_mean_loss=0.95,
        active_mean_loss=0.50,
        gamma_sweep_llcs={10.0: [1.0, 2.0, 3.0], 50.0: [1.1, 2.2, 3.1], 200.0: [1.2, 2.4, 3.3]},
        nbeta0_separation_threshold=0.05,
        max_chain_cv=0.5,
        burnin_steps=1,
    )
    assert diag["nbeta0_passed"] is True
    assert diag["stationarity_passed"] is True
    assert diag["gamma_sweep_consistent"] is True
    assert diag["conclusive"] is True


@pytest.mark.parametrize(
    "case_kwargs,expected_false_key",
    [
        (
            {
                "per_chain_llc": [2.0, 2.05, 1.98, 2.02],
                "loss_traces": [[0.8, 0.5, 0.5, 0.5, 0.5] for _ in range(4)],
                "nbeta0_mean_loss": 0.51,
                "active_mean_loss": 0.50,
                "gamma_sweep_llcs": {10.0: [1.0, 2.0], 50.0: [1.1, 2.1]},
            },
            "nbeta0_passed",
        ),
        (
            {
                "per_chain_llc": [2.0, 2.1, 1.9, 2.05],
                "loss_traces": [[0.9, 0.5, 0.7, 0.95, 1.25, 1.6, 2.0] for _ in range(4)],
                "nbeta0_mean_loss": 0.95,
                "active_mean_loss": 0.50,
                "gamma_sweep_llcs": {10.0: [1.0, 2.0], 50.0: [1.1, 2.1]},
            },
            "stationarity_passed",
        ),
        (
            {
                "per_chain_llc": [2.0, 2.1, 1.9, 2.05],
                "loss_traces": [[0.9, 0.50, 0.51, 0.49, 0.50] for _ in range(4)],
                "nbeta0_mean_loss": 0.95,
                "active_mean_loss": 0.50,
                "gamma_sweep_llcs": {10.0: [1.0, 3.0], 50.0: [3.5, 1.0]},
            },
            "gamma_sweep_consistent",
        ),
        (
            {
                "per_chain_llc": [0.2, 5.0, 0.5, 4.5],
                "loss_traces": [[0.9, 0.50, 0.51, 0.49, 0.50] for _ in range(4)],
                "nbeta0_mean_loss": 0.95,
                "active_mean_loss": 0.50,
                "gamma_sweep_llcs": {10.0: [1.0, 2.0], 50.0: [1.1, 2.1]},
            },
            "dispersion_passed",
        ),
        (
            {
                "per_chain_llc": [2.0],
                "loss_traces": [[0.9, 0.50, 0.50, 0.50, 0.50]],
                "nbeta0_mean_loss": 0.95,
                "active_mean_loss": 0.50,
                "gamma_sweep_llcs": {10.0: [1.0, 2.0], 50.0: [1.1, 2.1]},
            },
            "dispersion_passed",
        ),
        (
            {
                "per_chain_llc": [-1.2, -0.8, -1.5, -1.0],
                "loss_traces": [[0.8, 0.40, 0.35, 0.30, 0.25] for _ in range(4)],
                "nbeta0_mean_loss": 0.95,
                "active_mean_loss": 0.30,
                "gamma_sweep_llcs": {1.0: [-1.1], 50.0: [1.2]},
            },
            "non_negative_passed",
        ),
    ],
)
def test_diagnostics_failure_modes(
    case_kwargs: dict, expected_false_key: str
) -> None:
    diag = run_llc_diagnostics(
        nbeta0_separation_threshold=0.05,
        max_chain_cv=0.5,
        burnin_steps=1,
        **case_kwargs,
    )
    assert diag[expected_false_key] is False
    assert diag["conclusive"] is False


def test_detect_llc_change_points_zscore_pelt_and_persistence() -> None:
    def _mk(vals: list[float], cid: str = "L1.MLP") -> list[dict]:
        return [
            {
                "run_id": "rlvr_seed42",
                "objective": "regret",
                "refinement": "wrLLC",
                "component_id": cid,
                "data_slice": "train",
                "step": (i + 1) * 4,
                "llc_mean": v,
                "change_detected": False,
            }
            for i, v in enumerate(vals)
        ]

    # Exact IEEE-754 boundary check: 3.0 - 2.1 = 0.8999999999999999
    rows = _mk([2.1, 2.1, 3.0, 3.0, 3.0])
    rule = {
        "method": "zscore_delta",
        "statistic": "llc_mean",
        "threshold": 1.5,
        "min_delta": 0.1,
        "persistence_steps": 1,
    }
    out = detect_llc_change_points(rows, rule)
    assert [r["change_detected"] for r in out] == [False, False, True, False, False]

    # Single-step spike rejected when persistence_steps=2
    spike = _mk([1.0, 3.0, 1.0, 1.0, 1.0])
    out_p2 = detect_llc_change_points(spike, {**rule, "persistence_steps": 2})
    assert not any(r["change_detected"] for r in out_p2)

    # T=2 permissive vs standard threshold
    two_step = _mk([1.0, 2.0])
    assert [
        r["change_detected"]
        for r in detect_llc_change_points(
            two_step,
            {"method": "zscore_delta", "statistic": "llc_mean", "threshold": 0.0, "min_delta": 0.0, "persistence_steps": 1},
        )
    ] == [False, True]
    assert not any(
        r["change_detected"]
        for r in detect_llc_change_points(two_step, rule)
    )

    # PELT method via ruptures
    pelt_rows = _mk([1.0, 1.0, 1.0, 5.0, 5.0, 5.0])
    pelt_out = detect_llc_change_points(
        pelt_rows,
        {"method": "pelt", "statistic": "llc_mean", "threshold": 1.0, "min_delta": 0.5, "persistence_steps": 1},
    )
    assert any(r["change_detected"] for r in pelt_out)


def test_llc_runner_e2e_smoke_and_preregistration_precedence(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "checkpoints"
    out_dir = tmp_path / "outputs"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    splits = generate_phase0_dataset(
        Phase0DatasetConfig(
            seed=42,
            base=7,
            num_digits=2,
            train_size=12,
            calibration_size=6,
            discovery_size=6,
            eval_size=6,
            related_size=6,
            contrast_size=4,
        )
    )
    save_dataset_splits(splits, data_dir)

    mcfg = {
        "vocab_size": 64,
        "d_model": 16,
        "n_layers": 1,
        "n_heads": 2,
        "d_head": 8,
        "d_mlp": 32,
        "max_seq_len": 32,
    }
    ckpt_paths = []
    for step_idx, step in enumerate((0, 4)):
        torch.manual_seed(42 + step_idx)
        model = ToyCausalLM(**mcfg)
        p = ckpt_dir / f"rlvr_step{step}.pt"
        torch.save({"model_state_dict": model.state_dict(), "model_config": mcfg}, p)
        ckpt_paths.append((step, p.name))

    manifest = {
        "entries": [
            {
                "run_id": "rlvr_seed42",
                "condition": "rlvr",
                "seed": 42,
                "step": step,
                "tokens_seen": step * 10,
                "eval_acc": 0.5,
                "eval_reward": 0.5,
                "checkpoint_path": fname,
                "is_supplemental_near_change": False,
            }
            for step, fname in ckpt_paths
        ]
    }
    manifest_path = ckpt_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    # Preregistration sets num_chains=2 (overriding YAML num_chains=4)
    prereg = {
        "locked_at_utc": "2026-12-03T00:00:00Z",
        "change_point_rule": {
            "llc": {
                "method": "zscore_delta",
                "statistic": "llc_mean",
                "threshold": 0.0,
                "min_delta": 0.0,
                "persistence_steps": 1,
            },
            "causal": {
                "method": "zscore_delta",
                "statistic": "effect_mean",
                "threshold": 1.5,
                "min_delta": 0.05,
                "persistence_steps": 1,
            },
        },
        "matching_window_checkpoints": 1,
        "sgld_calibration": {
            "nll": {"lr": 1e-4, "n_beta": 30.0, "gamma": 50.0, "num_chains": 2, "burnin": 2, "draws": 3},
            "regret": {"lr": 1e-4, "n_beta": 50.0, "gamma": 50.0, "num_chains": 2, "burnin": 2, "draws": 3},
            "nbeta0_separation_threshold": 0.05,
            "max_chain_cv": 0.5,
        },
        "budgets": {
            "num_runs_per_condition": 3,
            "checkpoint_interval_steps": 4,
            "max_candidate_components": 2,
        },
    }
    prereg_path = tmp_path / "preregistration.json"
    prereg_path.write_text(json.dumps(prereg), encoding="utf-8")

    cfg = {
        "seed": 42,
        "device": "cpu",
        "dtype": "float32",
        "paths": {
            "data_dir": str(data_dir),
            "checkpoints_dir": str(ckpt_dir),
            "manifest_path": str(manifest_path),
            "outputs_dir": str(out_dir),
            "preregistration_path": str(prereg_path),
        },
        "objectives": ["regret", "nll"],
        "refinements": ["whole", "wrLLC", "drLLC", "wdrLLC"],
        "data_slices": ["train", "related", "carry", "no_carry"],
        "sgld": {
            "num_chains": 4,  # Overridden by preregistration's num_chains=2
            "batch_size": 4,
            "max_eval_batches": 2,
            "gamma_grid": [10.0, 50.0],
            "nll": {"lr": 1e-4, "n_beta": 30.0, "gamma": 50.0, "num_chains": 4, "burnin": 2, "draws": 3},
            "regret": {"lr": 1e-4, "n_beta": 50.0, "gamma": 50.0, "num_chains": 4, "burnin": 2, "draws": 3},
            "nbeta0_separation_threshold": 0.05,
            "max_chain_cv": 0.5,
        },
    }

    records = run_llc_pipeline(cfg)
    assert records
    assert {r["objective"] for r in records} == {"regret", "nll"}
    assert {r["refinement"] for r in records} == {"whole", "wrLLC", "drLLC", "wdrLLC"}
    assert all(len(r["per_chain_llc"]) == 2 for r in records)
    assert any(r["component_id"] is None for r in records)
    assert any(isinstance(r["component_id"], str) for r in records)

    assert (out_dir / "llc_results.jsonl").is_file()
    parquet_path = out_dir / "llc_results.parquet"
    assert parquet_path.is_file()
    table = pq.read_table(parquet_path)
    assert table.num_rows == len(records)
