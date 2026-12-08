"""Self-contained unit and CLI smoke tests for Milestone M3 (`aaai_rlvr_llc.training`)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from aaai_rlvr_llc.data import PretrainedDatasetConfig, generate_pretrained_dataset, save_dataset_splits, verify_answer
from aaai_rlvr_llc.training import (
    ToySmokeCausalLM,
    ToySmokeTokenizer,
    compute_canonical_sha256,
    compute_file_sha256,
    compute_training_comparison,
    configure_hf_cache_env,
    evaluate_grpo_calibration,
    grpo_train_step,
    load_backbone_from_checkpoint,
    resolve_device_and_dtype,
    save_backbone_checkpoint,
    sft_train_step,
    validate_comparison_summary,
    validate_manifest,
    validate_model_tier,
    verify_unique_answer_format,
)
from aaai_rlvr_llc.training.trainer import _extract_terminated_completions

REPO_ROOT = Path(__file__).resolve().parents[2]


def _write_preregistration(path: Path) -> str:
    core = {
        "locked_at_utc": "2026-12-02T11:00:00Z",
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
                "threshold": 1.5,
                "min_delta": 0.05,
                "persistence_steps": 1,
            },
        },
        "matching_window_checkpoints": 1,
        "sgld_calibration": {
            "nll": {
                "lr": 1e-4,
                "n_beta": 30.0,
                "gamma": 50.0,
                "num_chains": 4,
                "burnin": 10,
                "draws": 20,
            },
            "regret": {
                "lr": 1e-4,
                "n_beta": 50.0,
                "gamma": 50.0,
                "num_chains": 4,
                "burnin": 10,
                "draws": 20,
            },
            "nbeta0_separation_threshold": 0.05,
            "max_chain_cv": 0.5,
        },
        "budgets": {
            "num_runs_per_condition": 3,
            "checkpoint_interval_steps": 4,
            "max_candidate_components": 4,
        },
    }
    digest = compute_canonical_sha256(core)
    payload = dict(core)
    payload["preregistration_hash"] = digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return digest


def test_evaluate_grpo_calibration_cases() -> None:
    res = evaluate_grpo_calibration(
        [
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 1.0, 1.0, 1.0],
        ],
        min_mixed_reward_fraction=0.25,
    )
    assert math.isclose(res["mixed_group_fraction"], 0.5)
    assert res["needs_sft_prep"] is False
    assert res["zero_variance"] is False
    assert 0.0 < res["mean_reward"] < 1.0

    zero_res = evaluate_grpo_calibration(
        [[0.0, 0.0, 0.0, 0.0] for _ in range(3)],
        min_mixed_reward_fraction=0.1,
    )
    assert zero_res["mean_reward"] == 0.0
    assert zero_res["mixed_group_fraction"] == 0.0
    assert zero_res["needs_sft_prep"] is True
    assert zero_res["zero_variance"] is True
    assert zero_res["room_for_improvement"] == 1.0

    one_res = evaluate_grpo_calibration(
        [[1.0, 1.0, 1.0, 1.0] for _ in range(3)],
        min_mixed_reward_fraction=0.1,
    )
    assert one_res["mean_reward"] == 1.0
    assert one_res["zero_variance"] is True
    assert one_res["room_for_improvement"] == 0.0

    with pytest.raises(ValueError):
        evaluate_grpo_calibration([], min_mixed_reward_fraction=0.1)
    with pytest.raises(ValueError):
        evaluate_grpo_calibration([[1.0, 0.0]], min_mixed_reward_fraction=1.5)


def test_validate_model_tier_and_production_yamls() -> None:
    validate_model_tier({"name_or_path": "Qwen/Qwen2.5-0.5B", "tier": "135M-500M"})
    validate_model_tier({"name_or_path": "HuggingFaceTB/SmolLM2-360M", "tier": "135M-500M"})
    validate_model_tier({"name_or_path": "tiny_smoke", "use_toy_smoke_backbone": True})

    for bad_cfg in (
        {"name_or_path": "Llama-3-70B", "tier": "70B", "use_toy_smoke_backbone": False},
        {"name_or_path": "Llama-3-70B", "tier": "135M-500M", "use_toy_smoke_backbone": False},
        {"name_or_path": "Tiny-50M", "tier": "50M", "use_toy_smoke_backbone": False},
        {"name_or_path": "Qwen/Qwen2.5-1.5B", "tier": "135M-500M", "use_toy_smoke_backbone": False},
    ):
        with pytest.raises(ValueError):
            validate_model_tier(bad_cfg)

    for cfg_name, expected_cond in (
        ("pretrained_grpo.yaml", "rlvr"),
        ("pretrained_sft.yaml", "sft"),
    ):
        cfg = yaml.safe_load((REPO_ROOT / "configs" / cfg_name).read_text(encoding="utf-8"))
        assert cfg["condition"] == expected_cond
        assert cfg["paths"]["remote_root"] == "/mnt/sdb1/aaai_rlvr_llc"
        assert cfg["device"] == "cuda:0"
        assert cfg["dtype"] == "bfloat16"
        assert len(cfg["seeds"]) >= 3
        validate_model_tier(cfg["model"])


def test_toy_smoke_tokenizer_and_causal_lm_roundtrip(tmp_path: Path) -> None:
    tok = ToySmokeTokenizer(vocab_size=64)
    prompt = "In base 7, compute 12 + 34. Output only 'Answer: <digits>'."
    answer = "Answer: 46"
    p_ids = tok.encode(prompt + "\n")
    a_ids = tok.encode(answer) + [tok.eos_token_id]
    assert len(p_ids) + len(a_ids) <= 32
    decoded_ans = tok.decode(a_ids, skip_special_tokens=True)
    assert decoded_ans == answer
    assert verify_answer(decoded_ans, answer, terminated=True) == 1.0

    model = ToySmokeCausalLM(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=2,
        d_head=16,
        d_mlp=64,
        max_seq_len=32,
    )
    prefixes = model.component_param_prefixes()
    assert set(prefixes.keys()) == {"L0.H0", "L0.H1", "L0.MLP", "L1.H0", "L1.H1", "L1.MLP"}
    param_names = [name for name, _ in model.named_parameters()]
    for prefix_list in prefixes.values():
        assert any(any(p.startswith(pfx) for pfx in prefix_list) for p in param_names)

    ckpt_file = save_backbone_checkpoint(
        model,
        tok,
        tmp_path / "toy_ckpt",
        metadata={"step": 4},
    )
    assert ckpt_file.is_file() and ckpt_file.suffix == ".pt"
    reloaded, reloaded_tok, meta = load_backbone_from_checkpoint(ckpt_file)
    assert meta["step"] == 4
    assert reloaded_tok.vocab_size == 64
    for (n1, p1), (n2, p2) in zip(model.named_parameters(), reloaded.named_parameters()):
        assert n1 == n2
        assert torch.equal(p1, p2)


def test_eos_masking_when_pad_equals_eos() -> None:
    tok = ToySmokeTokenizer(vocab_size=64)
    # Force pad_token_id == eos_token_id like Qwen2.5 / SmolLM2
    eos_id = tok.eos_token_id
    tok.pad_token_id = eos_id
    ans_toks = tok.encode("Answer: 12")
    # Row 0 terminates early at len(ans_toks), followed by trailing EOS/PAD tokens
    row0 = ans_toks + [eos_id, eos_id, eos_id]
    # Row 1 never hits EOS (unterminated)
    row1 = ans_toks + [tok.encode("3")[0]] * 3
    comp_ids = torch.tensor([row0, row1], dtype=torch.long)

    mask, texts, terminated = _extract_terminated_completions(comp_ids, eos_id, tok)
    assert terminated == [True, False]
    assert texts[0] == "Answer: 12"
    assert verify_answer(texts[0], "Answer: 12", terminated=terminated[0]) == 1.0
    assert verify_answer(texts[1], "Answer: 12", terminated=terminated[1]) == 0.0
    # First EOS included, trailing pads excluded
    expected_len0 = len(ans_toks) + 1
    assert mask[0, :expected_len0].all().item()
    assert not mask[0, expected_len0:].any().item()
    assert mask[1].all().item()


def test_sft_and_grpo_steps_update_weights() -> None:
    torch.manual_seed(7)
    tok = ToySmokeTokenizer(vocab_size=64)
    model = ToySmokeCausalLM(vocab_size=64, d_model=32, n_layers=2, n_heads=2, d_head=16, d_mlp=64, max_seq_len=32)
    ref_model = ToySmokeCausalLM(vocab_size=64, d_model=32, n_layers=2, n_heads=2, d_head=16, d_mlp=64, max_seq_len=32)
    ref_model.load_state_dict(model.state_dict())
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    batch = [
        {
            "prompt": "In base 7, compute 12 + 34. Output only 'Answer: <digits>'.",
            "canonical_answer": "Answer: 46",
            "verifier_answer": "Answer: 46",
        },
        {
            "prompt": "In base 7, compute 11 + 22. Output only 'Answer: <digits>'.",
            "canonical_answer": "Answer: 33",
            "verifier_answer": "Answer: 33",
        },
    ]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    w_before = model.lm_head.weight.detach().clone()
    sft_loss, sft_toks = sft_train_step(model, tok, opt, batch, max_seq_len=32)
    assert math.isfinite(sft_loss) and sft_toks > 0
    assert not torch.equal(w_before, model.lm_head.weight)

    stats = grpo_train_step(
        model,
        ref_model,
        tok,
        opt,
        batch,
        group_size=4,
        kl_coef=0.05,
        max_new_tokens=8,
        max_seq_len=32,
    )
    assert math.isfinite(stats["loss"])
    assert 0.0 <= stats["mean_reward"] <= 1.0
    assert stats["tokens_in_step"] > 0


def test_hf_cache_env_and_device_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hf_dir = tmp_path / "hf_cache"
    updated = configure_hf_cache_env(hf_dir)
    assert updated["HF_HOME"] == str(hf_dir.resolve())
    assert Path(updated["HF_HUB_CACHE"]).is_dir()

    # Remote /mnt/sdb1 guard must reject /tmp cache paths
    with pytest.raises(ValueError):
        configure_hf_cache_env("/tmp/bad_hf_cache", remote_root="/mnt/sdb1/aaai_rlvr_llc")

    # CPU must reject bfloat16
    with pytest.raises(ValueError):
        resolve_device_and_dtype("cpu", "bfloat16")
    dev, dt = resolve_device_and_dtype("cpu", "float32")
    assert dev.type == "cpu" and dt == torch.float32

    # Ensure unique format helper catches non-unique canonical answers
    assert verify_unique_answer_format(
        [{"prompt": "p1", "canonical_answer": "Answer: 12"}]
    ) is True
    assert verify_unique_answer_format(
        [
            {"prompt": "p1", "canonical_answer": "Answer: 12"},
            {"prompt": "p1", "canonical_answer": "Answer: 13"},
        ]
    ) is False


def test_manifest_and_comparison_validators(tmp_path: Path) -> None:
    prep = tmp_path / "prepared.pt"
    prep.write_bytes(b"prep")
    entries: list[dict[str, Any]] = [
        {
            "run_id": "prep_0",
            "condition": "prepared",
            "seed": 42,
            "step": 0,
            "tokens_seen": 0,
            "eval_acc": 0.2,
            "eval_reward": 0.2,
            "checkpoint_path": str(prep),
            "is_supplemental_near_change": False,
        }
    ]
    for cond in ("rlvr", "sft"):
        for seed in (42, 43, 44):
            for step_idx, step in enumerate((4, 6, 8), start=1):
                p = tmp_path / f"{cond}_s{seed}_{step}.pt"
                p.write_bytes(f"{cond}:{seed}:{step}".encode())
                entries.append(
                    {
                        "run_id": f"{cond}_s{seed}",
                        "condition": cond,
                        "seed": seed,
                        "step": step,
                        "tokens_seen": step * 16,
                        "eval_acc": min(1.0, 0.2 * step_idx + (0.1 if cond == "rlvr" else 0.0)),
                        "eval_reward": min(1.0, 0.2 * step_idx),
                        "checkpoint_path": str(p),
                        "parent_checkpoint_path": str(prep),
                        "is_supplemental_near_change": (step == 6),
                    }
                )

    validate_manifest(entries)
    comp = compute_training_comparison(entries)
    validate_comparison_summary(comp)
    assert comp["matched_performance"] is not comp["matched_compute"]

    # Negative: conflated comparison summary
    with pytest.raises(ValueError):
        validate_comparison_summary({"combined": {"rlvr": 0.8}})

    # Negative: divergent parent_checkpoint_path
    bad_parent = [dict(e) for e in entries]
    other_prep = tmp_path / "other.pt"
    other_prep.write_bytes(b"other")
    for e in bad_parent:
        if e["condition"] == "sft":
            e["parent_checkpoint_path"] = str(other_prep)
    with pytest.raises(ValueError):
        validate_manifest(bad_parent)

    # Negative: < 3 seeds
    fewer_seeds = [e for e in entries if not (e["condition"] == "rlvr" and e["seed"] == 44)]
    with pytest.raises(ValueError):
        validate_manifest(fewer_seeds)


def test_cli_sequential_grpo_then_sft_smoke(tmp_path: Path) -> None:
    import importlib.util

    script_path = REPO_ROOT / "scripts" / "run_training.py"
    spec = importlib.util.spec_from_file_location("run_training_cli", script_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)

    remote_root = tmp_path / "remote_root"
    data_dir = tmp_path / "data"
    ckpts_dir = remote_root / "checkpoints"
    logs_dir = remote_root / "logs"
    outputs_dir = remote_root / "outputs"
    hf_cache_dir = remote_root / "hf_cache"
    prereg_path = tmp_path / "artifacts" / "preregistration.json"

    splits = generate_pretrained_dataset(
        PretrainedDatasetConfig(
            seed=42,
            base=7,
            num_digits=2,
            train_size=24,
            calibration_size=12,
            discovery_size=12,
            eval_size=12,
            carry_size=12,
            no_carry_size=12,
            contrast_size=8,
            related_single_digit_size=16,
            related_carry_bit_size=12,
            related_base10_add_size=12,
            related_sub_size=12,
        )
    )
    save_dataset_splits(splits, data_dir)

    shared_paths = {
        "remote_root": str(remote_root),
        "hf_cache_dir": str(hf_cache_dir),
        "data_dir": str(data_dir),
        "checkpoints_dir": str(ckpts_dir),
        "manifest_path": str(ckpts_dir / "manifest.json"),
        "logs_dir": str(logs_dir),
        "outputs_dir": str(outputs_dir),
        "preregistration_path": str(prereg_path),
    }
    base_model_cfg = {
        "name_or_path": "tiny_smoke_transformer",
        "tier": "135M-500M",
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 2,
        "d_head": 16,
        "d_mlp": 64,
        "vocab_size": 64,
        "max_seq_len": 32,
        "use_toy_smoke_backbone": True,
    }
    grpo_cfg = {
        "seed": 42,
        "seeds": [42, 43, 44],
        "condition": "rlvr",
        "device": "cpu",
        "dtype": "float32",
        "paths": shared_paths,
        "model": base_model_cfg,
        "calibration": {
            "min_mixed_reward_fraction": 0.99,
            "group_size": 4,
            "brief_sft_prep_steps": 3,
            "max_eval_examples": 8,
        },
        "training": {
            "num_runs_per_condition": 3,
            "max_steps": 12,
            "batch_size": 4,
            "group_size": 4,
            "lr": 5e-4,
            "kl_coef": 0.05,
            "checkpoint_interval_steps": 4,
            "supplemental_near_change_interval": 2,
            "eval_max_examples": 8,
        },
    }
    sft_cfg = {
        "seed": 42,
        "seeds": [42, 43, 44],
        "condition": "sft",
        "device": "cpu",
        "dtype": "float32",
        "paths": shared_paths,
        "model": base_model_cfg,
        "training": {
            "num_runs_per_condition": 3,
            "max_steps": 12,
            "batch_size": 4,
            "lr": 5e-4,
            "checkpoint_interval_steps": 4,
            "supplemental_near_change_interval": 2,
            "eval_max_examples": 8,
        },
    }
    grpo_yaml = tmp_path / "grpo.yaml"
    sft_yaml = tmp_path / "sft.yaml"
    grpo_yaml.write_text(yaml.safe_dump(grpo_cfg, sort_keys=False), encoding="utf-8")
    sft_yaml.write_text(yaml.safe_dump(sft_cfg, sort_keys=False), encoding="utf-8")

    # Missing preregistration must exit non-zero
    assert cli_mod.main(["--config", str(grpo_yaml)]) != 0

    prereg_hash = _write_preregistration(prereg_path)

    # Sequential execution: GRPO then SFT
    assert cli_mod.main(["--config", str(grpo_yaml)]) == 0
    assert cli_mod.main(["--config", str(sft_yaml)]) == 0

    cal_summary = json.loads((outputs_dir / "calibration_summary.json").read_text(encoding="utf-8"))
    assert cal_summary["unique_answer_format"] is True
    assert cal_summary["needs_sft_prep"] is True
    assert cal_summary["brief_sft_prep_steps_executed"] == 3
    assert cal_summary["baseline_acc"] < 1.0
    assert cal_summary["checkpoint_interval_steps"] == 4
    assert cal_summary["max_candidate_components"] == 4

    manifest = json.loads((ckpts_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["preregistration_hash"] == prereg_hash
    prep_file = Path(manifest["prepared_checkpoint_path"])
    assert prep_file.is_file()
    assert compute_file_sha256(prep_file) == manifest["prepared_checkpoint_hash"]
    assert compute_file_sha256(prep_file) == hashlib.sha256(prep_file.read_bytes()).hexdigest()

    entries = manifest["entries"]
    validate_manifest(entries)
    assert {"prepared", "rlvr", "sft"}.issubset({e["condition"] for e in entries})
    supp_flags = {e["is_supplemental_near_change"] for e in entries if e["condition"] in ("rlvr", "sft")}
    assert supp_flags == {False, True}

    comp = json.loads((outputs_dir / "training_comparison_summary.json").read_text(encoding="utf-8"))
    validate_comparison_summary(comp)

    # Empty calibration.jsonl must fail cleanly with non-zero exit code
    (data_dir / "calibration.jsonl").write_text("", encoding="utf-8")
    assert cli_mod.main(["--config", str(grpo_yaml)]) != 0
