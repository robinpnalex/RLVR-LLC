"""End-to-end M5 refined LLC estimation runner (R(theta) & NLL, wrLLC/drLLC/wdrLLC, diagnostics)."""

from __future__ import annotations

from datetime import datetime
import hashlib
import importlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from aaai_rlvr_llc.data.schema import ArithmeticExample, load_examples_jsonl
from aaai_rlvr_llc.env.guards import (
    assert_supported_gpu,
    recommend_device,
    select_torch_dtype,
)
from aaai_rlvr_llc.llc.changepoints import detect_llc_change_points
from aaai_rlvr_llc.llc.diagnostics import run_llc_diagnostics
from aaai_rlvr_llc.llc.objectives import (
    ToyCharTokenizer,
    build_objective_loss_fn,
    encode_examples_to_batches,
)
from aaai_rlvr_llc.llc.refined import (
    enumerate_model_components,
    resolve_component_targets,
    run_wrllc_sgld_chains,
    validate_data_slice,
    validate_refinement_spec,
    validate_sgld_objective_calibration,
)
from aaai_rlvr_llc.llc.sgld import SGLDResult, run_sgld_chains

ALLOWED_CONDITIONS: frozenset[str] = frozenset({"original", "prepared", "rlvr", "sft"})

LLC_ARROW_SCHEMA = pa.schema(
    [
        pa.field("run_id", pa.string(), nullable=False),
        pa.field("condition", pa.string(), nullable=False),
        pa.field("seed", pa.int64(), nullable=False),
        pa.field("step", pa.int64(), nullable=False),
        pa.field("objective", pa.string(), nullable=False),
        pa.field("refinement", pa.string(), nullable=False),
        pa.field("component_id", pa.string(), nullable=True),
        pa.field("data_slice", pa.string(), nullable=False),
        pa.field("llc_mean", pa.float64(), nullable=False),
        pa.field("llc_std", pa.float64(), nullable=False),
        pa.field("per_chain_llc", pa.list_(pa.float64()), nullable=False),
        pa.field("nbeta0_passed", pa.bool_(), nullable=False),
        pa.field("stationarity_passed", pa.bool_(), nullable=False),
        pa.field("gamma_sweep_consistent", pa.bool_(), nullable=False),
        pa.field("conclusive", pa.bool_(), nullable=False),
        pa.field("change_detected", pa.bool_(), nullable=False),
    ]
)


class _ToySelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_head: int) -> None:
        super().__init__()
        inner_dim = n_heads * d_head
        self.n_heads = n_heads
        self.d_head = d_head
        self.q_proj = nn.Linear(d_model, inner_dim, bias=False)
        self.k_proj = nn.Linear(d_model, inner_dim, bias=False)
        self.v_proj = nn.Linear(d_model, inner_dim, bias=False)
        self.o_proj = nn.Linear(inner_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.d_head))
        causal = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device), diagonal=1
        )
        scores = scores.masked_fill(causal.unsqueeze(0).unsqueeze(0), float("-inf"))
        if attention_mask is not None:
            pad_mask = (attention_mask == 0).unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(pad_mask, -1e9)
        attn = F.softmax(scores.float(), dim=-1).to(dtype=x.dtype)
        ctx = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.d_head)
        return self.o_proj(ctx)


class _ToyMLP(nn.Module):
    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_mlp)
        self.fc2 = nn.Linear(d_mlp, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class _ToyBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_head: int, d_mlp: int) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = _ToySelfAttention(d_model, n_heads, d_head)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = _ToyMLP(d_model, d_mlp)

    def forward(self, x: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), attention_mask=attention_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class ToyCausalLM(nn.Module):
    """Lightweight causal transformer fallback compatible with Phase 0 / smoke .pt checkpoints."""

    def __init__(
        self,
        *,
        vocab_size: int = 64,
        d_model: int = 32,
        n_layers: int = 2,
        n_heads: int = 2,
        d_head: int = 16,
        d_mlp: int = 64,
        max_seq_len: int = 64,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_head=d_head,
            d_mlp=d_mlp,
            max_seq_len=max_seq_len,
        )
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [_ToyBlock(d_model, n_heads, d_head, d_mlp) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        max_pos = self.pos_emb.num_embeddings
        pos_ids = torch.arange(seq_len, device=input_ids.device).clamp(max=max_pos - 1)
        x = self.tok_emb(input_ids) + self.pos_emb(pos_ids).unsqueeze(0)
        for block in self.blocks:
            x = block(x, attention_mask=attention_mask)
        x = self.ln_f(x)
        return self.lm_head(x)


def _deterministic_seed(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _validate_preregistration_local(prereg: Mapping[str, Any]) -> None:
    try:
        pilot_mod = importlib.import_module("aaai_rlvr_llc.pilot")
        validator = getattr(pilot_mod, "validate_preregistration", None)
        if callable(validator):
            validator(prereg)
            return
    except ImportError:
        pass

    required = {
        "locked_at_utc",
        "change_point_rule",
        "matching_window_checkpoints",
        "sgld_calibration",
        "budgets",
    }
    missing = sorted(required - set(prereg.keys()))
    if missing:
        raise ValueError(f"preregistration.json missing required keys: {missing}")

    locked_at = prereg["locked_at_utc"]
    if not isinstance(locked_at, str) or not locked_at.strip():
        raise ValueError("locked_at_utc must be a non-empty ISO8601 string.")
    datetime.fromisoformat(locked_at.replace("Z", "+00:00"))

    cp_rules = prereg["change_point_rule"]
    if not isinstance(cp_rules, Mapping) or "llc" not in cp_rules or "causal" not in cp_rules:
        raise ValueError("change_point_rule must contain 'llc' and 'causal'.")

    sgld_cal = prereg["sgld_calibration"]
    if not isinstance(sgld_cal, Mapping):
        raise ValueError("sgld_calibration must be a mapping.")
    for key in ("nll", "regret", "nbeta0_separation_threshold", "max_chain_cv"):
        if key not in sgld_cal:
            raise ValueError(f"sgld_calibration missing {key!r}.")

    budgets = prereg["budgets"]
    if not isinstance(budgets, Mapping) or int(budgets.get("max_candidate_components", 0)) < 1:
        raise ValueError("budgets.max_candidate_components must be >= 1.")


def _load_preregistration(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Locked preregistration file not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in preregistration file {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(f"Preregistration JSON must be an object, got {type(payload).__name__}.")
    _validate_preregistration_local(payload)
    return payload


def _load_manifest(manifest_path: Path, checkpoints_dir: Path | None) -> list[dict[str, Any]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Checkpoint manifest not found: {manifest_path}")
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in manifest {manifest_path}: {exc}") from exc

    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict):
        entries = None
        for key in ("entries", "checkpoints", "runs", "records"):
            if isinstance(raw.get(key), list):
                entries = raw[key]
                break
        if entries is None:
            raise ValueError(
                f"Manifest {manifest_path} missing 'entries' list; keys={sorted(raw.keys())}"
            )
    else:
        raise ValueError(f"Manifest must be list or dict, got {type(raw).__name__}.")

    if not entries:
        raise ValueError(f"Manifest {manifest_path} contains zero checkpoint entries.")

    resolved_entries: list[dict[str, Any]] = []
    search_roots = [manifest_path.parent]
    if checkpoints_dir is not None:
        search_roots.append(checkpoints_dir)
    search_roots.append(Path.cwd())

    for idx, entry in enumerate(entries):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Manifest entry[{idx}] must be a dict.")
        cond = entry.get("condition")
        if cond not in ALLOWED_CONDITIONS:
            raise ValueError(f"Manifest entry[{idx}] invalid condition {cond!r}.")
        raw_ckpt = entry.get("checkpoint_path")
        if not isinstance(raw_ckpt, str) or not raw_ckpt.strip():
            raise ValueError(f"Manifest entry[{idx}] missing checkpoint_path.")

        cand = Path(raw_ckpt)
        if cand.is_absolute():
            resolved_ckpt = cand
        else:
            resolved_ckpt = manifest_path.parent / cand
            for root in search_roots:
                probe = root / cand
                if probe.exists():
                    resolved_ckpt = probe
                    break
        if not resolved_ckpt.exists():
            raise FileNotFoundError(
                f"Checkpoint path for manifest entry[{idx}] does not exist: {resolved_ckpt}"
            )

        for key in ("run_id", "seed", "step"):
            if key not in entry:
                raise ValueError(f"Manifest entry[{idx}] missing required key {key!r}.")

        copy_entry = dict(entry)
        copy_entry["resolved_checkpoint_path"] = str(resolved_ckpt)
        copy_entry["seed"] = int(entry["seed"])
        copy_entry["step"] = int(entry["step"])
        resolved_entries.append(copy_entry)

    resolved_entries.sort(key=lambda e: (str(e["run_id"]), int(e["step"])))
    return resolved_entries


def _read_jsonl_flexible(path: Path) -> list[Any]:
    try:
        return load_examples_jsonl(path)
    except ValueError:
        records: list[dict[str, Any]] = []
        with path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                obj = json.loads(stripped)
                if not isinstance(obj, dict):
                    raise ValueError(f"Invalid record at {path}:{line_no}")
                records.append(obj)
        return records


def _load_data_slices(
    data_dir: Path,
    requested_slices: Sequence[str],
    *,
    min_samples: int,
) -> dict[str, list[Any]]:
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    loaded: dict[str, list[Any]] = {}
    for slice_name in requested_slices:
        file_path = data_dir / f"{slice_name}.jsonl"
        if file_path.is_file():
            loaded[slice_name] = _read_jsonl_flexible(file_path)

    # Derive carry/no_carry from train/eval if separate files weren't materialized
    if "carry" not in loaded or "no_carry" not in loaded:
        pool: list[Any] = []
        for fallback_split in ("train", "eval", "discovery"):
            fp = data_dir / f"{fallback_split}.jsonl"
            if fp.is_file():
                pool.extend(_read_jsonl_flexible(fp))
        if "carry" not in loaded:
            loaded["carry"] = [
                r
                for r in pool
                if (r.get("has_carry") if isinstance(r, Mapping) else getattr(r, "has_carry", False))
                is True
            ]
        if "no_carry" not in loaded:
            loaded["no_carry"] = [
                r
                for r in pool
                if (r.get("has_carry") if isinstance(r, Mapping) else getattr(r, "has_carry", True))
                is False
            ]

    for slice_name in requested_slices:
        if slice_name not in loaded:
            raise FileNotFoundError(
                f"Required data slice '{slice_name}.jsonl' missing in {data_dir}."
            )
        validate_data_slice(loaded[slice_name], min_samples=min_samples)

    return loaded


def _infer_toy_config_from_state_dict(state_dict: Mapping[str, torch.Tensor]) -> dict[str, int]:
    vocab_size = 64
    d_model = 32
    max_seq_len = 64
    d_mlp = 64
    n_heads = 2

    for k, v in state_dict.items():
        if k.endswith("tok_emb.weight") or k.endswith("embed_tokens.weight") or k.endswith("wte.weight"):
            vocab_size, d_model = int(v.shape[0]), int(v.shape[1])
        elif k.endswith("pos_emb.weight") or k.endswith("wpe.weight"):
            max_seq_len = int(v.shape[0])
        elif k.endswith(("mlp.fc1.weight", "mlp.up_proj.weight", "mlp.w_in.weight", "mlp.c_fc.weight")):
            d_mlp = int(v.shape[0])

    layer_ids: set[int] = set()
    for k in state_dict:
        parts = k.split(".")
        for i in range(len(parts) - 1):
            if parts[i] in ("blocks", "layers", "h") and parts[i + 1].isdigit():
                layer_ids.add(int(parts[i + 1]))
    n_layers = (max(layer_ids) + 1) if layer_ids else 2
    d_head = max(1, d_model // n_heads)
    return {
        "vocab_size": vocab_size,
        "d_model": d_model,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_head": d_head,
        "d_mlp": d_mlp,
        "max_seq_len": max_seq_len,
    }


def _try_external_toy_loader(
    ckpt_path: Path,
    payload: Mapping[str, Any],
    device: str,
) -> tuple[nn.Module, Any] | None:
    for mod_name in ("aaai_rlvr_llc.pilot", "aaai_rlvr_llc.training"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue

        for fn_name in ("load_toy_checkpoint", "load_checkpoint", "load_model_and_tokenizer"):
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                try:
                    loaded = fn(ckpt_path, device=device)
                    if isinstance(loaded, tuple) and len(loaded) >= 2 and isinstance(loaded[0], nn.Module):
                        return loaded[0], loaded[1]
                except Exception:
                    pass

        for cls_name in ("ToyTransformer", "ToyCausalLM", "SmallTransformer"):
            cls = getattr(mod, cls_name, None)
            if cls is not None and isinstance(cls, type) and issubclass(cls, nn.Module):
                state = payload.get("model_state_dict") or payload.get("state_dict")
                mcfg = payload.get("model_config") or payload.get("config") or {}
                if isinstance(state, Mapping) and isinstance(mcfg, Mapping):
                    for ctor_kwargs in (mcfg, {"config": mcfg}):
                        try:
                            model = cls(**ctor_kwargs)
                            model.load_state_dict(state, strict=True)
                            model.to(device)
                            vocab_size = int(mcfg.get("vocab_size", 64))
                            tok = payload.get("tokenizer") or ToyCharTokenizer(
                                vocab_size=vocab_size,
                                char_to_id=payload.get("char_to_id") or payload.get("vocab"),
                            )
                            return model, tok
                        except Exception:
                            continue
    return None


def load_checkpoint_and_tokenizer(
    checkpoint_path: str | Path,
    *,
    cfg: Mapping[str, Any] | None = None,
    device: str = "cpu",
    torch_dtype: torch.dtype = torch.float32,
    hf_cache_dir: str | Path | None = None,
) -> tuple[nn.Module, Any, int]:
    """Load either an HF causal LM directory or a toy/smoke ``.pt`` checkpoint."""
    ckpt_path = Path(checkpoint_path)

    # Case A: HuggingFace directory (or model.safetensors inside an HF directory)
    if ckpt_path.is_file() and ckpt_path.suffix == ".safetensors" and (ckpt_path.parent / "config.json").is_file():
        ckpt_path = ckpt_path.parent
    if ckpt_path.is_dir() and (ckpt_path / "config.json").is_file():
        from transformers import AutoModelForCausalLM, AutoTokenizer

        cache_kw: dict[str, Any] = {}
        if hf_cache_dir is not None:
            cache_kw["cache_dir"] = str(hf_cache_dir)
        tokenizer = AutoTokenizer.from_pretrained(str(ckpt_path), **cache_kw)
        if tokenizer.eos_token_id is None:
            raise ValueError(f"HF tokenizer at {ckpt_path} has no eos_token_id.")
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            str(ckpt_path),
            torch_dtype=torch_dtype,
            **cache_kw,
        )
        model.to(device)
        model.eval()
        return model, tokenizer, int(tokenizer.eos_token_id)

    # Case B: PyTorch .pt/.pth checkpoint
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(payload, nn.Module):
        payload.to(device=device, dtype=torch_dtype)
        payload.eval()
        vsize = getattr(getattr(payload, "config", None), "vocab_size", 64)
        tok = ToyCharTokenizer(vocab_size=int(vsize))
        return payload, tok, tok.eos_token_id

    if not isinstance(payload, Mapping):
        raise ValueError(f"Unsupported checkpoint payload type at {ckpt_path}: {type(payload).__name__}.")

    ext = _try_external_toy_loader(ckpt_path, payload, device)
    if ext is not None:
        model, tok = ext
        model.to(device=device, dtype=torch_dtype)
        model.eval()
        eos_id = int(getattr(tok, "eos_token_id", 1))
        return model, tok, eos_id

    if "model_state_dict" in payload and isinstance(payload["model_state_dict"], Mapping):
        state_dict = payload["model_state_dict"]
    elif "state_dict" in payload and isinstance(payload["state_dict"], Mapping):
        state_dict = payload["state_dict"]
    elif all(isinstance(v, torch.Tensor) for v in payload.values()):
        state_dict = payload
    else:
        raise ValueError(f"Checkpoint {ckpt_path} does not contain a recognizable state_dict.")

    inferred = _infer_toy_config_from_state_dict(state_dict)
    raw_mcfg = payload.get("model_config") or payload.get("config") or (cfg or {}).get("model") or {}
    if not isinstance(raw_mcfg, Mapping):
        raw_mcfg = {}

    vocab_size = int(raw_mcfg.get("vocab_size", inferred["vocab_size"]))
    d_model = int(raw_mcfg.get("d_model", inferred["d_model"]))
    n_layers = int(raw_mcfg.get("n_layers", inferred["n_layers"]))
    n_heads = int(raw_mcfg.get("n_heads", inferred["n_heads"]))
    d_head = int(raw_mcfg.get("d_head", max(1, d_model // max(1, n_heads))))
    d_mlp = int(raw_mcfg.get("d_mlp", inferred["d_mlp"]))
    max_seq_len = int(raw_mcfg.get("max_seq_len", inferred["max_seq_len"]))

    model = ToyCausalLM(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_head=d_head,
        d_mlp=d_mlp,
        max_seq_len=max_seq_len,
    )
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    matched_count = len(model.state_dict()) - len(missing_keys)
    if matched_count == 0:
        raise ValueError(
            f"Checkpoint {ckpt_path} state_dict keys did not match ToyCausalLM "
            f"(unexpected={unexpected_keys[:5]})."
        )

    model.to(device=device, dtype=torch_dtype)
    model.eval()

    tok_cfg = payload.get("tokenizer_config") if isinstance(payload.get("tokenizer_config"), Mapping) else {}
    eos_id = int(payload.get("eos_token_id", tok_cfg.get("eos_token_id", 1)))
    pad_id = int(payload.get("pad_token_id", tok_cfg.get("pad_token_id", 0)))
    tok = ToyCharTokenizer(
        vocab_size=vocab_size,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
        char_to_id=payload.get("char_to_id") or payload.get("vocab"),
    )
    return model, tok, tok.eos_token_id


def _select_candidate_components(
    model: nn.Module,
    outputs_dir: Path,
    max_components: int,
) -> list[str]:
    model_comps = enumerate_model_components(model)
    model_comp_set = set(model_comps)

    # Prioritize components present in causal_results so (run_id, component_id, step) aligns in Phase 5
    causal_comps: list[str] = []
    causal_jsonl = outputs_dir / "causal_results.jsonl"
    causal_parquet = outputs_dir / "causal_results.parquet"
    if causal_jsonl.is_file():
        with causal_jsonl.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                rec = json.loads(stripped)
                if not rec.get("is_random_control") and rec.get("metric_type") != "eap":
                    cid = rec.get("component_id")
                    if isinstance(cid, str) and cid in model_comp_set and cid not in causal_comps:
                        causal_comps.append(cid)
    elif causal_parquet.is_file():
        table = pq.read_table(causal_parquet)
        for rec in table.to_pylist():
            if not rec.get("is_random_control") and rec.get("metric_type") != "eap":
                cid = rec.get("component_id")
                if isinstance(cid, str) and cid in model_comp_set and cid not in causal_comps:
                    causal_comps.append(cid)

    ordered: list[str] = list(causal_comps)
    for cid in model_comps:
        if cid not in ordered:
            ordered.append(cid)

    # Ensure at least one head and one MLP are included within budget if available
    selected = ordered[:max_components]
    if max_components >= 2:
        has_head = any(".H" in c for c in selected)
        has_mlp = any(c.endswith(".MLP") for c in selected)
        if not has_head:
            head_cand = next((c for c in ordered if ".H" in c), None)
            if head_cand is not None:
                selected[-1] = head_cand
        if not has_mlp:
            mlp_cand = next((c for c in ordered if c.endswith(".MLP")), None)
            if mlp_cand is not None:
                selected[-1] = mlp_cand
    return selected


def _write_llc_outputs(
    records: Sequence[Mapping[str, Any]],
    outputs_dir: Path,
    summary: Mapping[str, Any],
) -> tuple[Path, Path]:
    outputs_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = outputs_dir / "llc_results.jsonl"
    parquet_path = outputs_dir / "llc_results.parquet"
    diag_summary_path = outputs_dir / "llc_diagnostics_summary.json"

    with jsonl_path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(dict(rec), sort_keys=False))
            handle.write("\n")

    table = pa.Table.from_pylist(list(records), schema=LLC_ARROW_SCHEMA)
    pq.write_table(table, parquet_path)

    diag_summary_path.write_text(
        json.dumps(dict(summary), indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return jsonl_path, parquet_path


def _resolve_device_and_dtype(cfg: Mapping[str, Any]) -> tuple[str, torch.dtype]:
    raw_dev = str(cfg.get("device", "auto")).strip().lower()
    raw_dtype = str(cfg.get("dtype", "auto")).strip().lower()

    if raw_dev == "cpu":
        return "cpu", select_torch_dtype(raw_dtype, cuda_available=False)
    if raw_dev == "auto":
        dev = recommend_device(prefer_bf16=True)
        is_cuda = dev.startswith("cuda")
        return dev, select_torch_dtype(raw_dtype, cuda_available=is_cuda)

    assert_supported_gpu(allow_cpu=False)
    return raw_dev, select_torch_dtype(raw_dtype, cuda_available=True)


def run_llc_pipeline(
    config_path_or_dict: str | Path | Mapping[str, Any],
    *,
    preregistration_override: str | Path | None = None,
    manifest_override: str | Path | None = None,
    outputs_dir_override: str | Path | None = None,
    data_dir_override: str | Path | None = None,
    seed_override: int | None = None,
) -> list[dict[str, Any]]:
    """Run full M5 refined LLC pipeline across checkpoints, objectives, refinements & slices."""
    if isinstance(config_path_or_dict, Mapping):
        cfg: dict[str, Any] = dict(config_path_or_dict)
    else:
        cfg_path = Path(config_path_or_dict)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"LLC config file not found: {cfg_path}")
        loaded_yaml = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
        if not isinstance(loaded_yaml, Mapping):
            raise ValueError(f"LLC config {cfg_path} must be a YAML mapping.")
        cfg = dict(loaded_yaml)

    paths_cfg = cfg.get("paths") or {}
    if not isinstance(paths_cfg, Mapping):
        raise ValueError("Config 'paths' must be a mapping.")

    prereg_path = Path(
        preregistration_override
        if preregistration_override is not None
        else paths_cfg.get("preregistration_path", "artifacts/preregistration.json")
    )
    manifest_path = Path(
        manifest_override
        if manifest_override is not None
        else paths_cfg.get("manifest_path", "checkpoints/manifest.json")
    )
    outputs_dir = Path(
        outputs_dir_override
        if outputs_dir_override is not None
        else paths_cfg.get("outputs_dir", "outputs")
    )
    data_dir = Path(
        data_dir_override
        if data_dir_override is not None
        else paths_cfg.get("data_dir", "data")
    )
    checkpoints_dir = (
        Path(paths_cfg["checkpoints_dir"]) if paths_cfg.get("checkpoints_dir") else None
    )
    hf_cache_dir = paths_cfg.get("hf_cache_dir")

    prereg = _load_preregistration(prereg_path)
    manifest_entries = _load_manifest(manifest_path, checkpoints_dir)

    objectives = list(cfg.get("objectives", ["regret", "nll"]))
    if not objectives:
        raise ValueError("Config 'objectives' cannot be empty.")
    refinements = list(cfg.get("refinements", ["whole", "wrLLC", "drLLC", "wdrLLC"]))
    data_slices_cfg = list(cfg.get("data_slices", ["train", "related", "carry", "no_carry"]))
    min_slice_samples = int(cfg.get("min_slice_samples", 2))
    slices_data = _load_data_slices(data_dir, data_slices_cfg, min_samples=min_slice_samples)

    sgld_cfg = dict(cfg.get("sgld") or {})
    use_prereg_precedence = bool(cfg.get("preregistration_precedence", True))
    prereg_sgld = prereg["sgld_calibration"]

    obj_hparams: dict[str, dict[str, Any]] = {}
    for obj in objectives:
        base_obj = dict(sgld_cfg.get(obj) or {})
        if use_prereg_precedence and obj in prereg_sgld:
            for k in ("lr", "n_beta", "gamma", "num_chains", "burnin", "draws"):
                if k in prereg_sgld[obj]:
                    base_obj[k] = prereg_sgld[obj][k]
        base_obj.setdefault("num_chains", int(sgld_cfg.get("num_chains", 4)))
        base_obj.setdefault("burnin", int(base_obj.get("burnin", sgld_cfg.get("num_burnin_steps", 10))))
        base_obj.setdefault("draws", int(base_obj.get("draws", sgld_cfg.get("num_draws", 20))))
        base_obj.setdefault(
            "num_steps_bw_draws", int(sgld_cfg.get("num_steps_bw_draws", 1))
        )
        obj_hparams[obj] = base_obj

    if "nll" in obj_hparams and "regret" in obj_hparams:
        validate_sgld_objective_calibration(
            nll_cfg=obj_hparams["nll"],
            regret_cfg=obj_hparams["regret"],
            require_separate_calibration=False,
        )

    nbeta0_threshold = float(
        prereg_sgld["nbeta0_separation_threshold"]
        if use_prereg_precedence
        else sgld_cfg.get("nbeta0_separation_threshold", 0.05)
    )
    max_chain_cv = float(
        prereg_sgld["max_chain_cv"]
        if use_prereg_precedence
        else sgld_cfg.get("max_chain_cv", 0.5)
    )
    min_chains = int(sgld_cfg.get("min_chains", 2))
    stationarity_max_drift_z = float(sgld_cfg.get("stationarity_max_drift_z", 2.5))
    stationarity_max_r2 = float(sgld_cfg.get("stationarity_max_r2_with_drift", 0.85))
    stationarity_max_rel_shift = float(sgld_cfg.get("stationarity_max_rel_half_shift", 0.10))
    gamma_sweep_min_spearman = float(sgld_cfg.get("gamma_sweep_min_spearman", 0.8))

    batch_size = int(sgld_cfg.get("batch_size", 8))
    max_eval_batches = int(sgld_cfg.get("max_eval_batches", 4))
    raw_gamma_grid = [float(g) for g in sgld_cfg.get("gamma_grid", [10.0, 50.0, 200.0])]
    base_seed = int(seed_override if seed_override is not None else cfg.get("seed", 42))
    backend = str(cfg.get("backend", "pytorch"))
    cp_rule = prereg["change_point_rule"]["llc"]
    max_candidate_components = int(prereg["budgets"]["max_candidate_components"])

    device, torch_dtype = _resolve_device_and_dtype(cfg)

    # Probe first checkpoint to enumerate model components consistently across all checkpoints
    first_model, _first_tok, _first_eos = load_checkpoint_and_tokenizer(
        manifest_entries[0]["resolved_checkpoint_path"],
        cfg=cfg,
        device="cpu",
        torch_dtype=torch.float32,
        hf_cache_dir=hf_cache_dir,
    )
    selected_components = _select_candidate_components(
        first_model, outputs_dir, max_candidate_components
    )
    valid_component_set = set(enumerate_model_components(first_model)) | set(selected_components)
    del first_model

    # Build refinement schedule: (refinement, component_id, data_slice)
    default_slice = "train" if "train" in slices_data else data_slices_cfg[0]
    eval_specs: list[tuple[str, str | None, str]] = []
    if "whole" in refinements:
        eval_specs.append(("whole", None, default_slice))
    if "wrLLC" in refinements:
        for cid in selected_components:
            eval_specs.append(("wrLLC", cid, default_slice))
    if "drLLC" in refinements:
        for sl in data_slices_cfg:
            eval_specs.append(("drLLC", None, sl))
    if "wdrLLC" in refinements:
        for cid in selected_components:
            for sl in data_slices_cfg:
                eval_specs.append(("wdrLLC", cid, sl))

    for ref, cid, sl in eval_specs:
        validate_refinement_spec(
            refinement=ref,
            component_id=cid,
            data_slice=sl,
            valid_components=valid_component_set,
            valid_slices=set(data_slices_cfg),
        )

    # Store per-record intermediate SGLD results keyed by trajectory for gamma-sweep assembly
    raw_items: list[dict[str, Any]] = []
    encoded_slice_cache: dict[tuple[Any, str], list[dict[str, torch.Tensor]]] = {}

    def _tokenizer_cache_id(tok: Any, eos_id: int) -> tuple[Any, ...]:
        if isinstance(tok, ToyCharTokenizer):
            return ("toy", tok.vocab_size, eos_id, tuple(sorted(tok._char_to_id.items())))
        return ("hf", getattr(tok, "name_or_path", type(tok).__qualname__), eos_id, getattr(tok, "vocab_size", None))

    for entry in manifest_entries:
        ckpt_path = entry["resolved_checkpoint_path"]
        model, tokenizer, eos_token_id = load_checkpoint_and_tokenizer(
            ckpt_path,
            cfg=cfg,
            device=device,
            torch_dtype=torch_dtype,
            hf_cache_dir=hf_cache_dir,
        )
        max_seq_len = getattr(getattr(model, "config", None), "max_seq_len", None)

        tok_cache_key = _tokenizer_cache_id(tokenizer, eos_token_id)
        for slice_name in data_slices_cfg:
            if (tok_cache_key, slice_name) not in encoded_slice_cache:
                encoded_slice_cache[(tok_cache_key, slice_name)] = encode_examples_to_batches(
                    slices_data[slice_name],
                    tokenizer,
                    batch_size=batch_size,
                    max_seq_len=max_seq_len,
                    device=device,
                    eos_token_id=eos_token_id,
                )

        # Pre-resolve component targets for this model
        comp_targets: dict[str, tuple[list[str], dict[str, torch.Tensor] | None]] = {}
        for cid in selected_components:
            comp_targets[cid] = resolve_component_targets(model, cid)

        for obj in objectives:
            hp = obj_hparams[obj]
            lr = float(hp["lr"])
            n_beta = float(hp["n_beta"])
            gamma = float(hp["gamma"])
            num_chains = int(hp["num_chains"])
            burnin = int(hp["burnin"])
            draws = int(hp["draws"])
            thin = int(hp["num_steps_bw_draws"])

            gamma_grid = sorted({float(g) for g in raw_gamma_grid} | {gamma})
            if len(gamma_grid) < 2:
                gamma_grid = sorted({gamma, gamma * 2.0})

            for ref, cid, sl in eval_specs:
                batches = encoded_slice_cache[(tok_cache_key, sl)]
                step_fn, eval_fn = build_objective_loss_fn(
                    batches,
                    objective=obj,  # type: ignore[arg-type]
                    eos_token_id=eos_token_id,
                    max_eval_batches=max_eval_batches,
                )
                eval_seed = _deterministic_seed(
                    base_seed, entry["run_id"], entry["step"], obj, ref, cid, sl
                )

                def _run_one(
                    *,
                    eff_nbeta: float,
                    eff_gamma: float,
                    eff_chains: int,
                    eff_seed: int,
                ) -> SGLDResult:
                    if cid is None:
                        return run_sgld_chains(
                            model=model,
                            loss_fn=step_fn,
                            eval_loss_fn=eval_fn,
                            lr=lr,
                            n_beta=eff_nbeta,
                            gamma=eff_gamma,
                            num_chains=eff_chains,
                            burnin=burnin,
                            draws=draws,
                            num_steps_bw_draws=thin,
                            seed=eff_seed,
                            backend=backend,  # type: ignore[arg-type]
                            fallback_to_pytorch=bool(cfg.get("devinterp_fallback_to_pytorch", True)),
                            raise_on_divergence=False,
                        )
                    prefixes, masks = comp_targets[cid]
                    return run_wrllc_sgld_chains(
                        model=model,
                        loss_fn=step_fn,
                        eval_loss_fn=eval_fn,
                        target_param_prefixes=prefixes,
                        param_masks=masks,
                        lr=lr,
                        n_beta=eff_nbeta,
                        gamma=eff_gamma,
                        num_chains=eff_chains,
                        burnin=burnin,
                        draws=draws,
                        num_steps_bw_draws=thin,
                        seed=eff_seed,
                        backend=backend,  # type: ignore[arg-type]
                        raise_on_divergence=False,
                    )

                active_res = _run_one(
                    eff_nbeta=n_beta,
                    eff_gamma=gamma,
                    eff_chains=num_chains,
                    eff_seed=eval_seed,
                )
                nbeta0_res = _run_one(
                    eff_nbeta=0.0,
                    eff_gamma=gamma,
                    eff_chains=min(2, num_chains),
                    eff_seed=eval_seed + 7919,
                )

                # Run gamma sweep for this checkpoint
                sweep_by_gamma: dict[float, float] = {}
                for g_val in gamma_grid:
                    if math.isclose(g_val, gamma, rel_tol=1e-12, abs_tol=1e-15):
                        sweep_by_gamma[g_val] = active_res.llc_mean
                    else:
                        g_res = _run_one(
                            eff_nbeta=n_beta,
                            eff_gamma=g_val,
                            eff_chains=min(2, num_chains),
                            eff_seed=eval_seed + int(g_val * 17),
                        )
                        sweep_by_gamma[g_val] = g_res.llc_mean

                raw_items.append(
                    {
                        "run_id": str(entry["run_id"]),
                        "condition": str(entry["condition"]),
                        "seed": int(entry["seed"]),
                        "step": int(entry["step"]),
                        "objective": str(obj),
                        "refinement": str(ref),
                        "component_id": cid,
                        "data_slice": str(sl),
                        "active_res": active_res,
                        "nbeta0_mean_loss": nbeta0_res.active_mean_loss,
                        "burnin": burnin,
                        "sweep_by_gamma": sweep_by_gamma,
                        "gamma_grid": gamma_grid,
                    }
                )

        del model

    # Group trajectories to evaluate gamma-sweep rank consistency across checkpoints
    traj_indices: dict[tuple[str, str, str, str | None, str], list[int]] = {}
    for idx, item in enumerate(raw_items):
        key = (
            item["run_id"],
            item["objective"],
            item["refinement"],
            item["component_id"],
            item["data_slice"],
        )
        traj_indices.setdefault(key, []).append(idx)

    records: list[dict[str, Any]] = [{} for _ in raw_items]
    for _key, idxs in traj_indices.items():
        sorted_idxs = sorted(idxs, key=lambda i: int(raw_items[i]["step"]))
        gamma_grid = raw_items[sorted_idxs[0]]["gamma_grid"]
        gamma_sweep_llcs: dict[float, list[float]] = {
            float(g): [float(raw_items[i]["sweep_by_gamma"][float(g)]) for i in sorted_idxs]
            for g in gamma_grid
        }
        for i in sorted_idxs:
            item = raw_items[i]
            res: SGLDResult = item["active_res"]
            if res.diverged:
                diag = {
                    "nbeta0_passed": False,
                    "stationarity_passed": False,
                    "gamma_sweep_consistent": False,
                    "conclusive": False,
                }
                llc_mean = 0.0
                llc_std = 0.0
                per_chain = [0.0 for _ in res.per_chain_llc] or [0.0]
            else:
                diag = run_llc_diagnostics(
                    per_chain_llc=res.per_chain_llc,
                    loss_traces=res.loss_traces,
                    nbeta0_mean_loss=item["nbeta0_mean_loss"],
                    active_mean_loss=res.active_mean_loss,
                    gamma_sweep_llcs=gamma_sweep_llcs,
                    nbeta0_separation_threshold=nbeta0_threshold,
                    max_chain_cv=max_chain_cv,
                    burnin_steps=item["burnin"],
                    min_chains=min_chains,
                    stationarity_max_drift_z=stationarity_max_drift_z,
                    stationarity_max_r2_with_drift=stationarity_max_r2,
                    stationarity_max_rel_half_shift=stationarity_max_rel_shift,
                    gamma_sweep_min_spearman=gamma_sweep_min_spearman,
                )
                llc_mean = float(res.llc_mean)
                llc_std = float(res.llc_std)
                per_chain = [float(x) for x in res.per_chain_llc]

            records[i] = {
                "run_id": item["run_id"],
                "condition": item["condition"],
                "seed": item["seed"],
                "step": item["step"],
                "objective": item["objective"],
                "refinement": item["refinement"],
                "component_id": item["component_id"],
                "data_slice": item["data_slice"],
                "llc_mean": llc_mean,
                "llc_std": llc_std,
                "per_chain_llc": per_chain,
                "nbeta0_passed": bool(diag["nbeta0_passed"]),
                "stationarity_passed": bool(diag["stationarity_passed"]),
                "gamma_sweep_consistent": bool(diag["gamma_sweep_consistent"]),
                "conclusive": bool(diag["conclusive"]),
                "change_detected": False,
            }

    final_records = detect_llc_change_points(records, cp_rule)
    diag_summary = {
        "total_records": len(final_records),
        "conclusive_count": sum(1 for r in final_records if r["conclusive"]),
        "inconclusive_count": sum(1 for r in final_records if not r["conclusive"]),
        "change_detected_count": sum(1 for r in final_records if r["change_detected"]),
        "objectives": objectives,
        "refinements": refinements,
        "data_slices": data_slices_cfg,
        "selected_components": selected_components,
        "preregistration_precedence": use_prereg_precedence,
    }
    _write_llc_outputs(final_records, outputs_dir, diag_summary)
    return final_records


__all__ = [
    "LLC_ARROW_SCHEMA",
    "ToyCausalLM",
    "load_checkpoint_and_tokenizer",
    "run_llc_pipeline",
]
