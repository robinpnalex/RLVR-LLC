"""Dual-backbone SFT & GRPO trainers, ToySmokeCausalLM, and checkpoint loaders."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
import random
import re
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from aaai_rlvr_llc.data.verifier import verify_answer
from aaai_rlvr_llc.env.guards import (
    ALLOWED_REMOTE_PREFIX,
    assert_not_ssh_config,
    assert_supported_gpu,
    recommend_device,
    select_torch_dtype,
    validate_remote_path,
)
from aaai_rlvr_llc.training.manifest import compute_file_sha256

_DEFAULT_SMOKE_KEYWORDS: tuple[str, ...] = (
    "Answer: ",
    "Answer:",
    "<digits>",
    "In",
    "base",
    "compute",
    "Output",
    "only",
    "mod",
    "does",
    "produce",
    "any",
    "carry",
    "yes",
    "no",
    "for",
    "or",
    "as",
    ",",
    ".",
    "+",
    "-",
    "(",
    ")",
    "'",
    "?",
    "\n",
    ":",
    "=",
    " ",
)

_TOKENIZE_RE = re.compile(r"Answer: |Answer:|<digits>|[A-Za-z]+|[0-9]|\n|[^\w\s]")


class ToySmokeTokenizer:
    """Deterministic keyword+digit tokenizer fitting M1 arithmetic prompts in <=32 tokens."""

    def __init__(self, vocab_size: int = 64) -> None:
        if vocab_size < 16:
            raise ValueError(f"vocab_size must be >= 16, got {vocab_size}.")

        base_tokens: list[str] = [
            "<PAD>",
            "<BOS>",
            "<EOS>",
            "<UNK>",
            *[str(d) for d in range(10)],
            *_DEFAULT_SMOKE_KEYWORDS,
            *[chr(ord("a") + i) for i in range(20)],
        ]
        if len(base_tokens) < vocab_size:
            for idx in range(len(base_tokens), vocab_size):
                base_tokens.append(f"<EXTRA_{idx}>")
        self.id_to_token: list[str] = base_tokens[:vocab_size]
        self.token_to_id: dict[str, int] = {
            tok: idx for idx, tok in enumerate(self.id_to_token)
        }
        self.vocab_size = len(self.id_to_token)
        self.pad_token = "<PAD>"
        self.bos_token = "<BOS>"
        self.eos_token = "<EOS>"
        self.unk_token = "<UNK>"
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3
        self.padding_side = "right"

    def encode(self, text: str, *, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = [self.bos_token_id] if add_special_tokens else []
        for match in _TOKENIZE_RE.finditer(text):
            piece = match.group(0)
            if piece in self.token_to_id:
                ids.append(self.token_to_id[piece])
            elif piece.isalpha():
                for ch in piece.lower():
                    ids.append(self.token_to_id.get(ch, self.unk_token_id))
            else:
                ids.append(self.token_to_id.get(piece, self.unk_token_id))
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def decode(
        self,
        token_ids: Sequence[int] | torch.Tensor,
        *,
        skip_special_tokens: bool = True,
    ) -> str:
        if isinstance(token_ids, torch.Tensor):
            raw_ids = [int(x) for x in token_ids.detach().cpu().tolist()]
        else:
            raw_ids = [int(x) for x in token_ids]

        special = {self.pad_token_id, self.bos_token_id, self.eos_token_id}
        tokens: list[str] = []
        for tid in raw_ids:
            if skip_special_tokens and tid in special:
                continue
            if 0 <= tid < len(self.id_to_token):
                tokens.append(self.id_to_token[tid])
            elif not skip_special_tokens:
                tokens.append(self.unk_token)

        parts: list[str] = []
        no_space_before = {",", ".", "?", ":", "'", ")", "\n"}
        for tok in tokens:
            if not parts:
                parts.append(tok)
                continue
            prev = parts[-1]
            if (
                prev.endswith((" ", "\n", "'", "("))
                or tok in no_space_before
                or (len(prev) == 1 and prev.isdigit() and len(tok) == 1 and tok.isdigit())
            ):
                parts.append(tok)
            else:
                parts.append(" " + tok)
        return "".join(parts)

    def batch_decode(
        self,
        sequences: Sequence[Sequence[int]] | torch.Tensor,
        *,
        skip_special_tokens: bool = True,
    ) -> list[str]:
        if isinstance(sequences, torch.Tensor):
            rows = sequences.detach().cpu().tolist()
        else:
            rows = list(sequences)
        return [self.decode(row, skip_special_tokens=skip_special_tokens) for row in rows]

    def __call__(
        self,
        texts: str | Sequence[str],
        *,
        padding: bool = True,
        truncation: bool = True,
        max_length: int | None = None,
        return_tensors: str | None = None,
    ) -> dict[str, Any]:
        items = [texts] if isinstance(texts, str) else list(texts)
        encoded = [self.encode(t) for t in items]
        if truncation and max_length is not None:
            encoded = [seq[:max_length] for seq in encoded]
        target_len = max((len(seq) for seq in encoded), default=0) if padding else None

        padded_ids: list[list[int]] = []
        attn_masks: list[list[int]] = []
        for seq in encoded:
            if target_len is None:
                padded_ids.append(seq)
                attn_masks.append([1] * len(seq))
            else:
                pad_len = target_len - len(seq)
                if self.padding_side == "left":
                    padded_ids.append([self.pad_token_id] * pad_len + seq)
                    attn_masks.append([0] * pad_len + [1] * len(seq))
                else:
                    padded_ids.append(seq + [self.pad_token_id] * pad_len)
                    attn_masks.append([1] * len(seq) + [0] * pad_len)

        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor(padded_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attn_masks, dtype=torch.long),
            }
        return {"input_ids": padded_ids, "attention_mask": attn_masks}

    def to_dict(self) -> dict[str, Any]:
        return {"vocab_size": self.vocab_size}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ToySmokeTokenizer":
        return cls(vocab_size=int(data.get("vocab_size", 64)))


class ToyAttentionHead(nn.Module):
    """Single causal attention head with explicit ``q, k, v, o`` linear projections."""

    def __init__(self, d_model: int, d_head: int) -> None:
        super().__init__()
        self.d_head = int(d_head)
        self.q = nn.Linear(d_model, d_head, bias=False)
        self.k = nn.Linear(d_model, d_head, bias=False)
        self.v = nn.Linear(d_model, d_head, bias=False)
        self.o = nn.Linear(d_head, d_model, bias=False)

    def forward(self, x: torch.Tensor, allow_mask: torch.Tensor) -> torch.Tensor:
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        scores = scores.masked_fill(~allow_mask, torch.finfo(scores.dtype).min)
        weights = F.softmax(scores.float(), dim=-1).to(dtype=x.dtype)
        ctx = torch.matmul(weights, v)
        return self.o(ctx)


class ToyMultiHeadAttention(nn.Module):
    """Multi-head causal self-attention summing explicit per-head outputs."""

    def __init__(self, d_model: int, n_heads: int, d_head: int, max_seq_len: int) -> None:
        super().__init__()
        self.heads = nn.ModuleList(
            [ToyAttentionHead(d_model, d_head) for _ in range(n_heads)]
        )
        causal = torch.tril(torch.ones((max_seq_len, max_seq_len), dtype=torch.bool))
        self.register_buffer("causal_mask", causal, persistent=False)

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        causal = self.causal_mask[:seq_len, :seq_len].unsqueeze(0)
        if attention_mask is not None:
            active = attention_mask.bool()
            key_ok = active.unsqueeze(1)
            query_ok = active.unsqueeze(2)
            # Keep self-attention unmasked for pad queries so softmax never divides 0/0.
            allow_mask = causal & (key_ok | (~query_ok))
        else:
            allow_mask = causal.expand(bsz, seq_len, seq_len)

        out = torch.zeros_like(x)
        for head in self.heads:
            out = out + head(x, allow_mask)
        return out


class ToyMLP(nn.Module):
    """Feed-forward MLP block compatible with M4/M5 component prefix hooks."""

    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_mlp)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_mlp, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class ToyTransformerBlock(nn.Module):
    """Pre-LN causal transformer block."""

    def __init__(
        self, d_model: int, n_heads: int, d_head: int, d_mlp: int, max_seq_len: int
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = ToyMultiHeadAttention(d_model, n_heads, d_head, max_seq_len)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = ToyMLP(d_model, d_mlp)

    def forward(
        self, x: torch.Tensor, attention_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = x + self.attn(self.ln1(x), attention_mask=attention_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class ToySmokeCausalLM(nn.Module):
    """Lightweight causal LM with explicit per-head/MLP prefixes for M3/M4/M5."""

    def __init__(
        self,
        *,
        vocab_size: int = 64,
        d_model: int = 32,
        n_layers: int = 2,
        n_heads: int = 2,
        d_head: int = 16,
        d_mlp: int = 64,
        max_seq_len: int = 32,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
    ) -> None:
        super().__init__()
        effective_pos_len = max(int(max_seq_len), 128)
        self.config = SimpleNamespace(
            vocab_size=int(vocab_size),
            d_model=int(d_model),
            n_layers=int(n_layers),
            n_heads=int(n_heads),
            d_head=int(d_head),
            d_mlp=int(d_mlp),
            max_seq_len=int(max_seq_len),
            effective_pos_len=effective_pos_len,
            pad_token_id=int(pad_token_id),
            bos_token_id=int(bos_token_id),
            eos_token_id=int(eos_token_id),
            use_cache=False,
        )
        self.tok_emb = nn.Embedding(int(vocab_size), int(d_model))
        self.pos_emb = nn.Embedding(effective_pos_len, int(d_model))
        self.blocks = nn.ModuleList(
            [
                ToyTransformerBlock(
                    int(d_model),
                    int(n_heads),
                    int(d_head),
                    int(d_mlp),
                    effective_pos_len,
                )
                for _ in range(int(n_layers))
            ]
        )
        self.ln_f = nn.LayerNorm(int(d_model))
        self.lm_head = nn.Linear(int(d_model), int(vocab_size), bias=False)

    def component_param_prefixes(self) -> dict[str, list[str]]:
        """Return M4/M5-compatible parameter name prefixes per head and MLP."""
        prefixes: dict[str, list[str]] = {}
        for layer_idx in range(self.config.n_layers):
            for head_idx in range(self.config.n_heads):
                prefixes[f"L{layer_idx}.H{head_idx}"] = [
                    f"blocks.{layer_idx}.attn.heads.{head_idx}."
                ]
            prefixes[f"L{layer_idx}.MLP"] = [f"blocks.{layer_idx}.mlp."]
        return prefixes

    def gradient_checkpointing_enable(self, *args: Any, **kwargs: Any) -> None:
        return None

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        **kwargs: Any,
    ) -> SimpleNamespace:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        if attention_mask is not None:
            pos_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(
                min=0, max=self.config.effective_pos_len - 1
            )
        else:
            pos_ids = (
                torch.arange(seq_len, device=device)
                .clamp(max=self.config.effective_pos_len - 1)
                .unsqueeze(0)
                .expand(bsz, seq_len)
            )
        x = self.tok_emb(input_ids) + self.pos_emb(pos_ids)
        for block in self.blocks:
            x = block(x, attention_mask=attention_mask)
        logits = self.lm_head(self.ln_f(x))
        return SimpleNamespace(logits=logits)

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        max_new_tokens: int = 12,
        do_sample: bool = True,
        temperature: float = 1.0,
        eos_token_id: int | None = None,
        pad_token_id: int | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        eos_id = self.config.eos_token_id if eos_token_id is None else int(eos_token_id)
        pad_id = self.config.pad_token_id if pad_token_id is None else int(pad_token_id)

        cur_ids = input_ids
        cur_mask = (
            attention_mask
            if attention_mask is not None
            else torch.ones_like(cur_ids, dtype=torch.long)
        )
        bsz = cur_ids.shape[0]
        finished = torch.zeros(bsz, dtype=torch.bool, device=cur_ids.device)
        max_ctx = self.config.effective_pos_len

        for _ in range(int(max_new_tokens)):
            win_ids = cur_ids[:, -max_ctx:]
            win_mask = cur_mask[:, -max_ctx:]
            logits = self(win_ids, attention_mask=win_mask).logits[:, -1, :]
            if do_sample:
                temp = max(float(temperature), 1e-5)
                probs = F.softmax(logits.float() / temp, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)
            else:
                next_tok = logits.argmax(dim=-1)

            prev_finished = finished
            next_tok = torch.where(
                prev_finished,
                torch.full_like(next_tok, pad_id),
                next_tok,
            )
            finished = prev_finished | (next_tok == eos_id)
            cur_ids = torch.cat([cur_ids, next_tok.unsqueeze(1)], dim=1)
            cur_mask = torch.cat(
                [cur_mask, (~prev_finished).long().unsqueeze(1)], dim=1
            )
            if finished.all().item():
                break

        return cur_ids


def configure_hf_cache_env(
    hf_cache_dir: str | Path | None = None,
    *,
    remote_root: str | Path | None = None,
) -> dict[str, str]:
    """Validate storage boundaries and export HuggingFace cache env vars prior to HF calls."""
    if remote_root is not None and str(remote_root).strip():
        remote_p = Path(remote_root)
        assert_not_ssh_config(remote_p)
        resolved_remote = remote_p.expanduser().resolve(strict=False)
        if resolved_remote.is_relative_to(ALLOWED_REMOTE_PREFIX):
            validate_remote_path(resolved_remote, name="remote_root")

    env_updates: dict[str, str] = {}
    if hf_cache_dir is not None and str(hf_cache_dir).strip():
        hf_path = Path(hf_cache_dir).expanduser().resolve(strict=False)
        assert_not_ssh_config(hf_path)
        if remote_root is not None and str(remote_root).strip():
            resolved_remote = Path(remote_root).expanduser().resolve(strict=False)
            if resolved_remote.is_relative_to(ALLOWED_REMOTE_PREFIX):
                validate_remote_path(hf_path, name="hf_cache_dir")

        hub_dir = hf_path / "hub"
        transformers_dir = hf_path / "transformers"
        datasets_dir = hf_path / "datasets"
        for d in (hf_path, hub_dir, transformers_dir, datasets_dir):
            d.mkdir(parents=True, exist_ok=True)

        env_updates = {
            "HF_HOME": str(hf_path),
            "HF_HUB_CACHE": str(hub_dir),
            "TRANSFORMERS_CACHE": str(transformers_dir),
            "HF_DATASETS_CACHE": str(datasets_dir),
        }
        os.environ.update(env_updates)

    return env_updates


def resolve_device_and_dtype(
    device_str: str = "cpu",
    dtype_str: str = "float32",
) -> tuple[torch.device, torch.dtype]:
    """Resolve and guard target device and dtype against ``sm_61`` / CPU ``bf16`` traps."""
    raw_dev = str(device_str).strip() or "cpu"
    if raw_dev == "auto":
        raw_dev = recommend_device(prefer_bf16=True)

    if raw_dev == "cpu":
        dtype = select_torch_dtype(dtype_str, cuda_available=False)
        return torch.device("cpu"), dtype

    if raw_dev.startswith("cuda"):
        idx = int(raw_dev.split(":", 1)[1]) if ":" in raw_dev else 0
        assert_supported_gpu(device_index=idx, allow_cpu=False)
        dtype = select_torch_dtype(dtype_str, device_index=idx)
        return torch.device(f"cuda:{idx}"), dtype

    raise ValueError(f"Unsupported device specification: {device_str!r}")


def load_split_records(path: str | Path) -> list[dict[str, str]]:
    """Load JSONL split records (M1 ``ArithmeticExample`` or plain dict) and normalize answers."""
    in_path = Path(path)
    if not in_path.exists() or not in_path.is_file():
        raise ValueError(f"Required split file does not exist: {in_path}")

    records: list[dict[str, str]] = []
    with in_path.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON in {in_path} at line {line_no}: {exc}"
                ) from exc
            if not isinstance(raw, Mapping):
                raise ValueError(
                    f"Expected JSON object in {in_path} at line {line_no}."
                )
            prompt = raw.get("prompt")
            canonical = raw.get("canonical_answer")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(
                    f"Record at {in_path}:{line_no} missing non-empty 'prompt'."
                )
            if not isinstance(canonical, str) or not canonical.strip():
                raise ValueError(
                    f"Record at {in_path}:{line_no} missing non-empty 'canonical_answer'."
                )
            canon_clean = canonical.strip()
            verifier_answer = (
                canon_clean
                if canon_clean.startswith("Answer: ")
                else f"Answer: {canon_clean}"
            )
            records.append(
                {
                    "id": str(raw.get("id", f"row_{line_no}")),
                    "task_family": str(raw.get("task_family", "")),
                    "prompt": prompt,
                    "canonical_answer": canon_clean,
                    "verifier_answer": verifier_answer,
                }
            )

    if not records:
        raise ValueError(f"Dataset split file is empty: {in_path}")
    return records


def build_backbone_and_tokenizer(
    model_cfg: Mapping[str, Any],
    *,
    device: torch.device,
    dtype: torch.dtype,
    hf_cache_dir: str | Path | None = None,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Construct either ``ToySmokeCausalLM`` or HuggingFace ``AutoModelForCausalLM``."""
    use_toy = bool(model_cfg.get("use_toy_smoke_backbone", False))
    if use_toy:
        vocab_size = int(model_cfg.get("vocab_size", 64))
        d_model = int(model_cfg.get("d_model", 32))
        n_layers = int(model_cfg.get("n_layers", 2))
        n_heads = int(model_cfg.get("n_heads", 2))
        d_head = int(model_cfg.get("d_head", max(1, d_model // n_heads)))
        d_mlp = int(model_cfg.get("d_mlp", d_model * 2))
        max_seq_len = int(model_cfg.get("max_seq_len", 32))

        tokenizer = ToySmokeTokenizer(vocab_size=vocab_size)
        model = ToySmokeCausalLM(
            vocab_size=tokenizer.vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            n_heads=n_heads,
            d_head=d_head,
            d_mlp=d_mlp,
            max_seq_len=max_seq_len,
            pad_token_id=tokenizer.pad_token_id,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        ).to(device=device, dtype=dtype)
        meta = {
            "backbone_type": "toy_smoke",
            "model_config": {
                "vocab_size": tokenizer.vocab_size,
                "d_model": d_model,
                "n_layers": n_layers,
                "n_heads": n_heads,
                "d_head": d_head,
                "d_mlp": d_mlp,
                "max_seq_len": max_seq_len,
            },
            "tokenizer_config": tokenizer.to_dict(),
        }
        return model, tokenizer, meta

    configure_hf_cache_env(hf_cache_dir)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_name = str(model_cfg["name_or_path"])
    cache_arg = str(hf_cache_dir) if hf_cache_dir else None

    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir=cache_arg)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "<|pad|>"})

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        cache_dir=cache_arg,
    )
    if len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
        model.resize_token_embeddings(len(tokenizer))
    model = model.to(device=device)

    if bool(model_cfg.get("gradient_checkpointing", False)) and hasattr(
        model, "gradient_checkpointing_enable"
    ):
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False

    meta = {
        "backbone_type": "huggingface",
        "name_or_path": model_name,
        "max_seq_len": int(model_cfg.get("max_seq_len", 128)),
    }
    return model, tokenizer, meta


def save_backbone_checkpoint(
    model: nn.Module,
    tokenizer: Any,
    ckpt_target: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save checkpoint and always return a concrete **file** path (for SHA-256 & M4/M5)."""
    target = Path(ckpt_target)
    target.parent.mkdir(parents=True, exist_ok=True)
    meta_dict = dict(metadata) if metadata is not None else {}

    if isinstance(model, ToySmokeCausalLM):
        file_path = target if target.suffix == ".pt" else target.with_suffix(".pt")
        cpu_state = {
            k: v.detach().cpu().clone() for k, v in model.state_dict().items()
        }
        payload = {
            "format": "aaai_rlvr_llc_v1",
            "backbone_type": "toy_smoke",
            "model_config": {
                "vocab_size": model.config.vocab_size,
                "d_model": model.config.d_model,
                "n_layers": model.config.n_layers,
                "n_heads": model.config.n_heads,
                "d_head": model.config.d_head,
                "d_mlp": model.config.d_mlp,
                "max_seq_len": model.config.max_seq_len,
                "pad_token_id": model.config.pad_token_id,
                "bos_token_id": model.config.bos_token_id,
                "eos_token_id": model.config.eos_token_id,
            },
            "tokenizer_config": (
                tokenizer.to_dict()
                if hasattr(tokenizer, "to_dict")
                else {"vocab_size": model.config.vocab_size}
            ),
            "state_dict": cpu_state,
            "metadata": meta_dict,
        }
        torch.save(payload, file_path)
        return file_path

    # HuggingFace checkpoint: save into directory and return concrete weight file path
    ckpt_dir = target.with_suffix("") if target.suffix else target
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ckpt_dir, safe_serialization=True)
    tokenizer.save_pretrained(ckpt_dir)
    (ckpt_dir / "aaai_meta.json").write_text(
        json.dumps(meta_dict, indent=2, sort_keys=True),
        encoding="utf-8",
    )

    for candidate_name in ("model.safetensors", "pytorch_model.bin"):
        cand = ckpt_dir / candidate_name
        if cand.is_file():
            return cand
    safetensor_shards = sorted(ckpt_dir.glob("*.safetensors"))
    if safetensor_shards:
        return safetensor_shards[0]
    bin_shards = sorted(ckpt_dir.glob("*.bin"))
    if bin_shards:
        return bin_shards[0]
    raise RuntimeError(
        f"HuggingFace save_pretrained in {ckpt_dir} did not emit a weight file."
    )


def load_backbone_from_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str | torch.device = "cpu",
    dtype: torch.dtype | None = None,
    hf_cache_dir: str | Path | None = None,
    gradient_checkpointing: bool = False,
) -> tuple[nn.Module, Any, dict[str, Any]]:
    """Shared M3/M4/M5 loader accepting either a ``.pt`` bundle or HF weight file/dir."""
    path = Path(checkpoint_path)
    target_device = torch.device(device) if isinstance(device, str) else device
    target_dtype = torch.float32 if dtype is None else dtype

    if path.is_file() and path.suffix == ".pt":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(payload, Mapping) or payload.get("backbone_type") != "toy_smoke":
            raise ValueError(f"Unsupported .pt checkpoint payload at {path}.")
        mcfg = dict(payload["model_config"])
        tcfg = dict(payload.get("tokenizer_config", {"vocab_size": mcfg["vocab_size"]}))
        tokenizer = ToySmokeTokenizer.from_dict(tcfg)
        model = ToySmokeCausalLM(**mcfg)
        model.load_state_dict(payload["state_dict"], strict=True)
        model = model.to(device=target_device, dtype=target_dtype)
        return model, tokenizer, dict(payload.get("metadata", {}))

    ckpt_dir = path.parent if path.is_file() else path
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    configure_hf_cache_env(hf_cache_dir)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir))
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(str(ckpt_dir), torch_dtype=target_dtype)
    model = model.to(device=target_device)

    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        if hasattr(model, "config"):
            model.config.use_cache = False

    meta_path = ckpt_dir / "aaai_meta.json"
    meta = (
        json.loads(meta_path.read_text(encoding="utf-8"))
        if meta_path.is_file()
        else {}
    )
    return model, tokenizer, meta


def _build_optimizer(
    model: nn.Module,
    lr: float,
    *,
    use_8bit_adam: bool = True,
) -> torch.optim.Optimizer:
    params = [p for p in model.parameters() if p.requires_grad]
    is_cuda = any(p.is_cuda for p in params)
    if use_8bit_adam and is_cuda:
        try:
            import bitsandbytes as bnb  # type: ignore[import-not-found]

            return bnb.optim.AdamW8bit(params, lr=float(lr))
        except Exception:
            pass
    return torch.optim.AdamW(params, lr=float(lr))


def _encode_text(tokenizer: Any, text: str) -> list[int]:
    if isinstance(tokenizer, ToySmokeTokenizer):
        return tokenizer.encode(text, add_special_tokens=False)
    return list(tokenizer.encode(text, add_special_tokens=False))


def _decode_ids(tokenizer: Any, token_ids: Sequence[int]) -> str:
    if isinstance(tokenizer, ToySmokeTokenizer):
        return tokenizer.decode(token_ids, skip_special_tokens=True)
    return str(tokenizer.decode(list(token_ids), skip_special_tokens=True))


def _get_model_max_seq_len(model: nn.Module, tokenizer: Any, fallback: int = 128) -> int:
    cfg = getattr(model, "config", None)
    for attr in ("max_seq_len", "max_position_embeddings", "n_positions"):
        val = getattr(cfg, attr, None)
        if isinstance(val, int) and val > 0:
            return val
    tok_max = getattr(tokenizer, "model_max_length", None)
    if isinstance(tok_max, int) and 0 < tok_max < 100_000:
        return tok_max
    return fallback


def _left_pad_batch(
    sequences: Sequence[Sequence[int]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_len = max(len(seq) for seq in sequences)
    bsz = len(sequences)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    for row_idx, seq in enumerate(sequences):
        seq_len = len(seq)
        if seq_len > 0:
            input_ids[row_idx, max_len - seq_len :] = torch.tensor(
                seq, dtype=torch.long, device=device
            )
            attn_mask[row_idx, max_len - seq_len :] = 1
    return input_ids, attn_mask


def _right_pad_sft_batch(
    input_seqs: Sequence[Sequence[int]],
    label_seqs: Sequence[Sequence[int]],
    pad_token_id: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_len = max(len(seq) for seq in input_seqs)
    bsz = len(input_seqs)
    input_ids = torch.full((bsz, max_len), pad_token_id, dtype=torch.long, device=device)
    attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
    labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)
    for row_idx, (inp, lbl) in enumerate(zip(input_seqs, label_seqs)):
        seq_len = len(inp)
        input_ids[row_idx, :seq_len] = torch.tensor(inp, dtype=torch.long, device=device)
        attn_mask[row_idx, :seq_len] = 1
        labels[row_idx, :seq_len] = torch.tensor(lbl, dtype=torch.long, device=device)
    return input_ids, attn_mask, labels


def _extract_terminated_completions(
    comp_ids: torch.Tensor,
    eos_token_id: int,
    tokenizer: Any,
) -> tuple[torch.Tensor, list[str], list[bool]]:
    """Mask completion tokens up to and including the first EOS token (safe if pad == eos)."""
    bsz, comp_len = comp_ids.shape
    mask = torch.zeros((bsz, comp_len), dtype=torch.bool, device=comp_ids.device)
    texts: list[str] = []
    terminated_flags: list[bool] = []
    comp_cpu = comp_ids.detach().cpu().tolist()

    for row_idx, row in enumerate(comp_cpu):
        eos_pos: int | None = None
        for pos, tok in enumerate(row):
            if int(tok) == int(eos_token_id):
                eos_pos = pos
                break
        if eos_pos is not None:
            mask[row_idx, : eos_pos + 1] = True
            texts.append(_decode_ids(tokenizer, row[:eos_pos]))
            terminated_flags.append(True)
        else:
            mask[row_idx, :] = True
            texts.append(_decode_ids(tokenizer, row))
            terminated_flags.append(False)

    return mask, texts, terminated_flags


def _compute_completion_logprobs(
    model: nn.Module,
    full_ids: torch.Tensor,
    full_attn: torch.Tensor,
    prompt_len: int,
    comp_ids: torch.Tensor,
) -> torch.Tensor:
    """Compute fp32 token log-probs for ``comp_ids`` without full-vocab fp32 copies."""
    logits = model(full_ids, attention_mask=full_attn).logits
    comp_len = comp_ids.shape[1]
    pred_logits = logits[:, prompt_len - 1 : prompt_len - 1 + comp_len, :].float()
    gathered = pred_logits.gather(dim=-1, index=comp_ids.unsqueeze(-1)).squeeze(-1)
    log_z = torch.logsumexp(pred_logits, dim=-1)
    return gathered - log_z


def _set_use_cache(model: nn.Module, enabled: bool) -> bool | None:
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "use_cache"):
        prev = bool(cfg.use_cache)
        cfg.use_cache = enabled
        return prev
    return None


@torch.no_grad()
def evaluate_model_on_split(
    model: nn.Module,
    tokenizer: Any,
    examples: Sequence[Mapping[str, str]],
    *,
    max_examples: int | None = None,
    max_new_tokens: int = 12,
    batch_size: int = 16,
    max_seq_len: int | None = None,
) -> tuple[float, float]:
    """Evaluate greedy accuracy and verifiable reward on ``examples``."""
    if not examples:
        raise ValueError("Cannot evaluate on empty split.")

    subset = list(examples[:max_examples]) if max_examples else list(examples)
    device = next(model.parameters()).device
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    model_max_len = max_seq_len or _get_model_max_seq_len(model, tokenizer)
    prompt_budget = max(8, model_max_len - int(max_new_tokens))

    was_training = model.training
    prev_cache = _set_use_cache(model, True)
    model.eval()

    total_reward = 0.0
    for start in range(0, len(subset), batch_size):
        chunk = subset[start : start + batch_size]
        prompt_seqs = [
            _encode_text(tokenizer, ex["prompt"].rstrip() + "\n")[-prompt_budget:]
            for ex in chunk
        ]
        prompt_ids, prompt_attn = _left_pad_batch(prompt_seqs, pad_id, device)
        sequences = model.generate(
            prompt_ids,
            attention_mask=prompt_attn,
            max_new_tokens=int(max_new_tokens),
            do_sample=False,
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )
        comp_ids = sequences[:, prompt_ids.shape[1] :]
        if comp_ids.shape[1] == 0:
            continue
        _, decoded, terminated_flags = _extract_terminated_completions(
            comp_ids, eos_id, tokenizer
        )
        for ex, gen_text, term in zip(chunk, decoded, terminated_flags):
            total_reward += verify_answer(
                gen_text, ex["verifier_answer"], terminated=term
            )

    if prev_cache is not None:
        _set_use_cache(model, prev_cache)
    if was_training:
        model.train()

    mean_score = float(total_reward / len(subset))
    return mean_score, mean_score


@torch.no_grad()
def sample_grpo_calibration_groups(
    model: nn.Module,
    tokenizer: Any,
    examples: Sequence[Mapping[str, str]],
    *,
    group_size: int = 4,
    max_examples: int | None = None,
    max_new_tokens: int = 12,
    temperature: float = 1.0,
    batch_size: int = 8,
    max_seq_len: int | None = None,
) -> list[list[float]]:
    """Sample ``group_size`` rollouts per calibration prompt and score with ``verify_answer``."""
    if not examples:
        raise ValueError("Calibration split cannot be empty.")
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}.")

    subset = list(examples[:max_examples]) if max_examples else list(examples)
    device = next(model.parameters()).device
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    model_max_len = max_seq_len or _get_model_max_seq_len(model, tokenizer)
    prompt_budget = max(8, model_max_len - int(max_new_tokens))

    was_training = model.training
    prev_cache = _set_use_cache(model, True)
    model.eval()

    rewards_per_group: list[list[float]] = []
    for start in range(0, len(subset), batch_size):
        chunk = subset[start : start + batch_size]
        prompt_seqs = [
            _encode_text(tokenizer, ex["prompt"].rstrip() + "\n")[-prompt_budget:]
            for ex in chunk
        ]
        prompt_ids, prompt_attn = _left_pad_batch(prompt_seqs, pad_id, device)
        prompt_ids_rep = prompt_ids.repeat_interleave(group_size, dim=0)
        prompt_attn_rep = prompt_attn.repeat_interleave(group_size, dim=0)

        sequences = model.generate(
            prompt_ids_rep,
            attention_mask=prompt_attn_rep,
            max_new_tokens=int(max_new_tokens),
            do_sample=True,
            temperature=float(temperature),
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )
        comp_ids = sequences[:, prompt_ids_rep.shape[1] :]
        if comp_ids.shape[1] == 0:
            rewards_per_group.extend([[0.0] * group_size for _ in chunk])
            continue
        _, decoded, terminated_flags = _extract_terminated_completions(
            comp_ids, eos_id, tokenizer
        )
        for i, ex in enumerate(chunk):
            grp: list[float] = []
            for g in range(group_size):
                flat_idx = i * group_size + g
                grp.append(
                    verify_answer(
                        decoded[flat_idx],
                        ex["verifier_answer"],
                        terminated=terminated_flags[flat_idx],
                    )
                )
            rewards_per_group.append(grp)

    if prev_cache is not None:
        _set_use_cache(model, prev_cache)
    if was_training:
        model.train()

    return rewards_per_group


def _sample_batch(
    examples: Sequence[Mapping[str, str]],
    batch_size: int,
    rng: random.Random,
) -> list[Mapping[str, str]]:
    if len(examples) >= batch_size:
        return rng.sample(list(examples), batch_size)
    return [rng.choice(examples) for _ in range(batch_size)]


def sft_train_step(
    model: nn.Module,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    batch: Sequence[Mapping[str, str]],
    *,
    micro_batch_size: int | None = None,
    max_seq_len: int | None = None,
    max_grad_norm: float = 1.0,
) -> tuple[float, int]:
    """Execute one genuine SFT gradient step with ``-100`` prompt masking and EOS target."""
    device = next(model.parameters()).device
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    seq_cap = max_seq_len or _get_model_max_seq_len(model, tokenizer)

    input_seqs: list[list[int]] = []
    label_seqs: list[list[int]] = []
    for ex in batch:
        p_ids = _encode_text(tokenizer, ex["prompt"].rstrip() + "\n")
        a_ids = _encode_text(tokenizer, ex["canonical_answer"]) + [eos_id]
        max_prompt = max(1, seq_cap - len(a_ids))
        if len(p_ids) > max_prompt:
            p_ids = p_ids[-max_prompt:]
        full_seq = (p_ids + a_ids)[:seq_cap]
        lbl_seq = ([-100] * len(p_ids) + a_ids)[:seq_cap]
        input_seqs.append(full_seq)
        label_seqs.append(lbl_seq)

    mb_size = len(batch) if not micro_batch_size else max(1, int(micro_batch_size))
    num_mbs = max(1, math.ceil(len(batch) / mb_size))

    model.train()
    prev_cache = _set_use_cache(model, False)
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(batch), mb_size):
        inp_mb, attn_mb, lbl_mb = _right_pad_sft_batch(
            input_seqs[start : start + mb_size],
            label_seqs[start : start + mb_size],
            pad_id,
            device,
        )
        logits = model(inp_mb, attention_mask=attn_mb).logits
        shift_logits = logits[:, :-1, :].float()
        shift_labels = lbl_mb[:, 1:]
        if (shift_labels != -100).any().item():
            loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.shape[-1]),
                shift_labels.reshape(-1),
                ignore_index=-100,
            )
            (loss / float(num_mbs)).backward()
            total_loss += float(loss.detach().item())
        total_tokens += int(attn_mb.sum().item())

    torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
    optimizer.step()

    if prev_cache is not None:
        _set_use_cache(model, prev_cache)

    return float(total_loss / float(num_mbs)), total_tokens


def grpo_train_step(
    model: nn.Module,
    ref_model: nn.Module,
    tokenizer: Any,
    optimizer: torch.optim.Optimizer,
    batch: Sequence[Mapping[str, str]],
    *,
    group_size: int = 4,
    kl_coef: float = 0.05,
    clip_eps: float = 0.2,
    temperature: float = 0.8,
    max_new_tokens: int = 12,
    micro_batch_size: int | None = None,
    max_seq_len: int | None = None,
    max_grad_norm: float = 1.0,
) -> dict[str, float]:
    """Execute one genuine GRPO step (Shao et al., 2024) with frozen ref-model KL."""
    device = next(model.parameters()).device
    ref_device = next(ref_model.parameters()).device
    pad_id = int(tokenizer.pad_token_id)
    eos_id = int(tokenizer.eos_token_id)
    seq_cap = max_seq_len or _get_model_max_seq_len(model, tokenizer)
    prompt_budget = max(8, seq_cap - int(max_new_tokens))

    prompt_seqs = [
        _encode_text(tokenizer, ex["prompt"].rstrip() + "\n")[-prompt_budget:]
        for ex in batch
    ]
    prompt_ids, prompt_attn = _left_pad_batch(prompt_seqs, pad_id, device)
    prompt_ids_rep = prompt_ids.repeat_interleave(group_size, dim=0)
    prompt_attn_rep = prompt_attn.repeat_interleave(group_size, dim=0)
    canon_rep = [
        ex["verifier_answer"] for ex in batch for _ in range(group_size)
    ]

    prev_cache = _set_use_cache(model, True)
    model.eval()
    with torch.no_grad():
        sequences = model.generate(
            prompt_ids_rep,
            attention_mask=prompt_attn_rep,
            max_new_tokens=int(max_new_tokens),
            do_sample=True,
            temperature=float(temperature),
            eos_token_id=eos_id,
            pad_token_id=pad_id,
        )

    prompt_len = prompt_ids_rep.shape[1]
    comp_ids = sequences[:, prompt_len:]
    if comp_ids.shape[1] == 0:
        if prev_cache is not None:
            _set_use_cache(model, prev_cache)
        return {
            "loss": 0.0,
            "mean_reward": 0.0,
            "mixed_group_fraction": 0.0,
            "tokens_in_step": int(prompt_attn_rep.sum().item()),
        }

    comp_mask, decoded, terminated_flags = _extract_terminated_completions(
        comp_ids, eos_id, tokenizer
    )
    rewards_list = [
        verify_answer(txt, ans, terminated=term)
        for txt, ans, term in zip(decoded, canon_rep, terminated_flags)
    ]
    rewards_t = torch.tensor(rewards_list, dtype=torch.float32, device=device).view(
        len(batch), group_size
    )
    mean_r = rewards_t.mean(dim=1, keepdim=True)
    std_r = rewards_t.std(dim=1, unbiased=False, keepdim=True)
    advantages = ((rewards_t - mean_r) / (std_r + 1e-6)).reshape(-1)
    mixed_count = int(((rewards_t.max(dim=1).values - rewards_t.min(dim=1).values) > 1e-8).sum().item())

    full_ids = torch.cat([prompt_ids_rep, comp_ids], dim=1)
    full_attn = torch.cat([prompt_attn_rep, comp_mask.long()], dim=1)
    total_rollouts = full_ids.shape[0]
    tokens_in_step = int(full_attn.sum().item())

    mb_size = total_rollouts if not micro_batch_size else max(1, int(micro_batch_size))
    num_mbs = max(1, math.ceil(total_rollouts / mb_size))

    old_lps_chunks: list[torch.Tensor] = []
    ref_lps_chunks: list[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, total_rollouts, mb_size):
            end = min(total_rollouts, start + mb_size)
            old_lp = _compute_completion_logprobs(
                model,
                full_ids[start:end],
                full_attn[start:end],
                prompt_len,
                comp_ids[start:end],
            )
            old_lps_chunks.append(old_lp)

            ref_lp = _compute_completion_logprobs(
                ref_model,
                full_ids[start:end].to(ref_device),
                full_attn[start:end].to(ref_device),
                prompt_len,
                comp_ids[start:end].to(ref_device),
            ).to(device)
            ref_lps_chunks.append(ref_lp)

    old_logprobs = torch.cat(old_lps_chunks, dim=0)
    ref_logprobs = torch.cat(ref_lps_chunks, dim=0)

    model.train()
    _set_use_cache(model, False)
    optimizer.zero_grad(set_to_none=True)

    total_loss = 0.0
    for start in range(0, total_rollouts, mb_size):
        end = min(total_rollouts, start + mb_size)
        new_lp = _compute_completion_logprobs(
            model,
            full_ids[start:end],
            full_attn[start:end],
            prompt_len,
            comp_ids[start:end],
        )
        old_lp = old_logprobs[start:end]
        ref_lp = ref_logprobs[start:end]
        adv_mb = advantages[start:end].unsqueeze(1)
        mask_mb = comp_mask[start:end].float()

        log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
        ratio = torch.exp(log_ratio)
        surr1 = ratio * adv_mb
        surr2 = ratio.clamp(1.0 - float(clip_eps), 1.0 + float(clip_eps)) * adv_mb
        ref_diff = (ref_lp - new_lp).clamp(-20.0, 20.0)
        kl = torch.exp(ref_diff) - ref_diff - 1.0

        token_obj = torch.minimum(surr1, surr2) - float(kl_coef) * kl
        seq_obj = (token_obj * mask_mb).sum(dim=1) / mask_mb.sum(dim=1).clamp(min=1.0)
        loss = -seq_obj.mean()
        (loss / float(num_mbs)).backward()
        total_loss += float(loss.detach().item())

    torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))
    optimizer.step()

    if prev_cache is not None:
        _set_use_cache(model, prev_cache)

    return {
        "loss": float(total_loss / float(num_mbs)),
        "mean_reward": float(rewards_t.mean().item()),
        "mixed_group_fraction": float(mixed_count / len(batch)),
        "tokens_in_step": tokens_in_step,
    }


def run_brief_sft_preparation(
    model: nn.Module,
    tokenizer: Any,
    train_examples: Sequence[Mapping[str, str]],
    *,
    steps: int,
    batch_size: int = 8,
    micro_batch_size: int | None = None,
    lr: float = 5e-4,
    max_seq_len: int | None = None,
    use_8bit_adam: bool = True,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Run brief SFT preparation to establish answer formatting and mixed rewards."""
    if steps <= 0:
        return []
    rng = random.Random(seed)
    optimizer = _build_optimizer(model, lr, use_8bit_adam=use_8bit_adam)
    history: list[dict[str, Any]] = []
    for step in range(1, int(steps) + 1):
        batch = _sample_batch(train_examples, batch_size, rng)
        loss, toks = sft_train_step(
            model,
            tokenizer,
            optimizer,
            batch,
            micro_batch_size=micro_batch_size,
            max_seq_len=max_seq_len,
        )
        history.append({"step": step, "loss": loss, "tokens": toks})
    return history


def run_branched_condition(
    *,
    condition: str,
    seeds: Sequence[int],
    prepared_checkpoint_path: str | Path,
    train_examples: Sequence[Mapping[str, str]],
    eval_examples: Sequence[Mapping[str, str]],
    checkpoints_dir: str | Path,
    training_cfg: Mapping[str, Any],
    model_cfg: Mapping[str, Any],
    device: torch.device,
    dtype: torch.dtype,
    checkpoint_interval_steps: int,
    hf_cache_dir: str | Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run ``rlvr`` (GRPO) or ``sft`` across multiple seeds from the identical prepared ckpt."""
    if condition not in ("rlvr", "sft"):
        raise ValueError(f"Unsupported branched condition: {condition!r}")

    ckpt_dir = Path(checkpoints_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    parent_path_str = str(Path(prepared_checkpoint_path))

    max_steps = int(training_cfg.get("max_steps", 12))
    if max_steps < 2:
        raise ValueError(f"training.max_steps must be >= 2, got {max_steps}.")

    batch_size = int(training_cfg.get("batch_size", 8))
    micro_batch_size = training_cfg.get("micro_batch_size")
    lr = float(training_cfg.get("lr", 5e-4))
    max_grad_norm = float(training_cfg.get("max_grad_norm", 1.0))
    group_size = int(training_cfg.get("group_size", 4))
    kl_coef = float(training_cfg.get("kl_coef", 0.05))
    clip_eps = float(training_cfg.get("clip_eps", 0.2))
    temperature = float(training_cfg.get("temperature", 0.8))
    supp_interval = int(training_cfg.get("supplemental_near_change_interval", 2))
    candidate_delta = float(training_cfg.get("candidate_change_delta", 0.05))
    eval_max_examples = training_cfg.get("eval_max_examples")
    max_seq_len = int(model_cfg.get("max_seq_len", 128))
    max_new_tokens = int(model_cfg.get("max_new_tokens", 12))
    grad_ckpt = bool(model_cfg.get("gradient_checkpointing", False))
    use_8bit_adam = bool(model_cfg.get("use_8bit_adam", True))
    offload_ref_to_cpu = bool(model_cfg.get("offload_ref_to_cpu", True))

    off_interval_steps = [
        s
        for s in range(1, max_steps + 1)
        if s % checkpoint_interval_steps != 0
        and supp_interval > 0
        and s % supp_interval == 0
    ]

    entries: list[dict[str, Any]] = []
    run_logs: list[dict[str, Any]] = []

    for seed in seeds:
        seed_int = int(seed)
        rng = random.Random(seed_int)
        torch.manual_seed(seed_int)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed_int)

        model, tokenizer, _ = load_backbone_from_checkpoint(
            prepared_checkpoint_path,
            device=device,
            dtype=dtype,
            hf_cache_dir=hf_cache_dir,
            gradient_checkpointing=grad_ckpt,
        )
        optimizer = _build_optimizer(model, lr, use_8bit_adam=use_8bit_adam)

        ref_model: nn.Module | None = None
        if condition == "rlvr":
            if isinstance(model, ToySmokeCausalLM):
                ref_model = copy.deepcopy(model).to(device=device, dtype=dtype)
            else:
                ref_dev = (
                    torch.device("cpu")
                    if (offload_ref_to_cpu and device.type == "cuda")
                    else device
                )
                ref_dtype = (
                    torch.float32
                    if ref_dev.type == "cpu"
                    else dtype
                )
                ref_model, _, _ = load_backbone_from_checkpoint(
                    prepared_checkpoint_path,
                    device=ref_dev,
                    dtype=ref_dtype,
                    hf_cache_dir=hf_cache_dir,
                    gradient_checkpointing=False,
                )
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)

        run_id = f"{condition}_s{seed_int}"
        tokens_seen = 0
        prev_metric: float | None = None
        saved_regular = 0
        saved_supplemental = 0
        step_history: list[dict[str, Any]] = []

        for step in range(1, max_steps + 1):
            batch = _sample_batch(train_examples, batch_size, rng)
            if condition == "rlvr":
                assert ref_model is not None
                step_stats = grpo_train_step(
                    model,
                    ref_model,
                    tokenizer,
                    optimizer,
                    batch,
                    group_size=group_size,
                    kl_coef=kl_coef,
                    clip_eps=clip_eps,
                    temperature=temperature,
                    max_new_tokens=max_new_tokens,
                    micro_batch_size=micro_batch_size,
                    max_seq_len=max_seq_len,
                    max_grad_norm=max_grad_norm,
                )
                cur_metric = float(step_stats["mean_reward"])
                step_loss = float(step_stats["loss"])
                tokens_seen += int(step_stats["tokens_in_step"])
            else:
                step_loss, toks = sft_train_step(
                    model,
                    tokenizer,
                    optimizer,
                    batch,
                    micro_batch_size=micro_batch_size,
                    max_seq_len=max_seq_len,
                    max_grad_norm=max_grad_norm,
                )
                cur_metric = float(step_loss)
                tokens_seen += int(toks)

            step_history.append(
                {
                    "step": step,
                    "loss": step_loss,
                    "metric": cur_metric,
                    "tokens_seen": tokens_seen,
                }
            )

            is_regular = step % checkpoint_interval_steps == 0
            is_supplemental = False
            if not is_regular and step in off_interval_steps:
                delta = abs(cur_metric - prev_metric) if prev_metric is not None else 0.0
                if delta >= candidate_delta or (
                    step == off_interval_steps[-1] and saved_supplemental == 0
                ):
                    is_supplemental = True
            elif (
                step == max_steps
                and saved_regular == 0
            ):
                is_regular = True

            # Fallback if supplemental_near_change_interval divided checkpoint_interval_steps
            if (
                not is_regular
                and not is_supplemental
                and not off_interval_steps
                and step == max_steps - 1
                and saved_supplemental == 0
            ):
                is_supplemental = True

            prev_metric = cur_metric

            if is_regular or is_supplemental:
                eval_acc, eval_reward = evaluate_model_on_split(
                    model,
                    tokenizer,
                    eval_examples,
                    max_examples=int(eval_max_examples) if eval_max_examples else None,
                    max_new_tokens=max_new_tokens,
                    max_seq_len=max_seq_len,
                )
                ckpt_stem = ckpt_dir / f"{run_id}_step{step}"
                ckpt_file = save_backbone_checkpoint(
                    model,
                    tokenizer,
                    ckpt_stem,
                    metadata={
                        "run_id": run_id,
                        "condition": condition,
                        "seed": seed_int,
                        "step": step,
                        "tokens_seen": tokens_seen,
                        "parent_checkpoint_path": parent_path_str,
                    },
                )
                entries.append(
                    {
                        "run_id": run_id,
                        "condition": condition,
                        "seed": seed_int,
                        "step": step,
                        "tokens_seen": int(tokens_seen),
                        "eval_acc": float(eval_acc),
                        "eval_reward": float(eval_reward),
                        "checkpoint_path": str(ckpt_file),
                        "checkpoint_hash": compute_file_sha256(ckpt_file),
                        "parent_checkpoint_path": parent_path_str,
                        "is_supplemental_near_change": bool(is_supplemental),
                    }
                )
                if is_supplemental:
                    saved_supplemental += 1
                else:
                    saved_regular += 1

        run_logs.append(
            {
                "run_id": run_id,
                "condition": condition,
                "seed": seed_int,
                "total_tokens_seen": tokens_seen,
                "saved_regular_checkpoints": saved_regular,
                "saved_supplemental_checkpoints": saved_supplemental,
                "history": step_history,
            }
        )

    return entries, run_logs
