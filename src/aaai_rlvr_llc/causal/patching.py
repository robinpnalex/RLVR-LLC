"""Unified PyTorch hook adapter, checkpoint loader, and exact causal interventions."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import importlib
import math
from pathlib import Path
import re
from typing import Any, Iterator, Mapping, Sequence
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from aaai_rlvr_llc.data.verifier import compute_sequence_logprob_with_eos

_DIGIT_CHARS = "0123456789"
_PUNCT_CHARS = " +-*=:.,?!'<>()\n"
_TOKEN_RE = re.compile(r"[A-Za-z_]+|[0-9]|[^\sA-Za-z0-9_]")


class SimpleArithmeticTokenizer:
    """Deterministic fallback tokenizer for toy transformers without an attached HF tokenizer.

    Reserves IDs 0..3 for ``<pad>``, ``<bos>``, ``<eos>``, ``<unk>``, assigns
    unique IDs to every digit ``0-9`` and arithmetic punctuation character, and
    maps words/characters deterministically into the remaining vocabulary slots.
    """

    def __init__(self, vocab_size: int = 64) -> None:
        if vocab_size < 16:
            raise ValueError(f"vocab_size must be >= 16, got {vocab_size}.")
        self.vocab_size = int(vocab_size)
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3
        self.padding_side = "left"

        self._char_to_id: dict[str, int] = {}
        idx = 4
        for ch in _DIGIT_CHARS + _PUNCT_CHARS:
            if idx < self.vocab_size:
                self._char_to_id[ch] = idx
                idx += 1
        self._word_start_id = idx
        self._common_words = (
            "In",
            "base",
            "compute",
            "Output",
            "only",
            "Answer",
            "digits",
            "does",
            "produce",
            "any",
            "carry",
            "yes",
            "or",
            "no",
            "for",
            "as",
            "mod",
            "eval",
        )
        self._word_to_id: dict[str, int] = {}
        for word in self._common_words:
            if idx < self.vocab_size:
                self._word_to_id[word] = idx
                idx += 1
        self._hash_base = min(self._word_start_id + len(self._word_to_id), self.vocab_size - 1)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = [self.bos_token_id] if add_special_tokens else []
        if self.vocab_size >= 128:
            for ch in text:
                code = ord(ch)
                if ch in self._char_to_id:
                    ids.append(self._char_to_id[ch])
                elif 32 <= code < 127 and (4 + len(_DIGIT_CHARS) + len(_PUNCT_CHARS) + code - 32) < self.vocab_size:
                    ids.append(4 + len(_DIGIT_CHARS) + len(_PUNCT_CHARS) + code - 32)
                else:
                    span = max(1, self.vocab_size - self._word_start_id)
                    ids.append(self._word_start_id + (zlib.crc32(ch.encode("utf-8")) % span))
        else:
            for tok in _TOKEN_RE.findall(text):
                if tok in self._char_to_id:
                    ids.append(self._char_to_id[tok])
                elif tok in self._word_to_id:
                    ids.append(self._word_to_id[tok])
                elif len(tok) == 1:
                    span = max(1, self.vocab_size - self._word_start_id)
                    ids.append(self._word_start_id + (zlib.crc32(tok.encode("utf-8")) % span))
                else:
                    span = max(1, self.vocab_size - self._word_start_id)
                    ids.append(self._word_start_id + (zlib.crc32(tok.encode("utf-8")) % span))
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids


class DictVocabTokenizer:
    """Tokenizer adapter backed by a ``char_to_id`` / ``token_to_id`` mapping."""

    def __init__(
        self,
        token_to_id: Mapping[str, int],
        *,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        unk_token_id: int = 3,
    ) -> None:
        self._stoi = {str(k): int(v) for k, v in token_to_id.items()}
        self.pad_token_id = int(self._stoi.get("<pad>", pad_token_id))
        self.bos_token_id = int(self._stoi.get("<bos>", bos_token_id))
        self.eos_token_id = int(self._stoi.get("<eos>", eos_token_id))
        self.unk_token_id = int(self._stoi.get("<unk>", unk_token_id))
        self.vocab_size = max(self._stoi.values(), default=3) + 1
        self.padding_side = "left"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = [self.bos_token_id] if add_special_tokens else []
        if all(len(k) == 1 or k.startswith("<") for k in self._stoi):
            for ch in text:
                ids.append(self._stoi.get(ch, self.unk_token_id))
        else:
            for tok in _TOKEN_RE.findall(text):
                if tok in self._stoi:
                    ids.append(self._stoi[tok])
                else:
                    for ch in tok:
                        ids.append(self._stoi.get(ch, self.unk_token_id))
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids


class ToyAttention(nn.Module):
    """Multi-head / GQA causal self-attention exposing ``o_proj`` for pre-hooks."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        n_kv_heads: int | None = None,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.d_head = int(d_head)
        self.n_kv_heads = int(n_kv_heads) if n_kv_heads is not None else self.n_heads
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})."
            )
        self.q_proj = nn.Linear(self.d_model, self.n_heads * self.d_head, bias=False)
        self.k_proj = nn.Linear(self.d_model, self.n_kv_heads * self.d_head, bias=False)
        self.v_proj = nn.Linear(self.d_model, self.n_kv_heads * self.d_head, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.d_head, self.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.n_kv_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.n_kv_heads, self.d_head).transpose(1, 2)

        if self.n_kv_heads != self.n_heads:
            repeat_factor = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(repeat_factor, dim=1)
            v = v.repeat_interleave(repeat_factor, dim=1)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device),
            diagonal=1,
        )
        scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), -1e9)
        if attention_mask is not None:
            key_keep = attention_mask.bool().unsqueeze(1).unsqueeze(2)
            scores = scores.masked_fill(~key_keep, -1e9)

        attn_weights = F.softmax(scores.float(), dim=-1).to(q.dtype)
        context = torch.matmul(attn_weights, v)
        z = context.transpose(1, 2).contiguous().view(bsz, seq_len, self.n_heads * self.d_head)
        return self.o_proj(z)


class ToyMLP(nn.Module):
    """Two-layer MLP block matching standard transformer feed-forward layout."""

    def __init__(self, d_model: int, d_mlp: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_mlp, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_mlp, d_model, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class ToyBlock(nn.Module):
    """Pre-norm causal transformer block."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_head: int,
        d_mlp: int,
        n_kv_heads: int | None = None,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.self_attn = ToyAttention(
            d_model=d_model,
            n_heads=n_heads,
            d_head=d_head,
            n_kv_heads=n_kv_heads,
        )
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = ToyMLP(d_model=d_model, d_mlp=d_mlp)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.self_attn(self.ln1(x), attention_mask=attention_mask)
        x = x + self.mlp(self.ln2(x))
        return x


class ToyTransformerBackbone(nn.Module):
    """Structural causal transformer backbone compatible with M2/M3 smoke configs."""

    def __init__(
        self,
        *,
        vocab_size: int = 64,
        d_model: int = 32,
        n_layers: int = 2,
        n_heads: int = 2,
        d_head: int | None = None,
        d_mlp: int | None = None,
        max_seq_len: int = 32,
        n_kv_heads: int | None = None,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.n_layers = int(n_layers)
        self.n_heads = int(n_heads)
        self.d_head = int(d_head) if d_head is not None else self.d_model // self.n_heads
        self.d_mlp = int(d_mlp) if d_mlp is not None else 4 * self.d_model
        self.max_seq_len = int(max_seq_len)

        self.tok_emb = nn.Embedding(self.vocab_size, self.d_model)
        self.pos_emb = nn.Embedding(self.max_seq_len, self.d_model)
        self.blocks = nn.ModuleList(
            [
                ToyBlock(
                    d_model=self.d_model,
                    n_heads=self.n_heads,
                    d_head=self.d_head,
                    d_mlp=self.d_mlp,
                    n_kv_heads=n_kv_heads,
                )
                for _ in range(self.n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(self.d_model)
        self.lm_head = nn.Linear(self.d_model, self.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        if seq_len > self.max_seq_len:
            raise ValueError(
                f"Input sequence length {seq_len} exceeds ToyTransformerBackbone max_seq_len={self.max_seq_len}."
            )
        if attention_mask is not None:
            pos_ids = (attention_mask.long().cumsum(dim=-1) - 1).clamp(min=0, max=self.max_seq_len - 1)
        else:
            pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)

        x = self.tok_emb(input_ids) + self.pos_emb(pos_ids)
        for block in self.blocks:
            x = block(x, attention_mask=attention_mask)
        x = self.ln_f(x)
        return self.lm_head(x)


@dataclass(frozen=True)
class _HeadHookSpec:
    layer_idx: int
    kind: str  # "hook_z" | "pre_proj" | "mha_pre_proj"
    module: nn.Module
    attn_module: nn.Module | None
    n_heads: int
    d_head: int


@dataclass(frozen=True)
class _MlpHookSpec:
    layer_idx: int
    module: nn.Module


@dataclass
class PreparedBatch:
    """Aligned clean/corrupt tokenized batch for causal screening and patching."""

    prompt_len: int
    clean_prompt_ids: torch.Tensor
    clean_prompt_mask: torch.Tensor
    corrupt_prompt_ids: torch.Tensor | None
    corrupt_prompt_mask: torch.Tensor | None
    clean_full_ids: torch.Tensor
    clean_full_mask: torch.Tensor
    clean_prompt_lengths: torch.Tensor
    corrupt_ans_full_ids: torch.Tensor | None
    corrupt_ans_full_mask: torch.Tensor | None
    corrupt_ans_prompt_lengths: torch.Tensor | None
    has_corrupted_answer: torch.Tensor
    has_corrupted_prompt: torch.Tensor


def _extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, Mapping) and "logits" in output:
        return output["logits"]
    if isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported model output type for logits extraction: {type(output).__name__}.")


def _resolve_attr_chain(obj: Any, chain: str) -> Any | None:
    cur = obj
    for part in chain.split("."):
        if not hasattr(cur, part):
            return None
        cur = getattr(cur, part)
    return cur


class ModelHookAdapter:
    """Unified PyTorch hook adapter for Toy, HuggingFace, and HookedTransformer models."""

    def __init__(self, model: nn.Module, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype

        self.eos_token_id = getattr(tokenizer, "eos_token_id", None)
        if self.eos_token_id is None:
            self.eos_token_id = getattr(getattr(model, "config", None), "eos_token_id", None)
        if self.eos_token_id is None:
            self.eos_token_id = 2
        self.eos_token_id = int(self.eos_token_id)

        pad_id = getattr(tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = self.eos_token_id
        self.pad_token_id = int(pad_id)

        self.embed_module, self.blocks, self.head_specs, self.mlp_specs, self.max_seq_len = (
            self._discover_architecture(model)
        )
        self.n_layers = len(self.blocks)
        if self.n_layers == 0:
            raise ValueError("ModelHookAdapter could not discover any transformer layers.")
        self.n_heads = self.head_specs[0].n_heads
        self.d_head = self.head_specs[0].d_head

        self.head_ids: list[str] = [
            f"L{spec.layer_idx}.H{head_idx}"
            for spec in self.head_specs
            for head_idx in range(spec.n_heads)
        ]
        self.mlp_ids: list[str] = [f"L{spec.layer_idx}.MLP" for spec in self.mlp_specs]
        self.all_component_ids: list[str] = self.head_ids + self.mlp_ids

    @staticmethod
    def component_type(component_id: str) -> str:
        if ".MLP" in component_id:
            return "mlp"
        return "head"

    @staticmethod
    def parse_component_id(component_id: str) -> tuple[int, str, int | None]:
        match_head = re.fullmatch(r"L(\d+)\.H(\d+)", component_id)
        if match_head:
            return int(match_head.group(1)), "head", int(match_head.group(2))
        match_mlp = re.fullmatch(r"L(\d+)\.MLP", component_id)
        if match_mlp:
            return int(match_mlp.group(1)), "mlp", None
        match_rand = re.fullmatch(r"L(\d+)\.RAND(\d*)", component_id)
        if match_rand:
            idx = int(match_rand.group(2)) if match_rand.group(2) else 0
            return int(match_rand.group(1)), "rand", idx
        raise ValueError(f"Unrecognized component_id format: {component_id!r}.")

    @staticmethod
    def _discover_architecture(
        model: nn.Module,
    ) -> tuple[nn.Module, Sequence[nn.Module], list[_HeadHookSpec], list[_MlpHookSpec], int | None]:
        # 1. HookedTransformer (TransformerLens)
        if (
            hasattr(model, "blocks")
            and hasattr(model, "cfg")
            and len(model.blocks) > 0
            and hasattr(model.blocks[0], "attn")
            and hasattr(model.blocks[0].attn, "hook_z")
        ):
            embed_mod = getattr(model, "hook_embed", None) or getattr(model, "embed")
            cfg = model.cfg
            n_heads = int(cfg.n_heads)
            d_head = int(cfg.d_head)
            max_seq_len = int(getattr(cfg, "n_ctx", 0)) or None
            head_specs = [
                _HeadHookSpec(
                    layer_idx=idx,
                    kind="hook_z",
                    module=blk.attn.hook_z,
                    attn_module=blk.attn,
                    n_heads=n_heads,
                    d_head=d_head,
                )
                for idx, blk in enumerate(model.blocks)
            ]
            mlp_specs = [
                _MlpHookSpec(
                    layer_idx=idx,
                    module=getattr(blk, "hook_mlp_out", None) or blk.mlp,
                )
                for idx, blk in enumerate(model.blocks)
            ]
            return embed_mod, model.blocks, head_specs, mlp_specs, max_seq_len

        # 2. Discover block list (HF or Custom)
        blocks: Sequence[nn.Module] | None = None
        for chain in (
            "model.layers",
            "transformer.h",
            "gpt_neox.layers",
            "model.decoder.layers",
            "transformer.blocks",
            "blocks",
            "layers",
            "h",
        ):
            cand = _resolve_attr_chain(model, chain)
            if isinstance(cand, nn.ModuleList) and len(cand) > 0:
                blocks = cand
                break
        if blocks is None:
            raise ValueError(
                f"Unable to locate transformer block list on model {type(model).__name__}."
            )

        # Discover embedding module
        embed_mod: nn.Module | None = None
        if hasattr(model, "get_input_embeddings") and callable(model.get_input_embeddings):
            try:
                embed_mod = model.get_input_embeddings()
            except Exception:
                embed_mod = None
        if embed_mod is None:
            for chain in (
                "model.embed_tokens",
                "transformer.wte",
                "gpt_neox.embed_in",
                "model.decoder.embed_tokens",
                "tok_emb",
                "embed_tokens",
                "embed",
            ):
                cand = _resolve_attr_chain(model, chain)
                if isinstance(cand, nn.Module):
                    embed_mod = cand
                    break
        if embed_mod is None:
            raise ValueError(
                f"Unable to locate token embedding module on model {type(model).__name__}."
            )

        cfg = getattr(model, "config", None)
        max_seq_len: int | None = None
        for attr in ("max_seq_len", "max_position_embeddings", "n_positions", "n_ctx"):
            val = getattr(model, attr, None)
            if val is None and cfg is not None:
                val = getattr(cfg, attr, None)
            if isinstance(val, int) and val > 0:
                max_seq_len = val
                break

        head_specs: list[_HeadHookSpec] = []
        mlp_specs: list[_MlpHookSpec] = []

        for layer_idx, blk in enumerate(blocks):
            attn_mod: nn.Module | None = None
            for attn_name in ("self_attn", "attn", "attention"):
                if hasattr(blk, attn_name) and isinstance(getattr(blk, attn_name), nn.Module):
                    attn_mod = getattr(blk, attn_name)
                    break
            if attn_mod is None:
                raise ValueError(f"Block {layer_idx} missing attention module.")

            if isinstance(attn_mod, nn.MultiheadAttention):
                n_heads = int(attn_mod.num_heads)
                d_head = int(attn_mod.head_dim)
                head_specs.append(
                    _HeadHookSpec(
                        layer_idx=layer_idx,
                        kind="mha_pre_proj",
                        module=attn_mod.out_proj,
                        attn_module=attn_mod,
                        n_heads=n_heads,
                        d_head=d_head,
                    )
                )
            else:
                proj_mod: nn.Module | None = None
                for proj_name in ("o_proj", "c_proj", "dense", "out_proj", "proj"):
                    if hasattr(attn_mod, proj_name) and isinstance(getattr(attn_mod, proj_name), nn.Module):
                        proj_mod = getattr(attn_mod, proj_name)
                        break
                if proj_mod is None:
                    raise ValueError(
                        f"Attention module in block {layer_idx} ({type(attn_mod).__name__}) "
                        "lacks o_proj/c_proj/dense/out_proj."
                    )

                in_features = int(getattr(proj_mod, "in_features", 0))
                n_heads = (
                    getattr(attn_mod, "n_heads", None)
                    or getattr(attn_mod, "num_heads", None)
                    or getattr(model, "n_heads", None)
                    or (getattr(cfg, "num_attention_heads", None) if cfg is not None else None)
                    or (getattr(cfg, "n_head", None) if cfg is not None else None)
                )
                if n_heads is None:
                    raise ValueError(f"Cannot infer n_heads for block {layer_idx}.")
                n_heads = int(n_heads)
                d_head = (
                    getattr(attn_mod, "d_head", None)
                    or getattr(attn_mod, "head_dim", None)
                    or getattr(model, "d_head", None)
                    or (getattr(cfg, "head_dim", None) if cfg is not None else None)
                )
                if d_head is None:
                    if in_features > 0 and in_features % n_heads == 0:
                        d_head = in_features // n_heads
                    elif cfg is not None and hasattr(cfg, "hidden_size"):
                        d_head = int(cfg.hidden_size) // n_heads
                    else:
                        raise ValueError(f"Cannot infer d_head for block {layer_idx}.")
                d_head = int(d_head)
                head_specs.append(
                    _HeadHookSpec(
                        layer_idx=layer_idx,
                        kind="pre_proj",
                        module=proj_mod,
                        attn_module=attn_mod,
                        n_heads=n_heads,
                        d_head=d_head,
                    )
                )

            mlp_mod: nn.Module | None = None
            for mlp_name in ("mlp", "ffn", "feed_forward"):
                if hasattr(blk, mlp_name) and isinstance(getattr(blk, mlp_name), nn.Module):
                    mlp_mod = getattr(blk, mlp_name)
                    break
            if mlp_mod is None:
                raise ValueError(f"Block {layer_idx} missing MLP module (mlp/ffn/feed_forward).")
            mlp_specs.append(_MlpHookSpec(layer_idx=layer_idx, module=mlp_mod))

        return embed_mod, blocks, head_specs, mlp_specs, max_seq_len

    def _encode_text(self, text: str) -> list[int]:
        try:
            ids = self.tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            ids = self.tokenizer.encode(text)
        return [int(t) for t in ids if int(t) != self.eos_token_id]

    def prepare_batch(self, examples: Sequence[Mapping[str, Any]]) -> PreparedBatch:
        """Tokenize and align clean/corrupted prompt pairs and answer+EOS sequences."""
        if not examples:
            raise ValueError("Cannot prepare an empty example batch.")

        clean_prompts: list[list[int]] = []
        clean_answers: list[list[int]] = []
        corrupt_prompts: list[list[int] | None] = []
        corrupt_answers: list[list[int] | None] = []

        for ex in examples:
            c_p = self._encode_text(str(ex["prompt"]))
            c_a = self._encode_text(str(ex["canonical_answer"]))
            if not c_p:
                c_p = [self.pad_token_id]
            if not c_a:
                c_a = [self.eos_token_id]

            raw_cp = ex.get("corrupted_prompt")
            raw_ca = ex.get("corrupted_answer")
            k_p = self._encode_text(str(raw_cp)) if raw_cp else None
            k_a = self._encode_text(str(raw_ca)) if raw_ca else None

            if self.max_seq_len is not None:
                max_ans_len = max(len(c_a) + 1, (len(k_a) + 1) if k_a is not None else 0)
                max_prompt_allow = max(1, self.max_seq_len - max_ans_len)
                if len(c_p) > max_prompt_allow:
                    c_p = c_p[-max_prompt_allow:]
                if k_p is not None and len(k_p) > max_prompt_allow:
                    k_p = k_p[-max_prompt_allow:]

            clean_prompts.append(c_p)
            clean_answers.append(c_a)
            corrupt_prompts.append(k_p)
            corrupt_answers.append(k_a)

        max_p = max(
            max(len(p) for p in clean_prompts),
            max((len(p) for p in corrupt_prompts if p is not None), default=0),
        )
        max_ans_total = max(
            max(len(a) + 1 for a in clean_answers),
            max((len(a) + 1 for a in corrupt_answers if a is not None), default=0),
        )
        if self.max_seq_len is not None and max_p + max_ans_total > self.max_seq_len:
            max_p = max(1, self.max_seq_len - max_ans_total)
            clean_prompts = [p[-max_p:] for p in clean_prompts]
            corrupt_prompts = [p[-max_p:] if p is not None else None for p in corrupt_prompts]

        bsz = len(examples)
        clean_p_ids = torch.full((bsz, max_p), self.pad_token_id, dtype=torch.long, device=self.device)
        clean_p_mask = torch.zeros((bsz, max_p), dtype=torch.long, device=self.device)
        clean_p_lens = torch.zeros((bsz,), dtype=torch.long, device=self.device)

        has_cp = any(p is not None for p in corrupt_prompts)
        corrupt_p_ids = (
            torch.full((bsz, max_p), self.pad_token_id, dtype=torch.long, device=self.device)
            if has_cp
            else None
        )
        corrupt_p_mask = (
            torch.zeros((bsz, max_p), dtype=torch.long, device=self.device)
            if has_cp
            else None
        )
        has_cp_flags = torch.zeros((bsz,), dtype=torch.bool, device=self.device)

        full_len = max_p + max_ans_total
        clean_full_ids = torch.full((bsz, full_len), self.pad_token_id, dtype=torch.long, device=self.device)
        clean_full_mask = torch.zeros((bsz, full_len), dtype=torch.long, device=self.device)

        has_ca = any(a is not None for a in corrupt_answers)
        corrupt_ans_full_ids = (
            torch.full((bsz, full_len), self.pad_token_id, dtype=torch.long, device=self.device)
            if has_ca
            else None
        )
        corrupt_ans_full_mask = (
            torch.zeros((bsz, full_len), dtype=torch.long, device=self.device)
            if has_ca
            else None
        )
        has_ca_flags = torch.zeros((bsz,), dtype=torch.bool, device=self.device)

        for idx in range(bsz):
            cp = clean_prompts[idx]
            lp = len(cp)
            clean_p_ids[idx, max_p - lp : max_p] = torch.tensor(cp, dtype=torch.long, device=self.device)
            clean_p_mask[idx, max_p - lp : max_p] = 1
            clean_p_lens[idx] = lp

            ca = clean_answers[idx] + [self.eos_token_id]
            clean_full_ids[idx, max_p - lp : max_p] = clean_p_ids[idx, max_p - lp : max_p]
            clean_full_mask[idx, max_p - lp : max_p] = 1
            clean_full_ids[idx, max_p : max_p + len(ca)] = torch.tensor(
                ca, dtype=torch.long, device=self.device
            )
            clean_full_mask[idx, max_p : max_p + len(ca)] = 1

            kp = corrupt_prompts[idx]
            if kp is not None and corrupt_p_ids is not None and corrupt_p_mask is not None:
                lkp = len(kp)
                corrupt_p_ids[idx, max_p - lkp : max_p] = torch.tensor(
                    kp, dtype=torch.long, device=self.device
                )
                corrupt_p_mask[idx, max_p - lkp : max_p] = 1
                has_cp_flags[idx] = True

            ka = corrupt_answers[idx]
            if (
                ka is not None
                and corrupt_ans_full_ids is not None
                and corrupt_ans_full_mask is not None
            ):
                ka_eos = ka + [self.eos_token_id]
                corrupt_ans_full_ids[idx, max_p - lp : max_p] = clean_p_ids[idx, max_p - lp : max_p]
                corrupt_ans_full_mask[idx, max_p - lp : max_p] = 1
                corrupt_ans_full_ids[idx, max_p : max_p + len(ka_eos)] = torch.tensor(
                    ka_eos, dtype=torch.long, device=self.device
                )
                corrupt_ans_full_mask[idx, max_p : max_p + len(ka_eos)] = 1
                has_ca_flags[idx] = True
            elif corrupt_ans_full_ids is not None and corrupt_ans_full_mask is not None:
                corrupt_ans_full_ids[idx] = clean_full_ids[idx]
                corrupt_ans_full_mask[idx] = clean_full_mask[idx]

        return PreparedBatch(
            prompt_len=max_p,
            clean_prompt_ids=clean_p_ids,
            clean_prompt_mask=clean_p_mask,
            corrupt_prompt_ids=corrupt_p_ids,
            corrupt_prompt_mask=corrupt_p_mask,
            clean_full_ids=clean_full_ids,
            clean_full_mask=clean_full_mask,
            clean_prompt_lengths=clean_p_lens,
            corrupt_ans_full_ids=corrupt_ans_full_ids,
            corrupt_ans_full_mask=corrupt_ans_full_mask,
            corrupt_ans_prompt_lengths=clean_p_lens if has_ca else None,
            has_corrupted_answer=has_ca_flags,
            has_corrupted_prompt=has_cp_flags,
        )

    def forward_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run model forward pass and return logits tensor ``(B, S, V)``."""
        try:
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
        except TypeError:
            try:
                out = self.model(input_ids, attention_mask=attention_mask)
            except TypeError:
                out = self.model(input_ids)
        return _extract_logits(out)

    @contextmanager
    def _mha_out_proj_context(self) -> Iterator[None]:
        """Temporarily route ``nn.MultiheadAttention`` through ``out_proj`` module."""
        saved: list[tuple[nn.MultiheadAttention, Any]] = []
        try:
            for spec in self.head_specs:
                if spec.kind == "mha_pre_proj" and isinstance(spec.attn_module, nn.MultiheadAttention):
                    mha = spec.attn_module
                    orig_forward = mha.forward
                    saved.append((mha, orig_forward))

                    def _make_wrapped(mod: nn.MultiheadAttention) -> Any:
                        def _wrapped_forward(
                            query: torch.Tensor,
                            key: torch.Tensor,
                            value: torch.Tensor,
                            key_padding_mask: torch.Tensor | None = None,
                            need_weights: bool = True,
                            attn_mask: torch.Tensor | None = None,
                            average_attn_weights: bool = True,
                            is_causal: bool = False,
                        ) -> tuple[torch.Tensor, torch.Tensor | None]:
                            batch_first = getattr(mod, "batch_first", False)
                            q_in = query if batch_first else query.transpose(0, 1)
                            k_in = key if batch_first else key.transpose(0, 1)
                            v_in = value if batch_first else value.transpose(0, 1)

                            bsz, tgt_len, embed_dim = q_in.shape
                            src_len = k_in.shape[1]
                            num_heads = mod.num_heads
                            head_dim = mod.head_dim

                            if mod._qkv_same_embed_dim:
                                qkv = F.linear(q_in, mod.in_proj_weight, mod.in_proj_bias)
                                q, k, v = qkv.chunk(3, dim=-1)
                            else:
                                q_b = mod.in_proj_bias[:embed_dim] if mod.in_proj_bias is not None else None
                                k_b = (
                                    mod.in_proj_bias[embed_dim : 2 * embed_dim]
                                    if mod.in_proj_bias is not None
                                    else None
                                )
                                v_b = (
                                    mod.in_proj_bias[2 * embed_dim :]
                                    if mod.in_proj_bias is not None
                                    else None
                                )
                                q = F.linear(q_in, mod.q_proj_weight, q_b)
                                k = F.linear(k_in, mod.k_proj_weight, k_b)
                                v = F.linear(v_in, mod.v_proj_weight, v_b)

                            q = q.view(bsz, tgt_len, num_heads, head_dim).transpose(1, 2)
                            k = k.view(bsz, src_len, num_heads, head_dim).transpose(1, 2)
                            v = v.view(bsz, src_len, num_heads, head_dim).transpose(1, 2)

                            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(head_dim)
                            neg_inf = float("-inf")
                            if is_causal and attn_mask is None:
                                c_mask = torch.triu(
                                    torch.ones((tgt_len, src_len), dtype=torch.bool, device=q.device),
                                    diagonal=1,
                                )
                                scores = scores.masked_fill(c_mask.unsqueeze(0).unsqueeze(0), neg_inf)
                            if attn_mask is not None:
                                if attn_mask.dtype == torch.bool:
                                    m = attn_mask
                                    if m.ndim == 2:
                                        m = m.unsqueeze(0).unsqueeze(0)
                                    elif m.ndim == 3:
                                        m = m.view(bsz, num_heads, tgt_len, src_len)
                                    scores = scores.masked_fill(m, neg_inf)
                                else:
                                    m = attn_mask
                                    if m.ndim == 2:
                                        m = m.unsqueeze(0).unsqueeze(0)
                                    elif m.ndim == 3:
                                        m = m.view(bsz, num_heads, tgt_len, src_len)
                                    scores = scores + m
                            if key_padding_mask is not None:
                                if key_padding_mask.dtype == torch.bool:
                                    kp = key_padding_mask.unsqueeze(1).unsqueeze(2)
                                    scores = scores.masked_fill(kp, neg_inf)
                                else:
                                    scores = scores + key_padding_mask.unsqueeze(1).unsqueeze(2)

                            attn_probs = F.softmax(scores.float(), dim=-1)
                            attn_probs = torch.nan_to_num(attn_probs, nan=0.0).to(q.dtype)
                            z = torch.matmul(attn_probs, v)
                            z = z.transpose(1, 2).contiguous().view(bsz, tgt_len, embed_dim)
                            out = mod.out_proj(z)
                            if not batch_first:
                                out = out.transpose(0, 1)
                            if need_weights:
                                w_ret = attn_probs.mean(dim=1) if average_attn_weights else attn_probs
                                return out, w_ret
                            return out, None

                        return _wrapped_forward

                    mha.forward = _make_wrapped(mha)
            yield
        finally:
            for mha, orig_forward in saved:
                mha.forward = orig_forward

    @contextmanager
    def hook_context(
        self,
        *,
        capture_store: dict[str, torch.Tensor] | None = None,
        interventions: Mapping[str, torch.Tensor] | None = None,
        residual_perturbation: tuple[int, torch.Tensor] | None = None,
        alpha_perturbations: Mapping[str, tuple[float, torch.Tensor]] | None = None,
        enable_embed_grad: bool = False,
        grad_store: dict[str, torch.Tensor] | None = None,
        prompt_len: int | None = None,
    ) -> Iterator[dict[str, int]]:
        """Attach unified forward / pre-forward / autograd hooks cleanly."""
        handles: list[Any] = []
        fire_counts: dict[str, int] = {"heads": 0, "mlps": 0, "embeds": 0}
        interventions = interventions or {}
        alpha_perturbations = alpha_perturbations or {}

        with self._mha_out_proj_context():
            try:
                if enable_embed_grad:

                    def _embed_hook(_mod: nn.Module, _inp: Any, output: torch.Tensor) -> torch.Tensor:
                        fire_counts["embeds"] += 1
                        if isinstance(output, torch.Tensor) and not output.requires_grad:
                            return output.requires_grad_(True)
                        return output

                    handles.append(self.embed_module.register_forward_hook(_embed_hook))

                for hspec in self.head_specs:
                    layer_idx = hspec.layer_idx
                    n_heads = hspec.n_heads
                    d_head = hspec.d_head

                    def _make_head_pre_hook(
                        l_idx: int, nh: int, dh: int, is_hook_z: bool
                    ) -> Any:
                        def _apply_head_tensor(z_raw: torch.Tensor) -> torch.Tensor:
                            fire_counts["heads"] += 1
                            bsz, seq_len = z_raw.shape[0], z_raw.shape[1]
                            p_slice = seq_len if prompt_len is None else min(seq_len, prompt_len)
                            z_view = z_raw if is_hook_z else z_raw.view(bsz, seq_len, nh, dh)

                            if capture_store is not None:
                                for j in range(nh):
                                    cid = f"L{l_idx}.H{j}"
                                    captured = z_view[:, :p_slice, j, :]
                                    capture_store[cid] = (
                                        captured if enable_embed_grad else captured.detach()
                                    )

                            if grad_store is not None and enable_embed_grad and z_raw.requires_grad:

                                def _save_z_grad(
                                    grad: torch.Tensor,
                                    _l: int = l_idx,
                                    _nh: int = nh,
                                    _dh: int = dh,
                                    _ps: int = p_slice,
                                ) -> None:
                                    g_view = grad if is_hook_z else grad.view(grad.shape[0], grad.shape[1], _nh, _dh)
                                    for j in range(_nh):
                                        grad_store[f"L{_l}.H{j}"] = g_view[:, :_ps, j, :].detach()

                                z_raw.register_hook(_save_z_grad)

                            modified: torch.Tensor | None = None
                            for j in range(nh):
                                cid = f"L{l_idx}.H{j}"
                                if cid in interventions:
                                    if modified is None:
                                        modified = z_view.clone()
                                    target = interventions[cid].to(
                                        device=z_view.device, dtype=z_view.dtype
                                    )
                                    if target.shape[0] != bsz and bsz % target.shape[0] == 0:
                                        target = target.repeat(bsz // target.shape[0], 1, 1)
                                    patch_len = min(seq_len, target.shape[1])
                                    modified[:, :patch_len, j, :] = target[:, :patch_len, :]
                                if cid in alpha_perturbations:
                                    alpha, diff = alpha_perturbations[cid]
                                    if modified is None:
                                        modified = z_view.clone()
                                    diff_t = diff.to(device=z_view.device, dtype=z_view.dtype)
                                    if diff_t.shape[0] != bsz and bsz % diff_t.shape[0] == 0:
                                        diff_t = diff_t.repeat(bsz // diff_t.shape[0], 1, 1)
                                    modified[:, :p_slice, j, :] = (
                                        modified[:, :p_slice, j, :] - float(alpha) * diff_t[:, :p_slice, :]
                                    )

                            if residual_perturbation is not None and residual_perturbation[0] == l_idx:
                                delta_rand = residual_perturbation[1].to(
                                    device=z_view.device, dtype=z_view.dtype
                                )
                                if modified is None:
                                    modified = z_view.clone()
                                if delta_rand.shape[0] != bsz and bsz % delta_rand.shape[0] == 0:
                                    delta_rand = delta_rand.repeat(bsz // delta_rand.shape[0], 1, 1, 1)
                                modified[:, :p_slice, :, :] = (
                                    modified[:, :p_slice, :, :] + delta_rand[:, :p_slice, :, :]
                                )

                            if modified is not None:
                                return modified if is_hook_z else modified.reshape(bsz, seq_len, nh * dh)
                            return z_raw

                        if is_hook_z:

                            def _hook_z_fn(_mod: nn.Module, _inp: Any, output: torch.Tensor) -> torch.Tensor:
                                return _apply_head_tensor(output)

                            return _hook_z_fn

                        def _pre_proj_fn(
                            _mod: nn.Module, args: tuple[Any, ...]
                        ) -> tuple[Any, ...] | None:
                            z_new = _apply_head_tensor(args[0])
                            if z_new is args[0]:
                                return None
                            return (z_new, *args[1:])

                        return _pre_proj_fn

                    if hspec.kind == "hook_z":
                        handles.append(
                            hspec.module.register_forward_hook(
                                _make_head_pre_hook(layer_idx, n_heads, d_head, True)
                            )
                        )
                    else:
                        handles.append(
                            hspec.module.register_forward_pre_hook(
                                _make_head_pre_hook(layer_idx, n_heads, d_head, False)
                            )
                        )

                for mspec in self.mlp_specs:
                    layer_idx = mspec.layer_idx

                    def _make_mlp_hook(l_idx: int) -> Any:
                        def _mlp_hook_fn(_mod: nn.Module, _inp: Any, output: Any) -> Any:
                            fire_counts["mlps"] += 1
                            is_tuple = isinstance(output, tuple)
                            out_t = output[0] if is_tuple else output
                            bsz, seq_len, _ = out_t.shape
                            p_slice = seq_len if prompt_len is None else min(seq_len, prompt_len)
                            cid = f"L{l_idx}.MLP"

                            if capture_store is not None:
                                captured = out_t[:, :p_slice, :]
                                capture_store[cid] = (
                                    captured if enable_embed_grad else captured.detach()
                                )

                            if grad_store is not None and enable_embed_grad and out_t.requires_grad:

                                def _save_mlp_grad(
                                    grad: torch.Tensor, _cid: str = cid, _ps: int = p_slice
                                ) -> None:
                                    grad_store[_cid] = grad[:, :_ps, :].detach()

                                out_t.register_hook(_save_mlp_grad)

                            modified: torch.Tensor | None = None
                            if cid in interventions:
                                modified = out_t.clone()
                                target = interventions[cid].to(device=out_t.device, dtype=out_t.dtype)
                                if target.shape[0] != bsz and bsz % target.shape[0] == 0:
                                    target = target.repeat(bsz // target.shape[0], 1, 1)
                                patch_len = min(seq_len, target.shape[1])
                                modified[:, :patch_len, :] = target[:, :patch_len, :]
                            if cid in alpha_perturbations:
                                alpha, diff = alpha_perturbations[cid]
                                if modified is None:
                                    modified = out_t.clone()
                                diff_t = diff.to(device=out_t.device, dtype=out_t.dtype)
                                if diff_t.shape[0] != bsz and bsz % diff_t.shape[0] == 0:
                                    diff_t = diff_t.repeat(bsz // diff_t.shape[0], 1, 1)
                                modified[:, :p_slice, :] = (
                                    modified[:, :p_slice, :] - float(alpha) * diff_t[:, :p_slice, :]
                                )

                            if modified is not None:
                                return (modified, *output[1:]) if is_tuple else modified
                            return output

                        return _mlp_hook_fn

                    handles.append(mspec.module.register_forward_hook(_make_mlp_hook(layer_idx)))

                yield fire_counts
            finally:
                for h in handles:
                    h.remove()

    def _score_logprob_from_batch(
        self,
        logits_clean: torch.Tensor,
        batch: PreparedBatch,
        logits_corrupt: torch.Tensor | None = None,
    ) -> torch.Tensor:
        lp_clean = compute_sequence_logprob_with_eos(
            logits_clean,
            batch.clean_full_ids,
            self.eos_token_id,
            attention_mask=batch.clean_full_mask,
            prompt_lengths=batch.clean_prompt_lengths,
            logits_are_shifted=False,
        )
        if not torch.isfinite(lp_clean).all().item():
            raise FloatingPointError("Non-finite clean log-probability encountered in causal metric.")

        if (
            logits_corrupt is not None
            and batch.corrupt_ans_full_ids is not None
            and batch.corrupt_ans_prompt_lengths is not None
        ):
            lp_corrupt = compute_sequence_logprob_with_eos(
                logits_corrupt,
                batch.corrupt_ans_full_ids,
                self.eos_token_id,
                attention_mask=batch.corrupt_ans_full_mask,
                prompt_lengths=batch.corrupt_ans_prompt_lengths,
                logits_are_shifted=False,
            )
            if not torch.isfinite(lp_corrupt).all().item():
                raise FloatingPointError(
                    "Non-finite corrupted log-probability encountered in causal metric."
                )
            return torch.where(batch.has_corrupted_answer, lp_clean - lp_corrupt, lp_clean)
        return lp_clean

    def compute_metric(
        self,
        batch: PreparedBatch,
        *,
        interventions: Mapping[str, torch.Tensor] | None = None,
        residual_perturbation: tuple[int, torch.Tensor] | None = None,
        alpha_perturbations: Mapping[str, tuple[float, torch.Tensor]] | None = None,
        capture_store: dict[str, torch.Tensor] | None = None,
        enable_embed_grad: bool = False,
        grad_store: dict[str, torch.Tensor] | None = None,
        use_corrupt_prompt: bool = False,
    ) -> torch.Tensor:
        """Compute scalar causal metric ``M(x)`` (shape ``(B,)``) under optional hooks."""
        bsz = batch.clean_full_ids.shape[0]
        p_len = batch.prompt_len

        if use_corrupt_prompt and batch.corrupt_prompt_ids is not None and batch.corrupt_prompt_mask is not None:
            clean_ids = batch.clean_full_ids.clone()
            clean_mask = batch.clean_full_mask.clone()
            clean_ids[:, :p_len] = torch.where(
                batch.has_corrupted_prompt.unsqueeze(1),
                batch.corrupt_prompt_ids,
                clean_ids[:, :p_len],
            )
            clean_mask[:, :p_len] = torch.where(
                batch.has_corrupted_prompt.unsqueeze(1),
                batch.corrupt_prompt_mask,
                clean_mask[:, :p_len],
            )
            p_lens_clean = torch.where(
                batch.has_corrupted_prompt,
                batch.corrupt_prompt_mask.sum(dim=-1),
                batch.clean_prompt_lengths,
            )
            if batch.corrupt_ans_full_ids is not None and batch.corrupt_ans_full_mask is not None:
                corr_ids = batch.corrupt_ans_full_ids.clone()
                corr_mask = batch.corrupt_ans_full_mask.clone()
                corr_ids[:, :p_len] = clean_ids[:, :p_len]
                corr_mask[:, :p_len] = clean_mask[:, :p_len]
            else:
                corr_ids = None
                corr_mask = None
        else:
            clean_ids = batch.clean_full_ids
            clean_mask = batch.clean_full_mask
            p_lens_clean = batch.clean_prompt_lengths
            corr_ids = batch.corrupt_ans_full_ids
            corr_mask = batch.corrupt_ans_full_mask

        has_corrupt_ans = bool(batch.has_corrupted_answer.any().item()) and corr_ids is not None

        with self.hook_context(
            capture_store=capture_store,
            interventions=interventions,
            residual_perturbation=residual_perturbation,
            alpha_perturbations=alpha_perturbations,
            enable_embed_grad=enable_embed_grad,
            grad_store=grad_store,
            prompt_len=p_len,
        ) as fire_counts:
            if has_corrupt_ans and corr_ids is not None and corr_mask is not None:
                cat_ids = torch.cat([clean_ids, corr_ids], dim=0)
                cat_mask = torch.cat([clean_mask, corr_mask], dim=0)
                cat_logits = self.forward_logits(cat_ids, attention_mask=cat_mask)
                logits_clean = cat_logits[:bsz]
                logits_corrupt = cat_logits[bsz:]
            else:
                logits_clean = self.forward_logits(clean_ids, attention_mask=clean_mask)
                logits_corrupt = None

        if fire_counts["heads"] != self.n_layers or fire_counts["mlps"] != self.n_layers:
            raise RuntimeError(
                f"Hook count mismatch: expected {self.n_layers} head/mlp hooks, "
                f"got heads={fire_counts['heads']}, mlps={fire_counts['mlps']}."
            )

        lp_clean = compute_sequence_logprob_with_eos(
            logits_clean,
            clean_ids,
            self.eos_token_id,
            attention_mask=clean_mask,
            prompt_lengths=p_lens_clean,
            logits_are_shifted=False,
        )
        if not torch.isfinite(lp_clean).all().item():
            raise FloatingPointError("Non-finite clean log-probability in causal metric.")

        if logits_corrupt is not None and corr_ids is not None and corr_mask is not None:
            lp_corrupt = compute_sequence_logprob_with_eos(
                logits_corrupt,
                corr_ids,
                self.eos_token_id,
                attention_mask=corr_mask,
                prompt_lengths=p_lens_clean,
                logits_are_shifted=False,
            )
            if not torch.isfinite(lp_corrupt).all().item():
                raise FloatingPointError("Non-finite corrupted log-probability in causal metric.")
            return torch.where(batch.has_corrupted_answer, lp_clean - lp_corrupt, lp_clean)
        return lp_clean

    @torch.no_grad()
    def capture_prompt_activations(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        *,
        interventions: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run ``no_grad`` pass and capture all head and MLP activations."""
        captured: dict[str, torch.Tensor] = {}
        with self.hook_context(
            capture_store=captured,
            interventions=interventions,
            prompt_len=input_ids.shape[1],
        ) as fire_counts:
            _ = self.forward_logits(input_ids, attention_mask=attention_mask)
        if fire_counts["heads"] != self.n_layers or fire_counts["mlps"] != self.n_layers:
            raise RuntimeError(
                f"Capture hook mismatch: heads={fire_counts['heads']}, mlps={fire_counts['mlps']}."
            )
        return captured


def _infer_toy_cfg_from_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    model_cfg: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = dict(model_cfg or {})
    if "tok_emb.weight" in state_dict:
        vocab_size, d_model = state_dict["tok_emb.weight"].shape
        cfg.setdefault("vocab_size", int(vocab_size))
        cfg.setdefault("d_model", int(d_model))
    if "pos_emb.weight" in state_dict:
        cfg.setdefault("max_seq_len", int(state_dict["pos_emb.weight"].shape[0]))
    layer_indices: set[int] = set()
    for key in state_dict:
        m = re.match(r"blocks\.(\d+)\.", key)
        if m:
            layer_indices.add(int(m.group(1)))
    if layer_indices:
        cfg.setdefault("n_layers", max(layer_indices) + 1)
    if "blocks.0.mlp.fc1.weight" in state_dict:
        cfg.setdefault("d_mlp", int(state_dict["blocks.0.mlp.fc1.weight"].shape[0]))

    d_model = int(cfg.get("d_model", 32))
    n_heads = int(cfg.get("n_heads", 2))
    d_head = int(cfg.get("d_head", max(1, d_model // n_heads)))
    return {
        "vocab_size": int(cfg.get("vocab_size", 64)),
        "d_model": d_model,
        "n_layers": int(cfg.get("n_layers", 2)),
        "n_heads": n_heads,
        "d_head": d_head,
        "d_mlp": int(cfg.get("d_mlp", 4 * d_model)),
        "max_seq_len": int(cfg.get("max_seq_len", 32)),
        "n_kv_heads": cfg.get("n_kv_heads"),
    }


def _try_build_m2_model(
    model_cfg: Mapping[str, Any],
    state_dict: Mapping[str, torch.Tensor],
) -> nn.Module | None:
    try:
        pilot_mod = importlib.import_module("aaai_rlvr_llc.pilot")
    except Exception:
        return None
    for builder_name in ("build_toy_transformer", "ToyArithmeticTransformer"):
        builder = getattr(pilot_mod, builder_name, None)
        if builder is None:
            continue
        try:
            if isinstance(builder, type):
                inst = builder(**model_cfg)
            else:
                inst = builder(model_cfg)
            inst.load_state_dict(state_dict, strict=True)
            return inst
        except Exception:
            continue
    return None


def _tokenizer_from_payload(
    payload: Mapping[str, Any],
    vocab_size: int,
    model_cfg: Mapping[str, Any] | None = None,
) -> Any:
    tok = payload.get("tokenizer")
    if tok is not None and hasattr(tok, "encode"):
        return tok
    for key in ("tokenizer_vocab", "vocab", "char_to_id", "token_to_id"):
        mapping = payload.get(key)
        if isinstance(mapping, Mapping) and len(mapping) > 0:
            return DictVocabTokenizer(mapping)
    if model_cfg and isinstance(model_cfg.get("name_or_path"), str):
        cand_dir = Path(model_cfg["name_or_path"])
        if cand_dir.is_dir() and (cand_dir / "tokenizer_config.json").is_file():
            from transformers import AutoTokenizer

            tok_hf = AutoTokenizer.from_pretrained(str(cand_dir))
            if tok_hf.pad_token_id is None:
                tok_hf.pad_token_id = tok_hf.eos_token_id
            tok_hf.padding_side = "left"
            return tok_hf
    return SimpleArithmeticTokenizer(vocab_size=vocab_size)


def load_model_for_causal(
    checkpoint_path: str | Path | nn.Module,
    *,
    model_cfg: Mapping[str, Any] | None = None,
    tokenizer: Any | None = None,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float32,
) -> ModelHookAdapter:
    """Load an in-memory module, HF directory, ``.safetensors``, or ``.pt`` checkpoint."""
    target_device = torch.device(device)

    if isinstance(checkpoint_path, nn.Module):
        model = checkpoint_path.to(device=target_device, dtype=dtype)
        model.eval()
        if tokenizer is None:
            vsize = int(getattr(model, "vocab_size", getattr(getattr(model, "config", None), "vocab_size", 64)))
            tokenizer = SimpleArithmeticTokenizer(vocab_size=vsize)
        return ModelHookAdapter(model, tokenizer)

    ckpt_p = Path(checkpoint_path)
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {ckpt_p}")

    # Case 1: HuggingFace directory
    if ckpt_p.is_dir():
        if not (ckpt_p / "config.json").is_file():
            raise ValueError(f"Directory checkpoint missing config.json: {ckpt_p}")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(str(ckpt_p), torch_dtype=dtype)
        model.to(target_device)
        model.eval()
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(str(ckpt_p))
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id
            tokenizer.padding_side = "left"
        return ModelHookAdapter(model, tokenizer)

    if ckpt_p.stat().st_size == 0:
        raise ValueError(f"Checkpoint file is empty: {ckpt_p}")

    # Case 2: .safetensors single file
    if ckpt_p.suffix == ".safetensors":
        from safetensors.torch import load_file

        state_dict = load_file(str(ckpt_p), device=str(target_device))
        sibling_cfg = ckpt_p.parent / "config.json"
        if sibling_cfg.is_file():
            from transformers import AutoModelForCausalLM, AutoTokenizer

            model = AutoModelForCausalLM.from_pretrained(str(ckpt_p.parent), dtype=dtype)
            model.to(device=target_device)
            model.eval()
            if tokenizer is None:
                tokenizer = AutoTokenizer.from_pretrained(str(ckpt_p.parent))
                if tokenizer.pad_token_id is None:
                    tokenizer.pad_token_id = tokenizer.eos_token_id
                tokenizer.padding_side = "left"
            return ModelHookAdapter(model, tokenizer)

        inferred = _infer_toy_cfg_from_state_dict(state_dict, model_cfg)
        model = ToyTransformerBackbone(**inferred)
        model.load_state_dict(state_dict, strict=True)
        model.to(device=target_device, dtype=dtype)
        model.eval()
        tok = tokenizer or SimpleArithmeticTokenizer(vocab_size=inferred["vocab_size"])
        return ModelHookAdapter(model, tok)

    # Case 3: .pt / .pth / .ckpt
    try:
        payload = torch.load(str(ckpt_p), map_location=target_device, weights_only=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to load PyTorch checkpoint {ckpt_p}: {exc}") from exc

    if isinstance(payload, nn.Module):
        model = payload.to(device=target_device, dtype=dtype)
        model.eval()
        if tokenizer is None:
            vsize = int(getattr(model, "vocab_size", getattr(getattr(model, "config", None), "vocab_size", 64)))
            tokenizer = SimpleArithmeticTokenizer(vocab_size=vsize)
        return ModelHookAdapter(model, tokenizer)

    if not isinstance(payload, Mapping):
        raise ValueError(f"Unsupported checkpoint payload type {type(payload).__name__} in {ckpt_p}.")

    hf_ref = payload.get("hf_model_dir") or payload.get("pretrained_model_name_or_path")
    state_dict = payload.get("model_state_dict") or payload.get("state_dict")

    if hf_ref is not None:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        model = AutoModelForCausalLM.from_pretrained(str(hf_ref), torch_dtype=dtype)
        if isinstance(state_dict, Mapping):
            model.load_state_dict(state_dict, strict=False)
        model.to(target_device)
        model.eval()
        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(str(hf_ref))
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token_id = tokenizer.eos_token_id
            tokenizer.padding_side = "left"
        return ModelHookAdapter(model, tokenizer)

    if state_dict is None and all(isinstance(v, torch.Tensor) for v in payload.values()):
        state_dict = payload

    if not isinstance(state_dict, Mapping) or len(state_dict) == 0:
        raise ValueError(f"Checkpoint {ckpt_p} contains neither nn.Module nor valid state_dict.")

    raw_cfg = payload.get("model_config") or payload.get("config") or payload.get("architecture")
    merged_cfg = dict(model_cfg or {})
    if isinstance(raw_cfg, Mapping):
        merged_cfg.update(raw_cfg)

    inferred = _infer_toy_cfg_from_state_dict(state_dict, merged_cfg)
    model = _try_build_m2_model(inferred, state_dict)
    if model is None:
        model = ToyTransformerBackbone(**inferred)
        model.load_state_dict(state_dict, strict=True)

    model.to(device=target_device, dtype=dtype)
    model.eval()
    tok = tokenizer or _tokenizer_from_payload(payload, inferred["vocab_size"], merged_cfg)
    return ModelHookAdapter(model, tok)


def bootstrap_ci(
    values: Sequence[float] | np.ndarray,
    *,
    num_bootstrap: int = 200,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return deterministic clamped ``(mean, ci_low, ci_high)`` with 95% percentile CI."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("bootstrap_ci requires a non-empty 1D array of values.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("bootstrap_ci received non-finite (NaN/Inf) values.")

    mean_val = float(np.mean(arr))
    if arr.size == 1 or float(np.ptp(arr)) == 0.0 or num_bootstrap <= 1:
        return mean_val, mean_val, mean_val

    rng = np.random.Generator(np.random.PCG64(int(seed)))
    indices = rng.integers(0, arr.size, size=(int(num_bootstrap), arr.size))
    boot_means = np.mean(arr[indices], axis=1)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    ci_low_f = min(float(ci_low), mean_val)
    ci_high_f = max(float(ci_high), mean_val)
    return mean_val, ci_low_f, ci_high_f


def _build_replacement_map(
    adapter: ModelHookAdapter,
    batch: PreparedBatch,
    clean_acts: Mapping[str, torch.Tensor],
    *,
    replacement_type: str,
) -> tuple[dict[str, torch.Tensor], bool]:
    """Build per-component replacement tensors of shape ``(B, S, D)``."""
    bsz = batch.clean_full_ids.shape[0]
    seq_len = next(iter(clean_acts.values())).shape[1]
    use_full = seq_len == batch.clean_full_ids.shape[1]
    mask = (batch.clean_full_mask if use_full else batch.clean_prompt_mask).to(dtype=torch.float32)
    denom = mask.sum().clamp(min=1.0)

    if replacement_type == "mean_ablation":
        repl: dict[str, torch.Tensor] = {}
        for cid, act in clean_acts.items():
            m = mask.unsqueeze(-1).to(dtype=act.dtype)
            pooled = (act * m).sum(dim=(0, 1)) / denom.to(dtype=act.dtype)
            repl[cid] = pooled.view(1, 1, -1).expand(bsz, seq_len, -1).clone()
        return repl, False

    if replacement_type == "zero_ablation":
        return {cid: torch.zeros_like(act) for cid, act in clean_acts.items()}, False

    if replacement_type in {"symmetric_contrast", "contrast_resample"}:
        if (
            batch.corrupt_prompt_ids is not None
            and batch.corrupt_prompt_mask is not None
            and bool(batch.has_corrupted_prompt.any().item())
        ):
            if use_full:
                p_len = batch.prompt_len
                c_full_ids = batch.clean_full_ids.clone()
                c_full_mask = batch.clean_full_mask.clone()
                c_full_ids[:, :p_len] = torch.where(
                    batch.has_corrupted_prompt.unsqueeze(1),
                    batch.corrupt_prompt_ids,
                    c_full_ids[:, :p_len],
                )
                c_full_mask[:, :p_len] = torch.where(
                    batch.has_corrupted_prompt.unsqueeze(1),
                    batch.corrupt_prompt_mask,
                    c_full_mask[:, :p_len],
                )
                corrupt_acts = adapter.capture_prompt_activations(c_full_ids, c_full_mask)
            else:
                corrupt_acts = adapter.capture_prompt_activations(
                    batch.corrupt_prompt_ids, batch.corrupt_prompt_mask
                )
            repl = {}
            has_cp = batch.has_corrupted_prompt.view(bsz, 1, 1)
            for cid, c_act in clean_acts.items():
                k_act = corrupt_acts[cid]
                if bsz > 1:
                    rolled = torch.roll(c_act, shifts=-1, dims=0)
                    repl[cid] = torch.where(has_cp, k_act, rolled)
                else:
                    m = mask.unsqueeze(-1).to(dtype=c_act.dtype)
                    mean_act = ((c_act * m).sum(dim=(0, 1)) / denom.to(dtype=c_act.dtype)).view(1, 1, -1).expand_as(c_act)
                    repl[cid] = torch.where(has_cp, k_act, mean_act)
            return repl, True

        if bsz >= 2:
            return {cid: torch.roll(act, shifts=-1, dims=0) for cid, act in clean_acts.items()}, False

        # N == 1 fallback without corrupted prompt: mean ablation
        repl = {}
        for cid, act in clean_acts.items():
            m = mask.unsqueeze(-1).to(dtype=act.dtype)
            pooled = (act * m).sum(dim=(0, 1)) / denom.to(dtype=act.dtype)
            repl[cid] = pooled.view(1, 1, -1).expand(bsz, seq_len, -1).clone()
        return repl, False

    raise ValueError(
        f"Unsupported replacement_type {replacement_type!r}; "
        "expected 'mean_ablation', 'symmetric_contrast', 'contrast_resample', or 'zero_ablation'."
    )


def _component_order_key(adapter: ModelHookAdapter, cid: str) -> tuple[int, int, int]:
    layer_idx, kind, head_idx = adapter.parse_component_id(cid)
    if kind == "head":
        return (layer_idx, 0, int(head_idx or 0))
    if kind == "mlp":
        return (layer_idx, 1, 0)
    return (layer_idx, 2, int(head_idx or 0))


@torch.no_grad()
def compute_path_patching_effects(
    adapter: ModelHookAdapter,
    batch: PreparedBatch,
    clean_metric: torch.Tensor,
    clean_acts: Mapping[str, torch.Tensor],
    repl_acts: Mapping[str, torch.Tensor],
    sender_id: str,
    *,
    max_downstream_receivers: int = 24,
) -> np.ndarray:
    """Wang et al. (2023) frozen-path patching across direct residual + downstream receivers."""
    sender_layer, sender_kind, _ = adapter.parse_component_id(sender_id)
    if sender_kind == "rand":
        # Orthogonal random-direction control has zero structured downstream pathway
        return np.zeros((batch.clean_full_ids.shape[0],), dtype=np.float64)
    if (repl_acts[sender_id] - clean_acts[sender_id]).abs().max().item() <= 1e-7:
        return np.zeros((batch.clean_full_ids.shape[0],), dtype=np.float64)

    sender_order = _component_order_key(adapter, sender_id)
    downstream = [
        cid
        for cid in adapter.all_component_ids
        if _component_order_key(adapter, cid) > sender_order
        and not (sender_kind == "head" and adapter.parse_component_id(cid)[0] == sender_layer and adapter.parse_component_id(cid)[1] == "head")
    ]

    # Case A: Direct residual path (sender -> logits), freezing all downstream components at clean
    direct_interventions: dict[str, torch.Tensor] = {sender_id: repl_acts[sender_id]}
    for cid in downstream:
        direct_interventions[cid] = clean_acts[cid]
    m_direct = adapter.compute_metric(batch, interventions=direct_interventions)
    best_effects = (clean_metric - m_direct).detach().float().cpu().numpy().astype(np.float64)
    best_abs_mean = float(abs(np.mean(best_effects)))

    if not downstream:
        return best_effects

    # Group downstream receivers by layer/kind so Pass 3 computes all heads in a layer together
    downstream_layers = sorted({adapter.parse_component_id(cid)[0] for cid in downstream})
    receivers_probed = 0

    for recv_layer in downstream_layers:
        if receivers_probed >= max_downstream_receivers:
            break

        # 1. Downstream heads in recv_layer (if recv_layer > sender_layer)
        if recv_layer > sender_layer:
            recv_heads = [f"L{recv_layer}.H{j}" for j in range(adapter.n_heads)]
            freeze_before: dict[str, torch.Tensor] = {sender_id: repl_acts[sender_id]}
            for cid in downstream:
                c_layer, c_kind, _ = adapter.parse_component_id(cid)
                if c_layer < recv_layer:
                    freeze_before[cid] = clean_acts[cid]

            # Pass 3: isolate sender -> recv_heads
            cap_store = adapter.capture_prompt_activations(
                batch.clean_full_ids,
                batch.clean_full_mask,
                interventions=freeze_before,
            )
            for rh in recv_heads:
                if receivers_probed >= max_downstream_receivers:
                    break
                diff = (cap_store[rh] - clean_acts[rh]).abs().max().item()
                if diff <= 1e-7:
                    continue
                receivers_probed += 1
                m_recv = adapter.compute_metric(batch, interventions={rh: cap_store[rh]})
                eff = (clean_metric - m_recv).detach().float().cpu().numpy().astype(np.float64)
                abs_mean = float(abs(np.mean(eff)))
                if abs_mean > best_abs_mean:
                    best_abs_mean = abs_mean
                    best_effects = eff

        # 2. Downstream MLP in recv_layer
        recv_mlp = f"L{recv_layer}.MLP"
        if recv_mlp in downstream and receivers_probed < max_downstream_receivers:
            freeze_before_mlp: dict[str, torch.Tensor] = {sender_id: repl_acts[sender_id]}
            for cid in downstream:
                c_layer, c_kind, _ = adapter.parse_component_id(cid)
                if c_layer < recv_layer or (c_layer == recv_layer and c_kind == "head"):
                    freeze_before_mlp[cid] = clean_acts[cid]
            cap_mlp_store = adapter.capture_prompt_activations(
                batch.clean_full_ids,
                batch.clean_full_mask,
                interventions=freeze_before_mlp,
            )
            diff_mlp = (cap_mlp_store[recv_mlp] - clean_acts[recv_mlp]).abs().max().item()
            if diff_mlp > 1e-7:
                receivers_probed += 1
                m_recv_mlp = adapter.compute_metric(
                    batch, interventions={recv_mlp: cap_mlp_store[recv_mlp]}
                )
                eff_mlp = (clean_metric - m_recv_mlp).detach().float().cpu().numpy().astype(np.float64)
                abs_mean_mlp = float(abs(np.mean(eff_mlp)))
                if abs_mean_mlp > best_abs_mean:
                    best_abs_mean = abs_mean_mlp
                    best_effects = eff_mlp

    return best_effects


@torch.no_grad()
def run_exact_interventions(
    adapter: ModelHookAdapter,
    *,
    examples: Sequence[Mapping[str, Any]],
    split: str,
    candidate_components: Sequence[str],
    random_control_components: Sequence[str],
    metric_types: Sequence[str],
    replacement_types: Sequence[str],
    run_id: str,
    condition: str,
    seed: int,
    step: int,
    bootstrap_samples: int = 200,
    batch_size: int = 16,
    rng_seed: int = 42,
) -> list[dict[str, Any]]:
    """Run ``act_patch``, ``path_patch``, and ``ablation`` for candidates & controls."""
    if not examples:
        raise ValueError(f"Split {split!r} cannot be empty for exact interventions.")

    target_entries: list[tuple[str, bool]] = [(c, False) for c in candidate_components] + [
        (c, True) for c in random_control_components
    ]

    # Accumulate per-example effects across mini-batches per (component_id, is_ctrl, metric_type, repl_type)
    effects_acc: dict[tuple[str, bool, str, str], list[float]] = {
        (cid, is_ctrl, mtype, rtype): []
        for cid, is_ctrl in target_entries
        for mtype in metric_types
        for rtype in replacement_types
    }

    for start in range(0, len(examples), max(1, int(batch_size))):
        chunk = examples[start : start + max(1, int(batch_size))]
        batch = adapter.prepare_batch(chunk)
        clean_acts = adapter.capture_prompt_activations(
            batch.clean_full_ids, batch.clean_full_mask
        )
        clean_metric = adapter.compute_metric(batch)

        for rtype in replacement_types:
            repl_acts, has_paired_corrupt_prompt = _build_replacement_map(
                adapter, batch, clean_acts, replacement_type=rtype
            )
            corrupt_base_metric: torch.Tensor | None = None
            if (
                "act_patch" in metric_types
                and rtype in {"symmetric_contrast", "contrast_resample"}
                and has_paired_corrupt_prompt
            ):
                corrupt_base_metric = adapter.compute_metric(batch, use_corrupt_prompt=True)

            for cid, is_ctrl in target_entries:
                _, c_kind, rand_idx = adapter.parse_component_id(cid)

                if c_kind == "rand":
                    # Orthogonal random-direction control hook in layer 0
                    gen = torch.Generator(device="cpu").manual_seed(int(rng_seed) + int(rand_idx or 0) * 997)
                    rand_dir = torch.randn(
                        (1, 1, adapter.n_heads, adapter.d_head),
                        generator=gen,
                        dtype=torch.float32,
                    ).to(device=adapter.device, dtype=adapter.dtype)
                    rand_dir = rand_dir / rand_dir.norm().clamp(min=1e-6)
                    # Project onto tiny orthogonal perturbation scaled to 1e-2 of mean norm
                    l0_stack = torch.stack(
                        [clean_acts[f"L0.H{j}"] for j in range(adapter.n_heads)], dim=2
                    )
                    proj = (l0_stack * rand_dir).sum(dim=(-1, -2), keepdim=True)
                    delta_rand = -0.01 * proj * rand_dir
                    m_rand = adapter.compute_metric(batch, residual_perturbation=(0, delta_rand))
                    eff_rand = (clean_metric - m_rand).detach().float().cpu().numpy().astype(np.float64)
                    for mtype in metric_types:
                        if mtype == "path_patch":
                            effects_acc[(cid, is_ctrl, mtype, rtype)].extend([0.0] * len(chunk))
                        else:
                            effects_acc[(cid, is_ctrl, mtype, rtype)].extend(eff_rand.tolist())
                    continue

                # Clean-to-replacement perturbation (used by ablation and fallback act_patch)
                m_noised = adapter.compute_metric(batch, interventions={cid: repl_acts[cid]})
                noised_shift = (clean_metric - m_noised).detach().float().cpu().numpy().astype(np.float64)

                for mtype in metric_types:
                    if mtype == "ablation":
                        effects_acc[(cid, is_ctrl, mtype, rtype)].extend(noised_shift.tolist())
                    elif mtype == "act_patch":
                        if corrupt_base_metric is not None:
                            m_denoised = adapter.compute_metric(
                                batch,
                                interventions={cid: clean_acts[cid]},
                                use_corrupt_prompt=True,
                            )
                            eff = (
                                (m_denoised - corrupt_base_metric)
                                .detach()
                                .float()
                                .cpu()
                                .numpy()
                                .astype(np.float64)
                            )
                            effects_acc[(cid, is_ctrl, mtype, rtype)].extend(eff.tolist())
                        else:
                            effects_acc[(cid, is_ctrl, mtype, rtype)].extend(noised_shift.tolist())
                    elif mtype == "path_patch":
                        eff_path = compute_path_patching_effects(
                            adapter,
                            batch,
                            clean_metric,
                            clean_acts,
                            repl_acts,
                            cid,
                        )
                        effects_acc[(cid, is_ctrl, mtype, rtype)].extend(eff_path.tolist())
                    else:
                        raise ValueError(f"Unsupported exact metric_type: {mtype!r}.")

    records: list[dict[str, Any]] = []
    for offset, (cid, is_ctrl, mtype, rtype) in enumerate(sorted(effects_acc.keys())):
        vals = effects_acc[(cid, is_ctrl, mtype, rtype)]
        mean_val, ci_low, ci_high = bootstrap_ci(
            vals,
            num_bootstrap=bootstrap_samples,
            seed=int(rng_seed) + offset,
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
                "metric_type": str(mtype),
                "replacement_type": str(rtype),
                "effect_mean": float(mean_val),
                "effect_ci_low": float(ci_low),
                "effect_ci_high": float(ci_high),
                "is_random_control": bool(is_ctrl),
                "change_detected": False,
            }
        )

    return records
