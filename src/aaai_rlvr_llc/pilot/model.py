"""Controlled toy transformer model for Phase 0 calibration & fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
import torch.nn.functional as F

from aaai_rlvr_llc.causal.patching import SimpleArithmeticTokenizer, ToyTransformerBackbone


class ToyArithmeticTransformer(ToyTransformerBackbone):
    """Causal toy transformer compatible with M3 training, M4 causal, and M5 LLC."""

    def get_config_dict(self) -> dict[str, Any]:
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "n_layers": self.n_layers,
            "n_heads": self.n_heads,
            "d_head": self.d_head,
            "d_mlp": self.d_mlp,
            "max_seq_len": self.max_seq_len,
        }

    @torch.no_grad()
    def generate_tokens(
        self,
        prompt_ids: torch.Tensor,
        *,
        max_new_tokens: int = 12,
        eos_token_id: int = 2,
        temperature: float = 1.0,
        do_sample: bool = False,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Autoregressively generate completion token IDs of shape ``(B, T_gen)``."""
        self.eval()
        cur = prompt_ids
        bsz = cur.shape[0]
        finished = torch.zeros(bsz, dtype=torch.bool, device=cur.device)
        generated: list[torch.Tensor] = []

        for _ in range(max_new_tokens):
            if cur.shape[1] >= self.max_seq_len:
                cur_in = cur[:, -self.max_seq_len :]
            else:
                cur_in = cur
            logits = self(cur_in)[:, -1, :]
            if do_sample and temperature > 0.0:
                probs = F.softmax(logits.float() / float(temperature), dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
            else:
                next_tok = logits.argmax(dim=-1)
            next_tok = torch.where(finished, torch.full_like(next_tok, eos_token_id), next_tok)
            generated.append(next_tok)
            finished = finished | (next_tok == eos_token_id)
            cur = torch.cat([cur, next_tok.unsqueeze(-1)], dim=1)
            if bool(finished.all().item()):
                break

        return torch.stack(generated, dim=1)


def build_toy_transformer(model_cfg: Mapping[str, Any]) -> ToyArithmeticTransformer:
    """Build ``ToyArithmeticTransformer`` from a config mapping."""
    return ToyArithmeticTransformer(
        vocab_size=int(model_cfg.get("vocab_size", 64)),
        d_model=int(model_cfg.get("d_model", 32)),
        n_layers=int(model_cfg.get("n_layers", 2)),
        n_heads=int(model_cfg.get("n_heads", 2)),
        d_head=int(model_cfg["d_head"]) if model_cfg.get("d_head") is not None else None,
        d_mlp=int(model_cfg["d_mlp"]) if model_cfg.get("d_mlp") is not None else None,
        max_seq_len=int(model_cfg.get("max_seq_len", 32)),
        n_kv_heads=model_cfg.get("n_kv_heads"),
    )


def save_toy_checkpoint(
    model: ToyArithmeticTransformer,
    path: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Save a portable ``.pt`` checkpoint loadable by M4 causal & M5 LLC."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_config": model.get_config_dict(),
    }
    if metadata:
        payload["metadata"] = dict(metadata)
    torch.save(payload, out)
    return out


def decode_simple_tokens(
    tokenizer: SimpleArithmeticTokenizer,
    token_ids: list[int],
) -> str:
    """Invert ``SimpleArithmeticTokenizer`` IDs back to readable text."""
    id_to_str: dict[int, str] = {}
    for ch, idx in tokenizer._char_to_id.items():
        id_to_str[idx] = ch
    for word, idx in tokenizer._word_to_id.items():
        id_to_str[idx] = word

    parts: list[str] = []
    for tid in token_ids:
        if tid == tokenizer.eos_token_id:
            break
        if tid in (tokenizer.pad_token_id, tokenizer.bos_token_id):
            continue
        tok_s = id_to_str.get(int(tid), "")
        if not tok_s:
            continue
        if parts and parts[-1].isalpha() and tok_s.isalpha():
            parts.append(" " + tok_s)
        elif parts and parts[-1] == ":" and tok_s.isdigit():
            parts.append(" " + tok_s)
        else:
            parts.append(tok_s)
    return "".join(parts).strip()
