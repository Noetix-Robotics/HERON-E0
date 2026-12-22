"""Resolve action DiT kwargs; accepts GR00T-style dim names."""

from __future__ import annotations

from typing import Any


def resolve_action_dit_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Normalize config to ``input_embedding_dim`` + ``output_hidden_dim`` + ``hidden_dim``.

    GR00T N1.7 mapping:
      input_embedding_dim 1536 — action/state token embed + DiT inner
      hidden_size 1024 — DiT output + action decoder MLP
      backbone_embedding_dim 2048 — VLM cross-attn K/V (``text_dim``)
      num_heads 32, attention_head_dim 48 — DiT inner 1536
    """
    out = dict(cfg)
    if out.get("backbone_embedding_dim") is not None and out.get("text_dim") is None:
        out["text_dim"] = int(out["backbone_embedding_dim"])

    hidden_size = out.pop("hidden_size", None)
    output_hidden = out.pop("output_hidden_dim", None)
    if output_hidden is None and hidden_size is not None:
        output_hidden = int(hidden_size)

    input_emb = out.get("input_embedding_dim")
    hidden_dim = out.get("hidden_dim")
    if input_emb is None:
        input_emb = int(hidden_dim) if hidden_dim is not None else 1024
    else:
        input_emb = int(input_emb)

    dec_dim = int(output_hidden) if output_hidden is not None else input_emb
    out["input_embedding_dim"] = input_emb
    out["output_hidden_dim"] = dec_dim
    out["hidden_dim"] = input_emb
    return out
