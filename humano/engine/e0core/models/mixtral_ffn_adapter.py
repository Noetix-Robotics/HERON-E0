"""Thin DiT FFN adapter around HF ``MixtralSparseMoeBlock`` (no reimplementation)."""

from __future__ import annotations

import os
from typing import Iterable

import torch
from torch import nn


def dit_moe_enabled() -> bool:
    raw = os.environ.get("HERON_E0_DIT_MOE", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def dit_moe_from_layer() -> int:
    """First block index that uses Mixtral MoE FFN (default mid-late: 2 → blocks 2..N-1)."""
    return int(os.environ.get("HERON_E0_DIT_MOE_FROM", "2").strip() or "2")


def dit_moe_num_experts() -> int:
    return int(os.environ.get("HERON_E0_DIT_MOE_EXPERTS", "4").strip() or "4")


def dit_moe_top_k() -> int:
    return int(os.environ.get("HERON_E0_DIT_MOE_TOP_K", "2").strip() or "2")


def moe_aux_coef() -> float:
    return float(os.environ.get("HERON_E0_MOE_AUX_COEF", "0.001").strip() or "0")


def make_mixtral_moe_config(*, hidden_size: int, intermediate_size: int):
    """Minimal MixtralConfig for SparseMoeBlock with our DiT dims."""
    from transformers.models.mixtral.configuration_mixtral import MixtralConfig

    return MixtralConfig(
        hidden_size=int(hidden_size),
        intermediate_size=int(intermediate_size),
        num_local_experts=dit_moe_num_experts(),
        num_experts_per_tok=dit_moe_top_k(),
        hidden_act="silu",
        router_jitter_noise=0.0,
        output_router_logits=True,
        router_aux_loss_coef=moe_aux_coef(),
        # Unused by SparseMoeBlock but required by MixtralConfig defaults path:
        num_attention_heads=max(1, int(hidden_size) // 48),
        num_key_value_heads=max(1, int(hidden_size) // 48),
        num_hidden_layers=1,
        vocab_size=8,
    )


class MixtralFfnAdapter(nn.Module):
    """``block.ffn`` drop-in: returns hidden only; stashes router_logits for aux."""

    def __init__(self, *, hidden_size: int, intermediate_size: int):
        super().__init__()
        from transformers.models.mixtral.modeling_mixtral import MixtralSparseMoeBlock

        self.moe = MixtralSparseMoeBlock(
            make_mixtral_moe_config(
                hidden_size=hidden_size, intermediate_size=intermediate_size
            )
        )
        self.last_router_logits: torch.Tensor | None = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        # HF MixtralSparseMoeBlock expects (B, T, C) and returns (hidden, router_logits).
        out, router_logits = self.moe(hidden_states)
        self.last_router_logits = router_logits
        return out


def maybe_replace_dit_ffn_with_mixtral(
    blocks: nn.ModuleList,
    *,
    hidden_dim: int,
    ffn_dim: int,
    from_layer: int | None = None,
) -> int:
    """Replace ``block.ffn`` on ``[from_layer..]`` with HF Mixtral MoE. Returns count."""
    if not dit_moe_enabled():
        return 0
    start = int(from_layer) if from_layer is not None else dit_moe_from_layer()
    n = 0
    for i, block in enumerate(blocks):
        if i < start:
            continue
        block.ffn = MixtralFfnAdapter(hidden_size=hidden_dim, intermediate_size=ffn_dim)
        n += 1
    return n


def iter_mixtral_ffn_adapters(module: nn.Module) -> Iterable[MixtralFfnAdapter]:
    for m in module.modules():
        if isinstance(m, MixtralFfnAdapter):
            yield m


def collect_router_logits(module: nn.Module) -> tuple[torch.Tensor, ...]:
    out: list[torch.Tensor] = []
    for m in iter_mixtral_ffn_adapters(module):
        if m.last_router_logits is not None:
            out.append(m.last_router_logits)
    return tuple(out)


def mixtral_load_balance_aux(module: nn.Module) -> torch.Tensor | float:
    """HF ``load_balancing_loss_func`` over all Mixtral FFN adapters (0 if none)."""
    logits = collect_router_logits(module)
    if not logits:
        return 0.0
    from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func

    n_exp = dit_moe_num_experts()
    top_k = dit_moe_top_k()
    return load_balancing_loss_func(logits, num_experts=n_exp, top_k=top_k)
