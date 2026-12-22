"""Cross-attention mode helpers for action DiT blocks.

VGGT dual_vlm_vggt / dual_cosmos_vggt removed; resolve raises ValueError.
"""

from __future__ import annotations

from typing import Literal, Optional

import torch.nn as nn

ActionCrossAttnMode = Literal["interleave_vlm", "all_vlm", "self_only"]

_REMOVED_MODES = frozenset({"dual_vlm_vggt", "dual_cosmos_vggt"})

_LEGACY_MODE_MAP = {
    "interleave_cosmos": "interleave_vlm",
    "all_cosmos": "all_vlm",
}


def resolve_action_cross_attn_mode(
    action_cross_attn_mode: Optional[str] = None,
    *,
    interleave_self_attention: Optional[bool] = None,
) -> ActionCrossAttnMode:
    """Resolve mode from explicit config or legacy ``interleave_self_attention``."""
    if action_cross_attn_mode is not None:
        key = str(action_cross_attn_mode).strip().lower()
        if key in _REMOVED_MODES or _LEGACY_MODE_MAP.get(key, key) in _REMOVED_MODES:
            raise ValueError(
                f"action_cross_attn_mode={action_cross_attn_mode!r} removed "
                "(VGGT-Omega / dual_vlm_vggt no longer supported); "
                "use interleave_vlm | all_vlm | self_only"
            )
        key = _LEGACY_MODE_MAP.get(key, key)
        if key in {"interleave_vlm", "all_vlm", "self_only"}:
            return key  # type: ignore[return-value]
        raise ValueError(
            f"Unknown action_cross_attn_mode={action_cross_attn_mode!r}; "
            "expected interleave_vlm | all_vlm | self_only"
        )
    if interleave_self_attention is False:
        return "all_vlm"
    return "interleave_vlm"


def cross_attn_target(mode: ActionCrossAttnMode, block_idx: int) -> Optional[str]:
    """Return cross-attn context key for a block: ``vlm`` or None."""
    if mode == "self_only":
        return None
    if mode == "all_vlm":
        return "vlm"
    # interleave_vlm: even layers cross-attend VLM, odd self-only.
    return "vlm" if block_idx % 2 == 0 else None


def resolve_recur_depth(
    *,
    training: bool,
    train_min: int = 1,
    train_max: int = 1,
    eval_depth: int = 1,
    override: int | None = None,
) -> int:
    """Pick mid-stack loop count R. Train may sample ``[train_min, train_max]``."""
    if override is not None:
        return max(1, int(override))
    if training:
        lo = max(1, int(train_min))
        hi = max(lo, int(train_max))
        if lo == hi:
            return lo
        import torch

        return int(torch.randint(lo, hi + 1, (1,)).item())
    return max(1, int(eval_depth))


def dit_recur_block_order(
    num_layers: int, mid_layers: int, recur_depth: int
) -> list[int]:
    """Prelude + ``[mid] × R`` + coda. ``R=1`` is a plain sequential stack.

    Example L=6, mid=2, R=2 → ``[0,1, 2,3, 2,3, 4,5]`` (not ``2,2,3,3``).
    """
    L = max(0, int(num_layers))
    mid_n = max(0, min(int(mid_layers), L))
    R = max(1, int(recur_depth))
    if L == 0 or mid_n == 0:
        return list(range(L))
    mid_start = (L - mid_n) // 2
    order = list(range(0, mid_start))
    mid = list(range(mid_start, mid_start + mid_n))
    for _ in range(R):
        order.extend(mid)
    order.extend(range(mid_start + mid_n, L))
    return order


def make_action_dit_block(
    mode: ActionCrossAttnMode | str,
    block_idx: int,
    *,
    hidden_dim: int,
    attn_head_dim: int,
    num_heads: int,
    ffn_dim: int,
    eps: float,
):
    """One ``DiTBlock``; drop cross-attn modules when this layer never uses them."""
    from fastwam.models.wan22.wan_video_dit import DiTBlock

    block = DiTBlock(
        hidden_dim=hidden_dim,
        attn_head_dim=attn_head_dim,
        num_heads=num_heads,
        ffn_dim=ffn_dim,
        eps=eps,
    )
    if cross_attn_target(mode, block_idx) is None:
        del block._modules["cross_attn"]
        del block._modules["norm3"]
    return block


def build_action_dit_blocks(
    mode: ActionCrossAttnMode | str,
    *,
    num_layers: int,
    hidden_dim: int,
    attn_head_dim: int,
    num_heads: int,
    ffn_dim: int,
    eps: float,
) -> nn.ModuleList:
    """Build DiT blocks; omit cross-attn weights on layers that never use them.

    Task split (mutually exclusive):
    - ``HERON_E0_DIT_TASK_TRUNK=1``: plain blocks here; ``ActionFMDiT`` splits mid-late
      into dual full-block stacks (L2).
    - ``HERON_E0_DIT_TASK_FFN=1``: mid-late FFN → hard nav|wbc dual (L0).
    - ``HERON_E0_DIT_MOE=1``: mid-late FFN → HF Mixtral soft MoE.
    """
    from e0core.models.mixtral_ffn_adapter import maybe_replace_dit_ffn_with_mixtral
    from e0core.models.task_dual_ffn import (
        assert_task_split_mutex,
        maybe_replace_dit_ffn_with_task_dual,
        task_trunk_enabled,
    )

    assert_task_split_mutex()
    blocks = [
        make_action_dit_block(
            mode,
            block_idx,
            hidden_dim=hidden_dim,
            attn_head_dim=attn_head_dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            eps=eps,
        )
        for block_idx in range(num_layers)
    ]
    out = nn.ModuleList(blocks)
    if task_trunk_enabled():
        # L2 wiring happens in ActionFMDiT (twin full stacks).
        return out
    n_task = maybe_replace_dit_ffn_with_task_dual(
        out, hidden_dim=hidden_dim, ffn_dim=ffn_dim
    )
    if n_task == 0:
        maybe_replace_dit_ffn_with_mixtral(
            out, hidden_dim=hidden_dim, ffn_dim=ffn_dim
        )
    return out
