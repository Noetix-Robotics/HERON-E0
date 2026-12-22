"""Cross-attention mode helpers for action DiT blocks."""

from __future__ import annotations

from typing import Literal, Optional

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
