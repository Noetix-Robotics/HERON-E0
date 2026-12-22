"""DiT4DiT-style proprio prefix: past frames encoded and prepended to the action sequence."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn


def split_proprio_future(
    action: torch.Tensor,
    past_window: int,
) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
    """Split ``[B,T,D]`` into proprio ``[B,W,D]`` and future ``[B,T-W,D]``."""
    w = int(past_window)
    if w <= 0:
        return None, action
    if action.shape[1] <= w:
        raise ValueError(f"action T={action.shape[1]} must exceed past_action_window_size={w}")
    return action[:, :w], action[:, w:]


def split_proprio_future_pad(
    action_is_pad: Optional[torch.Tensor],
    past_window: int,
) -> Optional[torch.Tensor]:
    if action_is_pad is None or int(past_window) <= 0:
        return action_is_pad
    return action_is_pad[:, int(past_window) :]


def split_proprio_future_dim_pad(
    action_dim_is_pad: Optional[torch.Tensor],
    past_window: int,
) -> Optional[torch.Tensor]:
    if action_dim_is_pad is None or int(past_window) <= 0:
        return action_dim_is_pad
    pad = action_dim_is_pad
    if pad.ndim == 3:
        return pad[:, int(past_window) :]
    if pad.ndim == 2 and pad.shape[0] > int(past_window):
        return pad[int(past_window) :]
    return pad


def _add_continuous_pos(
    tokens: torch.Tensor,
    position_embedding: Optional[nn.Embedding],
) -> torch.Tensor:
    """Content first, then pos — continuous ids over the full sequence."""
    if position_embedding is None:
        return tokens
    total_len = int(tokens.shape[1])
    pos_ids = torch.arange(total_len, device=tokens.device, dtype=torch.long)
    return tokens + position_embedding(pos_ids).unsqueeze(0)


def merge_proprio_action_embeddings(
    proprio_encoder: nn.Module,
    action_encoder: nn.Module,
    proprio_tokens: Optional[torch.Tensor],
    action_tokens: torch.Tensor,
    *,
    position_embedding: Optional[nn.Embedding] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Encode prefix + action tokens, then add continuous position embeddings."""
    batch_size, action_seq_len, _ = action_tokens.shape
    action_emb = action_encoder(action_tokens)

    proprio_len = 0
    if proprio_tokens is not None and proprio_tokens.shape[1] > 0:
        proprio_emb = proprio_encoder(proprio_tokens)
        tokens = torch.cat([proprio_emb, action_emb], dim=1)
        proprio_len = int(proprio_tokens.shape[1])
    else:
        tokens = action_emb

    tokens = _add_continuous_pos(tokens, position_embedding)
    meta = {
        "batch_size": batch_size,
        "action_seq_len": action_seq_len,
        "proprio_len": proprio_len,
        "total_seq_len": tokens.shape[1],
    }
    return tokens, meta


def merge_prefix_learnable_query(
    proprio_encoder: nn.Module,
    proprio_tokens: torch.Tensor,
    action_query: torch.Tensor,
    *,
    batch_size: int,
    query_len: int,
    position_embedding: Optional[nn.Embedding] = None,
    goal_emb: Optional[torch.Tensor] = None,
    goal_len: int = 0,
    rtc_action_emb: Optional[torch.Tensor] = None,
    rtc_prefix_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """``[proprio | goal | action_query]`` then one continuous PE over the full cat.

    ``goal_emb`` is already encoded ``[B,Kg,D]``. If None and ``goal_len>0``, zeros
    are inserted so sequence length stays fixed (optional conditioning).

    Training RTC: ``rtc_action_emb`` ``[B,H,D]`` replaces the learnable query where
    ``rtc_prefix_mask`` ``[B,H]`` is True (clean prefix, ``t < delay``).
    """
    if proprio_tokens.ndim != 3:
        raise ValueError(f"proprio_tokens must be [B,P,D], got {tuple(proprio_tokens.shape)}")
    if int(proprio_tokens.shape[0]) != int(batch_size):
        raise ValueError(
            f"proprio batch {proprio_tokens.shape[0]} != batch_size {batch_size}"
        )
    q_len = int(query_len)
    if q_len < 1 or q_len > int(action_query.shape[0]):
        raise ValueError(
            f"query_len={q_len} out of range for action_query rows={action_query.shape[0]}"
        )
    prefix_emb = proprio_encoder(proprio_tokens)
    query_emb = action_query[:q_len].unsqueeze(0).expand(batch_size, -1, -1)
    query_emb = query_emb.to(dtype=prefix_emb.dtype, device=prefix_emb.device)
    if rtc_action_emb is not None:
        if rtc_prefix_mask is None:
            raise ValueError("rtc_prefix_mask required when rtc_action_emb is set")
        if rtc_action_emb.shape != (batch_size, q_len, prefix_emb.shape[-1]):
            raise ValueError(
                f"rtc_action_emb expected {[batch_size, q_len, prefix_emb.shape[-1]]}, "
                f"got {tuple(rtc_action_emb.shape)}"
            )
        if rtc_prefix_mask.shape != (batch_size, q_len):
            raise ValueError(
                f"rtc_prefix_mask expected {[batch_size, q_len]}, "
                f"got {tuple(rtc_prefix_mask.shape)}"
            )
        m = rtc_prefix_mask.to(device=query_emb.device, dtype=torch.bool).unsqueeze(-1)
        rtc_e = rtc_action_emb.to(dtype=query_emb.dtype, device=query_emb.device)
        query_emb = torch.where(m, rtc_e, query_emb)
    g_len = int(goal_len)
    if goal_emb is not None:
        if goal_emb.ndim != 3 or int(goal_emb.shape[0]) != int(batch_size):
            raise ValueError(f"goal_emb must be [B,Kg,D], got {tuple(goal_emb.shape)}")
        g_len = int(goal_emb.shape[1])
        g_emb = goal_emb.to(dtype=prefix_emb.dtype, device=prefix_emb.device)
    elif g_len > 0:
        g_emb = torch.zeros(
            batch_size,
            g_len,
            prefix_emb.shape[-1],
            dtype=prefix_emb.dtype,
            device=prefix_emb.device,
        )
    else:
        g_emb = None
    if g_emb is not None:
        tokens = torch.cat([prefix_emb, g_emb, query_emb], dim=1)
    else:
        tokens = torch.cat([prefix_emb, query_emb], dim=1)
    tokens = _add_continuous_pos(tokens, position_embedding)
    meta = {
        "batch_size": batch_size,
        "action_seq_len": q_len,
        "proprio_len": int(proprio_tokens.shape[1]),
        "goal_len": g_len,
        "total_seq_len": int(tokens.shape[1]),
        "rtc_prefix": bool(rtc_action_emb is not None),
    }
    return tokens, meta
