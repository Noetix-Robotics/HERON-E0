"""Future action placeholder tokens (all-zero ``[B, T, D]``)."""

from __future__ import annotations

import torch


def make_future_action_placeholder(
    batch_size: int,
    seq_len: int,
    raw_action_dim: int,
    *,
    device: torch.device | str,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Inference / ACT zero future tokens ``[B, T, D]``."""
    return torch.zeros(
        int(batch_size),
        int(seq_len),
        int(raw_action_dim),
        device=device,
        dtype=dtype,
    )
