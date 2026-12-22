"""Hard task-split DiT FFN / full-block trunk: nav vs WBC (no learned router).

L0 ``HERON_E0_DIT_TASK_FFN=1``: mid-late FFN dual banks (GELU Sequential).
L2 ``HERON_E0_DIT_TASK_TRUNK=1``: mid-late **entire DiTBlock** dual stacks
(self-attn + cross-attn + FFN + AdaLN modulation); early layers shared.

Routing: ``is_nav = ~lang_nz`` (R2R/goals → nav; demo5/lang → wbc).
"""

from __future__ import annotations

import os
from typing import Iterable

import torch
from torch import nn


def task_ffn_enabled() -> bool:
    raw = os.environ.get("HERON_E0_DIT_TASK_FFN", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def task_trunk_enabled() -> bool:
    """L2: dual full DiTBlock stacks from ``HERON_E0_DIT_TASK_TRUNK_FROM``."""
    raw = os.environ.get("HERON_E0_DIT_TASK_TRUNK", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def task_ffn_from_layer() -> int:
    """First block index with dual FFN (default mid-late: 2)."""
    return int(os.environ.get("HERON_E0_DIT_TASK_FFN_FROM", "2").strip() or "2")


def task_trunk_from_layer() -> int:
    """First block index that is task-private (default 2 → shared 0..1)."""
    return int(
        os.environ.get(
            "HERON_E0_DIT_TASK_TRUNK_FROM",
            os.environ.get("HERON_E0_DIT_TASK_FFN_FROM", "2"),
        ).strip()
        or "2"
    )


def make_dit_ffn(hidden_dim: int, ffn_dim: int) -> nn.Sequential:
    """Match ``DiTBlock.ffn``: Linear → GELU(tanh) → Linear."""
    return nn.Sequential(
        nn.Linear(hidden_dim, ffn_dim),
        nn.GELU(approximate="tanh"),
        nn.Linear(ffn_dim, hidden_dim),
    )


class TaskDualFfn(nn.Module):
    """Hard-gated dual FFN; only the selected bank gets grads for each row."""

    def __init__(self, *, hidden_dim: int, ffn_dim: int):
        super().__init__()
        self.ffn_nav = make_dit_ffn(hidden_dim, ffn_dim)
        self.ffn_wbc = make_dit_ffn(hidden_dim, ffn_dim)

    def forward(
        self, hidden_states: torch.Tensor, is_nav: torch.Tensor | None = None
    ) -> torch.Tensor:
        """``hidden_states`` [B,T,C]; ``is_nav`` [B] bool (True → nav expert)."""
        if is_nav is None:
            return self.ffn_nav(hidden_states)
        if is_nav.ndim != 1 or int(is_nav.shape[0]) != int(hidden_states.shape[0]):
            raise ValueError(
                f"is_nav expected [{hidden_states.shape[0]}], got {tuple(is_nav.shape)}"
            )
        nav = is_nav.to(device=hidden_states.device, dtype=torch.bool)
        out = hidden_states.new_empty(hidden_states.shape)
        nav_idx = nav.nonzero(as_tuple=False).squeeze(-1)
        wbc_idx = (~nav).nonzero(as_tuple=False).squeeze(-1)
        if int(nav_idx.numel()) > 0:
            out[nav_idx] = self.ffn_nav(hidden_states[nav_idx])
        if int(wbc_idx.numel()) > 0:
            out[wbc_idx] = self.ffn_wbc(hidden_states[wbc_idx])
        return out


def maybe_replace_dit_ffn_with_task_dual(
    blocks: nn.ModuleList,
    *,
    hidden_dim: int,
    ffn_dim: int,
    from_layer: int | None = None,
) -> int:
    """Replace mid-late ``block.ffn`` with :class:`TaskDualFfn`. Returns count."""
    if not task_ffn_enabled():
        return 0
    if task_trunk_enabled():
        raise RuntimeError(
            "HERON_E0_DIT_TASK_FFN=1 and HERON_E0_DIT_TASK_TRUNK=1 are mutually exclusive"
        )
    from e0core.models.mixtral_ffn_adapter import dit_moe_enabled

    if dit_moe_enabled():
        raise RuntimeError(
            "HERON_E0_DIT_TASK_FFN=1 and HERON_E0_DIT_MOE=1 are mutually exclusive"
        )
    start = int(from_layer) if from_layer is not None else task_ffn_from_layer()
    n = 0
    for i, block in enumerate(blocks):
        if i < start:
            continue
        block.ffn = TaskDualFfn(hidden_dim=hidden_dim, ffn_dim=ffn_dim)
        n += 1
    return n


def iter_task_dual_ffn(module: nn.Module) -> Iterable[TaskDualFfn]:
    for m in module.modules():
        if isinstance(m, TaskDualFfn):
            yield m


def resolve_task_is_nav(
    *,
    batch: int,
    device: torch.device,
    explicit: torch.Tensor | None = None,
    lang_nz: torch.Tensor | None = None,
    lang_mask: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Nav if not lang-conditioned; WBC if lang_nz.

    Returns ``None`` when neither task dual FFN nor task trunk is on.
    """
    if not (task_ffn_enabled() or task_trunk_enabled()):
        return None
    if explicit is not None:
        t = explicit.reshape(-1).to(device=device, dtype=torch.bool)
        if int(t.shape[0]) != int(batch):
            raise ValueError(f"task_is_nav B={t.shape[0]} != batch {batch}")
        return t
    if lang_nz is not None:
        nz = lang_nz.reshape(-1).to(device=device, dtype=torch.bool)
        if int(nz.shape[0]) != int(batch):
            raise ValueError(f"lang_nz B={nz.shape[0]} != batch {batch}")
        return ~nz
    if lang_mask is not None:
        nz = lang_mask.to(device=device, dtype=torch.bool).any(dim=-1)
        if int(nz.shape[0]) != int(batch):
            raise ValueError(f"lang_mask B={nz.shape[0]} != batch {batch}")
        return ~nz
    return torch.ones(int(batch), device=device, dtype=torch.bool)


def assert_task_split_mutex() -> None:
    """Raise if conflicting task-split / MoE knobs are set."""
    from e0core.models.mixtral_ffn_adapter import dit_moe_enabled

    n = int(task_ffn_enabled()) + int(task_trunk_enabled()) + int(dit_moe_enabled())
    if n > 1:
        raise RuntimeError(
            "HERON_E0_DIT_TASK_FFN / HERON_E0_DIT_TASK_TRUNK / HERON_E0_DIT_MOE are mutually exclusive"
        )
