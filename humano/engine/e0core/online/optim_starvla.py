"""starVLA RoboCasa-aligned AdamW + cosine_with_min_lr (shared by R2R / GR1)."""

from __future__ import annotations

import os
from typing import Any, Iterable, Sequence

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR


# Match starVLA examples/Robocasa_tabletop/.../starvla_cotrain_robocasa_gr1.yaml
STARVLA_ADAMW_BETAS = (0.9, 0.95)
STARVLA_ADAMW_EPS = 1.0e-8
STARVLA_WEIGHT_DECAY = 1.0e-8
STARVLA_WARMUP_STEPS = 5000
STARVLA_MAX_TRAIN_STEPS = 100_000
STARVLA_MIN_LR = 5.0e-7
STARVLA_ACTION_LR = 1.0e-4
STARVLA_VLM_LR = 1.0e-5


def resolve_adamw_betas() -> tuple[float, float]:
    """Override via ``HERON_E0_ADAMW_BETAS=0.85,0.95`` (comma-separated)."""
    raw = os.environ.get("HERON_E0_ADAMW_BETAS", "").strip()
    if not raw:
        return tuple(float(x) for x in STARVLA_ADAMW_BETAS)  # type: ignore[return-value]
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 2:
        raise ValueError(f"HERON_E0_ADAMW_BETAS must be 'b1,b2', got {raw!r}")
    b1, b2 = float(parts[0]), float(parts[1])
    if not (0.0 <= b1 < 1.0 and 0.0 <= b2 < 1.0):
        raise ValueError(f"HERON_E0_ADAMW_BETAS out of range: {(b1, b2)}")
    return (b1, b2)


def resolve_adamw_eps() -> float:
    """Override via ``HERON_E0_ADAMW_EPS`` (default ``1e-8``)."""
    raw = os.environ.get("HERON_E0_ADAMW_EPS", "").strip()
    if not raw:
        return float(STARVLA_ADAMW_EPS)
    eps = float(raw)
    if not (eps > 0.0):
        raise ValueError(f"HERON_E0_ADAMW_EPS must be > 0, got {eps}")
    return eps


def starvla_adamw_kwargs() -> dict[str, Any]:
    return {
        "betas": resolve_adamw_betas(),
        "eps": resolve_adamw_eps(),
        "weight_decay": STARVLA_WEIGHT_DECAY,
    }


def resolve_max_train_steps(default: int | None = None) -> int:
    raw = os.environ.get("HERON_E0_MAX_TRAIN_STEPS", "").strip()
    if raw:
        return max(1, int(raw))
    return int(default if default is not None else STARVLA_MAX_TRAIN_STEPS)


def resolve_warmup_steps(max_steps: int) -> int:
    raw = os.environ.get("HERON_E0_NUM_WARMUP_STEPS", "").strip()
    if raw:
        return max(0, min(int(raw), int(max_steps)))
    return min(int(STARVLA_WARMUP_STEPS), int(max_steps))


def resolve_min_lr() -> float:
    raw = os.environ.get("HERON_E0_MIN_LR", "").strip()
    if raw:
        return float(raw)
    return float(STARVLA_MIN_LR)


def build_adamw(
    param_groups: Sequence[dict[str, Any]] | Iterable[torch.nn.Parameter],
    *,
    lr: float | None = None,
) -> AdamW:
    """AdamW with starVLA RoboCasa β / wd. ``param_groups`` may already set per-group lr."""
    kw = starvla_adamw_kwargs()
    if isinstance(param_groups, dict):
        raise TypeError("pass a list of param groups or an iterable of parameters")
    groups = list(param_groups)
    if groups and isinstance(groups[0], dict) and "params" in groups[0]:
        return AdamW(groups, **kw)
    if lr is None:
        lr = float(os.environ.get("HERON_E0_ACTION_LR", STARVLA_ACTION_LR) or STARVLA_ACTION_LR)
    return AdamW(list(groups), lr=float(lr), **kw)


def _cosine_with_min_lr_lambda(
    current_step: int,
    *,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float,
) -> float:
    """Same shape as transformers ``cosine_with_min_lr`` (ratio of base lr)."""
    if num_warmup_steps > 0 and current_step < num_warmup_steps:
        return float(current_step) / float(max(1, num_warmup_steps))
    if current_step >= num_training_steps:
        return float(min_lr_ratio)
    progress = float(current_step - num_warmup_steps) / float(
        max(1, num_training_steps - num_warmup_steps)
    )
    import math

    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def build_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    num_training_steps: int,
    num_warmup_steps: int | None = None,
    min_lr: float | None = None,
    base_lr: float | None = None,
) -> LambdaLR:
    """Cosine decay to ``min_lr`` after linear warmup (starVLA RoboCasa)."""
    steps = max(1, int(num_training_steps))
    warmup = (
        int(num_warmup_steps)
        if num_warmup_steps is not None
        else resolve_warmup_steps(steps)
    )
    floor = float(min_lr if min_lr is not None else resolve_min_lr())
    # Ratio relative to each group's base lr (AdamW stores initial_lr).
    if base_lr is None:
        base_lrs = [float(g.get("initial_lr", g["lr"])) for g in optimizer.param_groups]
        ref = max(base_lrs) if base_lrs else float(STARVLA_ACTION_LR)
    else:
        ref = float(base_lr)
    min_ratio = float(floor) / float(max(ref, 1e-12))
    min_ratio = min(max(min_ratio, 0.0), 1.0)

    from experiment import decay_start,config,diagnostic
    start = decay_start(steps) if not diagnostic else steps
    if not diagnostic:
        assert warmup==1000 and floor==config["min_lr"] and ref==config["action_lr"]
    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step)/warmup
        if step <= start:
            return 1.0
        return _cosine_with_min_lr_lambda(
            int(step),
            num_warmup_steps=start,
            num_training_steps=steps,
            min_lr_ratio=min_ratio,
        )

    # Store initial_lr so LambdaLR multiplies correctly after resume.
    for g in optimizer.param_groups:
        g.setdefault("initial_lr", float(g["lr"]))
    return LambdaLR(optimizer, lr_lambda)
