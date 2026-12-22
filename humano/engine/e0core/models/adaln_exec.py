"""Shared AdaLN exec clocks: offset_vlm_age / offset_only config + helpers."""

from __future__ import annotations

import os
from typing import Any, Mapping

import torch

from e0core.online.exec_time import (
    ADALN_MODE_NONE,
    ADALN_MODE_OFFSET_ONLY,
    ADALN_MODE_OFFSET_VLM_AGE,
    ADALN_MODE_VLM_AGE,
    OFFSET_BINS,
    OFFSET_MAX,
    VLM_AGE_PERIOD,
    ep_relative_steps,
    steps_to_offset_vlm_age,
)

__all__ = [
    "ADALN_MODE_NONE",
    "ADALN_MODE_OFFSET_ONLY",
    "ADALN_MODE_OFFSET_VLM_AGE",
    "ADALN_MODE_VLM_AGE",
    "OFFSET_BINS",
    "OFFSET_MAX",
    "VLM_AGE_PERIOD",
    "adaln_checkpoint_metadata",
    "clocks_from_frame_index",
    "clocks_from_steps",
    "infer_clocks_from_ts",
    "needs_exec_clocks",
    "resolve_adaln_config",
    "vlm_age_from_control_step",
    "vlm_refresh_anchor",
]

_SUPPORTED = "none|offset_vlm_age|offset_only"
_OFFSET_ALIAS = "offset"  # historical shell alias → offset_only


def _env_adaln_mode() -> str | None:
    """Return env mode, or None if unset. Empty string after set → raise."""
    if "HERON_E0_ADALN_MODE" not in os.environ:
        return None
    raw = os.environ["HERON_E0_ADALN_MODE"].strip().lower()
    if not raw:
        raise ValueError(f"HERON_E0_ADALN_MODE is set but empty; use {_SUPPORTED}")
    return raw


def _normalize_mode(mode: str) -> str:
    m = str(mode or "").strip().lower()
    if m == _OFFSET_ALIAS:
        return ADALN_MODE_OFFSET_ONLY
    return m


def resolve_adaln_config(
    cfg: Mapping[str, Any] | None = None,
    *,
    vlm_age_h_default: int = 0,
    freq_dim_default: int = 256,
) -> dict[str, Any]:
    """Merge yaml/env into ActionACTDiT adaln kwargs.

    Priority: explicit ``adaln_mode`` arg in cfg → ``HERON_E0_ADALN_MODE`` env →
    ``none``. Supported: ``none`` | ``offset_vlm_age`` | ``offset_only``
    (alias ``offset`` → ``offset_only``). Legacy ``vlm_age`` rejected.
    """
    base = dict(cfg or {})
    cfg_mode = base.get("adaln_mode")
    if cfg_mode is not None and str(cfg_mode).strip() == "":
        raise ValueError(f"adaln_mode is empty; use {_SUPPORTED}")
    mode = _normalize_mode(str(cfg_mode or _env_adaln_mode() or ""))
    out = dict(base)
    if mode == ADALN_MODE_VLM_AGE:
        raise ValueError(
            "adaln_mode=vlm_age (legacy Embedding) removed; "
            f"use {_SUPPORTED}"
        )
    if mode == ADALN_MODE_OFFSET_VLM_AGE:
        out["adaln_mode"] = ADALN_MODE_OFFSET_VLM_AGE
        out["vlm_age_h"] = 0
        bins = int(out["offset_bins"]) if out.get("offset_bins") is not None else OFFSET_BINS
        period = (
            int(out["vlm_age_period"])
            if out.get("vlm_age_period") is not None
            else VLM_AGE_PERIOD
        )
        if bins <= 0:
            raise ValueError(f"offset_bins must be >0, got {bins}")
        if period <= 0:
            raise ValueError(f"vlm_age_period must be >0, got {period}")
        out["offset_bins"] = bins
        out["vlm_age_period"] = period
        out["age_freq_dim"] = int(out.get("age_freq_dim") or freq_dim_default)
        return out
    if mode == ADALN_MODE_OFFSET_ONLY:
        out["adaln_mode"] = ADALN_MODE_OFFSET_ONLY
        out["vlm_age_h"] = 0
        bins = int(out["offset_bins"]) if out.get("offset_bins") is not None else OFFSET_BINS
        if bins <= 0:
            raise ValueError(f"offset_bins must be >0, got {bins}")
        out["offset_bins"] = bins
        # Harmless defaults if yaml still carries them.
        out["vlm_age_period"] = int(out.get("vlm_age_period") or VLM_AGE_PERIOD)
        out["age_freq_dim"] = int(out.get("age_freq_dim") or freq_dim_default)
        return out
    out["vlm_age_h"] = max(0, int(out.get("vlm_age_h", vlm_age_h_default)))
    if mode and mode != ADALN_MODE_NONE:
        raise ValueError(f"adaln_mode must be {_SUPPORTED}, got {mode!r}")
    out["adaln_mode"] = ADALN_MODE_NONE
    return out


def needs_exec_clocks(model: Any) -> bool:
    """True when model needs ep-relative ``offset`` (offset_vlm_age or offset_only)."""
    expert = getattr(model, "action_expert", model)
    mode = str(getattr(expert, "adaln_mode", ADALN_MODE_NONE) or ADALN_MODE_NONE)
    return mode in (ADALN_MODE_OFFSET_VLM_AGE, ADALN_MODE_OFFSET_ONLY)


def _force_offset_zero() -> bool:
    """``HERON_E0_ADALN_FORCE_OFFSET_ZERO=1`` → pin AdaLN offset clock to 0 (web-aligned)."""
    raw = os.environ.get("HERON_E0_ADALN_FORCE_OFFSET_ZERO", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def clocks_from_steps(steps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    offset, age = steps_to_offset_vlm_age(steps)
    # deploy web always feeds offset=0; this matches that clock without
    # switching adaln_mode to none (keeps Fourier offset_lift / ckpt contract).
    if _force_offset_zero():
        offset = torch.zeros_like(offset)
    return offset, age


def vlm_refresh_anchor(
    control_step: int | torch.Tensor,
    *,
    period: int = VLM_AGE_PERIOD,
) -> torch.Tensor | int:
    """Last VLM image refresh control step (deploy: 50 Hz ctrl, 5 Hz VLM → period 10)."""
    p = max(1, int(period))
    if isinstance(control_step, torch.Tensor):
        s = control_step.long().clamp(min=0)
        return s - torch.remainder(s, p)
    s = max(0, int(control_step))
    return s - (s % p)


def vlm_age_from_control_step(
    control_step: int | torch.Tensor,
    *,
    period: int = VLM_AGE_PERIOD,
) -> torch.Tensor | int:
    """Steps since last VLM refresh ∈ {0..period-1}."""
    p = max(1, int(period))
    if isinstance(control_step, torch.Tensor):
        return torch.remainder(control_step.long().clamp(min=0), p)
    return max(0, int(control_step)) % p


def adaln_checkpoint_metadata(model: Any) -> dict[str, Any]:
    """Serialize adaln fields for distill/VLA ckpt compatibility."""
    from e0core.online.exec_time import fourier_max_cycles_ckpt_value

    expert = getattr(model, "action_expert", model)
    mode = str(getattr(expert, "adaln_mode", ADALN_MODE_NONE) or ADALN_MODE_NONE)
    meta: dict[str, Any] = {
        "adaln_mode": mode,
        "vlm_age_h": int(getattr(expert, "vlm_age_h", 0) or 0),
    }
    if mode in (ADALN_MODE_OFFSET_VLM_AGE, ADALN_MODE_OFFSET_ONLY):
        meta["offset_max"] = int(getattr(expert, "offset_max", OFFSET_MAX) or OFFSET_MAX)
        meta["age_freq_dim"] = int(getattr(expert, "age_freq_dim", 256) or 256)
        bins = int(getattr(expert, "offset_bins", OFFSET_BINS) or OFFSET_BINS)
        meta["fourier_max_cycles"] = fourier_max_cycles_ckpt_value(bins)
        meta["offset_encoding"] = "fourier_progress"
    if mode == ADALN_MODE_OFFSET_VLM_AGE:
        meta["vlm_age_period"] = int(
            getattr(expert, "vlm_age_period", VLM_AGE_PERIOD) or VLM_AGE_PERIOD
        )
    return meta


def clocks_from_frame_index(
    frame_idx: torch.Tensor,
    ep_starts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    steps = ep_relative_steps(frame_idx, ep_starts)
    return clocks_from_steps(steps)


def infer_clocks_from_ts(
    ts: torch.Tensor,
    *,
    ep_starts: torch.Tensor | None,
    enabled: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Distill/VLA infer: absolute frame index → offset/vlm_age clocks."""
    if not enabled:
        b = int(ts.shape[0])
        z = torch.zeros(b, device=ts.device, dtype=torch.long)
        return clocks_from_steps(z)
    if ep_starts is not None:
        return clocks_from_frame_index(ts, ep_starts)
    return clocks_from_steps(ts.long().clamp(min=0))
