"""Fourier features for elapsed control steps and the age of the last VLM frame."""

from __future__ import annotations

import math
import os

import torch

OFFSET_MAX = 5999  # inclusive; 6000 bins for clamp clock / t_scale
OFFSET_BINS = OFFSET_MAX + 1
VLM_AGE_PERIOD = 10
# Fastest log-spaced cycle count over t_scale (≈2–4s/cycle @ 50Hz). Nyquist via env.
DEFAULT_FOURIER_MAX_CYCLES = 64.0
ADALN_MODE_OFFSET_VLM_AGE = "offset_vlm_age"
ADALN_MODE_OFFSET_ONLY = "offset_only"
ADALN_MODE_VLM_AGE = "vlm_age"
ADALN_MODE_NONE = "none"


def wrap_offset_step(step: int | torch.Tensor) -> int | torch.Tensor:
    """Map uncapped exec clock into ``{0..OFFSET_MAX}`` (5999→0 next)."""
    if isinstance(step, torch.Tensor):
        return torch.remainder(step.long().clamp(min=0), OFFSET_BINS)
    return int(max(0, int(step))) % int(OFFSET_BINS)


def steps_to_offset_vlm_age(steps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``offset=min(steps,OFFSET_MAX)``, ``vlm_age=steps%10``. ``steps`` may exceed OFFSET_MAX."""
    s = steps.long().clamp(min=0)
    offset = torch.minimum(s, torch.as_tensor(OFFSET_MAX, device=s.device, dtype=torch.long))
    age = torch.remainder(s, VLM_AGE_PERIOD)
    return offset, age


def ep_relative_steps(
    frame_idx: torch.Tensor,
    ep_starts: torch.Tensor,
) -> torch.Tensor:
    """Batched ``steps = frame - ep_start`` on ``frame_idx.device``."""
    if ep_starts is None or int(ep_starts.numel()) == 0:
        raise ValueError("ep_relative_steps requires non-empty ep_starts")
    device = frame_idx.device
    cur = frame_idx.to(device=device, dtype=torch.long).reshape(-1)
    starts = (
        ep_starts
        if ep_starts.device == device
        else ep_starts.to(device=device, dtype=torch.long, non_blocking=True)
    )
    ep_i = torch.searchsorted(starts, cur, right=True) - 1
    ep_i.clamp_(0, starts.shape[0] - 1)
    return (cur - starts[ep_i]).clamp(min=0)


def fourier_period(
    phase: torch.Tensor,
    *,
    period: int = VLM_AGE_PERIOD,
    freq_dim: int,
) -> torch.Tensor:
    """Periodic Fourier features for ``phase ∈ {0..period-1}`` → ``[B, freq_dim]``.

    ``ω = phase * 2π/period``; harmonics ``k=1..freq_dim/2`` as ``[sin(kω), cos(kω)]``.
    """
    if freq_dim < 2 or freq_dim % 2 != 0:
        raise ValueError(f"freq_dim must be even and >=2, got {freq_dim}")
    p = max(1, int(period))
    x = phase.reshape(-1).to(dtype=torch.float32)
    omega = x * (2.0 * torch.pi / float(p))
    n = freq_dim // 2
    k = torch.arange(1, n + 1, device=omega.device, dtype=torch.float32)
    ang = omega.unsqueeze(1) * k.unsqueeze(0)
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


def resolve_fourier_max_cycles(
    t_scale: float,
    max_cycles: float | int | str | None = None,
) -> float:
    """Fastest log-spaced cycle count over ``t_scale``. Default ``64``.

    ``HERON_E0_FOURIER_MAX_CYCLES=nyquist`` restores Nyquist ``t_scale/2``.
    Never above Nyquist.
    """
    nyq = max(2.0, float(t_scale) / 2.0)

    def _parse(raw: float | int | str) -> float:
        if isinstance(raw, str):
            s = raw.strip().lower()
            if not s:
                return DEFAULT_FOURIER_MAX_CYCLES
            if s == "nyquist":
                return nyq
            return float(s)
        return float(raw)

    if max_cycles is None:
        raw = os.environ.get("HERON_E0_FOURIER_MAX_CYCLES", "").strip()
        cap = _parse(raw) if raw else DEFAULT_FOURIER_MAX_CYCLES
    else:
        cap = _parse(max_cycles)
    if not math.isfinite(cap) or cap < 1.0:
        raise ValueError(f"max_cycles must be >=1, got {max_cycles}")
    return min(cap, nyq)


def fourier_max_cycles_ckpt_value(t_scale: float = OFFSET_BINS) -> int | float | str:
    """Serialize the frequency cap for inference."""
    cap = resolve_fourier_max_cycles(t_scale)
    nyq = max(2.0, float(t_scale) / 2.0)
    if abs(cap - nyq) < 1e-6:
        return "nyquist"
    rounded = round(cap)
    if abs(cap - rounded) < 1e-6:
        return int(rounded)
    return cap


def apply_fourier_max_cycles_from_ckpt(payload: dict) -> None:
    """If env unset, copy ``fourier_max_cycles`` from ckpt so infer matches train."""
    raw = payload.get("fourier_max_cycles")
    if raw is None or str(raw).strip() == "":
        return
    if os.environ.get("HERON_E0_FOURIER_MAX_CYCLES", "").strip():
        return
    os.environ["HERON_E0_FOURIER_MAX_CYCLES"] = str(raw).strip()


def fourier_progress(
    steps: torch.Tensor,
    *,
    t_scale: float | int = OFFSET_BINS,
    freq_dim: int,
    max_cycles: float | int | None = None,
) -> torch.Tensor:
    """Encode elapsed steps using log-spaced frequencies over the time scale."""
    if freq_dim < 2 or freq_dim % 2 != 0:
        raise ValueError(f"freq_dim must be even and >=2, got {freq_dim}")
    scale = float(t_scale)
    if scale <= 0.0:
        raise ValueError(f"t_scale must be >0, got {t_scale}")
    u = steps.reshape(-1).to(dtype=torch.float32).clamp(min=0.0) / scale
    n = freq_dim // 2
    k = torch.arange(n, device=u.device, dtype=torch.float32)
    denom = float(max(n - 1, 1))
    lo = math.log(1.0)
    hi_cycles = resolve_fourier_max_cycles(scale, max_cycles)
    hi = math.log(hi_cycles)
    cycles = torch.exp(lo + (hi - lo) * k / denom)
    omega = (2.0 * math.pi) * cycles
    ang = u.unsqueeze(1) * omega.unsqueeze(0)
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
