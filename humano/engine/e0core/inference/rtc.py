"""Real-Time Chunking (RTC) — GR00T / Psi0-style action chunk blending.

Train FM: freeze prefix to clean, per-token t with clean-end bucket on prefix.
Infer: ``denoise_euler_rtc_prefix`` / schedule-weighted blend.
"""

from __future__ import annotations

import logging
import math
import os
from typing import Literal, Optional

import torch

_LOG = logging.getLogger(__name__)

RtcSchedule = Literal["exponential", "linear", "hard", "simple"]


def sample_rtc_delay(
    batch_size: int,
    horizon: int,
    max_delay: int = 8,
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Psi0 train RTC: ``delay ~ U{0 .. high-1}``, shape ``[B]`` long.

    ``high = max(1, min(max_delay, horizon))`` so H=1 is a no-op (only delay=0)
    and H < max_delay cannot zero the whole loss.
    """
    h = int(horizon)
    if h <= 0:
        raise ValueError(f"horizon must be positive, got {h}")
    high = max(1, min(int(max_delay), h))
    return torch.randint(0, high, (int(batch_size),), device=device, dtype=torch.long)


# Alias used by R2R / plan wording.
sample_rtc_train_delay = sample_rtc_delay


def prefix_mask_from_delay(
    delay: torch.Tensor,
    horizon: int,
) -> torch.Tensor:
    """Bool ``[B, H]``: True on frozen prefix steps ``t < delay``."""
    d = delay.reshape(-1).long()
    h = int(horizon)
    return torch.arange(h, device=d.device).unsqueeze(0) < d.unsqueeze(1)


def postfix_mask_from_delay(
    delay: torch.Tensor,
    horizon: int,
) -> torch.Tensor:
    """Float postfix weight ``[B, H, 1]`` (1 = supervise)."""
    return (~prefix_mask_from_delay(delay, horizon)).to(dtype=torch.float32).unsqueeze(-1)


def sample_rtc_postfix_mask(
    batch_size: int,
    horizon: int,
    max_delay: int = 8,
    *,
    device: torch.device | str = "cpu",
    delay: torch.Tensor | None = None,
) -> torch.Tensor:
    """Psi0 train RTC: random prefix delay, return postfix weight ``[B, H, 1]``.

    Pass ``delay`` to keep mask aligned with frozen-prefix conditioning (FM pin /
    ACT prefix encoder). When omitted, samples ``delay ~ U{0 .. high-1}``.
    """
    if delay is None:
        delay = sample_rtc_delay(
            batch_size, horizon, max_delay, device=device
        )
    else:
        delay = delay.reshape(-1).to(device=device, dtype=torch.long)
        if int(delay.shape[0]) != int(batch_size):
            raise ValueError(
                f"delay B={delay.shape[0]} != batch_size={batch_size}"
            )
    return postfix_mask_from_delay(delay, horizon)


def apply_fm_rtc_train_prefix(
    noisy_z: torch.Tensor,
    z_clean: torch.Tensor,
    delay: torch.Tensor,
    *,
    exclude_last_dims: int = 0,
) -> torch.Tensor:
    """Pin ``noisy_z[:, :d]`` to ``z_clean`` for FM frozen-prefix train RTC.

    ``delay`` is ``[B]`` (same tensor used for postfix loss). Spaces must match
    (physical or norm); caller is responsible.

    ``exclude_last_dims``: do not freeze the last N channels (R2R FM-79 done).
    """
    if noisy_z.shape != z_clean.shape:
        raise ValueError(
            f"noisy_z/z_clean shape mismatch: {tuple(noisy_z.shape)} vs "
            f"{tuple(z_clean.shape)}"
        )
    if noisy_z.ndim != 3:
        raise ValueError(f"noisy_z must be [B,H,D], got {tuple(noisy_z.shape)}")
    prefix = prefix_mask_from_delay(delay, int(noisy_z.shape[1]))  # [B,H]
    n_ex = max(0, int(exclude_last_dims))
    d = int(noisy_z.shape[-1])
    if n_ex <= 0:
        return torch.where(prefix.unsqueeze(-1), z_clean, noisy_z)
    if n_ex >= d:
        return noisy_z
    out = noisy_z.clone()
    freeze = prefix.unsqueeze(-1)
    out[..., : d - n_ex] = torch.where(
        freeze, z_clean[..., : d - n_ex], noisy_z[..., : d - n_ex]
    )
    return out


def apply_fm_rtc_prefix_timestep(
    t_disc: torch.Tensor,
    delay: torch.Tensor,
    horizon: int,
    *,
    clean_t: float | int | None = None,
) -> torch.Tensor:
    """Per-token timestep ``[B,H]`` for FM train RTC.

    Prefix tokens get ``clean_t`` (GR00T clean endpoint = max bucket, typically
    1000). Postfix keeps ``t_disc``. ``clean_t`` is **required** for
    ``groot_beta`` (do not rely on a Psi0 ``0`` default).
    """
    if clean_t is None:
        raise ValueError(
            "apply_fm_rtc_prefix_timestep requires clean_t "
            "(GR00T: fm.clean_timestep_bucket(); do not use Psi0 0)"
        )
    t = t_disc.reshape(-1)
    # Preserve integer buckets when t_disc is long (GR00T discretize).
    if t_disc.dtype == torch.long:
        t = t.to(dtype=torch.long)
        clean_val = int(clean_t)
    else:
        t = t.to(dtype=torch.float32)
        clean_val = float(clean_t)
    h = int(horizon)
    prefix = prefix_mask_from_delay(delay, h)
    if int(prefix.shape[0]) != int(t.shape[0]):
        raise ValueError(
            f"delay/t_disc batch mismatch: {prefix.shape[0]} vs {t.shape[0]}"
        )
    out = t[:, None].expand(-1, h).clone()
    return torch.where(prefix, torch.full_like(out, clean_val), out)


def make_rtc_prev_chunk(chunk: torch.Tensor, steps: int) -> torch.Tensor:
    """Psi0 deploy ``A_prev = concat(A[s:], 0…0)`` — drop first ``s``, zero-pad tail.

    Differs from ``shift_action_chunk_rtc`` (last-frame pad). FM RTC deploy uses this.
    """
    s = int(steps)
    if s <= 0:
        return chunk
    if chunk.ndim == 3:
        b, h, d = chunk.shape
        if s >= h:
            return torch.zeros_like(chunk)
        return torch.cat([chunk[:, s:], chunk.new_zeros(b, s, d)], dim=1)
    if s >= int(chunk.shape[0]):
        return torch.zeros_like(chunk)
    return torch.cat([chunk[s:], chunk.new_zeros(s, int(chunk.shape[-1]))], dim=0)


def rtc_deploy_params_ok(
    horizon: int,
    inference_delay: int,
    execution_horizon: int,
) -> bool:
    """True when paper constraint ``d <= s <= H - d`` holds."""
    h = int(horizon)
    d = int(inference_delay)
    s = int(execution_horizon)
    return d > 0 and s > 0 and d <= s <= h - d


def validate_rtc_params(
    horizon: int,
    inference_delay: int,
    execution_horizon: int,
) -> None:
    """Paper constraint: ``d <= s <= H - d`` (``predict_action_with_rtc_flow``)."""
    h = int(horizon)
    d = int(inference_delay)
    s = int(execution_horizon)
    if d <= 0 or s <= 0:
        raise ValueError(f"inference_delay and execution_horizon must be > 0, got d={d} s={s}")
    if not (d <= s <= h - d):
        raise ValueError(f"RTC constraint violated: need d <= s <= H-d, got d={d} s={s} H={h}")


def create_rtc_soft_mask(
    horizon: int,
    inference_delay: int,
    execution_horizon: int,
    *,
    schedule: RtcSchedule = "exponential",
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Soft mask W_i in [0, 1] — weight on **previous** chunk (1 = frozen)."""
    validate_rtc_params(horizon, inference_delay, execution_horizon)
    h = int(horizon)
    d = int(inference_delay)
    s = int(execution_horizon)
    mask = torch.zeros(h, device=device)
    if schedule == "hard":
        mask[:d] = 1.0
        return mask
    if schedule == "linear":
        mask[:d] = 1.0
        overlap_end = h - s
        if d < overlap_end:
            indices = torch.arange(d, overlap_end, device=device, dtype=torch.float32)
            mask[d:overlap_end] = 1.0 - (indices - float(d)) / float(overlap_end - d)
        return mask
    if schedule == "exponential":
        mask[:d] = 1.0
        overlap_end = h - s
        if d < overlap_end:
            indices = torch.arange(d, overlap_end, device=device, dtype=torch.float32)
            c_i = (overlap_end - indices) / float(overlap_end - d + 1)
            e = torch.tensor(math.e, device=device, dtype=torch.float32)
            mask[d:overlap_end] = c_i * (torch.exp(c_i) - 1.0) / (e - 1.0)
        return mask
    if schedule == "simple":
        mask[:d] = 1.0
        if d < h:
            indices = torch.arange(d, h, device=device, dtype=torch.float32)
            mask[d:] = torch.exp(-5.0 * (indices - float(d)) / float(h - d))
        return mask
    raise ValueError(f"Unknown RTC schedule: {schedule}")


def blend_action_chunks_rtc(
    new_chunk: torch.Tensor,
    prev_chunk: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """``mask * prev + (1 - mask) * new`` with broadcast over action dim."""
    if new_chunk.shape != prev_chunk.shape:
        raise ValueError(
            f"chunk shape mismatch: new={tuple(new_chunk.shape)} prev={tuple(prev_chunk.shape)}"
        )
    if mask.ndim != 1:
        raise ValueError(f"mask must be [H], got {tuple(mask.shape)}")
    h = int(mask.shape[0])
    if new_chunk.shape[-2] != h:
        raise ValueError(
            f"mask length {h} != chunk horizon {new_chunk.shape[-2]}"
        )
    m = mask.to(device=new_chunk.device, dtype=new_chunk.dtype).view(
        *([1] * (new_chunk.ndim - 2)), h, 1
    )
    return prev_chunk * m + new_chunk * (1.0 - m)


def shift_action_chunk_rtc(chunk: torch.Tensor, steps: int) -> torch.Tensor:
    """Roll chunk forward by ``steps``; pad tail with last frame (next query time origin)."""
    s = int(steps)
    if s <= 0:
        return chunk
    if chunk.ndim == 3:
        b, h, _d = chunk.shape
        if s >= h:
            return chunk[:, -1:, :].expand(b, h, -1)
        return torch.cat([chunk[:, s:], chunk[:, -1:, :].expand(b, s, -1)], dim=1)
    if s >= chunk.shape[0]:
        return chunk[-1:].expand(chunk.shape[0], -1)
    return torch.cat([chunk[s:], chunk[-1:].expand(s, -1)], dim=0)


def rtc_play_horizon(rtc_cfg: dict | None, chunk_h: int) -> int:
    """Control steps to play before replan: ``s`` when RTC on, else full ``chunk_h``."""
    h = max(1, int(chunk_h))
    if not rtc_cfg or not rtc_cfg.get("enabled"):
        return h
    s = int(rtc_cfg.get("execution_horizon") or 0)
    if s <= 0:
        return h
    return max(1, min(s, h))


def resolve_rtc_deploy_cfg(
    cfg,
    *,
    rtc_flag: Optional[bool] = None,
    inference_delay: int = 0,
    execution_horizon: int = 0,
    schedule: str = "",
    horizon: int = 0,
) -> dict:
    """Merge model ``rtc.*`` with CLI / env overrides.

    ``rtc_flag``: ``None`` → follow ``model.rtc.enabled`` (missing section defaults **on**);
    ``True``/``False`` force on/off (``--rtc`` / ``--no-rtc`` / ``USE_RTC``).
    When ``horizon>0`` and soft-mask params violate ``d<=s<=H-d``, ``enabled`` is
    forced off (train postfix RTC is unaffected).
    """
    model_rtc = getattr(cfg, "rtc", None)
    if model_rtc is None:
        model = getattr(cfg, "model", None)
        model_rtc = getattr(model, "rtc", None) if model is not None else None
    rtc_missing = model_rtc is None
    if model_rtc is None:
        model_rtc = {}

    def _get(obj, key: str, default):
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)

    # Missing rtc section → default on (USE_RTC unset path). Explicit yaml false stays off.
    yaml_on = True if rtc_missing else bool(_get(model_rtc, "enabled", True))
    if rtc_flag is None:
        enabled = yaml_on
    else:
        enabled = bool(rtc_flag)
    d = int(inference_delay or _get(model_rtc, "inference_delay", 6) or 6)
    s = int(execution_horizon or _get(model_rtc, "execution_horizon", 25) or 25)
    sched = str(schedule or _get(model_rtc, "schedule", "exponential") or "exponential")
    if enabled and int(horizon) > 0 and not rtc_deploy_params_ok(int(horizon), d, s):
        _LOG.warning(
            "RTC deploy disabled: need d<=s<=H-d, got d=%d s=%d H=%d",
            d,
            s,
            int(horizon),
        )
        enabled = False
    return {
        "enabled": enabled,
        "inference_delay": d,
        "execution_horizon": s,
        "schedule": sched,
        "max_delay": int(_get(model_rtc, "max_delay", 8) or 8),
    }



def apply_distill_rtc_train_mask(
    valid_mask: torch.Tensor | None,
    *,
    batch_size: int,
    horizon: int,
    device: torch.device | str,
) -> torch.Tensor | None:
    """AND Psi0 train postfix into distill ``valid_mask`` ``[B,H]`` (default on)."""
    if not distill_rtc_train_enabled():
        return valid_mask
    postfix = sample_rtc_postfix_mask(
        int(batch_size),
        int(horizon),
        distill_rtc_max_delay(),
        device=device,
    )
    post = postfix.squeeze(-1) > 0.5
    if valid_mask is None:
        return post
    return valid_mask.to(device=post.device, dtype=torch.bool) & post

def distill_rtc_train_enabled() -> bool:
    """Train-time postfix RTC for distill (default on). ``HERON_E0_DISTILL_RTC=0`` disables."""
    raw = os.environ.get("HERON_E0_DISTILL_RTC", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def distill_rtc_max_delay() -> int:
    raw = os.environ.get("HERON_E0_DISTILL_RTC_MAX_DELAY", "").strip()
    if raw:
        return max(1, int(raw))
    return 8


def distill_rtc_deploy_cfg(horizon: int) -> dict:
    """Distill infer soft-blend defaults (same d/s as VLA yaml). Env overrides."""
    d = int(os.environ.get("HERON_E0_RTC_INFERENCE_DELAY", "6") or 6)
    s = int(os.environ.get("HERON_E0_RTC_EXECUTION_HORIZON", "25") or 25)
    sched = str(os.environ.get("HERON_E0_RTC_SCHEDULE", "exponential") or "exponential")
    raw = os.environ.get("USE_RTC", os.environ.get("HERON_E0_DISTILL_RTC_DEPLOY", "")).strip().lower()
    if raw in ("0", "false", "no", "off"):
        enabled = False
    elif raw in ("1", "true", "yes", "on"):
        enabled = True
    else:
        # Deploy default on; independent of HERON_E0_DISTILL_RTC train flag.
        enabled = True
    h = int(horizon)
    if enabled and not rtc_deploy_params_ok(h, d, s):
        _LOG.warning(
            "distill RTC deploy disabled: need d<=s<=H-d, got d=%d s=%d H=%d",
            d,
            s,
            h,
        )
        enabled = False
    return {
        "enabled": enabled,
        "inference_delay": d,
        "execution_horizon": s,
        "schedule": sched,
    }
