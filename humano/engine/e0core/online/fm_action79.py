"""R2R FM logical action ``[z64 | Dex3-14]`` (+ shared DiT done head).

Dense DiT ``raw_action_dim=78`` (Psi0-aligned); no unified-512 sparse pack on the
train/deploy FM path. Done is predicted by ``ActionFMDiT.done_head``.

Legacy ``pack_*_to_unified`` helpers remain for migration / old-ckpt detection.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

from e0core.schema.unified_action_schema import (
    D_UNIFIED,
    NUM_G1_GRIPPER_JOINTS,
    SLICES,
    SONIC_MOTION_TOKEN_DIM,
)

Z_DIM = int(SONIC_MOTION_TOKEN_DIM)  # 64
DEX3_DIM = int(NUM_G1_GRIPPER_JOINTS)  # 14
DONE_DIM = 1  # legacy FM-channel done only
FM_ACTION_ZH_DIM = Z_DIM + DEX3_DIM  # 78
FM_ACTION79_DIM = Z_DIM + DEX3_DIM + DONE_DIM  # 79 legacy

_SL_Z = SLICES["sonic_motion_token_64"]
_SL_G = SLICES["g1_gripper_joints_14"]
_SL_D = SLICES["r2r_done_1"]


def fm_action79_enabled() -> bool:
    """Env ``HERON_E0_FM_ACTION79=1`` → z|hand FM + shared DiT done head.

    Default off (legacy sonic-64 FM). Train entrypoints set ``HERON_E0_FM_ACTION79=1``.
    """
    return os.environ.get("HERON_E0_FM_ACTION79", "0").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def fm_action_zh_slices() -> dict[str, tuple[int, int]]:
    return {
        "z": (0, Z_DIM),
        "dex3": (Z_DIM, FM_ACTION_ZH_DIM),
        "unified_z": _SL_Z,
        "unified_dex3": _SL_G,
    }


def fm_action79_slices() -> dict[str, tuple[int, int]]:
    """Legacy 79 layout (done in FM channel). Prefer ``fm_action_zh_slices``."""
    return {
        "z": (0, Z_DIM),
        "dex3": (Z_DIM, Z_DIM + DEX3_DIM),
        "done": (Z_DIM + DEX3_DIM, FM_ACTION79_DIM),
        "unified_z": _SL_Z,
        "unified_dex3": _SL_G,
        "unified_done": _SL_D,
    }


def pack_action_zh_to_unified(
    action_zh: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """``[B,H,78]`` → ``[B,H,512]`` (z + gripper; done slice left 0)."""
    if action_zh.ndim != 3 or int(action_zh.shape[-1]) != FM_ACTION_ZH_DIM:
        raise ValueError(
            f"action_zh expected [B,H,{FM_ACTION_ZH_DIM}], got {tuple(action_zh.shape)}"
        )
    b, h, _ = action_zh.shape
    if out is None:
        out = torch.zeros(
            b, h, D_UNIFIED, device=action_zh.device, dtype=action_zh.dtype
        )
    elif tuple(out.shape) != (b, h, D_UNIFIED):
        raise ValueError(f"out expected [{b},{h},{D_UNIFIED}], got {tuple(out.shape)}")
    else:
        out.zero_()
    zs, ze = _SL_Z
    gs, ge = _SL_G
    out[..., zs:ze] = action_zh[..., :Z_DIM]
    out[..., gs:ge] = action_zh[..., Z_DIM:]
    return out


def unpack_unified_to_action_zh(unified: torch.Tensor) -> torch.Tensor:
    """``[B,H,512]`` → ``[B,H,78]`` (z + gripper)."""
    if unified.ndim != 3 or int(unified.shape[-1]) != D_UNIFIED:
        raise ValueError(
            f"unified expected [B,H,{D_UNIFIED}], got {tuple(unified.shape)}"
        )
    zs, ze = _SL_Z
    gs, ge = _SL_G
    return torch.cat([unified[..., zs:ze], unified[..., gs:ge]], dim=-1)


def split_action_zh(
    action_zh: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split ``[...,78]`` → z64, dex3_14."""
    if int(action_zh.shape[-1]) != FM_ACTION_ZH_DIM:
        raise ValueError(
            f"action_zh last dim {action_zh.shape[-1]} != {FM_ACTION_ZH_DIM}"
        )
    return action_zh[..., :Z_DIM], action_zh[..., Z_DIM:]


def concat_action_zh(z: torch.Tensor, hand: torch.Tensor) -> torch.Tensor:
    """Pack ``z[B,H,64]``, ``hand[B,H,14]`` → ``[B,H,78]``."""
    if z.ndim != 3 or int(z.shape[-1]) != Z_DIM:
        raise ValueError(f"z expected [B,H,{Z_DIM}], got {tuple(z.shape)}")
    if hand.ndim != 3 or int(hand.shape[-1]) != DEX3_DIM:
        raise ValueError(f"hand expected [B,H,{DEX3_DIM}], got {tuple(hand.shape)}")
    if tuple(z.shape[:2]) != tuple(hand.shape[:2]):
        raise ValueError(f"z/hand B,H mismatch {tuple(z.shape)} {tuple(hand.shape)}")
    return torch.cat([z, hand], dim=-1)


def pack_action79_to_unified(
    action79: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Legacy ``[B,H,79]`` → unified (includes done slice)."""
    if action79.ndim != 3 or int(action79.shape[-1]) != FM_ACTION79_DIM:
        raise ValueError(
            f"action79 expected [B,H,{FM_ACTION79_DIM}], got {tuple(action79.shape)}"
        )
    b, h, _ = action79.shape
    if out is None:
        out = torch.zeros(
            b, h, D_UNIFIED, device=action79.device, dtype=action79.dtype
        )
    elif tuple(out.shape) != (b, h, D_UNIFIED):
        raise ValueError(f"out expected [{b},{h},{D_UNIFIED}], got {tuple(out.shape)}")
    else:
        out.zero_()
    zs, ze = _SL_Z
    gs, ge = _SL_G
    ds, de = _SL_D
    out[..., zs:ze] = action79[..., :Z_DIM]
    out[..., gs:ge] = action79[..., Z_DIM : Z_DIM + DEX3_DIM]
    out[..., ds:de] = action79[..., Z_DIM + DEX3_DIM :]
    return out


def unpack_unified_to_action79(unified: torch.Tensor) -> torch.Tensor:
    """Legacy ``[B,H,512]`` → ``[B,H,79]``."""
    if unified.ndim != 3 or int(unified.shape[-1]) != D_UNIFIED:
        raise ValueError(
            f"unified expected [B,H,{D_UNIFIED}], got {tuple(unified.shape)}"
        )
    zs, ze = _SL_Z
    gs, ge = _SL_G
    ds, de = _SL_D
    return torch.cat(
        [unified[..., zs:ze], unified[..., gs:ge], unified[..., ds:de]],
        dim=-1,
    )


def split_action79(
    action79: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Legacy split ``[...,79]`` → z64, dex3_14, done1."""
    if int(action79.shape[-1]) != FM_ACTION79_DIM:
        raise ValueError(
            f"action79 last dim {action79.shape[-1]} != {FM_ACTION79_DIM}"
        )
    z = action79[..., :Z_DIM]
    hand = action79[..., Z_DIM : Z_DIM + DEX3_DIM]
    done = action79[..., Z_DIM + DEX3_DIM :]
    return z, hand, done


def assert_sonic_z64(z: torch.Tensor | np.ndarray, *, name: str = "z") -> None:
    t = z if isinstance(z, torch.Tensor) else np.asarray(z)
    if int(t.shape[-1]) != Z_DIM:
        raise RuntimeError(f"{name} last dim {t.shape[-1]} != {Z_DIM} (sonic)")


def concat_action79(
    z: torch.Tensor,
    hand: torch.Tensor,
    done: torch.Tensor,
) -> torch.Tensor:
    """Legacy pack with done channel."""
    if z.ndim != 3 or int(z.shape[-1]) != Z_DIM:
        raise ValueError(f"z expected [B,H,{Z_DIM}], got {tuple(z.shape)}")
    if hand.ndim != 3 or int(hand.shape[-1]) != DEX3_DIM:
        raise ValueError(f"hand expected [B,H,{DEX3_DIM}], got {tuple(hand.shape)}")
    if done.ndim == 2:
        d = done.unsqueeze(-1)
    elif done.ndim == 3 and int(done.shape[-1]) == 1:
        d = done
    else:
        raise ValueError(f"done expected [B,H] or [B,H,1], got {tuple(done.shape)}")
    if tuple(z.shape[:2]) != tuple(hand.shape[:2]) or tuple(z.shape[:2]) != tuple(
        d.shape[:2]
    ):
        raise ValueError(
            f"z/hand/done B,H mismatch {tuple(z.shape)} {tuple(hand.shape)} "
            f"{tuple(d.shape)}"
        )
    return torch.cat([z, hand, d.to(dtype=z.dtype)], dim=-1)


def p_done_from_logits(
    done_logits: torch.Tensor, *, h0: int = 0
) -> torch.Tensor:
    """``p_done = sigmoid(logits)`` at horizon step ``h0`` → ``[B]``."""
    if done_logits.ndim == 1:
        raw = done_logits
    elif done_logits.ndim == 2:
        raw = done_logits[:, int(h0)]
    else:
        raise ValueError(
            f"done_logits expected [B] or [B,H], got {tuple(done_logits.shape)}"
        )
    return torch.sigmoid(raw.float())


def p_done_from_action79(action79: torch.Tensor, *, h0: int = 0) -> torch.Tensor:
    """Legacy: clamp FM done channel. Prefer ``p_done_from_logits``."""
    if int(action79.shape[-1]) != FM_ACTION79_DIM:
        raise ValueError(
            f"action79 last dim {action79.shape[-1]} != {FM_ACTION79_DIM}"
        )
    hi = int(h0)
    if action79.ndim == 2:
        raw = action79[..., -1]
    elif action79.ndim == 3:
        raw = action79[:, hi, -1]
    else:
        raise ValueError(
            f"action79 expected [B,79] or [B,H,79], got {tuple(action79.shape)}"
        )
    return raw.float().clamp(0.0, 1.0)


def assert_skill3_dex3_tape(
    unified_or_gripper: np.ndarray,
    *,
    source: str = "skill3",
    min_amax: float = 1e-3,
    min_nonzero_frac: float = 0.5,
) -> dict[str, float]:
    """Validate the amplitude and nonzero fraction of Dex3 targets."""
    u = np.asarray(unified_or_gripper, dtype=np.float32)
    if u.ndim == 2 and int(u.shape[-1]) == D_UNIFIED:
        gs, ge = _SL_G
        g = u[:, gs:ge]
        rs, re = SLICES["revo2_hand_12"]
        r = u[:, rs:re]
        revo_amax = float(np.abs(r).max()) if r.size else 0.0
    elif u.ndim == 2 and int(u.shape[-1]) == DEX3_DIM:
        g = u
        revo_amax = float("nan")
    else:
        raise ValueError(
            f"assert_skill3_dex3_tape expected [T,512] or [T,{DEX3_DIM}], got {u.shape}"
        )
    amax = float(np.abs(g).max()) if g.size else 0.0
    nz = float((np.abs(g).max(axis=-1) > 1e-6).mean()) if g.size else 0.0
    if amax < float(min_amax) or nz < float(min_nonzero_frac):
        raise RuntimeError(
            f"{source} Dex3 gripper tape empty/weak: amax={amax:.4g} "
            f"nonzero_frac={nz:.3f} (revo2_amax={revo_amax}); "
            "refuse training with revo2/zeros as hand GT"
        )
    if revo_amax == revo_amax and revo_amax > 1e-3 and amax < 1e-3:
        raise RuntimeError(
            f"{source}: revo2 slice nonzero but Dex3 empty — wrong hand schema"
        )
    return {"dex3_amax": amax, "dex3_nonzero_frac": nz, "revo2_amax": float(revo_amax)}


def soft_done_targets_horizon(
    exec_step: torch.Tensor,
    ep_len: torch.Tensor,
    horizon: int,
    *,
    soft_frames: int | None = None,
) -> torch.Tensor:
    """Per-step soft done ``[B,H]`` for ``exec_step + h`` (hold-past-end → 1)."""
    from e0core.online.done_pred import soft_done_target

    h = max(1, int(horizon))
    s0 = exec_step.reshape(-1).to(dtype=torch.float32)
    L = ep_len.reshape(-1).to(dtype=torch.float32, device=s0.device)
    if s0.shape != L.shape:
        raise ValueError(f"exec_step {tuple(s0.shape)} != ep_len {tuple(L.shape)}")
    outs: list[torch.Tensor] = []
    for hi in range(h):
        step_h = s0 + float(hi)
        t = soft_done_target(step_h, L, soft_frames=soft_frames)
        assert isinstance(t, torch.Tensor)
        outs.append(t.reshape(-1))
    return torch.stack(outs, dim=1)  # [B,H]


def accum_hand_stats(
    gripper14: np.ndarray,
    *,
    stride: int = 1,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Online mean/var for Dex3-14 (same style as z_star_stats)."""
    g = np.asarray(gripper14, dtype=np.float64)
    if g.ndim != 2 or int(g.shape[1]) != DEX3_DIM:
        raise ValueError(f"gripper14 expected [T,{DEX3_DIM}], got {g.shape}")
    s = max(1, int(stride))
    x = g[::s]
    n = int(x.shape[0])
    if n < 1:
        return 0, np.zeros(DEX3_DIM, dtype=np.float64), np.ones(DEX3_DIM, dtype=np.float64)
    mean = x.mean(axis=0)
    var = x.var(axis=0)
    std = np.sqrt(np.maximum(var, 1e-8))
    return n, mean, std


def save_hand_stats(
    path: Path | str,
    *,
    mean: np.ndarray,
    std: np.ndarray,
    n: int,
    source: str,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "dim": int(DEX3_DIM),
        "n": int(n),
        "mean": np.asarray(mean, dtype=np.float64).reshape(-1).tolist(),
        "std": np.asarray(std, dtype=np.float64).reshape(-1).tolist(),
        "source": str(source),
        "schema": "dex3_gripper_14",
    }
    import json

    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def load_hand_stats(
    path: Path | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    import json

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    mean = np.asarray(raw["mean"], dtype=np.float32).reshape(-1)
    std = np.asarray(raw["std"], dtype=np.float32).reshape(-1)
    if mean.size != DEX3_DIM or std.size != DEX3_DIM:
        raise ValueError(f"hand stats dim {mean.size}/{std.size} != {DEX3_DIM}")
    std = np.maximum(std, 1e-4)
    return (
        torch.as_tensor(mean, dtype=torch.float32),
        torch.as_tensor(std, dtype=torch.float32),
    )


def z_loss_weight() -> float:
    return float(os.environ.get("HERON_E0_W_Z", "1.0").strip() or "1.0")


def hand_loss_weight() -> float:
    return float(os.environ.get("HERON_E0_W_HAND", "1.0").strip() or "1.0")


def done_vel_loss_weight() -> float:
    """Completion loss is disabled for the goals-only recipe."""
    return float(os.environ.get("HERON_E0_W_DONE", "0").strip() or "0")


__all__ = [
    "DEX3_DIM",
    "DONE_DIM",
    "FM_ACTION79_DIM",
    "FM_ACTION_ZH_DIM",
    "Z_DIM",
    "accum_hand_stats",
    "assert_skill3_dex3_tape",
    "assert_sonic_z64",
    "concat_action79",
    "concat_action_zh",
    "done_vel_loss_weight",
    "fm_action79_enabled",
    "fm_action79_slices",
    "fm_action_zh_slices",
    "hand_loss_weight",
    "load_hand_stats",
    "p_done_from_action79",
    "p_done_from_logits",
    "pack_action79_to_unified",
    "pack_action_zh_to_unified",
    "save_hand_stats",
    "soft_done_targets_horizon",
    "split_action79",
    "split_action_zh",
    "unpack_unified_to_action79",
    "unpack_unified_to_action_zh",
    "z_loss_weight",
]
