"""Structured conditioning routes for sonic-latent pretraining.

``has_goal`` means a usable future-goal at this window (modality columns
exist and at least one valid slot). Without a usable goal: vision → VLA
only; no-vision → T2M only (never WBC/full). With a usable goal: vision →
VLA / WBC / full at 0.80 / 0.10 / 0.10; no-vision → T2M / WBC at 0.50 /
0.50. Vision windows never take synthetic T2M. VLA and T2M drop goal; WBC
and full require a real non-empty goal mask (never invent zeros as a
stand-in). Packed 5×54 goals: R2R-PE keeps pelvis-only with prob 0.80 else sparse
body sites; every other dataset always strips pelvis before routing.
Default AdaLN is off (``absent_noop``);
``HERON_E0_ADALN_MODE=offset_only`` keeps episode-relative offset on T2M only.
Body state (proprio / qpos) is zeroed independently with
``HERON_E0_PRETRAIN_STATE_DROPOUT`` (default 0). A missing source modality is
never invented.
"""

from __future__ import annotations

import hashlib
import os

import numpy as np
import torch

from e0core.online.exec_time import OFFSET_MAX

ROUTE_VLA = 0
ROUTE_WBC = 1
ROUTE_T2M = 2
ROUTE_FULL = 3
ROUTE_NAMES = ("vla", "wbc", "t2m", "full")
# Vision + usable goal: mostly VLA; thin WBC/full so goal+vision still trains.
ROUTE_IDS_WITH_VISION = (ROUTE_VLA, ROUTE_WBC, ROUTE_FULL)
ROUTE_PROBS_WITH_VISION = (0.80, 0.10, 0.10)
# Vision without a usable goal: VLA only (WBC/full need real goals).
ROUTE_IDS_WITH_VISION_NO_GOAL = (ROUTE_VLA,)
ROUTE_PROBS_WITH_VISION_NO_GOAL = (1.0,)
# No-vision + usable goal: half WBC / half T2M.
ROUTE_IDS_NO_VISION = (ROUTE_T2M, ROUTE_WBC)
ROUTE_PROBS_NO_VISION = (0.50, 0.50)
# No-vision without a usable goal: T2M only.
ROUTE_IDS_NO_VISION_NO_GOAL = (ROUTE_T2M,)
ROUTE_PROBS_NO_VISION_NO_GOAL = (1.0,)
# Padded over ROUTE_NAMES for vision logging/tests (T2M mass is data-driven).
ROUTE_PROBS = (0.80, 0.10, 0.0, 0.10)
# Packed goal layout (matches sonic_pelvis_goal.GOAL_DIM=54).
_PACKED_GOAL_DIM = 54
_PELVIS9_DIM = 9
_BODY_MASK_DIM = 6
# R2R: fraction of windows that keep a pelvis/root goal (else sparse body).
R2R_PELVIS_GOAL_PROB = 0.80


class MissingGoalError(RuntimeError):
    """WBC/full selected but the episode has no future-goal modality."""


def routes_enabled() -> bool:
    raw = os.environ.get("HERON_E0_STRUCTURED_ROUTES", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def body_state_dropout_prob() -> float:
    """P(zero the entire body-state / qpos conditioning row). Independent of route."""
    raw = os.environ.get("HERON_E0_PRETRAIN_STATE_DROPOUT", "0").strip()
    p = float(raw or "0")
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"HERON_E0_PRETRAIN_STATE_DROPOUT must be in [0,1], got {p}")
    return p


def route_contract() -> dict:
    """Recorded in the run config. Evaluation always disables routing."""
    adaln = os.environ.get("HERON_E0_ADALN_MODE", "").strip().lower()
    # Default uses state dropout (no AdaLN offset). Explicit offset_only
    # keeps T2M episode-relative offset and zeros every other route.
    if adaln in {"", "none"}:
        offset = "absent_noop"
    elif adaln in {"offset", "offset_only"}:
        offset = "t2m_keep__others_zero"
    else:
        offset = f"unknown_adaln:{adaln}"
    return {
        "enabled": True,
        "names": list(ROUTE_NAMES),
        "probs": [float(p) for p in ROUTE_PROBS],
        "probs_with_vision": [float(p) for p in ROUTE_PROBS_WITH_VISION],
        "vision_route_ids": [ROUTE_NAMES[i] for i in ROUTE_IDS_WITH_VISION],
        "probs_no_vision": [float(p) for p in ROUTE_PROBS_NO_VISION],
        "no_vision_route_ids": [ROUTE_NAMES[i] for i in ROUTE_IDS_NO_VISION],
        "t2m": "native_no_vision_only",
        "wbc": "vision_or_native_no_vision_requires_goal_modality",
        "body_dropout": body_state_dropout_prob(),
        "goal": "vla_t2m_drop__wbc_full_require_usable_goal_mask",
        "pelvis_goal": (
            "r2r_pe_pelvis80_sparse20__others_strip_pelvis9_and_root_mask"
        ),
        "r2r_pelvis_goal_prob": float(r2r_pelvis_goal_prob()),
        "offset": offset,
        "vla_equals_full_when_goal_missing": False,
        "no_goal_vision_routes": [ROUTE_NAMES[i] for i in ROUTE_IDS_WITH_VISION_NO_GOAL],
        "no_goal_no_vision_routes": [ROUTE_NAMES[i] for i in ROUTE_IDS_NO_VISION_NO_GOAL],
        "eval_routes": "off",
    }


def is_r2r_dataset(dataset_id: str) -> bool:
    """True for R2R-PE navigation corpora (pelvis goal allowed)."""
    return "R2R-PE" in str(dataset_id)


def r2r_pelvis_goal_prob() -> float:
    """P(R2R window keeps pelvis goal). Override via ``HERON_E0_R2R_PELVIS_GOAL_PROB``."""
    raw = os.environ.get("HERON_E0_R2R_PELVIS_GOAL_PROB", "").strip()
    p = float(R2R_PELVIS_GOAL_PROB if not raw else raw)
    if not (0.0 <= p <= 1.0):
        raise ValueError(f"HERON_E0_R2R_PELVIS_GOAL_PROB must be in [0,1], got {p}")
    return p


def _require_packed_goal(goal: np.ndarray) -> np.ndarray:
    g = np.array(goal, dtype=np.float32, copy=True)
    if g.shape[-1] != _PACKED_GOAL_DIM:
        raise ValueError(
            f"Packed goal last dim {g.shape[-1]} != {_PACKED_GOAL_DIM}"
        )
    return g


def strip_pelvis_from_packed_goal(
    goal: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Zero pelvis9 + root_mask; drop outer slots that lose every site.

    Packed layout: pelvis9 ‖ body geom ‖ body_mask6 ‖ root_mask1.
    Outer ``mask`` (per-slot valid) is ANDed with remaining site activity so
    pelvis-only windows become non-goals after the strip.
    """
    g = _require_packed_goal(goal)
    g[..., :_PELVIS9_DIM] = 0.0
    g[..., -1] = 0.0
    if mask is None:
        return g, None
    m = np.asarray(mask, dtype=bool).copy()
    if m.shape != g.shape[:-1]:
        raise ValueError(f"Goal/mask shapes differ: {g.shape} {m.shape}")
    body_on = g[..., -1 - _BODY_MASK_DIM : -1] > 0.5
    active = body_on.any(axis=-1)
    m &= active
    g[~m] = 0.0
    return g, m


def keep_pelvis_only_packed_goal(
    goal: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Keep pelvis9 + root_mask; zero all body geom/masks."""
    g = _require_packed_goal(goal)
    g[..., _PELVIS9_DIM:-1] = 0.0
    if mask is None:
        return g, None
    m = np.asarray(mask, dtype=bool).copy()
    if m.shape != g.shape[:-1]:
        raise ValueError(f"Goal/mask shapes differ: {g.shape} {m.shape}")
    root_on = g[..., -1] > 0.5
    m &= root_on
    g[~m] = 0.0
    return g, m


def apply_packed_goal_dataset_policy(
    goal: np.ndarray,
    mask: np.ndarray,
    *,
    dataset_id: str,
    seed: int,
    epoch: int,
    episode: int,
    t0: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Dataset-level pelvis policy before route dropout.

    - Non-R2R: never feed pelvis (sparse body sites only).
    - R2R-PE: with prob ``r2r_pelvis_goal_prob()`` keep pelvis-only goal;
      otherwise sparse body sites only (no pelvis). Stable per window.
    """
    m = np.asarray(mask, dtype=bool)
    if not is_r2r_dataset(dataset_id):
        g, m2 = strip_pelvis_from_packed_goal(goal, m)
        return g, m2 if m2 is not None else m
    payload = (
        f"pelvis|{int(seed)}|{int(epoch)}|{int(episode)}|{int(t0)}|{dataset_id}"
    ).encode()
    digest = hashlib.sha256(payload).digest()
    u = int.from_bytes(digest[:8], "little") / float(2**64)
    if u < float(r2r_pelvis_goal_prob()):
        g, m2 = keep_pelvis_only_packed_goal(goal, m)
    else:
        g, m2 = strip_pelvis_from_packed_goal(goal, m)
    return g, m2 if m2 is not None else m


def sample_route_id(
    *,
    seed: int,
    epoch: int,
    episode: int,
    t0: int,
    dataset_id: str,
    has_vision: bool,
    has_goal: bool = True,
) -> int:
    """Stable route for one window. Does not touch the global NumPy RNG.

    ``has_goal`` must mean a usable goal at this window (not merely that the
    parquet has future-goal columns). With a usable goal: no-vision →
    T2M/WBC; vision → VLA/WBC/full. Without: no-vision → T2M only; vision →
    VLA only.
    """
    payload = (
        f"{int(seed)}|{int(epoch)}|{int(episode)}|{int(t0)}|{dataset_id}|"
        f"g={int(bool(has_goal))}"
    ).encode()
    digest = hashlib.sha256(payload).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    if has_vision:
        if has_goal:
            ids = ROUTE_IDS_WITH_VISION
            probs = np.asarray(ROUTE_PROBS_WITH_VISION, dtype=np.float64)
        else:
            ids = ROUTE_IDS_WITH_VISION_NO_GOAL
            probs = np.asarray(ROUTE_PROBS_WITH_VISION_NO_GOAL, dtype=np.float64)
    else:
        if has_goal:
            ids = ROUTE_IDS_NO_VISION
            probs = np.asarray(ROUTE_PROBS_NO_VISION, dtype=np.float64)
        else:
            ids = ROUTE_IDS_NO_VISION_NO_GOAL
            probs = np.asarray(ROUTE_PROBS_NO_VISION_NO_GOAL, dtype=np.float64)
    choice = int(rng.choice(len(ids), p=probs))
    return int(ids[choice])


def apply_route_inputs(inputs: dict, route_id: int, text_inputs: dict) -> dict:
    """Drop vision for T2M. Other routes keep the source inputs.

    ``text_inputs`` must already be text-only. Missing vision is left missing
    on every route, including VLA and full.
    """
    route = int(route_id)
    if route not in (ROUTE_VLA, ROUTE_WBC, ROUTE_T2M, ROUTE_FULL):
        raise ValueError(f"Unknown route id {route_id}")
    if int(text_inputs["pixel_values"].shape[0]) != 0:
        raise ValueError("Text-only inputs must not contain vision rows")
    if route == ROUTE_T2M:
        return text_inputs
    return inputs


def apply_route_goal(
    goal: np.ndarray,
    mask: np.ndarray,
    route_id: int,
    *,
    goal_modality_present: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """WBC and full routes require a valid goal. Other routes get a fresh zero array."""
    route = int(route_id)
    if route not in (ROUTE_VLA, ROUTE_WBC, ROUTE_T2M, ROUTE_FULL):
        raise ValueError(f"Unknown route id {route_id}")
    g = np.asarray(goal, dtype=np.float32)
    m = np.asarray(mask, dtype=bool)
    if g.ndim != 2 or m.shape != (g.shape[0],):
        raise ValueError(f"Goal/mask shapes differ: {g.shape} {m.shape}")
    if route in (ROUTE_VLA, ROUTE_T2M):
        return np.zeros_like(g), np.zeros_like(m)
    if not goal_modality_present:
        raise MissingGoalError(
            f"route={ROUTE_NAMES[route]} requires future-goal modality, but parquet "
            "has no observation.future_goal columns"
        )
    if not bool(m.any()):
        raise MissingGoalError(
            f"route={ROUTE_NAMES[route]} requires a usable future-goal mask, but "
            "all slots are false at this window"
        )
    return g, m


def apply_wbc_null_context(
    ctx: torch.Tensor,
    mask: torch.Tensor,
    route_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace WBC rows with one detached zero token after VLM encoding.

    A fully false attention mask is not used: cross-attention over an empty
    key set is numerically unstable. The zero token carries no vision or
    language, and the zero multiplier blocks gradients into the tower for
    those rows.
    """
    if ctx.ndim != 3 or mask.ndim != 2:
        raise ValueError(f"Expected ctx [B,S,D] and mask [B,S], got {tuple(ctx.shape)} {tuple(mask.shape)}")
    if int(ctx.shape[0]) != int(mask.shape[0]) or int(ctx.shape[1]) != int(mask.shape[1]):
        raise ValueError("Context and mask shapes differ")
    if int(ctx.shape[1]) < 1:
        raise ValueError("VLM context sequence is empty")
    ids = route_ids.to(device=ctx.device)
    if ids.ndim != 1 or int(ids.shape[0]) != int(ctx.shape[0]):
        raise ValueError(f"route_ids expected [{int(ctx.shape[0])}], got {tuple(route_ids.shape)}")
    wbc = ids == ROUTE_WBC
    if not bool(wbc.any()):
        return ctx, mask
    gate = wbc.to(dtype=ctx.dtype).view(-1, 1, 1)
    mixed = ctx * (1.0 - gate)
    null_mask = torch.zeros_like(mask)
    null_mask[:, 0] = True
    mixed_mask = torch.where(wbc.unsqueeze(1), null_mask, mask)
    return mixed, mixed_mask


def apply_route_offset(
    steps: torch.Tensor,
    route_ids: torch.Tensor,
) -> torch.Tensor:
    """Keep AdaLN offset only on T2M; zero every other route.

    ``steps`` are episode-relative window starts (``t0``). Output is
    ``min(max(steps, 0), OFFSET_MAX)`` for T2M rows and ``0`` elsewhere.
    """
    if not torch.is_tensor(steps):
        steps = torch.as_tensor(steps)
    if not torch.is_tensor(route_ids):
        route_ids = torch.as_tensor(route_ids)
    s = steps.reshape(-1).to(dtype=torch.long)
    ids = route_ids.reshape(-1).to(dtype=torch.long)
    if int(s.shape[0]) != int(ids.shape[0]):
        raise ValueError(
            f"steps B={int(s.shape[0])} != route_ids B={int(ids.shape[0])}"
        )
    if ids.device != s.device:
        ids = ids.to(device=s.device)
    unknown = (ids < ROUTE_VLA) | (ids > ROUTE_FULL)
    if bool(unknown.any()):
        bad = ids[unknown][:8].tolist()
        raise ValueError(f"Unknown route id(s) in offset gate: {bad}")
    clamped = torch.minimum(
        s.clamp(min=0),
        torch.as_tensor(OFFSET_MAX, device=s.device, dtype=torch.long),
    )
    return torch.where(ids == ROUTE_T2M, clamped, torch.zeros_like(clamped))


def route_forward_kwargs(batch: dict, device: torch.device) -> dict[str, torch.Tensor]:
    """Train-step kwargs. Validation does not call this."""
    if "route_id" not in batch:
        return {}
    ids = batch["route_id"]
    if not torch.is_tensor(ids):
        ids = torch.as_tensor(ids)
    return {"route_ids": ids.to(device=device, dtype=torch.long)}
