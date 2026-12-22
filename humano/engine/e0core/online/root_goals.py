"""Sparse future root goals for student conditioning (ARDY-aligned sampling).

Disk → FK (same as teacher) → random in/out-of-horizon waypoints or short
trajectory → ego XY + dt_norm slots. Not a supervised loss target.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

NUM_ROOT_GOALS = 4
GOAL_DIM = 3  # dx, dy, dt_norm
FUTURE_SEC = 2.0
GOAL_DROPOUT_PROB = 0.8
# Clamp ego XY (meters) before DiT; unbounded BoneSEED displacements blow bf16.
GOAL_XY_CLAMP_M = 10.0
# park ARDY-style root-goal cond until encode/inject is settled; flip to re-enable.
ENABLE_ROOT_GOAL_COND = False


def max_goal_frames(fps: float = 50.0, future_sec: float = FUTURE_SEC) -> int:
    return max(1, int(round(float(future_sec) * float(fps))))


def _as_torch_pos_quat(
    pos: torch.Tensor | np.ndarray,
    quat: torch.Tensor | np.ndarray,
    *,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(pos, torch.Tensor):
        pos_t = pos.detach().to(dtype=torch.float32)
        dev = device or pos_t.device
        pos_t = pos_t.to(device=dev)
    else:
        dev = device or torch.device("cpu")
        pos_t = torch.as_tensor(np.asarray(pos, dtype=np.float32), device=dev)
    if isinstance(quat, torch.Tensor):
        quat_t = quat.detach().to(dtype=torch.float32, device=pos_t.device)
    else:
        quat_t = torch.as_tensor(
            np.asarray(quat, dtype=np.float32), device=pos_t.device
        )
    return pos_t.reshape(-1, 3), quat_t.reshape(-1, 4)


def _yaw_from_quat_wxyz_torch(q: torch.Tensor) -> torch.Tensor:
    """Z-up yaw from wxyz; ``q`` is ``[..., 4]`` → ``[...]``."""
    w, x, y, z = q.unbind(-1)
    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    return torch.atan2(siny, cosy)


def _ego_xy_torch(d_world_xy: torch.Tensor, yaw: torch.Tensor) -> torch.Tensor:
    """``d_world_xy [...,2]``, ``yaw [...]`` → ego XY ``[...,2]``."""
    c = torch.cos(-yaw)
    s = torch.sin(-yaw)
    x = d_world_xy[..., 0]
    y = d_world_xy[..., 1]
    return torch.stack([c * x - s * y, s * x + c * y], dim=-1)


def _same_episode_ok(
    frame_index: np.ndarray | None,
    t0: int,
    tk: int,
) -> bool:
    if frame_index is None:
        return True
    fi = np.asarray(frame_index, dtype=np.int64).reshape(-1)
    if t0 < 0 or tk < 0 or t0 >= len(fi) or tk >= len(fi) or tk <= t0:
        return False
    return int(fi[tk]) - int(fi[t0]) == int(tk - t0)


def _available_mask_torch(
    t0: torch.Tensor,
    *,
    t_max: int,
    future_frames: int,
    frame_index: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``cand [B,F]`` tape times and ``valid [B,F]`` same-ep mask."""
    device = t0.device
    B = int(t0.shape[0])
    F = int(future_frames)
    offs = torch.arange(1, F + 1, device=device, dtype=torch.long)
    t0l = t0.long().view(B, 1)
    cand = t0l + offs.view(1, F)
    valid = cand <= int(t_max)
    if frame_index is not None:
        fi = frame_index.long().reshape(-1).to(device=device)
        t0c = t0l.clamp(0, t_max).squeeze(1)
        cand_c = cand.clamp(0, t_max)
        fi0 = fi[t0c].view(B, 1)
        fik = fi[cand_c]
        valid = valid & ((fik - fi0) == offs.view(1, F))
    return cand, valid


def pack_ego_goal_slots(
    pos: np.ndarray,
    quat: np.ndarray,
    t0: int,
    frame_times: list[int],
    *,
    fps: float,
    future_sec: float = FUTURE_SEC,
    kg: int = NUM_ROOT_GOALS,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack times (any order) into Kg slots sorted by ascending Δt (numpy)."""
    pos_t, quat_t = _as_torch_pos_quat(pos, quat, device=torch.device("cpu"))
    t0_t = torch.tensor([int(t0)], dtype=torch.long)
    times = sorted(int(t) for t in frame_times)[:kg]
    pick = torch.full((1, kg), -1, dtype=torch.long)
    for i, t in enumerate(times):
        pick[0, i] = int(t)
    g, m = pack_ego_goal_slots_torch(
        pos_t, quat_t, t0_t, pick, fps=fps, future_sec=future_sec, kg=kg
    )
    return g[0].numpy(), m[0].numpy()


def pack_ego_goal_slots_torch(
    pos: torch.Tensor,
    quat: torch.Tensor,
    t0: torch.Tensor,
    times: torch.Tensor,
    *,
    fps: float,
    future_sec: float = FUTURE_SEC,
    kg: int = NUM_ROOT_GOALS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch pack ``times [B,Kg]`` (-1 = empty) → goals/mask on ``pos.device``."""
    device = pos.device
    t0b = t0.long().reshape(-1)
    B = int(t0b.shape[0])
    pick = times.long().to(device=device).reshape(B, kg)
    # Sort ascending Δt; keep -1 at end.
    big = torch.iinfo(torch.long).max
    sort_key = torch.where(pick >= 0, pick, torch.full_like(pick, big))
    order = torch.argsort(sort_key, dim=-1)
    pick = torch.gather(pick, -1, order)

    goals = torch.zeros((B, kg, GOAL_DIM), device=device, dtype=torch.float32)
    mask = torch.zeros((B, kg), device=device, dtype=torch.bool)
    t_max = int(pos.shape[0]) - 1
    if t_max < 0:
        return goals, mask

    t0c = t0b.clamp(0, t_max)
    yaw = _yaw_from_quat_wxyz_torch(quat[t0c])
    p0 = pos[t0c, :2]
    pick_c = pick.clamp(0, t_max)
    ok = (pick >= 0) & (pick > t0b.view(B, 1)) & (pick <= t_max)
    pos_k = pos[pick_c.reshape(-1)].reshape(B, kg, 3)
    quat_k = quat[pick_c.reshape(-1)].reshape(B, kg, 4)
    ok = ok & torch.isfinite(pos_k).all(dim=-1) & torch.isfinite(quat_k).all(dim=-1)
    d_world = pos_k[..., :2] - p0.unsqueeze(1)
    d_ego = _ego_xy_torch(d_world, yaw.unsqueeze(1).expand(-1, kg))
    d_ego = d_ego.clamp(-float(GOAL_XY_CLAMP_M), float(GOAL_XY_CLAMP_M))
    dt_norm = (pick.to(dtype=torch.float32) - t0b.view(B, 1).to(dtype=torch.float32)) / (
        float(fps) * float(future_sec)
    )
    dt_norm = dt_norm.clamp(0.0, 1.0)
    goals[..., 0] = torch.where(ok, d_ego[..., 0], goals[..., 0])
    goals[..., 1] = torch.where(ok, d_ego[..., 1], goals[..., 1])
    goals[..., 2] = torch.where(ok, dt_norm, goals[..., 2])
    mask = ok
    return goals, mask


def _torch_generator(
    rng: np.random.Generator | None, device: torch.device
) -> torch.Generator | None:
    """Optional torch.Generator; seed from numpy rng when provided."""
    if rng is None:
        return None
    if device.type == "cuda":
        gen = torch.Generator(device=device)
    else:
        gen = torch.Generator()
    gen.manual_seed(int(rng.integers(0, 2**31 - 1)))
    return gen


def _rand_uniform(
    shape: tuple[int, ...],
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> torch.Tensor:
    if generator is None:
        return torch.rand(shape, device=device)
    return torch.rand(shape, device=device, generator=generator)


def _sample_picks_batched(
    cand: torch.Tensor,
    valid: torch.Tensor,
    *,
    kg: int,
    generator: torch.Generator | None,
) -> torch.Tensor:
    """ARDY waypoint/traj picks on-device. Returns ``picks [B,Kg]`` (-1 empty)."""
    device = cand.device
    B, F = int(cand.shape[0]), int(cand.shape[1])
    kg = int(kg)
    # Compact valid candidates to the front of each row (stable among valid).
    keys = (~valid).long() * (F + 1) + torch.arange(F, device=device).view(1, F)
    order = torch.argsort(keys, dim=1)
    compact = cand.gather(1, order)
    n_avail = valid.sum(dim=1)
    empty = n_avail == 0

    mode_wp = _rand_uniform((B,), device=device, generator=generator) < 0.5

    # --- waypoints: sample k∈[1,min(Kg,n)], then Gumbel-topk without replacement ---
    max_k = torch.minimum(n_avail, torch.full_like(n_avail, kg))
    u_k = _rand_uniform((B,), device=device, generator=generator)
    k = (u_k * max_k.clamp(min=1).to(dtype=torch.float32)).long() + 1
    k = torch.where(max_k > 0, torch.minimum(k, max_k), torch.zeros_like(k))
    u_g = _rand_uniform((B, F), device=device, generator=generator).clamp_min(1e-8)
    scores = -torch.log(-torch.log(u_g))
    pos = torch.arange(F, device=device).view(1, F)
    scores = scores.masked_fill(pos >= n_avail.view(B, 1), float("-inf"))
    top_sc, top_idx = scores.topk(kg, dim=1)
    wp_times = compact.gather(1, top_idx)
    slot = torch.arange(kg, device=device).view(1, kg)
    wp_ok = (slot < k.view(B, 1)) & torch.isfinite(top_sc)
    wp_key = torch.where(wp_ok, wp_times, torch.full_like(wp_times, 1 << 30))
    wp_ord = torch.argsort(wp_key, dim=1)
    wp_sorted = torch.where(wp_ok, wp_times, torch.full_like(wp_times, -1)).gather(
        1, wp_ord
    )

    # --- short trajectory then linspace subsample to Kg ---
    u_tl = _rand_uniform((B,), device=device, generator=generator)
    traj_len = (u_tl * n_avail.clamp(min=1).to(dtype=torch.float32)).long() + 1
    traj_len = torch.where(n_avail > 0, torch.minimum(traj_len, n_avail), torch.zeros_like(traj_len))
    start_max = (n_avail - traj_len).clamp(min=0)
    u_st = _rand_uniform((B,), device=device, generator=generator)
    start_i = (u_st * (start_max.to(dtype=torch.float32) + 1.0 - 1e-6)).long()
    start_i = torch.minimum(start_i, start_max)
    j = torch.arange(kg, device=device).view(1, kg).expand(B, -1)
    short_idx = start_i.view(B, 1) + j
    short_ok = j < traj_len.view(B, 1)
    if kg <= 1:
        long_off = torch.zeros_like(j)
    else:
        long_off = torch.round(
            j.to(dtype=torch.float32)
            * (traj_len.view(B, 1) - 1).clamp(min=0).to(dtype=torch.float32)
            / float(kg - 1)
        ).long()
    long_idx = start_i.view(B, 1) + long_off
    use_short = traj_len.view(B, 1) <= kg
    idx = torch.where(use_short, short_idx, long_idx).clamp(0, F - 1)
    ok = torch.where(use_short, short_ok, traj_len.view(B, 1) > 0) & (~empty).view(B, 1)
    traj_times = torch.where(ok, compact.gather(1, idx), torch.full((B, kg), -1, device=device))

    picks = torch.where(mode_wp.view(B, 1), wp_sorted, traj_times)
    picks = torch.where(empty.view(B, 1), torch.full_like(picks, -1), picks)
    return picks


def sample_root_goals_from_fk(
    pos: torch.Tensor | np.ndarray,
    quat: torch.Tensor | np.ndarray,
    t0: torch.Tensor | np.ndarray | int,
    *,
    H: int,
    fps: float = 50.0,
    frame_index: torch.Tensor | np.ndarray | None = None,
    future_sec: float = FUTURE_SEC,
    kg: int = NUM_ROOT_GOALS,
    rng: np.random.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """ARDY-style random root goals: waypoints or short trajectory.

    Returns ``goals [B,Kg,3]``, ``mask [B,Kg]`` (bool). Per-env independent.
    Sampling + FK pack stay on device (no per-env Python / ``.cpu()``).
    """
    del H  # pool is (t0, t0+future]; in/out-horizon emerge from uniform draws
    if isinstance(pos, torch.Tensor):
        device = pos.device
    elif isinstance(t0, torch.Tensor):
        device = t0.device
    else:
        device = torch.device("cpu")
    pos_t, quat_t = _as_torch_pos_quat(pos, quat, device=device)
    if isinstance(t0, torch.Tensor):
        t0_t = t0.detach().long().to(device=device).reshape(-1)
    else:
        t0_t = torch.as_tensor(np.asarray(t0, dtype=np.int64).reshape(-1), device=device)
    fi_t: torch.Tensor | None = None
    if frame_index is not None:
        if isinstance(frame_index, torch.Tensor):
            fi_t = frame_index.detach().long().to(device=device).reshape(-1)
        else:
            fi_t = torch.as_tensor(
                np.asarray(frame_index, dtype=np.int64).reshape(-1), device=device
            )

    future_frames = max_goal_frames(fps, future_sec)
    t_max = int(pos_t.shape[0]) - 1
    cand, valid = _available_mask_torch(
        t0_t, t_max=t_max, future_frames=future_frames, frame_index=fi_t
    )
    gen = _torch_generator(rng, device)
    picks = _sample_picks_batched(cand, valid, kg=kg, generator=gen)

    return pack_ego_goal_slots_torch(
        pos_t, quat_t, t0_t, picks, fps=fps, future_sec=future_sec, kg=kg
    )


def goals_from_fixed_offsets(
    pos: torch.Tensor | np.ndarray,
    quat: torch.Tensor | np.ndarray,
    t0: torch.Tensor | np.ndarray | int,
    *,
    fps: float = 50.0,
    offsets_sec: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0),
    frame_index: torch.Tensor | np.ndarray | None = None,
    future_sec: float = FUTURE_SEC,
    kg: int = NUM_ROOT_GOALS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Teleop/infer helper — **not** the training distribution."""
    if isinstance(pos, torch.Tensor):
        device = pos.device
    elif isinstance(t0, torch.Tensor):
        device = t0.device
    else:
        device = torch.device("cpu")
    pos_t, quat_t = _as_torch_pos_quat(pos, quat, device=device)
    if isinstance(t0, torch.Tensor):
        t0_t = t0.detach().long().to(device=device).reshape(-1)
    else:
        t0_t = torch.as_tensor(np.asarray(t0, dtype=np.int64).reshape(-1), device=device)
    fi_t: torch.Tensor | None = None
    if frame_index is not None:
        if isinstance(frame_index, torch.Tensor):
            fi_t = frame_index.detach().long().to(device=device).reshape(-1)
        else:
            fi_t = torch.as_tensor(
                np.asarray(frame_index, dtype=np.int64).reshape(-1), device=device
            )
    B = int(t0_t.shape[0])
    t_max = int(pos_t.shape[0]) - 1
    offs = list(offsets_sec)[:kg]
    picks = torch.full((B, kg), -1, device=device, dtype=torch.long)
    for b in range(B):
        t0b = int(t0_t[b].item())
        col = 0
        for s in offs:
            tk = t0b + int(round(float(s) * float(fps)))
            if tk < 0 or tk > t_max:
                continue
            if fi_t is not None:
                if int(fi_t[tk].item()) - int(fi_t[t0b].item()) != int(tk - t0b):
                    continue
            picks[b, col] = int(tk)
            col += 1
            if col >= kg:
                break
    return pack_ego_goal_slots_torch(
        pos_t, quat_t, t0_t, picks, fps=fps, future_sec=future_sec, kg=kg
    )


def fetch_fk_for_goals(
    ref: Any,
    ts: torch.Tensor,
    *,
    fps: float | None = None,
    gpu_ref: dict[str, torch.Tensor] | None = None,
    future_sec: float = FUTURE_SEC,
) -> tuple[torch.Tensor | np.ndarray, torch.Tensor | np.ndarray, torch.Tensor, torch.Tensor | np.ndarray | None]:
    """Return (pos, quat, t_local[B], frame_index|None) covering goal pad."""
    from e0core.online.lazy_ref import is_lazy_ref

    fps_v = float(fps if fps is not None else getattr(ref, "fps", 50.0) or 50.0)
    pad = max_goal_frames(fps_v, future_sec)
    device = ts.device
    fi_ref = getattr(ref, "frame_index", None)

    if gpu_ref is not None and "fk_root_pos" in gpu_ref and "fk_root_quat" in gpu_ref:
        fi: torch.Tensor | np.ndarray | None = None
        if "frame_index" in gpu_ref:
            # Already pinned once — do not re-copy the full tape every step.
            fi = gpu_ref["frame_index"]
            t_lo = gpu_ref.get("t_lo", 0)
            t_lo_i = int(t_lo.item()) if isinstance(t_lo, torch.Tensor) else int(t_lo)
            if t_lo_i != 0:
                # FK tapes sliced; frame_index stays absolute — pass local ts for pos/quat.
                ts_local = ts.to(device=device).long() - t_lo_i
                # Align fi view to sliced tape for same-ep checks.
                n = int(gpu_ref["fk_root_pos"].shape[0])
                fi = fi[t_lo_i : t_lo_i + n]
                return (
                    gpu_ref["fk_root_pos"],
                    gpu_ref["fk_root_quat"],
                    ts_local.clamp(0, n - 1),
                    fi,
                )
        elif fi_ref is not None:
            fi = torch.as_tensor(
                np.asarray(fi_ref, dtype=np.int64).reshape(-1).copy(),
                device=device,
                dtype=torch.long,
            )
        return gpu_ref["fk_root_pos"], gpu_ref["fk_root_quat"], ts.to(device=device), fi

    if is_lazy_ref(ref):
        ts_np = ts.detach().long().cpu().numpy()
        sub, lo = ref.covering_materialize(ts_np, pad_after=pad, pad_before=0)
        fi = getattr(sub, "frame_index", None)
        if fi is not None:
            fi = torch.as_tensor(
                np.asarray(fi, dtype=np.int64).reshape(-1).copy(),
                device=device,
                dtype=torch.long,
            )
        pos = torch.as_tensor(sub.fk_root_pos, device=device, dtype=torch.float32)
        quat = torch.as_tensor(sub.fk_root_quat, device=device, dtype=torch.float32)
        return pos, quat, ts.to(device=device) - int(lo), fi

    fi_out: torch.Tensor | None = None
    if fi_ref is not None:
        fi_out = torch.as_tensor(
            np.asarray(fi_ref, dtype=np.int64).reshape(-1),
            device=device,
            dtype=torch.long,
        )
    pos = (
        ref.fk_root_pos
        if isinstance(ref.fk_root_pos, torch.Tensor)
        else torch.as_tensor(ref.fk_root_pos, device=device, dtype=torch.float32)
    )
    quat = (
        ref.fk_root_quat
        if isinstance(ref.fk_root_quat, torch.Tensor)
        else torch.as_tensor(ref.fk_root_quat, device=device, dtype=torch.float32)
    )
    return pos.to(device=device), quat.to(device=device), ts.to(device=device), fi_out


def apply_goal_dropout(
    goals: torch.Tensor,
    mask: torch.Tensor,
    *,
    prob: float = GOAL_DROPOUT_PROB,
    training: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batch-level drop of entire goal condition (ARDY CFG-style)."""
    if (not training) or float(prob) <= 0.0:
        return goals, mask
    b = int(goals.shape[0])
    drop = torch.rand(b, device=goals.device) < float(prob)
    if not bool(drop.any()):
        return goals, mask
    g = goals.clone()
    m = mask.clone()
    g[drop] = 0
    m[drop] = False
    return g, m


if __name__ == "__main__":
    # tiny self-check — ego + OOB mask
    T = 200
    pos = np.zeros((T, 3), dtype=np.float32)
    pos[:, 0] = np.arange(T) * 0.02
    quat = np.zeros((T, 4), dtype=np.float32)
    quat[:, 0] = 1.0
    fi = np.arange(T, dtype=np.int64)
    g, m = sample_root_goals_from_fk(
        pos, quat, np.array([10, 190]), H=8, fps=50.0, frame_index=fi, rng=np.random.default_rng(0)
    )
    assert g.shape == (2, NUM_ROOT_GOALS, 3) and m.shape == (2, NUM_ROOT_GOALS)
    assert bool(m[0].any()), "mid-episode should get goals"
    assert not bool(m[1].any()) or int(m[1].sum()) <= NUM_ROOT_GOALS
    print("root_goals self-check ok", m.sum(dim=-1).tolist())
