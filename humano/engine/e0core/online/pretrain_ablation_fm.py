"""HUMANO 40-step FM fine-tuning."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import logging
import math
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from e0core.data.pretrain_ablation import (
    HORIZON,
    IMAGE_HW,
    MIXES,
    QPOS_DIM,
    ROOT_DEFAULT,
    SONIC_DIM,
    AblationIndex,
    AblationWindows,
    collate_ablation,
    denorm_torch,
    index_from_payload,
    load_index,
    one_epoch_steps,
    sample_holdout_windows,
)
from e0core.data.structured_routes import (
    ROUTE_NAMES,
    apply_route_offset,
    body_state_dropout_prob,
    route_contract,
    route_forward_kwargs,
    routes_enabled,
)
from e0core.models.action_fm_scheduler import ActionFlowMatching, ActionFMConfig
from e0core.online.e0core_student import HeronE0ChunkStudent, build_e0core_student
from e0core.online.exec_time import ADALN_MODE_NONE, ADALN_MODE_OFFSET_ONLY, OFFSET_MAX
from e0core.online.optim_starvla import (
    STARVLA_ACTION_LR,
    STARVLA_MIN_LR,
    STARVLA_VLM_LR,
    STARVLA_WARMUP_STEPS,
    build_cosine_scheduler,
    resolve_adamw_betas,
    resolve_adamw_eps,
    resolve_min_lr,
    resolve_warmup_steps,
)
from e0core.online.pretrain_checkpointing import (
    atomic_weights,
    save_training_state,
    seek_scheduler,
)

logger = logging.getLogger("e0core.pretrain_ablation_fm")
# Generic recipes are goal-free. The HUMANO entrypoint binds 5x54.
FUTURE_GOAL_SLOTS = 0
FUTURE_GOAL_DIM = 3
# DiT action width: sonic64 supervised + reserved pad for finetune (default 256).
ACTION_DIM = int(os.environ.get("HERON_E0_ACTION_DIM", "256"))
if ACTION_DIM < int(SONIC_DIM):
    raise ValueError(f"HERON_E0_ACTION_DIM={ACTION_DIM} must be >= SONIC_DIM={SONIC_DIM}")
# Proprio / body-state width. Source qpos is QPOS_DIM=29; pad to 64 with zeros.
BODY_STATE_DIM = 64


def _cuda_amp_ctx():
    """Use BF16 autocast unless the action trunk runs in FP32."""
    env = os.environ.get("HERON_E0_ACTION_DTYPE", "").strip().lower()
    if env in ("fp32", "float32", "32"):
        return contextlib.nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16)


def _configure_action_sdpa_flash() -> str:
    """Optionally restrict CUDA SDPA to the flash backend."""
    raw = os.environ.get("HERON_E0_ACTION_SDPA_FLASH", "0").strip().lower()
    if raw in ("0", "false", "off", "no", ""):
        return "off"
    if not torch.cuda.is_available():
        return "skip_no_cuda"
    if not hasattr(torch.backends.cuda, "enable_flash_sdp"):
        return "skip_no_backend_api"
    torch.backends.cuda.enable_flash_sdp(True)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)
    return "flash_only"


def _format_eta(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    days, rem = divmod(total, 86400)
    hours, rem = divmod(rem, 3600)
    minutes, secs = divmod(rem, 60)
    if days:
        return f"{days}d{hours:02d}h{minutes:02d}m{secs:02d}s"
    return f"{hours:02d}h{minutes:02d}m{secs:02d}s"


def _as_float_grad_norm(value: Any) -> float | None:
    """Keep non-finite norms distinguishable from unavailable measurements."""
    if torch.is_tensor(value):
        if value.numel() != 1:
            return None
        return float(value.detach().float().item())
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    return float(raw) if raw else float(default)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    return int(raw) if raw else int(default)


def _parse_skip_update_ranges(raw: str | None = None) -> list[tuple[int, int]]:
    """Parse ``HERON_E0_SKIP_UPDATE_STEPS`` like ``29000-30000,31000-31000`` (inclusive)."""
    text = (raw if raw is not None else os.environ.get("HERON_E0_SKIP_UPDATE_STEPS", "")).strip()
    if not text:
        return []
    ranges: list[tuple[int, int]] = []
    for part in text.split(","):
        chunk = part.strip()
        if not chunk:
            continue
        if "-" not in chunk:
            raise ValueError(f"HERON_E0_SKIP_UPDATE_STEPS entry must be LO-HI, got {chunk!r}")
        lo_s, hi_s = chunk.split("-", 1)
        lo, hi = int(lo_s.strip()), int(hi_s.strip())
        if hi < lo:
            raise ValueError(f"HERON_E0_SKIP_UPDATE_STEPS empty range {chunk!r}")
        ranges.append((lo, hi))
    return ranges


def _step_in_skip_update_ranges(step: int, ranges: list[tuple[int, int]]) -> bool:
    for lo, hi in ranges:
        if lo <= int(step) <= hi:
            return True
    return False


class BatchIndexLogger:
    """Per-rank JSONL of each microbatch's train provenance.

    One line per optimizer step (local microbatch). Files live under
    ``output_dir/batch_indices/rank_XXXX.jsonl`` so a crash can be mapped back
    to ``(dataset_id, episode_index, t0)`` without an AllReduce. Alerts
    (non-finite loss / grad-spike skip) also append to ``alerts.jsonl``.
    """

    def __init__(
        self,
        out_dir: Path,
        *,
        rank: int,
        world_size: int,
        enabled: bool = True,
        every: int = 1,
        flush_every: int = 10,
    ) -> None:
        self.enabled = bool(enabled)
        self.every = max(1, int(every))
        self.flush_every = max(1, int(flush_every))
        self.rank = int(rank)
        self.world_size = int(world_size)
        self._n_since_flush = 0
        self._handle = None
        self.alert_path: Path | None = None
        self.path: Path | None = None
        if not self.enabled:
            return
        root = Path(out_dir) / "batch_indices"
        root.mkdir(parents=True, exist_ok=True)
        self.path = root / f"rank_{self.rank:04d}.jsonl"
        self.alert_path = root / "alerts.jsonl"
        self._handle = self.path.open("a", encoding="utf-8", buffering=1)

    @classmethod
    def from_env(cls, out_dir: Path, *, rank: int, world_size: int) -> "BatchIndexLogger":
        return cls(
            out_dir,
            rank=rank,
            world_size=world_size,
            enabled=_env_flag("HERON_E0_BATCH_INDEX_LOG", False),
            every=_env_int("HERON_E0_BATCH_INDEX_LOG_EVERY", 50),
            flush_every=_env_int("HERON_E0_BATCH_INDEX_FLUSH_EVERY", 50),
        )

    def config(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "every": self.every,
            "flush_every": self.flush_every,
            "path": None if self.path is None else str(self.path),
            "alert_path": None if self.alert_path is None else str(self.alert_path),
        }

    def close(self) -> None:
        if self._handle is not None:
            try:
                self._handle.flush()
                self._handle.close()
            finally:
                self._handle = None

    def _items(self, batch: dict[str, Any], per_mse: list[float] | None) -> list[list[Any]]:
        dataset_ids = [str(x) for x in list(batch.get("dataset_id") or [])]
        if not dataset_ids:
            return []
        ep = batch.get("episode_index")
        t0 = batch.get("t0")
        slot = batch.get("train_slot")
        sidx = batch.get("sample_index")
        route = batch.get("route_id")
        n = len(dataset_ids)

        def _tolist(value: Any, default: int = -1) -> list[int]:
            if value is None:
                return [default] * n
            if torch.is_tensor(value):
                return [int(x) for x in value.detach().cpu().tolist()]
            return [int(x) for x in list(value)]

        eps = _tolist(ep)
        t0s = _tolist(t0)
        slots = _tolist(slot)
        sidxs = _tolist(sidx)
        routes = _tolist(route)
        mses = list(per_mse) if per_mse is not None else [None] * n
        items: list[list[Any]] = []
        for i in range(n):
            row = [dataset_ids[i], eps[i], t0s[i], slots[i], sidxs[i], routes[i]]
            if mses[i] is not None:
                row.append(round(float(mses[i]), 6))
            items.append(row)
        return items

    def log(
        self,
        step: int,
        batch: dict[str, Any],
        *,
        loss: float | None = None,
        grad_norm: float | None = None,
        per_mse: list[float] | None = None,
        skipped: bool = False,
        alert: str | None = None,
        force: bool = False,
    ) -> None:
        if not self.enabled or self._handle is None:
            return
        if not force and not alert and (int(step) % self.every) != 0:
            return
        items = self._items(batch, per_mse)
        if not items and alert is None:
            return
        payload: dict[str, Any] = {
            "s": int(step),
            "r": self.rank,
            "w": self.world_size,
            # schema: [dataset_id, episode_index, t0, train_slot, sample_index, route_id, mse?]
            "items": items,
        }
        if loss is not None:
            payload["loss"] = float(loss)
        if grad_norm is not None:
            payload["gn"] = float(grad_norm)
        if skipped:
            payload["skipped"] = True
        if alert:
            payload["alert"] = str(alert)
        line = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        self._handle.write(line + "\n")
        self._n_since_flush += 1
        if alert or force or self._n_since_flush >= self.flush_every:
            self._handle.flush()
            self._n_since_flush = 0
        if alert and self.alert_path is not None:
            with self.alert_path.open("a", encoding="utf-8") as handle:
                handle.write(line + "\n")


def _batch_per_sample_mse(
    pred_v: torch.Tensor,
    target_v: torch.Tensor,
    *,
    batch_size: int,
    r_rep: int,
) -> list[float]:
    """Mean sonic MSE per original microbatch row (avg over noise repeats)."""
    err = (pred_v[..., : int(SONIC_DIM)].float() - target_v[..., : int(SONIC_DIM)].float()).pow(2)
    # pred is [B*r, T, D] under repeated_diffusion_steps.
    per = err.mean(dim=tuple(range(1, err.ndim)))
    if int(r_rep) > 1:
        per = per.view(int(r_rep), int(batch_size)).mean(dim=0)
    return [float(x) for x in per.detach().cpu().tolist()]


class GradSpikeGuard:
    """Compare pre-clip norms with the previous accepted step, EMA and absolute cap."""

    def __init__(
        self,
        *,
        enabled: bool,
        decay: float = 0.99,
        ratio: float = 2.5,
        step_ratio: float = 2.0,
        abs_min: float = 0.5,
        abs_max: float = 8.0,
        ema_init: float = 1.0,
        warmup_updates: int = 20,
    ) -> None:
        self.enabled = bool(enabled)
        self.decay = float(decay)
        self.ratio = float(ratio)
        self.step_ratio = float(step_ratio)
        self.abs_min = float(abs_min)
        self.abs_max = float(abs_max)
        self.warmup_updates = int(warmup_updates)
        init = float(ema_init)
        self.ema: float | None = init if init > 0 else None
        self.prev: float | None = init if init > 0 else None
        self.updates = 0
        self.skips = 0
        self.last_reason = ""

    @classmethod
    def from_env(cls) -> "GradSpikeGuard":
        return cls(
            enabled=_env_flag("HERON_E0_GRAD_SPIKE_SKIP", False),
            decay=_env_float("HERON_E0_GRAD_SPIKE_EMA_DECAY", 0.99),
            ratio=_env_float("HERON_E0_GRAD_SPIKE_RATIO", 2.5),
            step_ratio=_env_float("HERON_E0_GRAD_SPIKE_STEP_RATIO", 2.0),
            abs_min=_env_float("HERON_E0_GRAD_SPIKE_ABS_MIN", 0.5),
            abs_max=_env_float("HERON_E0_GRAD_SPIKE_ABS_MAX", 512.0),
            ema_init=_env_float("HERON_E0_GRAD_SPIKE_EMA_INIT", 1.0),
            warmup_updates=_env_int("HERON_E0_GRAD_SPIKE_WARMUP", 50),
        )

    def config(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "ema_decay": self.decay,
            "ratio": self.ratio,
            "step_ratio": self.step_ratio,
            "abs_min": self.abs_min,
            "abs_max": self.abs_max,
            "ema_init": self.ema,
            "warmup_updates": self.warmup_updates,
        }

    def should_skip(self, gn: float) -> bool:
        self.last_reason = ""
        if not self.enabled:
            return False
        if not math.isfinite(gn):
            self.last_reason = "non_finite"
            return True
        if gn < self.abs_min:
            return False
        reasons: list[str] = []
        # Absolute ceiling always active (incl. warmup) so resume explosions skip.
        if self.abs_max > 0 and gn > self.abs_max:
            reasons.append(f"abs>{self.abs_max:g}")
        warmed = self.updates >= self.warmup_updates
        if warmed and self.ema is not None and gn > self.ratio * self.ema:
            reasons.append(f"ema×{self.ratio:g}>{self.ema:.4g}")
        if warmed and self.prev is not None and gn > self.step_ratio * self.prev:
            reasons.append(f"prev×{self.step_ratio:g}>{self.prev:.4g}")
        if reasons:
            self.last_reason = "+".join(reasons)
            return True
        return False

    def observe(self, gn: float, skipped: bool) -> None:
        if skipped:
            self.skips += 1
            return
        if not math.isfinite(gn):
            return
        self.prev = float(gn)
        if self.ema is None:
            self.ema = float(gn)
        else:
            self.ema = self.decay * self.ema + (1.0 - self.decay) * float(gn)
        self.updates += 1


def _pre_step_grad_norm(accelerator: Any, student: torch.nn.Module) -> float | None:
    """Global L2 grad norm after backward, before optimizer.step (ZeRO-2 safe)."""
    if _deepspeed_active(accelerator):
        engine = accelerator.deepspeed_engine_wrapped.engine
        opt = getattr(engine, "optimizer", None)
        if opt is not None and hasattr(opt, "scaled_global_norm"):
            try:
                return _as_float_grad_norm(opt.scaled_global_norm())
            except (RuntimeError, TypeError, ValueError, AttributeError) as exc:
                logger.warning("Could not read the DeepSpeed gradient norm: %s", exc)
                return None
        return None
    # Use the accelerator norm implementation before the configured clip.
    return _as_float_grad_norm(accelerator.clip_grad_norm_(student.parameters(), 1e9))


def _deepspeed_active(accelerator: Any) -> bool:
    return (
        getattr(accelerator.state, "deepspeed_plugin", None) is not None
        and getattr(accelerator, "deepspeed_engine_wrapped", None) is not None
    )


def _cache_zero_backward_param_count() -> None:
    """DeepSpeed 0.18 scans every param in each grad hook. Cache the count."""
    try:
        import deepspeed.runtime.zero.stage_1_and_2 as zero_stage
    except ImportError:
        return
    original = getattr(zero_stage, "count_used_parameters_in_backward", None)
    if original is None:
        return
    cache: dict[Any, Any] = {}

    def cached(parameters):  # type: ignore[no-untyped-def]
        task_id = torch._C._current_graph_task_id()
        hit = cache.get(task_id)
        if hit is not None:
            return hit
        count = original(parameters)
        cache.clear()
        cache[task_id] = count
        return count

    zero_stage.count_used_parameters_in_backward = cached


def _assert_pretrain_rtc_off(student: HeronE0ChunkStudent) -> None:
    """Disable chunking and verify that no RTC parameters were built."""
    e0core = student.e0core
    e0core.rtc_enabled = False
    e0core.rtc_max_delay = 0
    e0core.rtc_inference_delay = 0
    e0core.rtc_execution_horizon = 0
    e0core.rtc_schedule = "off"
    rtc_params = [name for name, _ in student.named_parameters() if "rtc" in name.lower()]
    if rtc_params:
        raise RuntimeError(f"pretrain built RTC parameters: {rtc_params[:8]}")
    if getattr(e0core.action_expert, "rtc_prefix_encoder", None) is not None:
        raise RuntimeError("pretrain action expert built rtc_prefix_encoder")


def student_build_kwargs(
    *,
    vlm_path: str = "",
    dit_model_type: str = "DiT-B",
) -> dict[str, Any]:
    """Build the HUMANO action and observation layout."""
    if routes_enabled():
        env_mode = os.environ.get("HERON_E0_ADALN_MODE", "").strip().lower()
        adaln_mode = env_mode or ADALN_MODE_NONE
        if adaln_mode in {"offset", ADALN_MODE_OFFSET_ONLY}:
            adaln_mode = ADALN_MODE_OFFSET_ONLY
        elif adaln_mode in {"none", ADALN_MODE_NONE}:
            adaln_mode = ADALN_MODE_NONE
        else:
            raise ValueError(
                f"structured routes allow HERON_E0_ADALN_MODE=offset_only|none (got {adaln_mode!r})"
            )
    else:
        adaln_mode = ADALN_MODE_NONE
    kw: dict[str, Any] = {
        "use_vlm": True,
        "use_lang_latent_cache": False,
        "horizon": HORIZON,
        "history_len": 1,
        "adaln_mode": adaln_mode,
        "num_root_goals": FUTURE_GOAL_SLOTS,
        "root_goal_dim": FUTURE_GOAL_DIM,
        "action_head": "fm",
        "vlm_train_mode": os.environ.get("HERON_E0_VLM_TRAIN_MODE", "freeze"),
        "raw_action_dim": ACTION_DIM,
        "enable_done_head": False,
        "dit_model_type": dit_model_type,
        "proprio_dim": BODY_STATE_DIM,
    }
    if str(vlm_path).strip():
        kw["vlm_model_path"] = str(vlm_path).strip()
    return kw


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="HeronE0 sonic pretrain (QwenGR00T FM, no RTC)")
    p.add_argument("--data-root", type=str, default=str(ROOT_DEFAULT))
    p.add_argument("--mix", type=str, default=os.environ.get("HERON_E0_PRETRAIN_MIX", MIXES[0]))
    p.add_argument(
        "--output-dir",
        type=str,
        default=os.environ.get("HERON_E0_PRETRAIN_OUTPUT", "runs/pretrain_ablation_fm"),
    )
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument(
        "--grad-accum",
        type=int,
        default=1,
        help="Micro-batches per optimizer step. This run keeps it at 1.",
    )
    # Older launchers pass empty cache flags. HUMANO runs the frozen VLM online.
    p.add_argument("--input-cache", default="", help=argparse.SUPPRESS)
    p.add_argument("--processor-cache", default="", help=argparse.SUPPRESS)
    p.add_argument("--u8-root", default="", help=argparse.SUPPRESS)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument(
        "--max-steps", type=int, default=0, help="0 means one epoch over the train windows."
    )
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=10000)
    resume = p.add_mutually_exclusive_group()
    resume.add_argument("--resume-state", default="", help=argparse.SUPPRESS)
    resume.add_argument("--resume-weights", default="", help="Base checkpoint directory")
    p.add_argument("--state-save-every", type=int, default=10000)
    p.add_argument("--state-keep", type=int, default=2)
    p.add_argument(
        "--state-save-after",
        type=int,
        default=10,
        help="Save initial recovery state after this many additional optimizer steps",
    )
    p.add_argument("--val-every", type=int, default=1000)
    p.add_argument("--val-windows", type=int, default=32)
    p.add_argument("--image-size", type=int, nargs=2, default=list(IMAGE_HW), metavar=("H", "W"))
    p.add_argument(
        "--vlm-path",
        type=str,
        default=os.environ.get(
            "HERON_E0_VLM_MODEL_PATH",
            "./data",
        ),
    )
    p.add_argument(
        "--dit-model-type",
        type=str,
        default=os.environ.get("HERON_E0_DIT_MODEL_TYPE", "DiT-B"),
    )
    return p.parse_args()


def _build_param_groups(student: HeronE0ChunkStudent) -> list[dict[str, Any]]:
    act_lr = float(os.environ.get("HERON_E0_ACTION_LR", STARVLA_ACTION_LR) or STARVLA_ACTION_LR)
    vlm_lr = float(os.environ.get("HERON_E0_VLM_FT_LR", STARVLA_VLM_LR) or STARVLA_VLM_LR)
    act_params: list[torch.nn.Parameter] = []
    vlm_params: list[torch.nn.Parameter] = []
    for name, param in student.named_parameters():
        if not param.requires_grad:
            continue
        if "vlm_tower" in name or ".vlm." in name:
            vlm_params.append(param)
        else:
            act_params.append(param)
    groups: list[dict[str, Any]] = [
        {"params": act_params, "lr": act_lr, "name": "action_model"},
    ]
    if vlm_params:
        groups.append({"params": vlm_params, "lr": vlm_lr, "name": "qwen_vl_interface"})
    return groups


def _read_json(path: Path, tries: int = 50) -> dict:
    last: Exception | None = None
    for _ in range(int(tries)):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            last = exc
            time.sleep(0.2)
    raise RuntimeError(f"failed to read {path}: {last}")


def _setup_logging(is_main: bool) -> None:
    logging.basicConfig(
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%m/%d [%H:%M:%S]",
        level=logging.INFO if is_main else logging.WARNING,
        force=True,
    )


def _norm_tensors(index: AblationIndex, device: torch.device) -> dict[str, torch.Tensor]:
    def _t(arr) -> torch.Tensor:
        return torch.as_tensor(arr, device=device, dtype=torch.float32)

    # When BODY_STATE_DIM > QPOS_DIM, reserved slots stay raw-0 with mean=0/std=1.
    q_mean = torch.zeros(BODY_STATE_DIM, device=device, dtype=torch.float32)
    q_std = torch.ones(BODY_STATE_DIM, device=device, dtype=torch.float32)
    src_mean = _t(index.qpos_mean).reshape(-1)
    src_std = _t(index.qpos_std).reshape(-1)
    if int(src_mean.numel()) != int(QPOS_DIM) or int(src_std.numel()) != int(QPOS_DIM):
        raise ValueError(
            f"index qpos stats expected dim {QPOS_DIM}, "
            f"got mean={tuple(src_mean.shape)} std={tuple(src_std.shape)}"
        )
    q_mean[: int(QPOS_DIM)] = src_mean
    q_std[: int(QPOS_DIM)] = src_std
    return {
        "qpos_mean": q_mean.view(1, 1, -1),
        "qpos_std": q_std.view(1, 1, -1),
        "sonic_mean": _t(index.sonic_mean).view(1, 1, -1),
        "sonic_std": _t(index.sonic_std).view(1, 1, -1),
    }


def _pad_body_state(qpos: torch.Tensor, dim: int = BODY_STATE_DIM) -> torch.Tensor:
    """Identity when ``dim==QPOS_DIM``; otherwise zero-pad source qpos to ``dim``."""
    last = int(qpos.shape[-1])
    if last == int(dim):
        return qpos
    if last != int(QPOS_DIM):
        raise ValueError(f"expected qpos width {QPOS_DIM} or body-state width {dim}, got {last}")
    out = qpos.new_zeros(*qpos.shape[:-1], int(dim))
    out[..., : int(QPOS_DIM)] = qpos
    return out


def _normalize(qpos: torch.Tensor, sonic: torch.Tensor, stats: dict[str, torch.Tensor]):
    q = (qpos - stats["qpos_mean"]) / stats["qpos_std"]
    z = (sonic - stats["sonic_mean"]) / stats["sonic_std"]
    return q, z


def _pad_action(z: torch.Tensor, action_dim: int = ACTION_DIM) -> torch.Tensor:
    """Identity when ``action_dim==SONIC_DIM``; otherwise zero-pad sonic to DiT width."""
    last = int(z.shape[-1])
    if last == int(action_dim):
        return z
    if last != int(SONIC_DIM):
        raise ValueError(
            f"expected sonic width {SONIC_DIM} or action width {action_dim}, got {last}"
        )
    out = z.new_zeros(*z.shape[:-1], int(action_dim))
    out[..., : int(SONIC_DIM)] = z
    return out


def _supervised_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """FM / eval loss on sonic dims (full width when ``ACTION_DIM==SONIC_DIM``)."""
    return F.mse_loss(
        pred[..., : int(SONIC_DIM)].float(),
        target[..., : int(SONIC_DIM)].float(),
    )


def _make_loader(
    dataset: AblationWindows,
    batch_size: int,
    num_workers: int,
    *,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        collate_fn=collate_ablation,
        num_workers=int(num_workers),
        pin_memory=True,
        persistent_workers=bool(num_workers > 0),
        prefetch_factor=2 if num_workers > 0 else None,
        drop_last=True,
        # Worker creation must not advance the model noise RNG after restoration.
        generator=torch.Generator().manual_seed(314159),
    )


@torch.no_grad()
def _eval_batch(
    student: HeronE0ChunkStudent,
    fm: ActionFlowMatching,
    batch: dict[str, Any],
    stats: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[float, float, int]:
    """Flow-matching loss plus 4-step Euler sonic MSE on one test batch.

    The image and prompt are fixed for the loss forward and the Euler steps,
    so Qwen3-VL runs once. Each step after that is only the action DiT.
    The MSE is on raw sonic, after undoing the train norm. Returns
    ``(loss_sum, mse_sum, count)`` so ranks can allreduce a mean.
    """
    student.eval()
    qpos = batch["qpos"].to(device=device, dtype=torch.float32)
    sonic = batch["sonic"].to(device=device, dtype=torch.float32)
    root_goals = batch.get("root_goals")
    root_goal_mask = batch.get("root_goal_mask")
    if root_goals is not None:
        root_goals = root_goals.to(device=device, dtype=torch.float32)
    if root_goal_mask is not None:
        root_goal_mask = root_goal_mask.to(device=device, dtype=torch.bool)
    prompts = list(batch["prompts"])
    q_norm, z_norm = _normalize(_pad_body_state(qpos), sonic, stats)
    z_norm = _pad_action(z_norm)
    b, h = int(sonic.shape[0]), int(sonic.shape[1])
    if "vlm_inputs" in batch:
        lang_ctx, lang_mask = student.encode_cached_inputs(batch["vlm_inputs"])
    elif "pixel_values" in batch:
        lang_ctx, lang_mask = student.encode_cached_vision(
            batch["pixel_values"].to(device=device, dtype=torch.float32),
            batch["image_grid_thw"].to(device=device),
            prompts,
        )
    else:
        ego = batch["ego"].to(device=device, dtype=torch.float32)
        lang_ctx, lang_mask = student.encode_ego_vlm_images(ego, prompts)
    lang_ctx = lang_ctx.detach().clone()
    lang_mask = lang_mask.detach().clone()
    noise = torch.randn_like(z_norm)
    t_cont = fm.sample_training_t(b, z_norm.device, z_norm.dtype)
    noisy = fm.corrupt(z_norm, noise, t_cont)
    t_disc = fm.discretize_t(t_cont)
    target_v = fm.training_target(z_norm, noise)
    # Eval keeps routes off (full-like); offset_only therefore feeds zeros.
    offset_kw: dict[str, torch.Tensor] = {}
    if str(student.adaln_mode) == ADALN_MODE_OFFSET_ONLY:
        offset_kw["offset"] = torch.zeros(b, device=device, dtype=torch.long)
    with _cuda_amp_ctx():
        pred_v = student(
            q_norm,
            noisy_z=noisy,
            timestep=t_disc,
            lang_ctx=lang_ctx,
            lang_mask=lang_mask,
            root_goals=root_goals,
            root_goal_mask=root_goal_mask,
            **offset_kw,
        )[0]
    loss = _supervised_mse(pred_v, target_v)

    def predict_velocity(actions: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        with _cuda_amp_ctx():
            out = student(
                q_norm,
                noisy_z=actions,
                timestep=timesteps,
                lang_ctx=lang_ctx,
                lang_mask=lang_mask,
                root_goals=root_goals,
                root_goal_mask=root_goal_mask,
                **offset_kw,
            )
        return out[0].float()

    hat_norm = fm.denoise_euler(
        predict_velocity,
        batch_size=b,
        seq_len=h,
        action_dim=ACTION_DIM,
        device=device,
        dtype=torch.float32,
    )
    hat = denorm_torch(
        hat_norm[..., : int(SONIC_DIM)],
        mean=stats["sonic_mean"],
        std=stats["sonic_std"],
    )
    mse = F.mse_loss(hat, sonic)
    return float(loss.item()) * b, float(mse.item()) * b, b


def _apply_fm_config(student: HeronE0ChunkStudent) -> ActionFlowMatching:
    fm = ActionFlowMatching(
        ActionFMConfig(
            noise_beta_alpha=1.5,
            noise_beta_beta=1.0,
            noise_s=0.999,
            num_timestep_buckets=1000,
            num_inference_timesteps=4,
            repeated_diffusion_steps=8,
        )
    )
    student.e0core.action_fm = fm
    return fm


def _write_metrics(
    path: Path,
    metrics: dict[str, Any],
    extra_metrics: Callable[[], dict[str, float]] | None = None,
) -> None:
    record = {**metrics, **extra_metrics()} if extra_metrics is not None else metrics
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def train(
    args: argparse.Namespace,
    *,
    extra_metrics: Callable[[], dict[str, float]] | None = None,
) -> None:
    _cache_zero_backward_param_count()
    os.environ["HERON_E0_DISTILL_RTC"] = "0"
    os.environ["HERON_E0_VLM_CE_SCALE"] = "0"
    os.environ["HERON_E0_FM_ACTION79"] = "0"
    from experiment import config as cfg_run
    from experiment import diagnostic

    assert args.mix == cfg_run["mix"]
    if os.environ.get("HERON_E0_VLM_TRAIN_MODE") != "freeze":
        raise ValueError("HUMANO reproduction requires a frozen vision-language model")
    os.environ["HERON_E0_DIT_MODEL_TYPE"] = str(args.dit_model_type)
    os.environ.setdefault("HERON_E0_USE_GRADIENT_CHECKPOINTING", "0")
    os.environ.setdefault("HERON_E0_NUM_WARMUP_STEPS", str(STARVLA_WARMUP_STEPS))
    os.environ.setdefault("HERON_E0_MIN_LR", str(STARVLA_MIN_LR))
    os.environ.setdefault("HERON_E0_ACTION_LR", str(STARVLA_ACTION_LR))
    os.environ.setdefault("HERON_E0_VLM_FT_LR", str(STARVLA_VLM_LR))
    if args.resume_state or args.resume_weights != os.environ["HUMANO_SOURCE"]:
        raise ValueError("HUMANO expects the configured base checkpoint and a fresh optimizer")
    if args.input_cache or args.processor_cache or args.u8_root:
        raise ValueError(
            "HUMANO uses online VLM inputs. Set --cache in humano/launch.py for RGB frames."
        )

    from accelerate import Accelerator, DeepSpeedPlugin
    from accelerate.logging import get_logger
    from accelerate.utils import DataLoaderConfiguration, set_seed

    global logger
    logger = get_logger("e0core.pretrain_ablation_fm", log_level="INFO")

    grad_accum = max(1, int(args.grad_accum))
    deepspeed_plugin = DeepSpeedPlugin()
    # Keep the Accelerate and ZeRO accumulation settings in sync.
    deepspeed_plugin.deepspeed_config["gradient_accumulation_steps"] = grad_accum
    deepspeed_plugin.gradient_accumulation_steps = grad_accum
    accelerator = Accelerator(
        gradient_accumulation_steps=grad_accum,
        deepspeed_plugin=deepspeed_plugin,
        dataloader_config=DataLoaderConfiguration(
            dispatch_batches=False,
            split_batches=False,
            even_batches=False,
        ),
    )
    if accelerator.is_main_process:
        accelerator.print(accelerator.state)
    _setup_logging(accelerator.is_main_process)
    set_seed(42 + int(accelerator.process_index))
    sdpa_flash_mode = _configure_action_sdpa_flash()
    if accelerator.is_main_process:
        logger.info("action SDPA backend pin: %s (HERON_E0_ACTION_SDPA_FLASH)", sdpa_flash_mode)

    manifest_sha = hashlib.sha256(
        json.dumps(cfg_run, sort_keys=True).encode()
        + os.environ["AUG"].encode()
        + Path(__import__("vision").__file__).read_bytes()
    ).hexdigest()
    head_init = os.environ["HUMANO_HEAD_INIT"]
    start_step = 0
    out = Path(args.output_dir)
    if (out / "train_metrics.jsonl").exists() or (out / "ckpt_last.pt").exists():
        raise ValueError(f"Existing training output: {out}")
    if accelerator.is_main_process:
        out.mkdir(parents=True, exist_ok=True)
        (out / "checkpoints").mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()

    cache_path = out / "episode_manifest.json"
    if accelerator.is_main_process:
        index = load_index(args.data_root, args.mix, horizon=HORIZON)
        cache_path.write_text(
            json.dumps(index.to_payload()) + "\n",
            encoding="utf-8",
        )
        (out / "norm.json").write_text(
            json.dumps(index.norm_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        logger.info("data %s", json.dumps(index.summary()))
    accelerator.wait_for_everyone()
    index = index_from_payload(_read_json(cache_path))
    from tr_vla_data import BasicIndex

    index = BasicIndex(**vars(index))

    per_device_bs = int(args.batch_size)
    world = int(accelerator.num_processes)
    total_bs = per_device_bs * world * grad_accum
    epoch_steps = one_epoch_steps(index.n_train_windows, total_bs)
    if int(args.max_steps) <= 0:
        max_steps = epoch_steps
    else:
        max_steps = int(args.max_steps)
        if max_steps > epoch_steps and accelerator.is_main_process:
            logger.warning(
                "max_steps=%s exceeds one-epoch length %s (%.2fx); multi-epoch sampling",
                max_steps,
                epoch_steps,
                float(max_steps) / float(max(1, epoch_steps)),
            )
    if max_steps <= 0:
        raise ValueError("The dataset produced no complete training batches")
    usable = max_steps * total_bs
    state_metadata = {
        "world_size": world,
        "per_device_batch_size": per_device_bs,
        "gradient_accumulation_steps": grad_accum,
        "total_batch_size": total_bs,
        "max_train_steps": max_steps,
        "mix": str(args.mix),
        "dit_model_type": str(args.dit_model_type),
        "image_size": list(args.image_size),
        "index_sha256": hashlib.sha256(
            json.dumps(index.to_payload(), sort_keys=True).encode()
        ).hexdigest(),
        "warmup_steps": resolve_warmup_steps(max_steps),
        "min_lr": resolve_min_lr(),
        "action_lr": float(os.environ.get("HERON_E0_ACTION_LR", STARVLA_ACTION_LR)),
        "vlm_lr": float(os.environ.get("HERON_E0_VLM_FT_LR", STARVLA_VLM_LR)),
        "adaln_mode": student_build_kwargs(dit_model_type=str(args.dit_model_type))["adaln_mode"],
        "origin": str(args.resume_weights),
    }
    if FUTURE_GOAL_SLOTS > 0:
        state_metadata.update(
            num_root_goals=FUTURE_GOAL_SLOTS,
            root_goal_dim=FUTURE_GOAL_DIM,
        )
    image_hw = (int(args.image_size[0]), int(args.image_size[1]))
    use_routes = routes_enabled()
    train_ds = AblationWindows(
        index,
        epoch_size=usable,
        seed=42,
        split="train",
        image_hw=image_hw,
        u8_root=None,
        processor_cache_root=None,
        input_cache_root=None,
    )
    if use_routes:
        if not hasattr(train_ds, "structured_routes"):
            raise RuntimeError(
                "HERON_E0_STRUCTURED_ROUTES=1 requires a structured embodiment window dataset"
            )
        train_ds.structured_routes = True
    train_ds.set_epoch(0)
    # Index order is not time order. sample_step hashes (epoch, index, seed).
    loader = _make_loader(
        Subset(train_ds, range(start_step * total_bs, usable)) if start_step else train_ds,
        per_device_bs,
        int(args.num_workers),
        shuffle=False,
    )
    # Validate a small, fixed sample.  The previous implementation ignored
    # --val-windows and enumerated every holdout window (~45k for the 1:1
    # mixture), causing a large stall at each validation boundary.
    requested_val = max(0, int(args.val_windows))
    val_total = 0
    if requested_val > 0 and index.holdout:
        # Every rank must execute the same number of validation forwards before
        # the collective reduction.  Round up only when fewer than `world`
        # windows were requested; otherwise drop the small non-divisible tail.
        val_total = world if requested_val < world else (requested_val // world) * world
    holdout_all = sample_holdout_windows(index, val_total, seed=7)
    val_count = len(holdout_all) // world if world > 0 else 0
    val_start = int(accelerator.process_index) * val_count
    holdout_picks = holdout_all[val_start : val_start + val_count]
    holdout_val_loader: DataLoader | None = None
    if holdout_picks and int(args.val_every) > 0:
        val_ds = AblationWindows(
            index,
            epoch_size=len(holdout_picks),
            seed=7,
            split="holdout",
            image_hw=image_hw,
            holdout_windows=holdout_picks,
            u8_root=None,
            processor_cache_root=None,
            input_cache_root=None,
        )
        val_bs = max(1, min(per_device_bs, len(holdout_picks)))
        holdout_val_loader = _make_loader(val_ds, val_bs, num_workers=0, shuffle=False)

    train_val_loader: DataLoader | None = None
    if val_count > 0 and int(args.val_every) > 0:
        # A fixed train-split validation batch lets latent MSE distinguish
        # optimization progress from holdout generalization. Subset assigns
        # disjoint deterministic samples to ranks without distributed wrapping.
        train_val_full = AblationWindows(
            index,
            epoch_size=len(holdout_all),
            seed=17,
            split="train",
            image_hw=image_hw,
            u8_root=None,
            processor_cache_root=None,
            input_cache_root=None,
        )
        train_val_ds = Subset(
            train_val_full,
            range(val_start, val_start + val_count),
        )
        train_val_loader = _make_loader(
            train_val_ds,
            max(1, min(per_device_bs, val_count)),
            num_workers=0,
            shuffle=False,
        )

    device = accelerator.device
    e0core = build_e0core_student(
        device=str(device),
        **student_build_kwargs(vlm_path=args.vlm_path, dit_model_type=str(args.dit_model_type)),
    )
    student = HeronE0ChunkStudent(
        e0core,
        horizon=HORIZON,
        history_len=1,
        require_lang_ctx=True,
        goal_dropout_prob=0.0,
        fm_action79=False,
    )
    if use_routes:
        mode = str(student.adaln_mode)
        if mode == ADALN_MODE_OFFSET_ONLY:
            if student.e0core.action_expert.offset_lift is None:
                raise RuntimeError("offset_only requires action_expert.offset_lift")
        elif mode == ADALN_MODE_NONE:
            if student.e0core.action_expert.offset_lift is not None:
                raise RuntimeError("adaln_mode=none with routes must not build offset_lift")
        else:
            raise RuntimeError(f"structured routes allow adaln_mode=offset_only|none, got {mode!r}")
    else:
        if str(student.adaln_mode) != ADALN_MODE_NONE:
            raise RuntimeError(
                f"adaln_mode must be none without routes, got {student.adaln_mode!r}"
            )
        if student.e0core.action_expert.offset_lift is not None:
            raise RuntimeError("offset AdaLN was built; non-route pretrain keeps adaln_mode=none")
    _assert_pretrain_rtc_off(student)
    from experiment import RECIPE, decay_start

    state_drop = body_state_dropout_prob()
    assert state_drop == RECIPE["state_dropout"]
    student.e0core.configure_state_dropout(state_drop)
    _act_dtype = os.environ.get("HERON_E0_ACTION_DTYPE", "").strip().lower()
    from e0core.models.groot_fm.cross_attention_dit import require_action_attention_fp32

    _attn_marked, _attn_procs = require_action_attention_fp32(
        student.e0core.action_expert, where="pre-prepare"
    )
    if _attn_marked <= 0 or _attn_procs <= 0:
        raise RuntimeError(
            "FM pretrain requires groot DiT attn FP32 processors, got "
            f"marked={_attn_marked} procs={_attn_procs}"
        )
    logger.info(
        "RTC off rtc_enabled=%s delay=%s horizon=%s state_dropout=%s adaln_mode=%s routes=%s "
        "action_dtype=%s attn_fp32_blocks=%s attn_fp32_procs=%s student_torch_dtype=%s",
        student.e0core.rtc_enabled,
        student.e0core.rtc_inference_delay,
        student.e0core.rtc_execution_horizon,
        state_drop,
        student.adaln_mode,
        use_routes,
        _act_dtype or "default",
        _attn_marked,
        _attn_procs,
        student.e0core.torch_dtype,
    )
    fm = _apply_fm_config(student)
    student.train()

    from init_v2 import SHA, digest, initialize, vk

    audit = initialize(student, args.resume_weights, head_init, accelerator.is_main_process)
    audit["index_sha256"] = state_metadata["index_sha256"]
    audit["feature_manifest_sha256"] = manifest_sha
    audit["source"] = str(Path(args.resume_weights).resolve())
    if accelerator.is_main_process:
        (out / "init_audit.json").write_text(json.dumps(audit, indent=2))
        logger.info("INIT %s", json.dumps(audit))
    accelerator.wait_for_everyone()
    if not diagnostic:
        assert epoch_steps == cfg_run["epoch_steps"] and args.save_every == cfg_run["save_every"]
        assert max_steps == cfg_run["max_train_steps"] and total_bs == cfg_run["total_batch_size"]
        assert len(index.train) == cfg_run["episodes"] and not index.holdout
        assert (
            world == cfg_run["world_size"]
            and per_device_bs == cfg_run["per_device_batch_size"]
            and grad_accum == 1
        )
    groups = _build_param_groups(student)
    head = {id(x) for x in student.e0core.action_expert.parameters() if x.requires_grad}
    vlm = {id(x) for x in student.e0core.vlm_tower.parameters() if x.requires_grad}
    assert not vlm and head and len(groups) == 1
    assert {id(x) for x in groups[0]["params"]} == head
    assert {id(x) for x in student.parameters() if x.requires_grad} == head
    logger.info(
        "Verified optimizer groups %s",
        [(g["name"], g["lr"], sum(x.numel() for x in g["params"])) for g in groups],
    )
    adam_betas = resolve_adamw_betas()
    adam_eps = resolve_adamw_eps()
    grad_clip_norm = float(os.environ.get("HERON_E0_GRAD_CLIP_NORM", "1").strip() or "1")
    if not (grad_clip_norm > 0.0):
        raise ValueError(f"HERON_E0_GRAD_CLIP_NORM must be > 0, got {grad_clip_norm}")
    optimizer = torch.optim.AdamW(
        groups,
        betas=adam_betas,
        weight_decay=1e-5,
        eps=adam_eps,
        fused=True,
    )
    warmup_steps = resolve_warmup_steps(max_steps)
    lr_sched = build_cosine_scheduler(
        optimizer,
        num_training_steps=max_steps,
        num_warmup_steps=warmup_steps,
        min_lr=resolve_min_lr(),
    )
    seek_scheduler(lr_sched, start_step)
    student, optimizer, loader = accelerator.prepare(student, optimizer, loader)
    # Accelerate can replace attention processors during preparation.
    from e0core.models.groot_fm.cross_attention_dit import (
        require_student_action_attention_fp32,
    )

    marked, procs = require_student_action_attention_fp32(student, where="post-prepare")
    if marked <= 0 or procs <= 0:
        raise RuntimeError(
            f"FM pretrain post-prepare attn FP32 missing: marked={marked} procs={procs}"
        )
    if accelerator.is_main_process:
        logger.info(
            "post-prepare attn_fp32 forced marked=%s procs=%s",
            marked,
            procs,
        )
    # The scheduler advances once per global step.
    accelerator.register_for_checkpointing(lr_sched)
    if int(accelerator.gradient_accumulation_steps) != grad_accum:
        raise RuntimeError(
            f"Gradient accumulation is {accelerator.gradient_accumulation_steps}, expected {grad_accum}"
        )
    stats = _norm_tensors(index, accelerator.device)
    grad_spike_guard = GradSpikeGuard.from_env()
    if accelerator.is_main_process:
        snap = {
            "mix": str(args.mix),
            "resume_source": str(args.resume_weights),
            "head_init": head_init,
            "base_sha256": SHA,
            "vlm_initialized_from": str(args.resume_weights),
            "online_vlm_forward": True,
            "feature_cache": None,
            "manifest_sha256": manifest_sha,
            "mix_clean": False,
            "augmentation": os.environ["AUG"],
            "weight_decay": 1e-5,
            "resume_mode": "finetune_init",
            "start_step": start_step,
            "save_every": int(args.save_every),
            "state_save_every": int(args.state_save_every),
            "state_save_after": int(args.state_save_after),
            "state_keep": max(2, int(args.state_keep)),
            "per_device_batch_size": per_device_bs,
            "max_train_steps": max_steps,
            "num_warmup_steps": warmup_steps,
            "min_lr": resolve_min_lr(),
            "action_lr": float(os.environ.get("HERON_E0_ACTION_LR", STARVLA_ACTION_LR)),
            "vlm_lr": float(os.environ.get("HERON_E0_VLM_FT_LR", STARVLA_VLM_LR)),
            "adamw_betas": list(adam_betas),
            "adamw_eps": float(adam_eps),
            "grad_clip": float(grad_clip_norm),
            "dit_model_type": str(args.dit_model_type),
            "raw_action_dim": ACTION_DIM,
            "supervised_action_dim": SONIC_DIM,
            "proprio_dim": BODY_STATE_DIM,
            "qpos_dim": QPOS_DIM,
            "num_root_goals": FUTURE_GOAL_SLOTS,
            "root_goal_dim": FUTURE_GOAL_DIM,
            "horizon": HORIZON,
            "adaln_mode": str(student.adaln_mode),
            "rtc_train": False,
            "vlm_ce_scale": 0.0,
            "vlm_train_mode": os.environ.get("HERON_E0_VLM_TRAIN_MODE", "freeze"),
            "fm_convention": "groot_beta",
            "repeated_diffusion_steps": int(fm.cfg.repeated_diffusion_steps),
            "num_inference_timesteps": int(fm.cfg.num_inference_timesteps),
            "world_size": world,
            "gradient_accumulation_steps": int(accelerator.gradient_accumulation_steps),
            "total_batch_size": total_bs,
            "epoch_steps": epoch_steps,
            "train_windows_used": usable,
            "validation_windows_requested": int(args.val_windows),
            "validation_windows_effective": len(holdout_all),
            "validation_windows_per_rank": val_count,
            "input_cache": None,
            "frame_cache": "unaugmented_lanczos_rgb",
            "image_size": list(image_hw),
            "vlm_path": str(args.vlm_path),
            "structured_routes": route_contract() if use_routes else {"enabled": False},
            "state_dropout": state_drop,
            "input_recipe": RECIPE,
            "decay_start": decay_start(cfg_run["max_train_steps"]),
            "action_dtype": os.environ.get("HERON_E0_ACTION_DTYPE", "").strip() or "default",
            "grad_spike_guard": grad_spike_guard.config(),
            "batch_index_log": {
                "enabled": _env_flag("HERON_E0_BATCH_INDEX_LOG", False),
                "every": _env_int("HERON_E0_BATCH_INDEX_LOG_EVERY", 50),
                "flush_every": _env_int("HERON_E0_BATCH_INDEX_FLUSH_EVERY", 50),
                "dir": str(out / "batch_indices"),
            },
            "skip_update_steps": os.environ.get("HERON_E0_SKIP_UPDATE_STEPS", "").strip(),
            "data": {
                **index.summary(),
                "qpos_dim": QPOS_DIM,
                "sonic_dim": SONIC_DIM,
                "horizon": HORIZON,
            },
        }
        (out / "config.json").write_text(json.dumps(snap, indent=2) + "\n", encoding="utf-8")
        logger.info("train config %s", json.dumps({k: snap[k] for k in snap if k != "data"}))

    metrics_path = out / "train_metrics.jsonl"
    loss_log_path = out / "train_loss.log"
    val_path = out / "pretrain_val.jsonl"
    step = start_step
    data_iter = iter(loader)
    optimizer.zero_grad(set_to_none=True)
    data_time = 0.0
    model_time = 0.0
    loss_sum = 0.0
    n_micro = 0
    grad_norm_sum = 0.0
    grad_norm_count = 0
    grad_norm_last: float | None = None
    grad_spike_skips_window = 0
    skip_update_ranges = _parse_skip_update_ranges()
    skip_update_count = 0
    if skip_update_ranges and grad_accum != 1:
        # Skip path consumes one dataloader batch per optimizer step. With
        # accumulate>1 that would desynchronize microbatches vs step counters.
        raise RuntimeError(
            f"HERON_E0_SKIP_UPDATE_STEPS requires gradient_accumulation_steps=1, got {grad_accum}"
        )
    batch_index_logger = BatchIndexLogger.from_env(
        out, rank=int(accelerator.process_index), world_size=int(accelerator.num_processes)
    )
    route_counts = torch.zeros(len(ROUTE_NAMES), device=device, dtype=torch.float64)
    t_log_prev = time.perf_counter()
    if accelerator.is_main_process:
        logger.info("grad_spike_guard %s", json.dumps(grad_spike_guard.config()))
        logger.info("batch_index_log %s", json.dumps(batch_index_logger.config()))
        logger.info(
            "skip_update_steps %s",
            json.dumps(
                {
                    "ranges": skip_update_ranges,
                    "raw": os.environ.get("HERON_E0_SKIP_UPDATE_STEPS", ""),
                }
            ),
        )

    while step < max_steps:
        t0_data = time.perf_counter()
        try:
            batch = next(data_iter)
        except StopIteration as exc:
            raise RuntimeError(
                f"loader ended at optimizer step {step}, expected {max_steps}"
            ) from exc
        next_step = step + 1
        if _step_in_skip_update_ranges(next_step, skip_update_ranges):
            # Consume the batch and advance the schedule without a weight update.
            data_time += time.perf_counter() - t0_data
            step = next_step
            skip_update_count += 1
            lr_sched.step()
            if accelerator.is_main_process and (
                step % int(args.log_every) == 0 or any(step == lo for lo, _ in skip_update_ranges)
            ):
                logger.info(
                    "skip_update step=%s ranges=%s total_skips=%s",
                    step,
                    skip_update_ranges,
                    skip_update_count,
                )
            if step % int(args.log_every) == 0:
                if accelerator.is_main_process:
                    last_lrs = lr_sched.get_last_lr()
                    now = time.perf_counter()
                    window_sec = max(now - t_log_prev, 1e-9)
                    t_log_prev = now
                    metrics = {
                        "step": step,
                        "action_dit_loss": None,
                        "skip_update": 1,
                        "skip_update/total": int(skip_update_count),
                        "step/s": round(float(args.log_every) / window_sec, 3),
                        "epoch": round(step / float(epoch_steps), 4),
                        "learning_rate/action_model": float(last_lrs[0]),
                        "learning_rate/qwen_vl_interface": float(last_lrs[-1]),
                    }
                    _write_metrics(metrics_path, metrics, extra_metrics)
                    with loss_log_path.open("a", encoding="utf-8") as handle:
                        handle.write(f"Step {step}, Loss: {metrics})\n")
                # Keep the same window resets as the normal log path so the first
                # post-skip train log is not polluted by skip fetch time.
                data_time = 0.0
                model_time = 0.0
                loss_sum = 0.0
                n_micro = 0
                grad_norm_sum = 0.0
                grad_norm_count = 0
                grad_spike_skips_window = 0
                route_counts.zero_()
            # Still allow periodic checkpoints while skipping the bad window.
            if int(args.state_save_every) > 0 and (
                step % int(args.state_save_every) == 0
                or step >= max_steps
                or (
                    int(args.state_save_after) > 0
                    and step == start_step + int(args.state_save_after)
                )
            ):
                state_path = save_training_state(
                    accelerator, out, step, state_metadata, keep=int(args.state_keep)
                )
                if accelerator.is_main_process:
                    logger.info("Complete training state saved at %s", state_path)
            if step > 0 and (
                (int(args.save_every) > 0 and step % int(args.save_every) == 0) or step >= max_steps
            ):
                accelerator.wait_for_everyone()
                # ZeRO2: every rank must participate in gather for get_state_dict.
                state = accelerator.get_state_dict(student)
                if accelerator.is_main_process:
                    if any(str(k).startswith("module.") for k in state):
                        state = {str(k).replace("module.", "", 1): v for k, v in state.items()}
                    ckpt = {
                        "step": step,
                        "student": {
                            k: v for k, v in state.items() if k.startswith("e0core.action_expert.")
                        },
                        "head_init": head_init,
                        "norm_data": index.norm_dict(),
                        "vlm_patch_sha": digest(state[vk]),
                        "base_sha256": SHA,
                        "base_path": str(args.resume_weights),
                        "manifest_sha256": manifest_sha,
                        "raw_action_dim": ACTION_DIM,
                        "supervised_action_dim": SONIC_DIM,
                        "proprio_dim": BODY_STATE_DIM,
                        "qpos_dim": QPOS_DIM,
                        "horizon": HORIZON,
                        "adaln_mode": str(accelerator.unwrap_model(student).adaln_mode),
                        "rtc_train": False,
                        "fm_convention": "groot_beta",
                        "action_head": "fm",
                        "dit_model_type": str(args.dit_model_type),
                        "mix": str(args.mix),
                        "vlm_path": str(args.vlm_path),
                        "image_size": list(image_hw),
                        "norm": str(out / "norm.json"),
                        "world_size": world,
                        "per_device_batch_size": per_device_bs,
                    }
                    path = out / "checkpoints" / f"steps_{step}_pytorch_model.pt"
                    atomic_weights(ckpt, path, out / "ckpt_last.pt")
                    logger.info("checkpoint saved at %s", path)
                accelerator.wait_for_everyone()
            continue
        t0_model = time.perf_counter()
        qpos = batch["qpos"].to(device=device, dtype=torch.float32)
        sonic = batch["sonic"].to(device=device, dtype=torch.float32)
        root_goals = batch.get("root_goals")
        root_goal_mask = batch.get("root_goal_mask")
        if root_goals is not None:
            root_goals = root_goals.to(device=device, dtype=torch.float32)
        if root_goal_mask is not None:
            root_goal_mask = root_goal_mask.to(device=device, dtype=torch.bool)
        prompts = list(batch["prompts"])
        q_norm, clean = _normalize(_pad_body_state(qpos), sonic, stats)
        clean = _pad_action(clean)

        raw = accelerator.unwrap_model(student)
        live_fm = raw.e0core.action_fm
        if live_fm is None:
            raise RuntimeError("action_fm missing")
        r_rep = max(1, int(getattr(live_fm.cfg, "repeated_diffusion_steps", 1) or 1))
        clean_r = clean.repeat(r_rep, 1, 1)
        obs_r = q_norm.repeat(r_rep, 1, 1)
        noise = torch.randn_like(clean_r)
        t_cont = live_fm.sample_training_t(int(clean_r.shape[0]), clean_r.device, clean_r.dtype)
        noisy = live_fm.corrupt(clean_r, noise, t_cont)
        t_disc = live_fm.discretize_t(t_cont)
        target_v = live_fm.training_target(clean_r, noise)
        if root_goals is not None:
            root_goals = root_goals.repeat(r_rep, 1, 1)
        if root_goal_mask is not None:
            root_goal_mask = root_goal_mask.repeat(r_rep, 1)
        vision: dict[str, Any] = {"ego_prompts": prompts}
        if "lang_ctx" in batch:
            raise ValueError("HUMANO expects live VLM inputs")
        previous_calls = getattr(raw, "_live_v2_calls", 0)
        with torch.no_grad(), _cuda_amp_ctx():
            vision["lang_ctx"], vision["lang_mask"] = raw.encode_cached_inputs(batch["vlm_inputs"])
        assert vision["lang_ctx"].shape[0] == qpos.shape[0] and not vision["lang_ctx"].requires_grad
        if use_routes:
            if "route_id" not in batch:
                raise RuntimeError("Structured routes are on, but the batch has no route_id")
            vision.update(route_forward_kwargs(batch, device))
            route_counts += torch.bincount(vision["route_ids"], minlength=len(ROUTE_NAMES)).to(
                dtype=route_counts.dtype
            )
        elif "route_id" in batch:
            raise RuntimeError("route_id arrived while structured routes are off")

        offset = None
        if str(raw.adaln_mode) == ADALN_MODE_OFFSET_ONLY:
            if "t0" not in batch:
                raise RuntimeError("batch t0 is required for adaln_mode=offset_only")
            steps = batch["t0"].to(device=device, dtype=torch.long)
            if use_routes:
                offset = apply_route_offset(steps, vision["route_ids"])
            else:
                offset = torch.minimum(
                    steps.clamp(min=0),
                    torch.as_tensor(OFFSET_MAX, device=device, dtype=torch.long),
                )
            # Offset binds to action-B (after noise repeat); route_ids stay image-B.
            if r_rep > 1:
                offset = offset.repeat(r_rep)

        per_mse: list[float] | None = None
        skipped = False
        with accelerator.accumulate(student):
            with _cuda_amp_ctx():
                pred_v = student(
                    obs_r,
                    noisy_z=noisy,
                    timestep=t_disc,
                    root_goals=root_goals,
                    root_goal_mask=root_goal_mask,
                    offset=offset,
                    **vision,
                )[0]
                assert raw._live_v2_calls == previous_calls + 1
                if (step + 1) == 1 or (step + 1) % args.save_every == 0:
                    data = dict(
                        step=step + 1,
                        live_vlm_calls=raw._live_v2_calls,
                        feature_manifest=manifest_sha,
                        features=digest(vision["lang_ctx"]),
                        vlm_patch_sha=digest(raw.state_dict()[vk]),
                    )
                    assert data["vlm_patch_sha"] == audit["vlm_patch_sha"]
                    with (out / f"features_rank{accelerator.process_index}.jsonl").open("a") as lf:
                        lf.write(json.dumps(data) + "\n")
                loss = _supervised_mse(pred_v, target_v)
                per_mse = _batch_per_sample_mse(
                    pred_v, target_v, batch_size=int(qpos.shape[0]), r_rep=int(r_rep)
                )
            if not torch.isfinite(loss):
                batch_index_logger.log(
                    step + 1,
                    batch,
                    loss=float(loss.detach().item()) if torch.is_tensor(loss) else None,
                    per_mse=per_mse,
                    alert="non_finite_loss",
                    force=True,
                )
                batch_index_logger.close()
                raise RuntimeError(f"non-finite loss at step {step}")
            # DeepSpeed normally steps inside Accelerator.backward(). Split the
            # calls so both backends can check the norm before updating weights.
            engine = (
                accelerator.deepspeed_engine_wrapped.engine
                if _deepspeed_active(accelerator)
                else None
            )
            if engine is not None:
                engine.set_gradient_accumulation_boundary(
                    is_boundary=bool(accelerator.sync_gradients)
                )
                engine.backward(loss)
            else:
                accelerator.backward(loss)

            if accelerator.sync_gradients:
                norm = _pre_step_grad_norm(accelerator, student)
                skipped = norm is not None and grad_spike_guard.should_skip(norm)
                # Keep NaN/Inf out of the rolling mean and JSON logs.
                grad_norm_last = norm if norm is not None and math.isfinite(norm) else None
                if skipped:
                    grad_spike_skips_window += 1
                    if accelerator.is_main_process:
                        logger.warning(
                            "grad_spike_skip step=%s gn=%.6g ema=%s prev=%s reason=%s",
                            step + 1,
                            norm,
                            grad_spike_guard.ema,
                            grad_spike_guard.prev,
                            grad_spike_guard.last_reason,
                        )
                    batch_index_logger.log(
                        step + 1,
                        batch,
                        loss=float(loss.detach().item()),
                        grad_norm=grad_norm_last,
                        per_mse=per_mse,
                        skipped=True,
                        alert=f"grad_spike_skip:{grad_spike_guard.last_reason}",
                        force=True,
                    )
                    if engine is not None:
                        engine.zero_grad()
                elif engine is not None:
                    engine.step()
                else:
                    accelerator.clip_grad_norm_(student.parameters(), grad_clip_norm)
                    optimizer.step()
                if norm is not None:
                    grad_spike_guard.observe(norm, skipped=skipped)
                if grad_norm_last is not None:
                    grad_norm_sum += grad_norm_last
                    grad_norm_count += 1
                lr_sched.step()
            elif engine is None:
                optimizer.step()
            if engine is None:
                optimizer.zero_grad(set_to_none=True)

        data_time += t0_model - t0_data
        model_time += time.perf_counter() - t0_model
        loss_sum += float(loss.detach().item())
        n_micro += 1
        if not accelerator.sync_gradients:
            continue
        step += 1
        if not skipped:
            batch_index_logger.log(
                step,
                batch,
                loss=float(loss.detach().item()),
                grad_norm=None if grad_norm_last is None else float(grad_norm_last),
                per_mse=per_mse,
            )
        if step % int(args.log_every) == 0:
            # Rank-0 local stats by default (no AllReduce every log_every).
            log_reduce = _env_flag("HERON_E0_PRETRAIN_LOG_REDUCE")
            if log_reduce:
                log_loss = accelerator.reduce(
                    torch.tensor([loss_sum, n_micro], device=device, dtype=torch.float64),
                    reduction="sum",
                )
                reduced_routes = (
                    accelerator.reduce(route_counts, reduction="sum") if use_routes else None
                )
            else:
                log_loss = torch.tensor(
                    [loss_sum, max(n_micro, 1)], device=device, dtype=torch.float64
                )
                reduced_routes = route_counts.detach().clone() if use_routes else None
            if accelerator.is_main_process:
                last_lrs = lr_sched.get_last_lr()
                now = time.perf_counter()
                window_sec = max(now - t_log_prev, 1e-9)
                t_log_prev = now
                steps_per_sec = float(args.log_every) / window_sec
                eta_sec = (max_steps - step) / steps_per_sec
                metrics: dict[str, Any] = {
                    "action_dit_loss": float(log_loss[0] / log_loss[1]),
                    "timing/data": data_time / float(n_micro),
                    "timing/model": model_time / float(n_micro),
                    "step/s": round(steps_per_sec, 3),
                    "eta": _format_eta(eta_sec),
                    "epoch": round(step / float(epoch_steps), 4),
                    # DeepSpeed ZeRO clip threshold (config); logged for dashboards.
                    "grad_clip": float(grad_clip_norm),
                }
                if grad_norm_last is not None:
                    metrics["grad_norm"] = float(grad_norm_last)
                if grad_norm_count > 0:
                    metrics["grad_norm/mean"] = float(grad_norm_sum) / float(grad_norm_count)
                if grad_spike_guard.enabled:
                    metrics["grad_spike/skips"] = int(grad_spike_skips_window)
                    metrics["grad_spike/skips_total"] = int(grad_spike_guard.skips)
                    if grad_spike_guard.ema is not None:
                        metrics["grad_spike/ema"] = float(grad_spike_guard.ema)
                if reduced_routes is not None:
                    route_denom = max(float(reduced_routes.sum().item()), 1.0)
                    for name, count in zip(ROUTE_NAMES, reduced_routes.tolist()):
                        metrics[f"route/{name}"] = float(count) / route_denom
                for i, group in enumerate(optimizer.param_groups):
                    name = group.get("name", str(i))
                    metrics[f"learning_rate/{name}"] = (
                        last_lrs[i] if i < len(last_lrs) else last_lrs[-1]
                    )
                line = f"Step {step}, Loss: {metrics})"
                logger.info(line)
                with loss_log_path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
                _write_metrics(metrics_path, {"step": step, **metrics}, extra_metrics)
            data_time = 0.0
            model_time = 0.0
            loss_sum = 0.0
            n_micro = 0
            grad_norm_sum = 0.0
            grad_norm_count = 0
            grad_spike_skips_window = 0
            route_counts.zero_()
            # A barrier here can interfere with ZeRO collectives.

        if (
            (holdout_val_loader is not None or train_val_loader is not None)
            and int(args.val_every) > 0
            and step % int(args.val_every) == 0
        ):
            raw_eval = accelerator.unwrap_model(student)
            if raw_eval.e0core.action_fm is None:
                raise RuntimeError("action_fm missing")

            def _eval_loader(
                eval_loader: DataLoader | None,
                seed: int,
            ) -> tuple[float, float, int]:
                sum_loss = 0.0
                sum_mse = 0.0
                n_val = 0
                rng_devices: list[int] = []
                if accelerator.device.type == "cuda" and accelerator.device.index is not None:
                    rng_devices = [int(accelerator.device.index)]
                # Reuse exactly the same FM noise at every validation step so
                # movement in these curves reflects model changes, not RNG.
                with torch.random.fork_rng(devices=rng_devices):
                    eval_seed = seed + int(accelerator.process_index)
                    torch.random.default_generator.manual_seed(eval_seed)
                    for device_index in rng_devices:
                        torch.cuda.default_generators[device_index].manual_seed(eval_seed)
                    for val_batch in eval_loader or ():
                        part_loss, part_mse, part_n = _eval_batch(
                            raw_eval,
                            raw_eval.e0core.action_fm,
                            val_batch,
                            stats,
                            accelerator.device,
                        )
                        sum_loss += part_loss
                        sum_mse += part_mse
                        n_val += part_n
                return sum_loss, sum_mse, n_val

            train_loss, train_mse, n_train_val = _eval_loader(train_val_loader, 17000)
            holdout_loss, holdout_mse, n_holdout_val = _eval_loader(holdout_val_loader, 7000)
            reduced = torch.tensor(
                [
                    train_loss,
                    train_mse,
                    float(n_train_val),
                    holdout_loss,
                    holdout_mse,
                    float(n_holdout_val),
                ],
                device=accelerator.device,
                dtype=torch.float32,
            )
            reduced = accelerator.reduce(reduced, reduction="sum")
            student.train()
            if accelerator.is_main_process:
                train_denom = max(float(reduced[2].item()), 1.0)
                holdout_denom = max(float(reduced[5].item()), 1.0)
                holdout_fm = float(reduced[3].item()) / holdout_denom
                holdout_latent = float(reduced[4].item()) / holdout_denom
                row = {
                    "step": step,
                    "train_fm_velocity_loss": float(reduced[0].item()) / train_denom,
                    "train_latent_mse": float(reduced[1].item()) / train_denom,
                    "holdout_fm_velocity_loss": holdout_fm,
                    "holdout_latent_mse": holdout_latent,
                    "n_train": int(reduced[2].item()),
                    "n_holdout": int(reduced[5].item()),
                    # Compatibility aliases for existing plotting scripts.
                    "action_dit_loss": holdout_fm,
                    "sonic_mse": holdout_latent,
                    "n": int(reduced[5].item()),
                }
                line = f"Step {step}, Validation Loss: {row})"
                logger.info(line)
                with loss_log_path.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
                with val_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row) + "\n")

        if int(args.state_save_every) > 0 and (
            step % int(args.state_save_every) == 0
            or step >= max_steps
            or (int(args.state_save_after) > 0 and step == start_step + int(args.state_save_after))
        ):
            state_path = save_training_state(
                accelerator, out, step, state_metadata, keep=int(args.state_keep)
            )
            logger.info("Complete training state saved at %s", state_path)

        if step > 0 and (
            (int(args.save_every) > 0 and step % int(args.save_every) == 0) or step >= max_steps
        ):
            # All ranks must participate in DeepSpeed gather before rank0 writes.
            accelerator.wait_for_everyone()
            state = accelerator.get_state_dict(student)
            if any(str(k).startswith("module.") for k in state):
                state = {str(k).replace("module.", "", 1): v for k, v in state.items()}
            if accelerator.is_main_process:
                # Prefer unwrapped module state when get_state_dict looks empty/stale.
                if not state:
                    state = {
                        k: v.detach().cpu()
                        for k, v in accelerator.unwrap_model(student).state_dict().items()
                    }
                ckpt = {
                    "step": step,
                    "student": {
                        k: v for k, v in state.items() if k.startswith("e0core.action_expert.")
                    },
                    "head_init": head_init,
                    "norm_data": index.norm_dict(),
                    "vlm_patch_sha": digest(state[vk]),
                    "base_sha256": SHA,
                    "base_path": str(args.resume_weights),
                    "manifest_sha256": manifest_sha,
                    "raw_action_dim": ACTION_DIM,
                    "supervised_action_dim": SONIC_DIM,
                    "proprio_dim": BODY_STATE_DIM,
                    "qpos_dim": QPOS_DIM,
                    "horizon": HORIZON,
                    "adaln_mode": str(accelerator.unwrap_model(student).adaln_mode),
                    "rtc_train": False,
                    "fm_convention": "groot_beta",
                    "action_head": "fm",
                    "dit_model_type": str(args.dit_model_type),
                    "mix": str(args.mix),
                    "vlm_path": str(args.vlm_path),
                    "image_size": list(image_hw),
                    "norm": str(out / "norm.json"),
                    "world_size": world,
                    "per_device_batch_size": per_device_bs,
                }
                path = out / "checkpoints" / f"steps_{step}_pytorch_model.pt"
                atomic_weights(ckpt, path, out / "ckpt_last.pt")
                logger.info("checkpoint saved at %s", path)
            accelerator.wait_for_everyone()

            if accelerator.is_main_process and not diagnostic and cfg_run["masked"]:
                from milestones import mark

                mark(out, step, max_steps)

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        final_dir = out / "final_model"
        final_dir.mkdir(parents=True, exist_ok=True)
        os.link(
            out / "checkpoints" / f"steps_{max_steps}_pytorch_model.pt",
            final_dir / "pytorch_model.pt",
        )
        logger.info("training complete. final model at %s", final_dir)
    accelerator.wait_for_everyone()
    accelerator.end_training()


def main() -> None:
    train(_parse_args())


if __name__ == "__main__":
    main()
