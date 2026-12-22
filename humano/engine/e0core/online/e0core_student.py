"""Action student for live or cached vision-language features."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from e0core.data.cached_qwen_adapter import encode_cached_inputs, sanitize_context
from e0core.models.adaln_exec import resolve_adaln_config
from e0core.models.e0core import HeronE0
from e0core.models.vlm.tower import OFFICIAL_QWEN3VL_INSTRUCT
from e0core.online.exec_time import (
    ADALN_MODE_NONE,
    ADALN_MODE_OFFSET_ONLY,
    ADALN_MODE_OFFSET_VLM_AGE,
)
from e0core.online.fm_action79 import (
    FM_ACTION79_DIM,
    FM_ACTION_ZH_DIM,
    fm_action79_enabled,
)
from e0core.online.root_goals import (
    ENABLE_ROOT_GOAL_COND,
    GOAL_DROPOUT_PROB,
    NUM_ROOT_GOALS,
    apply_goal_dropout,
)
from e0core.schema.unified_action_schema import (
    D_UNIFIED,
    NUM_G1_BODY_QPOS,
    SEMANTIC_DIM,
    SLICES,
    SONIC_MOTION_TOKEN_DIM,
)

DEFAULT_HISTORY_LEN = 10
PROPRIO41_DIM = 41
_DEFAULT_VLM_PATH = Path("./data")

# DiT-L width (1536); depth 16 = starVLA RoboCasa QwenGR00T diffusion layers.
# text_dim is overwritten from VLM tower hidden_size after load (4B≈2560).
_HERON_E0_ACT_DIT = {
    "input_embedding_dim": 1536,
    "hidden_size": 1024,
    "ffn_dim": 4096,
    "num_heads": 32,
    "attn_head_dim": 48,
    "num_layers": 16,
    "text_dim": 2048,
    "freq_dim": 256,
    "eps": 1.0e-06,
    "use_gradient_checkpointing": False,
    "action_cross_attn_mode": "interleave_vlm",
    "add_pos_embed": True,
    "use_rope": True,
    "max_seq_len": 32,
    "proprio_dim": PROPRIO41_DIM,  # body29 + revo2_12
    "use_learnable_action_query": True,
    "num_action_queries": 1,
}

# Backward-compat alias (tests / old imports).
_DISTILL_ACT_DIT = _HERON_E0_ACT_DIT

_DEFAULT_PROMPT = "控制 G1 人形机器人跟随人类动作。"
_PREFIX_WINDOW = DEFAULT_HISTORY_LEN  # 10 = full Isaac HIST / Sonic decoder proprio


def resolve_student_cross_attn_mode(*, use_vlm: bool = False) -> str:
    """Default ``interleave_vlm``. Override ``HERON_E0_ACTION_CROSS_ATTN_MODE``.

    ``use_vlm`` kept for call-site compat; does not change the default.
    """
    import os

    from e0core.models.action_cross_attn import resolve_action_cross_attn_mode

    _ = use_vlm
    raw = os.environ.get("HERON_E0_ACTION_CROSS_ATTN_MODE", "").strip()
    if raw:
        return resolve_action_cross_attn_mode(raw)
    return "interleave_vlm"


def _resolve_vlm_path(vlm_model_path: str | None) -> str:
    import os

    if vlm_model_path:
        return str(vlm_model_path)
    env = os.environ.get("HERON_E0_VLM_MODEL_PATH", "").strip()
    if env:
        return env
    snapshot = next(_DEFAULT_VLM_PATH.glob("snapshots/*/config.json"), None)
    if snapshot is not None:
        return str(snapshot.parent)
    if (_DEFAULT_VLM_PATH / "config.json").is_file():
        return str(_DEFAULT_VLM_PATH)
    return OFFICIAL_QWEN3VL_INSTRUCT


def student_act_state_dict(student: nn.Module) -> dict[str, torch.Tensor]:
    """Checkpoint without frozen VLM weights (ACT only).

    HeronE0 aliases the same tower as ``vlm_tower`` and ``video_tower`` — drop both.
    LoRA adapters are saved separately via ``student_vlm_lora_payload``.
    """
    skip = ("e0core.vlm_tower.", "e0core.video_tower.")
    return {
        k: v.detach().cpu()
        for k, v in student.state_dict().items()
        if not k.startswith(skip)
    }


def student_vlm_lora_payload(student: nn.Module) -> dict[str, Any]:
    """PEFT adapter tensors + config for ChunkStudent ckpt (no full tower)."""
    raw = student.module if hasattr(student, "module") else student
    tower = getattr(getattr(raw, "e0core", None), "vlm_tower", None)
    if tower is None or not bool(getattr(tower, "lora_enabled", False)):
        return {}
    return {
        "vlm_lora": tower.vlm_lora_state_dict(),
        "vlm_lora_config": dict(getattr(tower, "lora_config", None) or {}),
    }


def _load_student_vlm_lora_if_any(student: nn.Module, payload: dict) -> None:
    """Restore PEFT adapters when ckpt carries ``vlm_lora``."""
    lora_sd = payload.get("vlm_lora")
    if not isinstance(lora_sd, dict) or not lora_sd:
        return
    raw = student.module if hasattr(student, "module") else student
    tower = getattr(getattr(raw, "e0core", None), "vlm_tower", None)
    if tower is None or not hasattr(tower, "apply_vlm_lora"):
        raise RuntimeError("ckpt has vlm_lora but student has no Qwen3VLTower")
    cfg = payload.get("vlm_lora_config") or {}
    if not bool(getattr(tower, "lora_enabled", False)):
        tower.apply_vlm_lora(
            r=int(cfg.get("r", 8)),
            alpha=int(cfg.get("lora_alpha", 16)),
            dropout=float(cfg.get("lora_dropout", 0.05)),
        )
    tower.load_vlm_lora_state_dict(lora_sd)


def student_optim_ckpt_path(weights_path: str | Path) -> Path:
    """Sidecar for AdamW: ``e0core_student_last.pt`` → ``e0core_student_last_optim.pt``."""
    p = Path(weights_path)
    return p.with_name(f"{p.stem}_optim{p.suffix}")


def save_student_weights_and_optim(
    weights_path: str | Path,
    payload: dict,
    *,
    optimizer_state: dict | None = None,
) -> tuple[Path, Path | None]:
    """Write infer weights and optional optimizer sidecar (no combined blob).

    ``e0core_student_last.pt`` — student + meta (remote infer / download).
    ``e0core_student_last_optim.pt`` — optimizer only (resume train).
    """
    import torch

    weights_path = Path(weights_path)
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    weights = {k: v for k, v in payload.items() if k != "optimizer"}
    opt_sd = optimizer_state
    if opt_sd is None and isinstance(payload.get("optimizer"), dict):
        opt_sd = payload["optimizer"]
    torch.save(weights, weights_path)
    optim_path: Path | None = None
    if opt_sd is not None:
        optim_path = student_optim_ckpt_path(weights_path)
        torch.save(
            {
                "optimizer": opt_sd,
                "steps_done": int(payload.get("steps_done", 0) or 0),
                "lr": float(payload.get("lr", 0.0) or 0.0),
            },
            optim_path,
        )
    return weights_path, optim_path


def load_optimizer_state_from_ckpt(
    weights_path: str | Path,
    payload: dict,
    *,
    map_location: str | torch.device = "cpu",
) -> dict | None:
    """Resume AdamW from combined legacy ckpt or ``*_optim.pt`` sidecar."""
    import torch

    if isinstance(payload.get("optimizer"), dict):
        return payload["optimizer"]
    optim_path = student_optim_ckpt_path(weights_path)
    if not optim_path.is_file():
        return None
    blob = torch.load(optim_path, map_location=map_location, weights_only=True)
    if isinstance(blob, dict) and isinstance(blob.get("optimizer"), dict):
        return blob["optimizer"]
    if isinstance(blob, dict) and "state" in blob and "param_groups" in blob:
        return blob
    return None


def _find_action_query_tensor(state_dict: dict) -> tuple[str, torch.Tensor]:
    """Return (key, tensor) for learnable action_query in a student/ACT state dict."""
    candidates = [
        k
        for k in state_dict
        if k.endswith("action_expert.action_query") or k.endswith(".action_query")
    ]
    ranked = sorted(
        candidates,
        key=lambda k: (0 if "action_expert.action_query" in k else 1, len(k)),
    )
    if not ranked:
        raise RuntimeError(
            "ckpt missing action_query Parameter "
            "(expected sa_prefix student with use_learnable_action_query=True)"
        )
    key = ranked[0]
    t = state_dict[key]
    if not hasattr(t, "shape") or len(t.shape) != 2:
        raise RuntimeError(f"ckpt action_query malformed: key={key!r} shape={getattr(t, 'shape', None)}")
    return key, t


def _remap_position_embedding_for_goals(
    sd: dict,
    *,
    prefix_len: int,
    horizon: int,
    goal_len: int,
    live_rows: int | None = None,
) -> dict:
    """Old layout ``[proprio|query]`` → new ``[proprio|goal|query]`` PE rows."""
    out = dict(sd)
    pe_keys = [
        k
        for k in out
        if k.endswith("action_expert.position_embedding.weight")
        or k.endswith(".position_embedding.weight")
    ]
    old_len = int(prefix_len) + int(horizon)
    content_len = old_len + int(goal_len)
    target_len = max(int(live_rows or content_len), content_len)
    for key in pe_keys:
        w = out[key]
        if not hasattr(w, "shape") or len(w.shape) != 2:
            continue
        if int(w.shape[0]) == target_len and int(w.shape[0]) != old_len:
            continue
        if int(w.shape[0]) != old_len:
            continue
        # new[0:P]←old[0:P]; new[P:P+Kg]←init; new[P+Kg:P+Kg+H]←old[P:]; pad to max_seq_len
        new_w = torch.zeros(target_len, int(w.shape[1]), dtype=w.dtype)
        nn.init.normal_(new_w, mean=0.0, std=0.02)
        p = int(prefix_len)
        kg = int(goal_len)
        new_w[:p].copy_(w[:p])
        new_w[p + kg : p + kg + int(horizon)].copy_(w[p : p + int(horizon)])
        out[key] = new_w
    return out


def split_action_expert_heads(sd: dict) -> dict[int, dict[str, torch.Tensor]] | None:
    """Map ``action_experts.{i}.*`` onto the live singular ``action_expert``."""
    heads: dict[int, dict[str, torch.Tensor]] = {}
    for key, value in sd.items():
        parts = str(key).split(".")
        if (
            len(parts) >= 4
            and parts[0] == "e0core"
            and parts[1] == "action_experts"
            and parts[2].isdigit()
        ):
            new_key = "e0core.action_expert." + ".".join(parts[3:])
            heads.setdefault(int(parts[2]), {})[new_key] = value
    if len(heads) < 2:
        return None
    return heads


def activate_skill_action_head(student: nn.Module, index: int) -> int:
    """Copy one per-skill action expert into the live ``action_expert``."""
    raw = student.module if hasattr(student, "module") else student
    heads = getattr(raw, "_e0core_skill_head_sds", None)
    if not isinstance(heads, dict) or not heads:
        return -1
    idx = int(index)
    if idx not in heads:
        raise KeyError(f"skill action head {idx} not in {sorted(heads)}")
    if int(getattr(raw, "_e0core_active_skill_head", -1)) == idx:
        return idx
    incompatible = raw.load_state_dict(heads[idx], strict=False)
    missing = [
        k
        for k in incompatible.missing_keys
        if k.startswith("e0core.action_expert.") and "vlm_tower" not in k
    ]
    if any(k.endswith("output_proj.weight") for k in missing):
        raise RuntimeError(
            f"skill head {idx} did not load output_proj; missing={missing[:6]}"
        )
    raw._e0core_active_skill_head = idx  # type: ignore[attr-defined]
    return idx


def load_student_act_state_dict(
    student: nn.Module,
    payload: dict,
    *,
    expected_horizon: int | None = None,
) -> None:
    """Check the action layout before loading an ACT checkpoint."""
    sd = payload["student"] if "student" in payload else payload
    raw = student.module if hasattr(student, "module") else student
    heads = split_action_expert_heads(sd) if isinstance(sd, dict) else None
    if heads is not None:
        active = 0
        if isinstance(payload, dict) and payload.get("train_skill_index") is not None:
            active = int(payload["train_skill_index"])
        if active not in heads:
            active = min(heads)
        sd = heads[active]
        raw._e0core_skill_head_sds = heads  # type: ignore[attr-defined]
        raw._e0core_active_skill_head = active  # type: ignore[attr-defined]
    h = int(expected_horizon if expected_horizon is not None else raw.horizon)
    hist_len = int(raw.history_len)

    def _ckpt_history_len() -> int | None:
        for key in ("history_len", "prefix_len", "proprio_window"):
            if key in payload and payload[key] is not None:
                return int(payload[key])
        return None

    def _norm_adaln_mode(m: str) -> str:
        s = str(m or "").strip().lower()
        # shell / meta alias; ActionACTDiT ctor also maps this → offset_only
        return ADALN_MODE_OFFSET_ONLY if s == "offset" else s

    live_mode = _norm_adaln_mode(
        getattr(raw.e0core.action_expert, "adaln_mode", ADALN_MODE_NONE)
    )
    if "adaln_mode" in payload and payload["adaln_mode"] is not None:
        ckpt_mode = _norm_adaln_mode(str(payload["adaln_mode"]))
        if ckpt_mode != live_mode:
            raise RuntimeError(
                f"ckpt adaln_mode={ckpt_mode!r} != runtime {live_mode!r} "
                "(supported: none|offset_vlm_age|offset_only; modes must match)"
            )
    elif live_mode in (ADALN_MODE_OFFSET_VLM_AGE, ADALN_MODE_OFFSET_ONLY):
        raise RuntimeError(
            f"ckpt missing adaln_mode but runtime is {live_mode!r} "
            "(refuse silent load of legacy τ Embedding ckpt)"
        )

    # Naive nn.Embedding offset LUT is cancelled; Fourier progress_only only.
    has_emb = any(
        str(k).endswith("offset_embed.weight")
        for k in (sd.keys() if hasattr(sd, "keys") else [])
    )
    has_lift = any(
        str(k).endswith("offset_lift.weight")
        for k in (sd.keys() if hasattr(sd, "keys") else [])
    )
    if has_emb and not has_lift:
        raise RuntimeError(
            "ckpt uses naive offset_embed Embedding LUT; runtime expects "
            "fourier_progress + offset_lift — retrain (Embedding is a bug)"
        )

    if "student" in payload:
        if payload.get("horizon") is None:
            raise RuntimeError(
                "ckpt missing 'horizon' (sa_prefix student requires explicit "
                "horizon in checkpoint meta)"
            )
        ckpt_h = int(payload["horizon"])
        if ckpt_h != h:
            raise RuntimeError(
                f"ckpt horizon={ckpt_h} != runtime/student horizon={h} "
                f"(pass matching --horizon / action_horizon)"
            )
    elif "horizon" in payload and payload["horizon"] is not None:
        ckpt_h = int(payload["horizon"])
        if ckpt_h != h:
            raise RuntimeError(
                f"ckpt horizon={ckpt_h} != runtime/student horizon={h}"
            )

    ckpt_hist = _ckpt_history_len()
    if ckpt_hist is not None and ckpt_hist != hist_len:
        raise RuntimeError(
            f"ckpt history_len={ckpt_hist} != runtime/student history_len={hist_len} "
            f"(sa_prefix_k{hist_len}; retrain — k8+zero ckpts are incompatible)"
        )

    # Legacy k8 without history_len meta: PE width differs — refuse silent load.
    pe_key = next(
        (k for k in sd if k.endswith("action_expert.position_embedding.weight")),
        None,
    )
    pe_live = getattr(raw.e0core.action_expert, "position_embedding", None)
    if pe_key is not None and pe_live is not None and ckpt_hist is None:
        ckpt_rows = int(sd[pe_key].shape[0])
        live_rows = int(pe_live.weight.shape[0])
        if ckpt_rows != live_rows:
            raise RuntimeError(
                f"ckpt PE rows={ckpt_rows} != live={live_rows} and no history_len meta; "
                f"likely sa_prefix_k8 vs k{hist_len} — retrain"
            )

    # Flow-matching ckpt has no action_query. Skip the ACT query / PE remap.
    if str(getattr(raw.e0core, "action_head", "act")) == "fm":
        incompatible = raw.load_state_dict(sd, strict=False)
        bad = [
            k
            for k in incompatible.missing_keys
            if "flow_action_encoder" in k or k.endswith("goal_encoder.weight")
        ]
        if bad:
            raise RuntimeError(
                f"FM ckpt missing keys {bad[:8]} "
                f"(unexpected={incompatible.unexpected_keys[:4]})"
            )
        _load_student_vlm_lora_if_any(raw, payload)
        return

    key, aq_ckpt = _find_action_query_tensor(sd)
    if int(aq_ckpt.shape[0]) != h:
        raise RuntimeError(
            f"ckpt {key} rows={int(aq_ckpt.shape[0])} != horizon={h} "
            f"(shape={tuple(aq_ckpt.shape)})"
        )
    aq_live = raw.e0core.action_expert.action_query
    if aq_live is None:
        raise RuntimeError("student missing action_query (build with use_learnable_action_query)")
    if int(aq_live.shape[0]) != h or int(aq_live.shape[1]) != int(aq_ckpt.shape[1]):
        raise RuntimeError(
            f"student action_query shape={tuple(aq_live.shape)} "
            f"!= ckpt {key} shape={tuple(aq_ckpt.shape)} (horizon={h})"
        )

    kg = int(getattr(raw.e0core.action_expert, "num_root_goals", 0) or 0)
    if kg > 0:
        live_rows = int(pe_live.weight.shape[0]) if pe_live is not None else None
        sd = _remap_position_embedding_for_goals(
            sd,
            prefix_len=hist_len,
            horizon=h,
            goal_len=kg,
            live_rows=live_rows,
        )

    incompatible = raw.load_state_dict(sd, strict=False)
    if int(raw.e0core.action_expert.action_query.shape[0]) != h:
        raise RuntimeError(
            f"after load, action_query rows="
            f"{int(raw.e0core.action_expert.action_query.shape[0])} != horizon={h}; "
            f"missing={incompatible.missing_keys[:8]}"
        )
    _load_student_vlm_lora_if_any(raw, payload)


def _apply_action_recur_env(cfg: dict) -> None:
    """Wire mid-layer recur depth from env into ``action_dit_config``.

    - ``HERON_E0_ACTION_RECUR_DEPTH=N`` → fixed train/eval R=N (baseline: 1).
    - ``HERON_E0_ACTION_RECUR_TRAIN_MAX=3`` (+ optional ``TRAIN_MIN``) → train sample
      ``U{min..max}``; ``HERON_E0_ACTION_RECUR_EVAL_DEPTH`` (default max) for eval.
    - ``HERON_E0_ACTION_RECUR_MID_LAYERS`` (default 2) = size of the shared mid stack.
    """
    import os

    mid = os.environ.get("HERON_E0_ACTION_RECUR_MID_LAYERS", "").strip()
    if mid:
        cfg["recur_mid_layers"] = max(0, int(mid))
    train_max = os.environ.get("HERON_E0_ACTION_RECUR_TRAIN_MAX", "").strip()
    train_min = os.environ.get("HERON_E0_ACTION_RECUR_TRAIN_MIN", "").strip()
    eval_d = os.environ.get("HERON_E0_ACTION_RECUR_EVAL_DEPTH", "").strip()
    depth = os.environ.get("HERON_E0_ACTION_RECUR_DEPTH", "").strip()
    if train_max:
        tmax = max(1, int(train_max))
        tmin = max(1, int(train_min)) if train_min else 1
        if tmin > tmax:
            tmin, tmax = tmax, tmin
        cfg["recur_train_min"] = tmin
        cfg["recur_train_max"] = tmax
        cfg["recur_eval_depth"] = max(1, int(eval_d)) if eval_d else tmax
    elif depth:
        d = max(1, int(depth))
        cfg["recur_train_min"] = d
        cfg["recur_train_max"] = d
        cfg["recur_eval_depth"] = max(1, int(eval_d)) if eval_d else d


def resolve_action_head(explicit: str | None = None) -> str:
    """``HERON_E0_ACTION_HEAD``: ``act`` (default) or ``fm``."""
    import os

    raw = explicit if explicit is not None else os.environ.get("HERON_E0_ACTION_HEAD", "act")
    head = str(raw).strip().lower()
    if head not in ("act", "fm"):
        raise ValueError(f"HERON_E0_ACTION_HEAD must be act or fm, got {head!r}")
    return head


def build_e0core_student(
    *,
    device: str = "cuda",
    use_vlm: bool = False,
    use_lang_latent_cache: bool = False,
    vlm_model_path: str | None = None,
    horizon: int = 32,
    vlm_age_h: int = 0,
    history_len: int | None = None,
    adaln_mode: str | None = None,
    num_root_goals: int | None = None,
    root_goal_dim: int | None = None,
    action_head: str = "act",
    vlm_lora: bool = False,
    vlm_lora_r: int = 64,
    vlm_lora_alpha: int = 128,
    vlm_lora_dropout: float = 0.05,
    vlm_train_mode: str | None = None,
    raw_action_dim: int | None = None,
    enable_done_head: bool | None = None,
    dit_model_type: str | None = None,
    proprio_dim: int | None = None,
) -> HeronE0:
    """HeronE0 ACT student: production GR00T dims + K×41 proprio prefix + action_query.

    - ``horizon`` / ``num_action_queries``: set by caller (BoneSEED distill → 1).
    - ``history_len``: proprio prefix K ∈ {1, 10}; default from
      ``distill_obs_hist_len()`` (env ``HERON_E0_DISTILL_OBS_HIST``, default K=1).
    - ``adaln_mode``: ``offset_vlm_age`` | ``offset_only`` | ``none``
      (legacy ``vlm_age`` rejected). Override via ``HERON_E0_ADALN_MODE`` / yaml.
    - ``use_lang_latent_cache``: no VLM tower; ``text_dim=2048`` + ``interleave_vlm``
      (caller feeds cached ctx). Preferred for BoneSEED full train.
    - ``use_vlm``: live VLM tower; still default ``interleave_vlm`` (same as VLA yaml).
    - ``vlm_train_mode``: ``full`` | ``lora`` | ``freeze`` (default from
      ``HERON_E0_VLM_TRAIN_MODE`` / ``HERON_E0_VLM_LORA``). starVLA robot path = ``full``.
    - ``vlm_lora``: legacy bool → forces ``lora`` mode when True.
    - ``num_root_goals`` / ``root_goal_dim``: optional goal prefix (e.g. R2R
      pelvis+sonic69 with Kg=1, dim=69). Default follows legacy
      ``ENABLE_ROOT_GOAL_COND`` (3-D ARDY slots) when unset.
    - ``raw_action_dim``: override DiT action width (e.g. GR1=29). When set,
      skips R2R dense-78 / unified-512 defaults; done head follows
      ``enable_done_head`` (default False unless FM79).
    - ``dit_model_type``: ``DiT-B`` | ``DiT-L`` (starVLA RoboCasa = DiT-B).
      Also ``HERON_E0_DIT_MODEL_TYPE``.
    - ``proprio_dim``: prefix width. Unset keeps ``student_frame_dim()``
      (41/43/70/72/73). Set it for a different state, such as joint qpos 29.
    """
    import os

    from e0core.online.student_obs import distill_obs_hist_len

    mode = str(vlm_train_mode or "").strip().lower()
    if not mode:
        mode = str(os.environ.get("HERON_E0_VLM_TRAIN_MODE", "") or "").strip().lower()
    if bool(vlm_lora):
        mode = "lora"
    if not mode:
        # starVLA QwenGR00T default when live VLM; action-only stays freeze.
        mode = "full" if bool(use_vlm) else "freeze"
    if use_vlm and mode not in ("full", "lora", "freeze"):
        raise ValueError(f"vlm_train_mode must be full|lora|freeze, got {mode!r}")
    if not use_vlm:
        mode = "freeze"

    hist_len = (
        int(history_len)
        if history_len is not None
        else int(distill_obs_hist_len())
    )
    if hist_len not in (1, int(DEFAULT_HISTORY_LEN)):
        raise ValueError(
            f"history_len must be 1 or {DEFAULT_HISTORY_LEN}, got {hist_len}"
        )

    cfg = dict(_HERON_E0_ACT_DIT)
    if proprio_dim is None:
        raise ValueError("Explicit proprio_dim required for HUMANO")
    else:
        cfg["proprio_dim"] = max(1, int(proprio_dim))
    dit_type = str(
        dit_model_type or os.environ.get("HERON_E0_DIT_MODEL_TYPE", "") or ""
    ).strip()
    # starVLA GR00T_ActionHeader presets.
    if dit_type.upper() in ("DIT-B", "B", "DIT_B"):
        cfg["input_embedding_dim"] = 768
        cfg["num_heads"] = 12
        cfg["attn_head_dim"] = 64
        cfg["hidden_size"] = 768
        cfg["ffn_dim"] = 3072
    elif dit_type.upper() in ("DIT-L", "L", "DIT_L"):
        cfg["input_embedding_dim"] = 1536
        cfg["num_heads"] = 32
        cfg["attn_head_dim"] = 48
        cfg["hidden_size"] = 1024
        cfg["ffn_dim"] = 4096
    layers = os.environ.get("HERON_E0_DISTILL_ACT_LAYERS", "").strip()
    if layers:
        cfg["num_layers"] = max(1, int(layers))
    # FM-only starVLA GR00T knobs (ACT DiT rejects these kwargs).
    if str(action_head).strip().lower() == "fm":
        cfg.setdefault("num_target_vision_tokens", 32)
        cfg.setdefault("dropout", 0.2)
        cfg.setdefault("interleave_self_attention", True)
    _gc = os.environ.get("HERON_E0_USE_GRADIENT_CHECKPOINTING", "").strip().lower()
    if _gc in ("1", "true", "yes", "on"):
        cfg["use_gradient_checkpointing"] = True
    _apply_action_recur_env(cfg)
    h = max(1, int(horizon))
    cfg["num_action_queries"] = h
    adaln_seed: dict = {}
    if adaln_mode:
        adaln_seed["adaln_mode"] = str(adaln_mode).strip().lower()
    adaln_resolved = resolve_adaln_config(
        adaln_seed,
        vlm_age_h_default=int(vlm_age_h),
        freq_dim_default=int(cfg.get("freq_dim", 256)),
    )
    for key in (
        "adaln_mode",
        "vlm_age_h",
        "offset_bins",
        "vlm_age_period",
        "age_freq_dim",
    ):
        if key in adaln_resolved:
            cfg[key] = adaln_resolved[key]
    # pos/RoPE: proprio (+ optional root-goal slots) + action_query.
    if num_root_goals is None:
        kg = int(NUM_ROOT_GOALS) if ENABLE_ROOT_GOAL_COND else 0
    else:
        kg = max(0, int(num_root_goals))
    cfg["max_seq_len"] = max(
        int(cfg.get("max_seq_len", 32)),
        hist_len + kg + h,
    )
    cfg["num_root_goals"] = kg
    if root_goal_dim is not None:
        cfg["root_goal_dim"] = int(root_goal_dim)
    want_mode = resolve_student_cross_attn_mode(use_vlm=bool(use_vlm))
    cfg["action_cross_attn_mode"] = want_mode
    # text_dim: placeholder; from_vlm_pretrained overwrites from tower hidden_size.
    cfg.setdefault("text_dim", int(cfg.get("text_dim", 2048)))
    # Dense [z64|hand14] + shared done head for both ACT and FM when FM79 is on.
    # Legacy ACT (flag off) still uses the 512-d unified layout.
    # Explicit ``raw_action_dim`` (GR1 29-d) bypasses R2R 78 / unified 512.
    head = str(action_head).strip().lower()
    if head not in ("fm", "act"):
        raise ValueError(f"action_head must be act or fm, got {head!r}")
    if raw_action_dim is not None:
        raw_adim = max(1, int(raw_action_dim))
        _dense78 = False
        if enable_done_head is None:
            cfg["enable_done_head"] = False
        else:
            cfg["enable_done_head"] = bool(enable_done_head)
    else:
        _dense78 = head in ("fm", "act") and fm_action79_enabled()
        if _dense78:
            cfg["enable_done_head"] = True
        if enable_done_head is not None:
            cfg["enable_done_head"] = bool(enable_done_head)
        raw_adim = int(FM_ACTION_ZH_DIM) if _dense78 else int(D_UNIFIED)

    if use_vlm and use_lang_latent_cache:
        raise ValueError("use_vlm and use_lang_latent_cache are mutually exclusive")
    if mode == "lora" and not bool(use_vlm):
        raise ValueError("vlm_train_mode=lora requires use_vlm=True")

    if use_vlm:
        path = _resolve_vlm_path(vlm_model_path)
        if not str(device).startswith("cuda"):
            raise RuntimeError(f"VLM student requires CUDA, got device={device!r}")
        # Attention runs in FP32 independently of the trunk dtype.
        _act_dtype_env = os.environ.get("HERON_E0_ACTION_DTYPE", "").strip().lower()
        if _act_dtype_env in ("bf16", "bfloat16", "attn_fp32", "attention_fp32", "attn32"):
            act_dtype = torch.bfloat16
        elif _act_dtype_env in ("fp32", "float32", "32", ""):
            act_dtype = torch.float32
        else:
            raise ValueError(
                f"HERON_E0_ACTION_DTYPE must be bf16, fp32, or attn_fp32, got {_act_dtype_env!r}"
            )
        from e0core.models.vlm.attn import require_vlm_flash_attn

        attn = require_vlm_flash_attn("flash_attention_2")
        _pml_raw = os.environ.get("HERON_E0_PROMPT_MAX_LENGTH", "256").strip()
        prompt_max_length = max(1, int(_pml_raw or "256"))
        use_lora = mode == "lora"
        freeze_vlm = mode != "full"
        _lora_kw = dict(
            vlm_lora=bool(use_lora),
            vlm_lora_r=int(vlm_lora_r),
            vlm_lora_alpha=int(vlm_lora_alpha),
            vlm_lora_dropout=float(vlm_lora_dropout),
        )
        model = HeronE0.from_vlm_pretrained(
            device=device,
            torch_dtype=act_dtype,
            vlm_model_path=path,
            freeze_vlm=bool(freeze_vlm),
            local_files_only=Path(path).is_dir(),
            attn_implementation=attn,
            action_dit_config=cfg,
            action_head=str(action_head),
            raw_action_dim=raw_adim,
            past_action_window_size=hist_len,
            prompt_max_length=prompt_max_length,
            **_lora_kw,
        )
        model.vlm_train_mode = mode  # type: ignore[attr-defined]
    else:
        dtype_env = os.environ.get("HERON_E0_DISTILL_STUDENT_DTYPE", "").strip().lower()
        if dtype_env in ("fp32", "float32", "32"):
            act_dtype = torch.float32
        elif dtype_env in ("bf16", "bfloat16"):
            act_dtype = torch.bfloat16
        elif str(device).startswith("cuda"):
            act_dtype = torch.bfloat16
        else:
            act_dtype = torch.float32
        model = HeronE0.from_action_only(
            device=device,
            torch_dtype=act_dtype,
            action_dit_config=cfg,
            action_head=str(action_head),
            raw_action_dim=raw_adim,
            past_action_window_size=hist_len,
        )

    from e0core.models.groot_fm.cross_attention_dit import require_action_attention_fp32

    _attn_marked, _attn_procs = require_action_attention_fp32(
        model.action_expert, where="build_e0core_student"
    )
    if _attn_marked > 0:
        print(  # noqa: T201
            f"[e0core] action DiT attn FP32 forced: blocks={_attn_marked} "
            f"procs={_attn_procs} trunk_dtype={act_dtype}",
            flush=True,
        )
    else:
        print(  # noqa: T201
            f"[e0core] action attn FP32 skip (no groot DiT blocks; head may be act); "
            f"trunk_dtype={act_dtype}",
            flush=True,
        )

    xattn_mode = str(getattr(model.action_expert, "action_cross_attn_mode", ""))
    if xattn_mode != want_mode:
        raise RuntimeError(
            f"action_cross_attn_mode mismatch: got {xattn_mode!r}, want {want_mode!r} "
            f"(default interleave_vlm; override HERON_E0_ACTION_CROSS_ATTN_MODE)"
        )
    if int(model.text_dim) < 512:
        raise RuntimeError(f"text_dim too small for Qwen3-VL, got {model.text_dim}")

    ae = model.action_expert
    print(  # noqa: T201
        "[e0core_student] action_recur "
        f"train=[{int(getattr(ae, 'recur_train_min', 1))},"
        f"{int(getattr(ae, 'recur_train_max', 1))}] "
        f"eval={int(getattr(ae, 'recur_eval_depth', 1))} "
        f"mid={int(getattr(ae, 'recur_mid_layers', 2))} "
        f"layers={int(getattr(ae, 'num_layers', len(ae.blocks)))} "
        f"text_dim={int(model.text_dim)}",
        flush=True,
    )

    if model.vlm_tower is not None:
        print(  # noqa: T201
            f"[e0core_student] vlm_attn={model.vlm_tower.attn_implementation} "
            f"vlm_dtype={model.vlm_tower.torch_dtype}",
            flush=True,
        )
        if mode == "full":
            model.vlm_tower.set_trainable(True)
            model.vlm_tower.train()
            n_ft = sum(p.numel() for p in model.vlm_tower.parameters() if p.requires_grad)
            print(  # noqa: T201
                f"[e0core_student] vlm_train_mode=full trainable={n_ft}",
                flush=True,
            )
        elif mode == "lora" or bool(getattr(model.vlm_tower, "lora_enabled", False)):
            # Adapters already trainable from apply_vlm_lora; do not zero them.
            model.vlm_tower.train()
            n_lora = sum(
                p.numel()
                for n, p in model.vlm_tower.named_parameters()
                if p.requires_grad and "lora_" in n
            )
            print(  # noqa: T201
                f"[e0core_student] vlm_train_mode=lora trainable_adapters={n_lora}",
                flush=True,
            )
        else:
            for p in model.vlm_tower.parameters():
                p.requires_grad_(False)
            model.vlm_tower.eval()
            print(  # noqa: T201
                "[e0core_student] vlm_train_mode=freeze",
                flush=True,
            )
    # Student-side reinit of final action Linear + done_head (std=0.02).
    # FM DiT / AdaLN / ActionEncoder keep PyTorch defaults like starVLA GR00T;
    # future_tokens / position_embedding already N(0,0.02) in ActionFMDiT.__init__.
    with torch.no_grad():
        op = model.action_expert.output_proj
        nn.init.normal_(op.weight, std=0.02)
        nn.init.zeros_(op.bias)
        dh = getattr(model.action_expert, "done_head", None)
        if dh is not None:
            nn.init.normal_(dh.weight, std=0.02)
            nn.init.zeros_(dh.bias)
    model.train()
    return model


class HeronE0ChunkStudent(nn.Module):
    """Chunk student: K×41 proprio prefix + action_query + lang → (z, q, smpl, hand).

    Distill default: ``horizon=1`` + ``adaln_mode=offset_only`` (caller sets).
    ``history_len`` is 1 (default) or 10 (full HIST when OBS_HIST on).
    """

    def __init__(
        self,
        e0core: HeronE0,
        horizon: int = 32,
        history_len: int = 1,
        *,
        require_lang_ctx: bool = False,
        goal_dropout_prob: float = GOAL_DROPOUT_PROB,
        fm_action79: bool | None = None,
    ):
        super().__init__()
        self.e0core = e0core
        self.horizon = int(horizon)
        self.history_len = int(history_len)
        self.require_lang_ctx = bool(require_lang_ctx)
        self.goal_dropout_prob = float(goal_dropout_prob)
        # R2R FM logical action [z64|Dex3-14] + shared DiT done_head.
        self.fm_action79 = (
            bool(fm_action79_enabled())
            if fm_action79 is None
            else bool(fm_action79)
        )
        self._last_done_logits: torch.Tensor | None = None
        self._last_vlm_batch: dict | None = None
        expert = e0core.action_expert
        if self.fm_action79 and str(getattr(e0core, "action_head", "")) in ("fm", "act"):
            if not bool(getattr(expert, "enable_done_head", False)):
                raise RuntimeError(
                    "dense z|hand requires enable_done_head (shared DiT done head)"
                )
            rad = int(getattr(expert, "raw_action_dim", -1))
            if rad != int(FM_ACTION_ZH_DIM):
                raise RuntimeError(
                    f"fm_action79 requires dense raw_action_dim={FM_ACTION_ZH_DIM}, "
                    f"got {rad}"
                )
        self.vlm_age_h = int(expert.vlm_age_h)
        self.adaln_mode = str(expert.adaln_mode)
        self.offset_max = int(expert.offset_max)
        self.vlm_age_period = int(expert.vlm_age_period)
        if self.vlm_age_period < 1:
            raise ValueError(f"vlm_age_period must be >=1, got {self.vlm_age_period}")
        if self.offset_max < 0:
            raise ValueError(f"offset_max must be >=0, got {self.offset_max}")
        if self.history_len not in (1, int(DEFAULT_HISTORY_LEN)):
            raise ValueError(
                f"history_len must be 1 or {DEFAULT_HISTORY_LEN}, got {self.history_len}"
            )
        expert = e0core.action_expert
        is_fm = str(getattr(e0core, "action_head", "act")) == "fm"
        if int(getattr(expert, "proprio_window", 0)) != self.history_len:
            raise RuntimeError(
                f"proprio_window={getattr(expert, 'proprio_window', None)} "
                f"!= history_len={self.history_len}"
            )
        self.proprio_dim = int(getattr(expert, "proprio_dim", -1))
        if self.proprio_dim < 1:
            raise RuntimeError(
                f"proprio_dim must be positive, got {getattr(expert, 'proprio_dim', None)}"
            )
        if is_fm:
            return
        if not getattr(expert, "use_learnable_action_query", False):
            raise RuntimeError("HeronE0ChunkStudent requires use_learnable_action_query=True")
        aq = getattr(expert, "action_query", None)
        if aq is None or int(aq.shape[0]) != self.horizon:
            raise RuntimeError(
                f"action_query rows={None if aq is None else tuple(aq.shape)} "
                f"!= horizon={self.horizon} (single-step requires exact match)"
            )

    def vlm_lora_enabled(self) -> bool:
        tower = self.e0core.vlm_tower
        return bool(tower is not None and getattr(tower, "lora_enabled", False))

    def vlm_train_mode(self) -> str:
        mode = str(getattr(self.e0core, "vlm_train_mode", "") or "").strip().lower()
        if mode in ("full", "lora", "freeze"):
            return mode
        if self.vlm_lora_enabled():
            return "lora"
        tower = self.e0core.vlm_tower
        if tower is None:
            return "freeze"
        if any(p.requires_grad for p in tower.parameters()):
            return "full"
        return "freeze"

    def trainable_parameters(self):
        mode = self.vlm_train_mode()
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("e0core.vlm_tower") or name.startswith("e0core.video_tower"):
                if mode == "full":
                    yield p
                elif mode == "lora" and "lora_" in name:
                    yield p
                # freeze: skip all VLM params
                continue
            yield p

    def trainable_param_groups(
        self,
        *,
        action_lr: float,
        lora_lr: float | None = None,
        vlm_lr: float | None = None,
    ) -> list[dict[str, Any]]:
        """AdamW groups: action / LoRA / full-FT VLM (starVLA-style split LRs)."""
        action_params: list[nn.Parameter] = []
        lora_params: list[nn.Parameter] = []
        vlm_params: list[nn.Parameter] = []
        mode = self.vlm_train_mode()
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_vlm = name.startswith("e0core.vlm_tower") or name.startswith(
                "e0core.video_tower"
            )
            if is_vlm and "lora_" in name:
                lora_params.append(p)
            elif is_vlm and mode == "full":
                vlm_params.append(p)
            elif is_vlm:
                continue
            else:
                action_params.append(p)
        groups: list[dict[str, Any]] = [
            {"params": action_params, "lr": float(action_lr)}
        ]
        if lora_params:
            groups.append(
                {"params": lora_params, "lr": float(lora_lr if lora_lr is not None else action_lr)}
            )
        if vlm_params:
            groups.append(
                {
                    "params": vlm_params,
                    "lr": float(vlm_lr if vlm_lr is not None else 1e-5),
                }
            )
        return groups

    def _encode_prompts(self, prompts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """VLM text → cross-attn context ``[B,S,D]`` + bool mask.

        Frozen tower: inference_mode + detach. LoRA: keep grad.
        """
        if not self.e0core.uses_vlm_tower():
            raise RuntimeError("_encode_prompts requires a VLM tower")
        from e0core.models.vlm.preprocess import build_text_only_vlm_chat_inputs

        tower = self.e0core.vlm_tower
        processor = getattr(tower, "processor", None)
        if processor is None:
            raise RuntimeError("VLM tower missing HuggingFace processor")
        cleaned = [
            (p if (p is not None and str(p).strip()) else _DEFAULT_PROMPT) for p in prompts
        ]
        batch = build_text_only_vlm_chat_inputs(
            processor,
            cleaned,
            model_max_length=int(getattr(self.e0core, "prompt_max_length", 512)),
        )
        # enable_grad() inside inference_mode still turns grad on.
        want_grad = bool(self.training) and self.vlm_train_mode() in ("full", "lora")
        encode_ctx = torch.enable_grad() if want_grad else torch.inference_mode()
        with encode_ctx:
            ctx, mask = tower.extract_action_context(
                batch["input_ids"],
                batch["attention_mask"],
                None,
                None,
                batch.get("mm_token_type_ids"),
            )
            ctx = ctx.to(dtype=self.e0core.torch_dtype)
            if not want_grad:
                ctx = ctx.detach()
                mask = mask.detach()
        return ctx, mask

    def _encode_vlm_pixels(
        self,
        ego: torch.Tensor,
        prompts: list[str],
        *,
        chest: torch.Tensor | None = None,
        max_length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Live ego (+ optional chest) → ``lang_ctx, lang_mask`` (grad when FT/LoRA)."""
        if not self.e0core.uses_vlm_tower():
            raise RuntimeError("VLM encode requires a VLM tower")
        from e0core.models.vlm.preprocess import build_deploy_vlm_inputs_from_pixels

        tower = self.e0core.vlm_tower
        processor = getattr(tower, "processor", None)
        if processor is None:
            raise RuntimeError("VLM tower missing HuggingFace processor")
        device = next(self.parameters()).device

        def _btchw(t: torch.Tensor) -> torch.Tensor:
            x = t.float()
            if x.ndim == 4:
                x = x.unsqueeze(1)
            if x.ndim != 5:
                raise ValueError(
                    f"expected image [B,T,C,H,W] or [B,C,H,W], got {tuple(x.shape)}"
                )
            return x

        ego_b = _btchw(ego)
        chest_b = _btchw(chest) if chest is not None else None
        if chest_b is not None and int(ego_b.shape[0]) != int(chest_b.shape[0]):
            raise ValueError(
                f"ego/chest batch mismatch {ego_b.shape[0]} vs {chest_b.shape[0]}"
            )
        cleaned = [
            (p if (p is not None and str(p).strip()) else _DEFAULT_PROMPT) for p in prompts
        ]
        if len(cleaned) != int(ego_b.shape[0]):
            raise ValueError(
                f"prompts B={len(cleaned)} != image B={int(ego_b.shape[0])}"
            )
        max_len = int(
            max_length
            if max_length is not None
            else getattr(self.e0core, "prompt_max_length", 512)
        )
        batch_v = build_deploy_vlm_inputs_from_pixels(
            processor,
            None,
            ego_b.cpu(),
            cleaned,
            model_max_length=max_len,
            chest_pixel=chest_b.cpu() if chest_b is not None else None,
            vlm_video_delta_indices=None,
        )

        def _to_dev(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=device, non_blocking=True)

        want_grad = bool(self.training) and self.vlm_train_mode() in ("full", "lora")
        encode_ctx = torch.enable_grad() if want_grad else torch.inference_mode()
        with encode_ctx:
            ctx, mask = tower.extract_action_context(
                _to_dev(batch_v["input_ids"]),
                _to_dev(batch_v["attention_mask"]),
                _to_dev(batch_v["pixel_values"]),
                _to_dev(batch_v["image_grid_thw"]),
                _to_dev(batch_v["mm_token_type_ids"])
                if batch_v.get("mm_token_type_ids") is not None
                else None,
            )
            ctx = ctx.to(dtype=self.e0core.torch_dtype)
            ctx = sanitize_context(ctx)
            import os as _os

            scale_raw = _os.environ.get("HERON_E0_VLM_FRAME_CTX_SCALE", "").strip()
            if scale_raw:
                ctx = ctx * float(scale_raw)
            if not want_grad:
                ctx = ctx.detach()
                mask = mask.detach()
        # Stash last VLM batch tensors for optional CE (GR1 / R2R live full).
        self._last_vlm_batch = {k: v for k, v in batch_v.items()}
        return ctx, mask

    def encode_dual_vlm_images(
        self,
        ego: torch.Tensor,
        chest: torch.Tensor,
        prompts: list[str],
        *,
        max_length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Live dual pixels → ``lang_ctx, lang_mask`` (grad when LoRA/full on)."""
        return self._encode_vlm_pixels(
            ego, prompts, chest=chest, max_length=max_length
        )

    def encode_cached_inputs(self, inputs: dict[str, torch.Tensor]):
        """Encode offline model inputs inside forward, preserving DDP gradients."""

        return encode_cached_inputs(self, inputs)

    def encode_cached_vision(
        self,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        prompts: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cached Qwen processor patches plus live text tokens. No image resize."""
        if not self.e0core.uses_vlm_tower():
            raise RuntimeError("cached vision requires a VLM tower")
        tower = self.e0core.vlm_tower
        processor = getattr(tower, "processor", None)
        if processor is None:
            raise RuntimeError("VLM tower missing HuggingFace processor")
        if pixel_values.ndim != 3:
            raise ValueError(f"pixel_values expected [B,N,C], got {tuple(pixel_values.shape)}")
        if image_grid_thw.ndim != 2 or int(image_grid_thw.shape[-1]) != 3:
            raise ValueError(f"image_grid_thw expected [B,3], got {tuple(image_grid_thw.shape)}")
        batch_n = int(pixel_values.shape[0])
        if int(image_grid_thw.shape[0]) != batch_n or len(prompts) != batch_n:
            raise ValueError("cached vision batch, grid, and prompts differ in length")
        cleaned = [
            (p if (p is not None and str(p).strip()) else _DEFAULT_PROMPT) for p in prompts
        ]
        merge = int(processor.image_processor.merge_size) ** 2
        chats: list[str] = []
        for i, text in enumerate(cleaned):
            content = [
                {"type": "text", "text": "Ego view:"},
                {"type": "image"},
                {"type": "text", "text": str(text).strip()},
            ]
            chat = processor.apply_chat_template(
                [{"role": "user", "content": content}],
                tokenize=False,
                add_generation_prompt=True,
                add_vision_id=True,
            )
            tokens = int(image_grid_thw[i].prod().item()) // merge
            chat = chat.replace(processor.image_token, "<|placeholder|>" * tokens, 1)
            chats.append(chat.replace("<|placeholder|>", processor.image_token))
        batch_v = dict(processor(text=chats, padding=True, return_tensors="pt"))
        batch_v["pixel_values"] = pixel_values.reshape(-1, int(pixel_values.shape[-1])).float()
        batch_v["image_grid_thw"] = image_grid_thw.long()
        device = next(self.parameters()).device

        def _to_dev(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=device, non_blocking=True)

        want_grad = bool(self.training) and self.vlm_train_mode() in ("full", "lora")
        encode_ctx = torch.enable_grad() if want_grad else torch.inference_mode()
        with encode_ctx:
            ctx, mask = tower.extract_action_context(
                _to_dev(batch_v["input_ids"]),
                _to_dev(batch_v["attention_mask"]),
                _to_dev(batch_v["pixel_values"]),
                _to_dev(batch_v["image_grid_thw"]),
                _to_dev(batch_v["mm_token_type_ids"])
                if batch_v.get("mm_token_type_ids") is not None
                else None,
            )
            ctx = ctx.to(dtype=self.e0core.torch_dtype)
            ctx = sanitize_context(ctx)
            if not want_grad:
                ctx = ctx.detach()
                mask = mask.detach()
        self._last_vlm_batch = {k: v for k, v in batch_v.items()}
        return ctx, mask

    def encode_ego_vlm_images(
        self,
        ego: torch.Tensor,
        prompts: list[str],
        *,
        max_length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Live single ego view (RoboCasa GR1) → ``lang_ctx, lang_mask``."""
        return self._encode_vlm_pixels(
            ego, prompts, chest=None, max_length=max_length
        )

    def encode_multi_view_images(
        self,
        views: torch.Tensor,
        prompts: list[str],
        *,
        labels: tuple[str, ...] = (
            "Left view:",
            "Right view:",
            "Wrist view:",
        ),
        max_length: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Live ``[B,V,C,H,W]`` views in ``[0,1]`` → ``lang_ctx, lang_mask``.

        Used by RoboCasa365 (left, right, wrist). Does not change the single-view
        or dual-view paths.
        """
        if not self.e0core.uses_vlm_tower():
            raise RuntimeError("VLM encode requires a VLM tower")
        from e0core.models.vlm.preprocess import (
            build_vlm_chat_inputs,
            make_psi0_vlm_image_transform,
            preprocess_frames_batch_for_vlm,
        )
        from e0core.models.vlm.tower import DEFAULT_VLM_IMAGE_SIZE_HW

        tower = self.e0core.vlm_tower
        processor = getattr(tower, "processor", None)
        if processor is None:
            raise RuntimeError("VLM tower missing HuggingFace processor")
        images_in = views.float()
        if images_in.ndim != 5:
            raise ValueError(f"multi views expected [B,V,C,H,W], got {tuple(images_in.shape)}")
        if images_in.shape[2] != 3:
            raise ValueError(f"expected 3 channels, got {tuple(images_in.shape)}")
        if float(images_in.detach().max()) > 1.5:
            images_in = images_in / 255.0
        batch, n_views = int(images_in.shape[0]), int(images_in.shape[1])
        cleaned = [
            (p if (p is not None and str(p).strip()) else _DEFAULT_PROMPT) for p in prompts
        ]
        if len(cleaned) != batch:
            raise ValueError(f"prompts B={len(cleaned)} != image B={batch}")
        transform = make_psi0_vlm_image_transform(
            DEFAULT_VLM_IMAGE_SIZE_HW, img_aug=False, training=False
        )
        pil_batch: list[list] = []
        for row in range(batch):
            frames = []
            for view in range(n_views):
                frames.extend(preprocess_frames_batch_for_vlm(images_in[row, view], transform))
            pil_batch.append(frames)
        max_len = int(max_length if max_length is not None else 4096)
        batch_v = build_vlm_chat_inputs(
            processor,
            pil_batch,
            cleaned,
            model_max_length=max_len,
            labels=labels[:n_views],
        )
        device = next(self.parameters()).device

        def _to_dev(t: torch.Tensor) -> torch.Tensor:
            return t.to(device=device, non_blocking=True)

        want_grad = bool(self.training) and self.vlm_train_mode() in ("full", "lora")
        encode_ctx = torch.enable_grad() if want_grad else torch.inference_mode()
        with encode_ctx:
            ctx, mask = tower.extract_action_context(
                _to_dev(batch_v["input_ids"]),
                _to_dev(batch_v["attention_mask"]),
                _to_dev(batch_v["pixel_values"]),
                _to_dev(batch_v["image_grid_thw"]),
                _to_dev(batch_v["mm_token_type_ids"])
                if batch_v.get("mm_token_type_ids") is not None
                else None,
            )
            ctx = ctx.to(dtype=self.e0core.torch_dtype)
            ctx = sanitize_context(ctx)
            if not want_grad:
                ctx = ctx.detach()
                mask = mask.detach()
        self._last_vlm_batch = {k: v for k, v in batch_v.items()}
        return ctx, mask

    def _bind_cond(
        self,
        obs_hist: torch.Tensor,
        prompts: list[str] | None = None,
        *,
        lang_ctx: torch.Tensor | None = None,
        lang_mask: torch.Tensor | None = None,
        root_goals: torch.Tensor | None = None,
        root_goal_mask: torch.Tensor | None = None,
        vlm_age: torch.Tensor | None = None,
        offset: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        _pd = int(self.proprio_dim)
        if obs_hist.ndim != 3 or int(obs_hist.shape[-1]) != _pd:
            raise ValueError(
                f"obs_hist expected [B,K,{_pd}], got {tuple(obs_hist.shape)}"
            )
        if int(obs_hist.shape[1]) != self.history_len:
            raise ValueError(
                f"obs_hist K={obs_hist.shape[1]} != history_len={self.history_len}"
            )
        b = int(obs_hist.shape[0])
        device, dtype = obs_hist.device, self.e0core.torch_dtype
        prefix = obs_hist.to(device=device, dtype=dtype)
        prefix = self.e0core._apply_state_dropout(prefix)  # noqa: SLF001
        if lang_ctx is not None:
            if lang_mask is None:
                raise ValueError("lang_mask required when lang_ctx is set")
            ctx = lang_ctx.to(device=device, dtype=dtype)
            mask = lang_mask.to(device=device, dtype=torch.bool)
            if int(ctx.shape[0]) != b:
                raise ValueError(f"lang_ctx B={ctx.shape[0]} != batch {b}")
            if int(ctx.shape[-1]) != int(self.e0core.text_dim):
                raise ValueError(
                    f"lang_ctx dim={ctx.shape[-1]} != text_dim={self.e0core.text_dim}"
                )
        elif self.e0core.uses_vlm_tower():
            if prompts is None:
                prompts = [_DEFAULT_PROMPT] * b
            if len(prompts) != b:
                raise ValueError(f"prompts len {len(prompts)} != batch {b}")
            ctx, mask = self._encode_prompts(prompts)
        elif self.require_lang_ctx:
            raise RuntimeError(
                "lang_ctx required (use_lang_latent_cache); refusing zero context"
            )
        else:
            ctx = torch.zeros(b, 1, self.e0core.text_dim, device=device, dtype=dtype)
            mask = torch.ones(b, 1, dtype=torch.bool, device=device)
        kg = int(getattr(self.e0core.action_expert, "num_root_goals", 0) or 0)
        goal_dim = int(getattr(self.e0core.action_expert, "root_goal_dim", 3) or 3)
        goal_tokens = None
        if kg > 0:
            if root_goals is None:
                g = torch.zeros(b, kg, goal_dim, device=device, dtype=dtype)
                gmask = torch.zeros(b, kg, device=device, dtype=torch.bool)
            else:
                g = root_goals.to(device=device, dtype=dtype)
                if g.shape != (b, kg, goal_dim):
                    raise ValueError(
                        f"root_goals expected {[b, kg, goal_dim]}, got {tuple(g.shape)}"
                    )
                gmask = (
                    torch.ones(b, kg, device=device, dtype=torch.bool)
                    if root_goal_mask is None
                    else root_goal_mask.to(device=device, dtype=torch.bool)
                )
                # Bookkeeping mask may zero packed slots for deploy/dropout; never
                # passed into DiT (content alone is the slot condition).
                g = g * gmask.to(dtype=g.dtype).unsqueeze(-1)
            g, gmask = apply_goal_dropout(
                g, gmask, prob=self.goal_dropout_prob, training=bool(self.training)
            )
            goal_tokens = g
        # goal_mask intentionally omitted from cond — not a model input.

        def _as_long_b(x: torch.Tensor | None, name: str) -> torch.Tensor:
            if x is None:
                raise ValueError(
                    f"{name} is required for adaln_mode={self.adaln_mode!r}"
                )
            t = x.reshape(-1)
            if t.dtype != torch.long:
                t = t.long()
            if t.device != device:
                t = t.to(device=device, non_blocking=True)
            if t.numel() == 1 and b > 1:
                t = t.expand(b)
            if t.shape[0] != b:
                raise ValueError(f"{name} B={t.shape[0]} != batch {b}")
            return t

        if self.adaln_mode == ADALN_MODE_OFFSET_VLM_AGE:
            age = _as_long_b(vlm_age, "vlm_age")
            off = _as_long_b(offset, "offset")
        elif self.adaln_mode == ADALN_MODE_OFFSET_ONLY:
            age = None
            off = _as_long_b(offset, "offset")
        else:
            age = None
            off = None
        return {
            "prefix": prefix,
            "ctx": ctx,
            "mask": mask,
            "goal_tokens": goal_tokens,
            "goal_mask": None,
            "age": age,
            "off": off,
        }

    def forward(
        self,
        obs_hist: torch.Tensor,
        prompts: list[str] | None = None,
        *,
        lang_ctx: torch.Tensor | None = None,
        lang_mask: torch.Tensor | None = None,
        dual_ego: torch.Tensor | None = None,
        dual_chest: torch.Tensor | None = None,
        dual_prompts: list[str] | None = None,
        ego_rgb: torch.Tensor | None = None,
        multi_rgb: torch.Tensor | None = None,
        view_labels: tuple[str, ...] | None = None,
        ego_prompts: list[str] | None = None,
        cached_pixels: torch.Tensor | None = None,
        cached_grid: torch.Tensor | None = None,
        cached_vlm_inputs: dict[str, torch.Tensor] | None = None,
        unified_proprio: torch.Tensor | None = None,
        root_goals: torch.Tensor | None = None,
        root_goal_mask: torch.Tensor | None = None,
        vlm_age: torch.Tensor | None = None,
        offset: torch.Tensor | None = None,
        noisy_z: torch.Tensor | None = None,
        timestep: torch.Tensor | None = None,
        task_is_nav: torch.Tensor | None = None,
        rtc_clean: torch.Tensor | None = None,
        rtc_delay: torch.Tensor | None = None,
        route_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        del unified_proprio  # legacy kw; prefix is obs_hist only
        # Live encode inside forward so DDP sees VLM/LoRA grads.
        # starVLA: encode once at image-B; action batch may be B*R (repeat ctx).
        n_live = sum(
            x is not None for x in (dual_ego, dual_chest, ego_rgb, cached_pixels)
        )
        if cached_vlm_inputs is not None:
            if any(x is not None for x in
                   (cached_pixels, cached_grid, ego_rgb, dual_ego, dual_chest, lang_ctx, lang_mask)):
                raise ValueError("cached_vlm_inputs conflicts with another VLM input")
            lang_ctx, lang_mask = self.encode_cached_inputs(cached_vlm_inputs)
        elif cached_pixels is not None:
            if cached_grid is None:
                raise ValueError("cached_grid is required with cached_pixels")
            if ego_rgb is not None or dual_ego is not None:
                raise ValueError("refuse live pixels together with cached vision")
            if lang_ctx is not None:
                raise ValueError("refuse lang_ctx with cached vision")
            lang_ctx, lang_mask = self.encode_cached_vision(
                cached_pixels,
                cached_grid,
                list(ego_prompts or prompts or []),
            )
        elif dual_ego is not None or dual_chest is not None:
            if dual_ego is None or dual_chest is None:
                raise ValueError("dual_ego and dual_chest must be passed together")
            if ego_rgb is not None:
                raise ValueError("refuse ego_rgb with dual_ego/chest")
            if lang_ctx is not None:
                raise ValueError("refuse lang_ctx with dual_ego/chest (LoRA live only)")
            lang_ctx, lang_mask = self.encode_dual_vlm_images(
                dual_ego,
                dual_chest,
                list(dual_prompts or prompts or []),
            )
        elif multi_rgb is not None:
            if any(x is not None for x in (ego_rgb, dual_ego, dual_chest, lang_ctx, cached_pixels)):
                raise ValueError("multi_rgb conflicts with another VLM input")
            lang_ctx, lang_mask = self.encode_multi_view_images(
                multi_rgb,
                list(ego_prompts or prompts or []),
                **({} if view_labels is None else {"labels": view_labels}),
            )
        elif ego_rgb is not None:
            if lang_ctx is not None:
                raise ValueError("refuse lang_ctx with ego_rgb (live VLM only)")
            lang_ctx, lang_mask = self.encode_ego_vlm_images(
                ego_rgb,
                list(ego_prompts or dual_prompts or prompts or []),
            )
        del n_live
        if route_ids is not None:
            if lang_ctx is None or lang_mask is None:
                raise ValueError("route_ids require an encoded VLM context")
            from e0core.data.structured_routes import apply_wbc_null_context

            # Before repeated_diffusion_steps copies the context, so each
            # noise repeat keeps the same route.
            lang_ctx, lang_mask = apply_wbc_null_context(lang_ctx, lang_mask, route_ids)
        b_obs = int(obs_hist.shape[0])
        if lang_ctx is not None and int(lang_ctx.shape[0]) != b_obs:
            b_ctx = int(lang_ctx.shape[0])
            if b_obs % b_ctx != 0:
                raise ValueError(
                    f"obs B={b_obs} not divisible by VLM ctx B={b_ctx} "
                    "(repeated_diffusion_steps mismatch)"
                )
            r_rep = b_obs // b_ctx
            lang_ctx = lang_ctx.repeat(r_rep, *([1] * (lang_ctx.ndim - 1)))
            if lang_mask is not None:
                lang_mask = lang_mask.repeat(r_rep, *([1] * (lang_mask.ndim - 1)))
        cond = self._bind_cond(
            obs_hist,
            prompts,
            lang_ctx=lang_ctx,
            lang_mask=lang_mask,
            root_goals=root_goals,
            root_goal_mask=root_goal_mask,
            vlm_age=vlm_age,
            offset=offset,
        )
        prefix = cond["prefix"]
        ctx = cond["ctx"]
        mask = cond["mask"]
        goal_tokens = cond["goal_tokens"]
        goal_mask = cond["goal_mask"]
        age = cond["age"]
        off = cond["off"]
        b, h = int(prefix.shape[0]), self.horizon
        device, dtype = prefix.device, prefix.dtype
        from e0core.models.task_dual_ffn import resolve_task_is_nav

        task_nav = resolve_task_is_nav(
            batch=b,
            device=device,
            explicit=task_is_nav,
            lang_mask=mask if lang_ctx is not None else None,
        )

        if str(self.e0core.action_head) == "fm":
            if noisy_z is None or timestep is None:
                raise RuntimeError(
                    "FM forward requires noisy_z [B,H,64|78] and timestep [B] or [B,H]; "
                    "inference uses sample_z"
                )
            # Match action-expert trunk dtype (bf16 or fp32). DiT attention
            # still computes in FP32 via Fp32SDPAAttnProcessor.
            _act_dev = device.type if isinstance(device, torch.device) else str(device)
            _amp = _act_dev.startswith("cuda")
            _act_amp_dtype = (
                self.e0core.torch_dtype
                if self.e0core.torch_dtype in (torch.float16, torch.bfloat16, torch.float32)
                else torch.float32
            )
            with torch.autocast(
                device_type="cuda" if _amp else "cpu",
                dtype=_act_amp_dtype,
                enabled=_amp,
            ):
                pred, done_logits = self._fm_velocity_and_done(
                    noisy_z,
                    timestep,
                    prefix=prefix,
                    ctx=ctx,
                    mask=mask,
                    goal_tokens=goal_tokens,
                    goal_mask=goal_mask,
                    vlm_age=age,
                    offset=off,
                    task_is_nav=task_nav,
                )
            self._last_done_logits = done_logits
            dit_dim = int(
                getattr(self.e0core.action_expert, "raw_action_dim", D_UNIFIED)
            )
            if int(noisy_z.shape[-1]) == FM_ACTION_ZH_DIM:
                # Dense 78 DiT: pred is already [B,H,78].
                a_zh = pred
                if int(a_zh.shape[-1]) != FM_ACTION_ZH_DIM:
                    raise RuntimeError(
                        f"dense FM78 vel dim {tuple(a_zh.shape)} != {FM_ACTION_ZH_DIM}"
                    )
                hand = a_zh[..., SONIC_MOTION_TOKEN_DIM:]
                q = a_zh.new_zeros(b, h, NUM_G1_BODY_QPOS)
                smpl = a_zh.new_zeros(b, h, SEMANTIC_DIM)
                out = (a_zh, q, smpl, hand)
            elif int(noisy_z.shape[-1]) == FM_ACTION79_DIM:
                raise RuntimeError(
                    "FM-79 (done-in-action) is removed; use z|hand 78 + done_head"
                )
            elif int(noisy_z.shape[-1]) == dit_dim and dit_dim not in (
                D_UNIFIED,
                FM_ACTION_ZH_DIM,
            ):
                # General FM (e.g. RoboCasa GR1 29-d): pred is action velocity.
                if int(pred.shape[-1]) != dit_dim:
                    raise RuntimeError(
                        f"FM vel dim {tuple(pred.shape)} != raw_action_dim={dit_dim}"
                    )
                q = pred.new_zeros(b, h, NUM_G1_BODY_QPOS)
                smpl = pred.new_zeros(b, h, SEMANTIC_DIM)
                hand = pred.new_zeros(b, h, 0)
                out = (pred, q, smpl, hand)
            else:
                out = self._slice_unified(pred)
        else:
            raw_dim = int(getattr(self.e0core.action_expert, "raw_action_dim", D_UNIFIED))
            if raw_dim == int(FM_ACTION_ZH_DIM):
                # 78-d ACT: do not pack a 512-d unified placeholder or _slice_unified.
                if rtc_clean is None:
                    act_in = torch.zeros(b, h, raw_dim, device=device, dtype=dtype)
                else:
                    act_in = rtc_clean.to(device=device, dtype=dtype)
                    if tuple(act_in.shape) != (b, h, raw_dim):
                        raise RuntimeError(
                            f"rtc_clean expected {[b, h, raw_dim]}, got {tuple(act_in.shape)}"
                        )
                expert = self.e0core.action_expert
                if getattr(expert, "done_head", None) is not None:
                    a_zh, done_logits = expert.forward_with_done(
                        act_in,
                        ctx,
                        mask,
                        proprio_tokens=prefix,
                        goal_tokens=goal_tokens,
                        goal_mask=goal_mask,
                        vlm_age=age,
                        offset=off,
                        rtc_delay=rtc_delay,
                    )
                    self._last_done_logits = done_logits
                else:
                    a_zh = self.e0core._predict_action_chunk(  # noqa: SLF001
                        act_in,
                        ctx,
                        mask,
                        proprio_tokens=prefix,
                        goal_tokens=goal_tokens,
                        goal_mask=goal_mask,
                        vlm_age=age,
                        offset=off,
                        rtc_delay=rtc_delay,
                    )
                    self._last_done_logits = None
                if int(a_zh.shape[-1]) != int(FM_ACTION_ZH_DIM):
                    raise RuntimeError(
                        f"ACT-z|hand expected {[b, h, FM_ACTION_ZH_DIM]}, got {tuple(a_zh.shape)}"
                    )
                hand = a_zh[..., SONIC_MOTION_TOKEN_DIM:]
                q = a_zh.new_zeros(b, h, NUM_G1_BODY_QPOS)
                smpl = a_zh.new_zeros(b, h, SEMANTIC_DIM)
                out = (a_zh, q, smpl, hand)
            else:
                placeholder = torch.zeros(b, h, D_UNIFIED, device=device, dtype=dtype)
                pred = self.e0core._predict_action_chunk(  # noqa: SLF001
                    placeholder,
                    ctx,
                    mask,
                    proprio_tokens=prefix,
                    goal_tokens=goal_tokens,
                    goal_mask=goal_mask,
                    vlm_age=age,
                    offset=off,
                    rtc_delay=rtc_delay,
                )
                out = self._slice_unified(pred)
        return out

    def _slice_unified(
        self, pred: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        zs, ze = SLICES["sonic_motion_token_64"]
        qs, qe = SLICES["g1_body_qpos_36"]
        hs, he = SLICES["revo2_hand_12"]
        z, q = pred[..., zs:ze], pred[..., qs:qe]
        smpl = pred[..., :SEMANTIC_DIM]
        hand = pred[..., hs:he]
        if z.shape[-1] != SONIC_MOTION_TOKEN_DIM or q.shape[-1] != NUM_G1_BODY_QPOS:
            raise RuntimeError(
                f"student slice dims z={z.shape[-1]} q={q.shape[-1]} "
                f"(want {SONIC_MOTION_TOKEN_DIM}/{NUM_G1_BODY_QPOS})"
            )
        if hand.shape[-1] != he - hs:
            raise RuntimeError(
                f"student hand slice dim={hand.shape[-1]} want={he - hs}"
            )
        return z, q, smpl, hand

    def _fm_velocity_and_done(
        self,
        noisy_z: torch.Tensor,
        timestep: torch.Tensor,
        *,
        prefix: torch.Tensor,
        ctx: torch.Tensor,
        mask: torch.Tensor,
        goal_tokens: torch.Tensor | None,
        goal_mask: torch.Tensor | None,
        vlm_age: torch.Tensor | None,
        offset: torch.Tensor | None,
        task_is_nav: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Dense FM78: ``noisy [B,H,78]`` → ``(vel [B,H,78], done_logits)``.

        Sonic-only ``[B,H,64]`` is zero-padded on hand dims when the DiT is 78-wide.
        """
        zs, ze = SLICES["sonic_motion_token_64"]
        b, h = int(prefix.shape[0]), self.horizon
        if noisy_z.ndim != 3 or tuple(noisy_z.shape[:2]) != (b, h):
            raise ValueError(
                f"noisy_z expected [{b},{h},D], got {tuple(noisy_z.shape)}"
            )
        last = int(noisy_z.shape[-1])
        device, dtype = prefix.device, prefix.dtype
        expert = self.e0core.action_expert
        dit_dim = int(getattr(expert, "raw_action_dim", D_UNIFIED))
        if self.fm_action79 and dit_dim != FM_ACTION_ZH_DIM:
            raise RuntimeError(
                f"fm_action79 requires dense DiT raw_action_dim={FM_ACTION_ZH_DIM}, "
                f"got {dit_dim} (rebuild student; 512-sparse ckpts unsupported)"
            )
        if last == dit_dim:
            # Dense match (78 R2R / 29 GR1 / 512 unified).
            noisy_u = noisy_z.to(device=device, dtype=dtype)
        elif last == FM_ACTION_ZH_DIM and dit_dim == FM_ACTION_ZH_DIM:
            noisy_u = noisy_z.to(device=device, dtype=dtype)
        elif last == int(ze - zs):
            if dit_dim == FM_ACTION_ZH_DIM:
                # Pad sonic-only → dense 78 (hand channels = 0).
                noisy_u = torch.zeros(
                    b, h, FM_ACTION_ZH_DIM, device=device, dtype=dtype
                )
                noisy_u[..., :last] = noisy_z.to(device=device, dtype=dtype)
            else:
                noisy_u = torch.zeros(b, h, D_UNIFIED, device=device, dtype=dtype)
                noisy_u[..., zs:ze] = noisy_z.to(device=device, dtype=dtype)
        elif last == FM_ACTION79_DIM:
            raise RuntimeError(
                "FM-79 (done-in-action) removed; pass z|hand dim "
                f"{FM_ACTION_ZH_DIM}"
            )
        else:
            raise ValueError(
                f"noisy_z dim {last} must match DiT raw_action_dim={dit_dim} "
                f"or sonic {ze - zs} / {FM_ACTION_ZH_DIM}"
            )
        if timestep.ndim == 1:
            t = timestep
        elif timestep.ndim == 2 and tuple(timestep.shape) == (b, h):
            t = timestep
        else:
            raise ValueError(
                f"timestep must be [B] or [B,H]=[{b},{h}], got {tuple(timestep.shape)}"
            )
        want_done = bool(getattr(expert, "enable_done_head", False)) and last in (
            FM_ACTION_ZH_DIM,
            int(ze - zs),
        )
        if want_done and hasattr(expert, "forward_with_done"):
            return expert.forward_with_done(
                noisy_u,
                t,
                ctx,
                mask,
                proprio_tokens=prefix,
                goal_tokens=goal_tokens,
                goal_mask=goal_mask,
                vlm_age=vlm_age,
                offset=offset,
                task_is_nav=task_is_nav,
            )
        vel = self.e0core._predict_velocity(  # noqa: SLF001
            noisy_u,
            t,
            ctx,
            mask,
            proprio_tokens=prefix,
            goal_tokens=goal_tokens,
            goal_mask=goal_mask,
            vlm_age=vlm_age,
            offset=offset,
            task_is_nav=task_is_nav,
        )
        return vel, None

    def _fm_velocity(
        self,
        noisy_z: torch.Tensor,
        timestep: torch.Tensor,
        *,
        prefix: torch.Tensor,
        ctx: torch.Tensor,
        mask: torch.Tensor,
        goal_tokens: torch.Tensor | None,
        goal_mask: torch.Tensor | None,
        vlm_age: torch.Tensor | None,
        offset: torch.Tensor | None,
    ) -> torch.Tensor:
        vel, _ = self._fm_velocity_and_done(
            noisy_z,
            timestep,
            prefix=prefix,
            ctx=ctx,
            mask=mask,
            goal_tokens=goal_tokens,
            goal_mask=goal_mask,
            vlm_age=vlm_age,
            offset=offset,
        )
        return vel

    @torch.no_grad()
    def sample_z(
        self,
        obs_hist: torch.Tensor,
        prompts: list[str] | None = None,
        *,
        lang_ctx: torch.Tensor | None = None,
        lang_mask: torch.Tensor | None = None,
        root_goals: torch.Tensor | None = None,
        root_goal_mask: torch.Tensor | None = None,
        vlm_age: torch.Tensor | None = None,
        offset: torch.Tensor | None = None,
        prev_z: torch.Tensor | None = None,
        inference_delay: int | None = None,
        action_dim: int | None = None,
    ) -> torch.Tensor:
        """Euler denoise from Gaussian. Same lang / goal / proprio / offset every step.

        When ``prev_z`` + ``inference_delay>0`` are set, uses FM RTC prefix denoise
        (freeze first ``d`` steps to ``prev_z`` during the ODE).

        ``action_dim``: ``64`` (sonic), ``78`` (``[z|Dex3]``), or DiT
        ``raw_action_dim`` (e.g. GR1=29). Stashes ``_last_done_logits`` from the
        final denoise step when done_head is on.
        """
        if str(self.e0core.action_head) != "fm" or self.e0core.action_fm is None:
            raise RuntimeError("sample_z requires action_head='fm'")
        dit_dim = int(
            getattr(self.e0core.action_expert, "raw_action_dim", D_UNIFIED)
        )
        if action_dim is not None:
            adim = int(action_dim)
        elif prev_z is not None:
            adim = int(prev_z.shape[-1])
        elif bool(self.fm_action79):
            adim = FM_ACTION_ZH_DIM
        elif dit_dim not in (D_UNIFIED, FM_ACTION_ZH_DIM, SONIC_MOTION_TOKEN_DIM):
            adim = dit_dim
        else:
            adim = SONIC_MOTION_TOKEN_DIM
        allowed = {SONIC_MOTION_TOKEN_DIM, FM_ACTION_ZH_DIM, dit_dim}
        if adim not in allowed:
            raise ValueError(
                f"action_dim must be one of {sorted(allowed)}, got {adim}"
            )
        was_training = bool(self.training)
        self.eval()
        self._last_done_logits = None
        try:
            cond = self._bind_cond(
                obs_hist,
                prompts,
                lang_ctx=lang_ctx,
                lang_mask=lang_mask,
                root_goals=root_goals,
                root_goal_mask=root_goal_mask,
                vlm_age=vlm_age,
                offset=offset,
            )
            b = int(cond["prefix"].shape[0])
            device = cond["prefix"].device
            dtype = cond["prefix"].dtype
            fm = self.e0core.action_fm
            last_done: list[torch.Tensor | None] = [None]
            from e0core.models.task_dual_ffn import resolve_task_is_nav

            task_nav = resolve_task_is_nav(
                batch=b,
                device=device,
                lang_mask=cond["mask"] if lang_ctx is not None else None,
            )

            def _pv(noisy_z: torch.Tensor, t_disc: torch.Tensor) -> torch.Tensor:
                pred, done_logits = self._fm_velocity_and_done(
                    noisy_z,
                    t_disc,
                    prefix=cond["prefix"],
                    ctx=cond["ctx"],
                    mask=cond["mask"],
                    goal_tokens=cond["goal_tokens"],
                    goal_mask=cond["goal_mask"],
                    vlm_age=cond["age"],
                    offset=cond["off"],
                    task_is_nav=task_nav,
                )
                last_done[0] = done_logits
                if adim == FM_ACTION_ZH_DIM or adim == dit_dim:
                    # Dense 78 or general DiT width (e.g. GR1 29): full velocity.
                    return pred
                if int(pred.shape[-1]) == FM_ACTION_ZH_DIM:
                    return pred[..., :SONIC_MOTION_TOKEN_DIM]
                zs, ze = SLICES["sonic_motion_token_64"]
                return pred[..., zs:ze]

            d = 0 if inference_delay is None else int(inference_delay)
            if prev_z is not None and d > 0:
                prev = prev_z.to(device=device, dtype=dtype)
                if prev.ndim == 2:
                    prev = prev.unsqueeze(0)
                if int(prev.shape[0]) == 1 and b > 1:
                    prev = prev.expand(b, -1, -1)
                if tuple(prev.shape[:2]) != (b, self.horizon):
                    raise ValueError(
                        f"prev_z expected [{b},{self.horizon},*], got {tuple(prev.shape)}"
                    )
                if int(prev.shape[-1]) != adim:
                    raise ValueError(
                        f"prev_z last dim {prev.shape[-1]} != action_dim {adim}"
                    )
                out = fm.denoise_euler_rtc_prefix(
                    _pv,
                    prev_actions=prev,
                    inference_delay=d,
                    batch_size=b,
                    seq_len=self.horizon,
                    action_dim=adim,
                    device=device,
                    dtype=dtype,
                    exclude_last_dims=0,
                )
            else:
                out = fm.denoise_euler(
                    _pv,
                    batch_size=b,
                    seq_len=self.horizon,
                    action_dim=adim,
                    device=device,
                    dtype=dtype,
                )
            self._last_done_logits = last_done[0]
            return out
        finally:
            if was_training:
                self.train()

    def infer_numpy(
        self,
        obs_hist: np.ndarray,
        prompt: str | None = None,
        *,
        lang_ctx: np.ndarray | None = None,
        lang_mask: np.ndarray | None = None,
        unified_proprio: np.ndarray | None = None,
        root_goals: np.ndarray | None = None,
        root_goal_mask: np.ndarray | None = None,
        offset: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        del unified_proprio
        h = torch.as_tensor(obs_hist, device=self.e0core.device, dtype=torch.float32)
        if h.ndim == 2:
            h = h.unsqueeze(0)
        kwargs: dict = {}
        if lang_ctx is not None:
            kwargs["lang_ctx"] = torch.as_tensor(
                lang_ctx, device=self.e0core.device, dtype=self.e0core.torch_dtype
            )
            if lang_mask is None:
                raise ValueError("lang_mask required with lang_ctx")
            kwargs["lang_mask"] = torch.as_tensor(
                lang_mask, device=self.e0core.device, dtype=torch.bool
            )
        else:
            kwargs["prompts"] = [prompt or _DEFAULT_PROMPT] * int(h.shape[0])
        if root_goals is not None:
            kwargs["root_goals"] = torch.as_tensor(
                root_goals, device=self.e0core.device, dtype=self.e0core.torch_dtype
            )
        if root_goal_mask is not None:
            kwargs["root_goal_mask"] = torch.as_tensor(
                root_goal_mask, device=self.e0core.device, dtype=torch.bool
            )
        if offset is not None:
            kwargs["offset"] = torch.as_tensor(
                offset, device=self.e0core.device, dtype=torch.long
            )
        elif self.adaln_mode == ADALN_MODE_OFFSET_ONLY:
            kwargs["offset"] = torch.zeros(
                int(h.shape[0]), dtype=torch.long, device=self.e0core.device
            )
        with torch.no_grad():
            if str(self.e0core.action_head) == "fm":
                z = self.sample_z(h, **kwargs)
                q = np.zeros((self.horizon, NUM_G1_BODY_QPOS), dtype=np.float32)
                return z[0].float().cpu().numpy(), q
            z, q, _smpl, _hand = self.forward(h, **kwargs)
        return z[0].float().cpu().numpy(), q[0].float().cpu().numpy()
