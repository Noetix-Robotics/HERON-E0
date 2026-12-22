"""HUMANO fine-tuning with separate body and hand loss metrics."""

from __future__ import annotations

import os

import dataset
import torch
from e0core.training import trainer

SONIC_SUP = 64
GRIP_SUP = 14
SUP_DIM = SONIC_SUP + GRIP_SUP
PROPRIO_LIVE = dataset.PROPRIO_LIVE_DIM
if dataset.ACTION_SUP_DIM != SUP_DIM or PROPRIO_LIVE != 46:
    raise ValueError("HUMANO requires 78 action channels and 46 state channels")

# Keep the sums on device until the main process writes a log record.
_PART_ACC: dict[str, torch.Tensor] = {}
_PART_COUNT = 0
_ACTION_STD: torch.Tensor | None = None
_STD2: torch.Tensor | None = None
_DEFAULT_GRIP_W = f"{SONIC_SUP / GRIP_SUP:.6f}"
_GRIP_W = float(os.environ.get("HERON_E0_GRIPPER_LOSS_WEIGHT", _DEFAULT_GRIP_W))


def _part_add(key: str, value: torch.Tensor) -> None:
    value = value.detach()
    _PART_ACC[key] = _PART_ACC[key] + value if key in _PART_ACC else value


def _loss_metrics() -> dict[str, float]:
    """Return the current window averages, including the legacy field names."""
    global _PART_COUNT
    metrics = {}
    for key, alias in (("sonic", "body"), ("gripper", "hand")):
        for suffix in ("", "_raw"):
            total = _PART_ACC.get(key + suffix)
            mean = total.item() / _PART_COUNT if total is not None and _PART_COUNT else 0.0
            metrics["loss_" + key + suffix] = mean
            metrics["loss_" + alias + suffix] = mean
    metrics["gripper_loss_weight"] = _GRIP_W
    _PART_ACC.clear()
    _PART_COUNT = 0
    return metrics


def _action_std2(device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
    global _STD2
    if _ACTION_STD is None:
        return None
    if _STD2 is None or _STD2.device != device or _STD2.dtype != dtype:
        _STD2 = _ACTION_STD[..., :SUP_DIM].to(device=device, dtype=dtype).reshape(-1).square()
    return _STD2


def configure_recipe():
    global _GRIP_W, _PART_COUNT, _ACTION_STD, _STD2
    _PART_ACC.clear()
    _PART_COUNT = 0
    _ACTION_STD = _STD2 = None
    _GRIP_W = float(os.environ.get("HERON_E0_GRIPPER_LOSS_WEIGHT", _DEFAULT_GRIP_W))
    trainer.ROOT_DEFAULT = dataset.ROOT_DEFAULT
    trainer.HORIZON = dataset.HORIZON
    trainer.QPOS_DIM = PROPRIO_LIVE
    trainer.SONIC_DIM = SUP_DIM
    trainer.MIXES = (dataset.MIX,)
    trainer.FUTURE_GOAL_SLOTS = dataset.FUTURE_GOAL_SLOTS
    trainer.FUTURE_GOAL_DIM = dataset.FUTURE_GOAL_DIM
    trainer.load_index = dataset.load_index
    trainer.ActionWindows = dataset.HumanoWindows
    trainer.collate_windows = dataset.collate_windows

    def _pad(x: torch.Tensor, width: int, padded: int) -> torch.Tensor:
        if x.shape[-1] == padded:
            return x
        if x.shape[-1] != width:
            raise ValueError(f"Expected width {width} or {padded}, got {x.shape[-1]}")
        out = x.new_zeros(*x.shape[:-1], padded)
        out[..., :width] = x
        return out

    def _pad_action(z: torch.Tensor, action_dim: int = trainer.ACTION_DIM) -> torch.Tensor:
        return _pad(z, SUP_DIM, action_dim)

    def _pad_body_state(qpos: torch.Tensor, dim: int = trainer.BODY_STATE_DIM) -> torch.Tensor:
        return _pad(qpos, PROPRIO_LIVE, dim)

    def _norm_tensors(index, device: torch.device) -> dict[str, torch.Tensor]:
        global _ACTION_STD, _STD2

        def _t(arr) -> torch.Tensor:
            return torch.as_tensor(arr, device=device, dtype=torch.float32)

        body_dim = int(trainer.BODY_STATE_DIM)
        q_mean = torch.zeros(body_dim, device=device, dtype=torch.float32)
        q_std = torch.ones(body_dim, device=device, dtype=torch.float32)
        src_mean = _t(index.qpos_mean).reshape(-1)
        src_std = _t(index.qpos_std).reshape(-1)
        if int(src_mean.numel()) != PROPRIO_LIVE or int(src_std.numel()) != PROPRIO_LIVE:
            raise ValueError(
                f"FT proprio stats want dim {PROPRIO_LIVE} "
                f"(body29|hands14|gravity3), got mean={tuple(src_mean.shape)} std={tuple(src_std.shape)}"
            )
        q_mean[:PROPRIO_LIVE] = src_mean
        q_std[:PROPRIO_LIVE] = src_std
        out = {
            "qpos_mean": q_mean.view(1, 1, -1),
            "qpos_std": q_std.view(1, 1, -1),
            "sonic_mean": _t(index.sonic_mean).view(1, 1, -1),
            "sonic_std": _t(index.sonic_std).view(1, 1, -1),
        }
        if out["sonic_mean"].numel() != SUP_DIM or out["sonic_std"].numel() != SUP_DIM:
            raise ValueError(f"Expected {SUP_DIM} action means and standard deviations")
        _ACTION_STD = out["sonic_std"]
        _STD2 = None
        return out

    def _supervised_mse(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        global _PART_COUNT
        err2 = (pred[..., :SUP_DIM].float() - target[..., :SUP_DIM].float()).square()
        per_dim = err2.reshape(-1, SUP_DIM).mean(dim=0)  # [78]
        loss_sonic = per_dim[:SONIC_SUP].mean()
        loss_grip = per_dim[SONIC_SUP:].mean()
        # The default weight balances 64 body channels against 14 hand channels.
        if _GRIP_W == 1.0:
            loss = per_dim.mean()
        else:
            w_sum = float(SONIC_SUP) + float(_GRIP_W) * float(GRIP_SUP)
            loss = (
                float(SONIC_SUP) * loss_sonic + float(_GRIP_W) * float(GRIP_SUP) * loss_grip
            ) / w_sum

        # Report raw MSE separately without changing the gradient.
        s2 = _action_std2(per_dim.device, per_dim.dtype)
        if s2 is not None:
            raw_dim = per_dim.detach() * s2
            _part_add("sonic_raw", raw_dim[:SONIC_SUP].mean())
            _part_add("gripper_raw", raw_dim[SONIC_SUP:].mean())
        else:
            _part_add("sonic_raw", loss_sonic)
            _part_add("gripper_raw", loss_grip)

        _part_add("sonic", loss_sonic)
        _part_add("gripper", loss_grip)
        _PART_COUNT += 1
        return loss

    def _normalize(qpos: torch.Tensor, sonic: torch.Tensor, stats: dict[str, torch.Tensor]):
        # Body 64 = z-score(body29|hands14|gravity3) + reserved zeros. Action: 78-d joint z-score.
        if int(sonic.shape[-1]) != SUP_DIM:
            raise ValueError(f"FT action width want {SUP_DIM}, got {sonic.shape[-1]}")
        if int(qpos.shape[-1]) != int(trainer.BODY_STATE_DIM):
            raise ValueError(
                f"FT body-state width want {trainer.BODY_STATE_DIM}, got {qpos.shape[-1]}"
            )
        q = (qpos - stats["qpos_mean"]) / stats["qpos_std"]
        z = (sonic - stats["sonic_mean"]) / stats["sonic_std"]
        return q, z

    def _batch_per_sample_mse(pred, target, *, batch_size, r_rep):
        err = (pred[..., :SUP_DIM].float() - target[..., :SUP_DIM].float()).square()
        # mean over horizon+dims, then undo repeat — one CPU sync via tolist().
        per = err.reshape(int(r_rep), int(batch_size), -1).mean(dim=(0, 2))
        return per.detach().cpu().tolist()

    trainer._pad_action = _pad_action
    trainer._pad_body_state = _pad_body_state
    trainer._norm_tensors = _norm_tensors
    trainer._supervised_mse = _supervised_mse
    trainer._normalize = _normalize
    trainer._batch_per_sample_mse = _batch_per_sample_mse
    return trainer


def main() -> None:
    os.environ.setdefault("HERON_E0_STRUCTURED_ROUTES", "0")
    os.environ.setdefault("HERON_E0_PRETRAIN_STATE_DROPOUT", "0")
    os.environ.setdefault("HERON_E0_ADALN_MODE", "none")
    os.environ.setdefault("HERON_E0_ACTION_DIM", "256")
    os.environ.setdefault("HERON_E0_VLM_TRAIN_MODE", "freeze")
    os.environ.setdefault("HERON_E0_GRIPPER_LOSS_WEIGHT", _DEFAULT_GRIP_W)
    configure_recipe()
    print(
        f"[finetune] gripper_loss_weight={_GRIP_W} "
        f"(normalized backward; denorm sonic/hand MSE logged for plots)",
        flush=True,
    )
    args = trainer._parse_args()
    if args.vlm_path != str(dataset.VLM_MODEL):
        print(f"vlm_path={args.vlm_path} (default package expects {dataset.VLM_MODEL})", flush=True)
    trainer.train(args, extra_metrics=_loss_metrics)


if __name__ == "__main__":
    main()
