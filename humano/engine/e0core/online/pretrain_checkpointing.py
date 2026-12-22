"""Transactional distributed training checkpoints (all ranks must participate)."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import torch


def atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_weights(payload: dict, path: Path, latest: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    link = latest.with_name(latest.name + ".tmp")
    link.unlink(missing_ok=True)
    # Same filesystem: avoid writing a second 20 GB copy.
    os.link(path, link)
    os.replace(link, latest)


def read_resume_metadata(path: str, weights_only: bool = False) -> dict:
    if not path:
        return {"step": 0, "mode": "fresh"}
    p = Path(path)
    if weights_only:
        ckpt = torch.load(p, map_location="cpu", mmap=True, weights_only=True)
        if "student" not in ckpt or "step" not in ckpt:
            raise ValueError("Expected a pretraining weights checkpoint with student and step")
        return {k: v for k, v in ckpt.items() if k != "student"} | {"mode": "weights_only"}
    marker = p / "complete.json"
    if not marker.is_file() or p.name.endswith(".incomplete"):
        raise ValueError(f"Incomplete training checkpoint: {p}")
    meta = json.loads(marker.read_text())
    if meta.get("format_version") != 1:
        raise ValueError("Unsupported training checkpoint format")
    return meta | {"mode": "full_state"}


def validate_resume(meta: dict, expected: dict) -> None:
    if meta["mode"] != "full_state":
        return
    # Intentional recipe/index growth (e.g. native-t2m no-vision restore) keeps
    # optimizer moments but changes epoch length / index fingerprint.
    allow_index_drift = os.environ.get("HERON_E0_RESUME_ALLOW_INDEX_DRIFT", "").strip() in {
        "1",
        "true",
        "True",
        "yes",
        "YES",
    }
    # mix: allow swapping corpus while keeping optimizer moments.
    soft_keys = {"index_sha256", "max_train_steps", "mix"} if allow_index_drift else set()
    for key, value in expected.items():
        if meta.get(key) != value:
            if key in soft_keys:
                import logging

                logging.getLogger(__name__).warning(
                    "full-state resume %s differs (allowed by HERON_E0_RESUME_ALLOW_INDEX_DRIFT): "
                    "saved=%r requested=%r",
                    key,
                    meta.get(key),
                    value,
                )
                continue
            raise ValueError(f"Resume mismatch {key}: saved={meta.get(key)!r}, requested={value!r}")


def seek_scheduler(scheduler, step: int) -> None:
    """Restore LR position for legacy weights; optimizer moments remain fresh."""
    scheduler.last_epoch = int(step)
    values = [base * fn(step) for base, fn in zip(scheduler.base_lrs, scheduler.lr_lambdas)]
    for group, value in zip(scheduler.optimizer.param_groups, values):
        group["lr"] = value
    scheduler._last_lr = values
    scheduler._step_count = int(step) + 1


def save_training_state(accelerator, out: Path, step: int, metadata: dict, keep: int = 2) -> Path:
    root = out / "training_states"
    target = root / f"step_{step:09d}"
    pending = root / (target.name + ".incomplete")
    if accelerator.is_main_process:
        root.mkdir(parents=True, exist_ok=True)
        if target.exists() or pending.exists():
            raise FileExistsError(f"Refusing checkpoint overwrite: {target}")
        pending.mkdir()
    accelerator.wait_for_everyone()
    accelerator.save_state(str(pending))
    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        # All model/optimizer shards and per-rank RNG files are now closed.
        atomic_json(pending / "complete.json", {**metadata, "step": step, "format_version": 1})
        os.replace(pending, target)
        atomic_json(root / "latest.json", {"path": target.name, "step": step})
        complete = sorted(p for p in root.glob("step_*")
                          if p.is_dir() and (p / "complete.json").is_file()
                          and not p.name.endswith(".incomplete"))
        for old in complete[:-max(2, int(keep))]:
            if old.parent.resolve() != root.resolve() or old.is_symlink():
                raise RuntimeError(f"Unsafe retention path: {old}")
            shutil.rmtree(old)
    accelerator.wait_for_everyone()
    return target
