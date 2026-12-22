"""Encode live processor outputs through the frozen version 2 VLM on every batch."""

import os
import warnings

import torch


def sanitize_context(context: torch.Tensor) -> torch.Tensor:
    """Keep the training and serving replacement value consistent."""
    if not torch.isfinite(context.detach()).all():
        warnings.warn("Replaced non-finite VLM features with zeros", RuntimeWarning, stacklevel=2)
    return torch.nan_to_num(context, nan=0.0, posinf=0.0, neginf=0.0)


def encode_cached_inputs(student, inputs):
    if not student.e0core.uses_vlm_tower():
        raise RuntimeError("A Qwen VLM tower is required")
    device = next(student.parameters()).device
    batch = {k: v.to(device=device, non_blocking=True) for k, v in inputs.items()}
    batch["pixel_values"] = batch["pixel_values"].float()
    train_vlm = bool(student.training) and student.vlm_train_mode() in ("full", "lora")
    # The action head needs to save frozen features for backward.
    with torch.enable_grad() if train_vlm else torch.no_grad():
        context, mask = student.e0core.vlm_tower.extract_action_context(
            batch["input_ids"],
            batch["attention_mask"],
            batch["pixel_values"],
            batch["image_grid_thw"],
            batch.get("mm_token_type_ids"),
        )
        context = sanitize_context(context.to(dtype=student.e0core.torch_dtype))
        scale = os.environ.get("HERON_E0_VLM_FRAME_CTX_SCALE", "").strip()
        if scale:
            context = context * float(scale)
        if not train_vlm:
            context = context.detach()
            mask = mask.detach()
    student._live_v2_calls = getattr(student, "_live_v2_calls", 0) + 1
    student._last_vlm_batch = batch
    return context, mask
