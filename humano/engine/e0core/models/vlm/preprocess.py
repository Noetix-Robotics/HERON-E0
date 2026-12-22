"""Qwen3-VL input preprocessing aligned with Psi0 Psi0ModelTransform."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence

QWEN_VL_IMAGE_PATCH_SIZE = 16

try:
    from qwen_vl_utils import process_vision_info
except ImportError as exc:  # pragma: no cover
    process_vision_info = None  # type: ignore[assignment]
    _QWEN_VL_UTILS_ERROR = exc
else:
    _QWEN_VL_UTILS_ERROR = None

# Psi0 `augmentation.ColorJitter` defaults (finetune-simple-psi0.sh uses img_aug).
PSI0_COLOR_JITTER = {
    "brightness": 0.2,
    "contrast": (0.8, 1.2),
    "saturation": (0.8, 1.2),
    "hue": 0.05,
}

# Dual-view chat prefixes (order = ego, then chest-forward).
# Disk key ``observation.images.left_wrist`` is a misnomer: chest-mounted forward cam.
VIEW_LABELS = ("Ego view:", "Chest forward view:")
CHEST_FORWARD_DISK_KEY = "observation.images.left_wrist"
CHEST_FORWARD_BATCH_KEY = "chest_forward"


def dual_view_vlm_labels(vlm_video_delta_indices: Sequence[int] | None = None) -> tuple[str, ...]:
    """Labels for Qwen content: T=1 → gold dual; T>1 → time-outer × view-inner (GR00T order)."""
    if vlm_video_delta_indices is None:
        return VIEW_LABELS
    deltas = [int(d) for d in vlm_video_delta_indices]
    if len(deltas) <= 1:
        return VIEW_LABELS
    labels: list[str] = []
    for d in deltas:
        for base in VIEW_LABELS:
            name = base[:-1] if base.endswith(":") else base
            if d == 0:
                labels.append(f"{name}:")
            else:
                labels.append(f"{name} (t{d}):")
    return tuple(labels)


def _require_qwen_vl_utils():
    if process_vision_info is None:
        raise ImportError(
            "qwen_vl_utils is required for Qwen3-VL; install with `pip install qwen-vl-utils`."
        ) from _QWEN_VL_UTILS_ERROR


def _v2():
    try:
        from torchvision.transforms import v2
    except ImportError:  # pragma: no cover
        from torchvision import transforms as v2  # type: ignore
    return v2


def make_psi0_vlm_image_transform(
    size: Tuple[int, int],
    *,
    img_aug: bool = False,
    training: bool = True,
):
    """Psi0 ``Psi0ModelTransform``: Resize(NEAREST) → CenterCrop → optional ColorJitter."""
    v2 = _v2()
    h, w = int(size[0]), int(size[1])
    ops = [
        v2.Resize((h, w), interpolation=v2.InterpolationMode.NEAREST),
        v2.CenterCrop((h, w)),
    ]
    if img_aug and training:
        ops.append(v2.ColorJitter(**PSI0_COLOR_JITTER))
    return v2.Compose(ops)


def tensor_frame_to_pil(frame: torch.Tensor) -> Image.Image:
    """Convert ``[C,H,W]`` float ``[0,1]`` to RGB PIL (Psi0 repacker output range)."""
    if frame.ndim != 3:
        raise ValueError(f"Expected [C,H,W], got {tuple(frame.shape)}")
    arr = (frame.detach().float().clamp(0, 1) * 255.0).byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


def preprocess_frame_for_vlm(
    frame: torch.Tensor,
    transform,
    *,
    vlm_image_size: Tuple[int, int] | None = None,
    img_aug: bool = False,
) -> Image.Image:
    """Apply Psi0 spatial transform on a single frame (always Resize NEAREST + CenterCrop)."""
    del vlm_image_size, img_aug  # kept for call-site compatibility
    return transform(tensor_frame_to_pil(frame))


def preprocess_frames_batch_for_vlm(
    frames: torch.Tensor,
    transform,
) -> List[Image.Image]:
    """Batched frame → PIL list; transform matches ``preprocess_frame_for_vlm``."""
    if frames.ndim == 3:
        frames = frames.unsqueeze(0)
    if frames.ndim != 4:
        raise ValueError(f"Expected [B,C,H,W], got {tuple(frames.shape)}")
    arr = (
        frames.detach().float().clamp(0, 1).mul(255.0).byte().permute(0, 2, 3, 1).cpu().numpy()
    )
    pils = [Image.fromarray(arr[i]) for i in range(int(arr.shape[0]))]
    workers = _vlm_tokenize_workers()
    if workers > 1 and len(pils) > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=min(workers, len(pils))) as pool:
            return list(pool.map(transform, pils))
    return [transform(pil) for pil in pils]


def preprocess_hwc_uint8_for_vlm(hwc: np.ndarray, transform) -> Image.Image:
    """Deploy fast path: uint8 HWC numpy → PIL → resize/crop (no GPU roundtrip)."""
    arr = np.ascontiguousarray(hwc, dtype=np.uint8)
    if arr.ndim != 3 or int(arr.shape[2]) != 3:
        raise ValueError(f"expected HWC RGB uint8, got {arr.shape}")
    return transform(Image.fromarray(arr))


@dataclass(frozen=True)
class _UniformInstructionKey:
    instruction: str
    num_views: int


# process-global; single-task datasets reuse chat template + token layout.
_UNIFORM_CHAT_TEXT: dict[tuple[int, _UniformInstructionKey], str] = {}


def _chat_text_cache_key(processor, instruction: str, num_views: int) -> tuple[int, _UniformInstructionKey]:
    return (id(processor), _UniformInstructionKey(instruction, int(num_views)))


def get_cached_chat_text(processor, instruction: str, num_views: int) -> str | None:
    return _UNIFORM_CHAT_TEXT.get(_chat_text_cache_key(processor, instruction, num_views))


def _apply_vision_chat_template(processor, messages: list[dict[str, Any]] | Any) -> str:
    """Qwen3-VL multi-image: ``add_vision_id=True`` → Picture 1:/Picture 2: prefixes."""
    return processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        add_vision_id=True,
    )


def _vlm_messages(
    images: Sequence[Image.Image],
    instruction: str,
    *,
    labels: Sequence[str] | None = None,
) -> list[list[dict[str, Any]]]:
    """Build user turn: labeled views then instruction (ego → chest-forward)."""
    view_labels = tuple(labels) if labels is not None else VIEW_LABELS
    content: list[dict[str, Any]] = []
    for i, img in enumerate(images):
        label = view_labels[i] if i < len(view_labels) else f"View {i + 1}:"
        content.append({"type": "text", "text": label})
        content.append({"type": "image", "image": img})
    content.append({"type": "text", "text": instruction})
    return [[{"role": "user", "content": content}]]


def _text_only_vlm_messages(instruction: str) -> list[list[dict[str, Any]]]:
    return [[{"role": "user", "content": [{"type": "text", "text": instruction}]}]]


def _build_batch_conversations(
    images: Sequence[Sequence[Image.Image]],
    instructions: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
) -> list[list[dict[str, Any]]]:
    """starVLA-style: one conversation (user turn) per batch row."""
    return [
        _vlm_messages(imgs, instr, labels=labels)[0]
        for imgs, instr in zip(images, instructions)
    ]


def _build_text_only_conversations(instructions: Sequence[str]) -> list[list[dict[str, Any]]]:
    return [_text_only_vlm_messages(normalize_vlm_instruction(i))[0] for i in instructions]


def _processor_batch_to_dict(batch: Any) -> Dict[str, torch.Tensor]:
    if hasattr(batch, "items"):
        return {k: v for k, v in batch.items() if torch.is_tensor(v)}
    raise TypeError(f"expected mapping or BatchFeature, got {type(batch)}")


def _trim_vlm_batch(
    batch: Dict[str, torch.Tensor],
    *,
    model_max_length: int | None,
    keep_keys: set[str] | None = None,
) -> Dict[str, torch.Tensor]:
    if keep_keys is None:
        keep_keys = {
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_grid_thw",
            "mm_token_type_ids",
        }
    out = {k: batch[k] for k in keep_keys if k in batch and batch[k] is not None}
    if model_max_length is not None and "input_ids" in out:
        ml = int(model_max_length)
        out["input_ids"] = out["input_ids"][:, :ml]
        if "attention_mask" in out:
            out["attention_mask"] = out["attention_mask"][:, :ml]
        if "mm_token_type_ids" in out:
            out["mm_token_type_ids"] = out["mm_token_type_ids"][:, :ml]
    return out


def _batch_tokenize_via_process_vision_info(
    processor,
    conversations: Sequence[list[dict[str, Any]]],
) -> Dict[str, torch.Tensor]:
    """starVLA Qwen2.5 path: one ``process_vision_info`` + one ``processor`` call."""
    _require_qwen_vl_utils()
    messages = list(conversations)
    texts = [_apply_vision_chat_template(processor, m) for m in messages]
    image_inputs, video_inputs = process_vision_info(
        messages, image_patch_size=QWEN_VL_IMAGE_PATCH_SIZE
    )
    batch = processor(
        text=texts,
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    return _processor_batch_to_dict(batch)


def _maybe_stack_batch_pixel_values(batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """HF batch processor returns flat ``[N_patches,D]``; stack to ``[B,P,D]`` for HeronE0 collate compat."""
    pv = batch.get("pixel_values")
    grid = batch.get("image_grid_thw")
    ids = batch.get("input_ids")
    if pv is None or grid is None or ids is None or pv.ndim != 2:
        return batch
    batch_size = int(ids.shape[0])
    grid_rows = int(grid.shape[0])
    if grid_rows % batch_size != 0:
        return batch
    imgs_per = grid_rows // batch_size
    total_patches = int(pv.shape[0])
    if total_patches % grid_rows != 0:
        return batch
    patches_per_image = total_patches // grid_rows
    patches_per_sample = patches_per_image * imgs_per
    if patches_per_sample * batch_size != total_patches:
        return batch
    batch["pixel_values"] = pv.reshape(batch_size, patches_per_sample, pv.shape[-1])
    return batch


def batch_tokenize_vlm_conversations(
    processor,
    conversations: Sequence[list[dict[str, Any]]],
    *,
    model_max_length: int | None = None,
    keep_keys: set[str] | None = None,
) -> Dict[str, torch.Tensor]:
    """Tokenize a batch of Qwen-VL conversations (starVLA ``build_qwenvl_inputs``)."""
    if not conversations:
        raise ValueError("conversations must be non-empty")
    batch = _batch_tokenize_via_process_vision_info(processor, conversations)
    batch = _maybe_stack_batch_pixel_values(batch)
    return _trim_vlm_batch(batch, model_max_length=model_max_length, keep_keys=keep_keys)


def build_qwenvl_inputs_single(
    processor,
    images: Sequence[Image.Image],
    instruction: str,
    *,
    chat_text: str | None = None,
) -> Dict[str, torch.Tensor]:
    """Match Psi0 ``Psi0ModelTransform.build_qwenvl_inputs`` (single sample)."""
    _require_qwen_vl_utils()
    instruction = normalize_vlm_instruction(instruction)
    messages = _vlm_messages(images, instruction)
    if chat_text is None:
        texts = [_apply_vision_chat_template(processor, m) for m in messages]
    else:
        texts = [chat_text]
    image_inputs, video_inputs = process_vision_info(
        messages, image_patch_size=QWEN_VL_IMAGE_PATCH_SIZE
    )
    return processor(
        text=texts,
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )


def _processor_tokenizer(processor):
    return getattr(processor, "tokenizer", processor)


def _processor_pad_token_id(processor) -> int:
    tok = _processor_tokenizer(processor)
    pad_id = getattr(tok, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tok, "eos_token_id", 0)
    return int(pad_id)


def normalize_vlm_instruction(instruction: str) -> str:
    """Normalize instruction before Qwen chat template.

    Psi0 default: lowercase. starVLA QwenGR00T / GR1: keep case
    (``HERON_E0_VLM_LOWERCASE=0``).
    """
    import os

    text = str(instruction).strip()
    raw = str(os.environ.get("HERON_E0_VLM_LOWERCASE", "1")).strip().lower()
    if raw in ("0", "false", "no", "off"):
        return text
    return text.lower()


def _token_rows_identical(items: List[Dict[str, torch.Tensor]]) -> bool:
    ids0 = items[0]["input_ids"]
    if ids0.ndim == 2:
        ids0 = ids0.squeeze(0)
    for x in items[1:]:
        ids = x["input_ids"]
        if ids.ndim == 2:
            ids = ids.squeeze(0)
        if not torch.equal(ids0, ids):
            return False
    return True


def collate_vlm_inputs(
    items: List[Dict[str, torch.Tensor]],
    *,
    pad_token_id: int,
    model_max_length: int | None = None,
    uniform_tokens: bool = False,
    keep_keys: set[str] | None = None,
) -> Dict[str, torch.Tensor]:
    """Pad token sequences like Psi0 ``PaddedCollatorForTogether``."""
    if not items:
        raise ValueError("items must be non-empty")
    if keep_keys is None:
        keep_keys = {
            "input_ids",
            "attention_mask",
            "pixel_values",
            "image_grid_thw",
            "mm_token_type_ids",
        }
    if len(items) == 1:
        out = {k: v for k, v in items[0].items() if k in keep_keys}
        if out["input_ids"].ndim == 1:
            out = {k: v.unsqueeze(0) if torch.is_tensor(v) else v for k, v in out.items()}
        return out

    batch_size = len(items)
    if uniform_tokens and _token_rows_identical(items):
        ids = items[0]["input_ids"]
        if ids.ndim == 2:
            ids = ids.squeeze(0)
        if model_max_length is not None:
            ids = ids[: int(model_max_length)]
        input_ids = ids.unsqueeze(0).expand(batch_size, -1)
        attn = items[0]["attention_mask"]
        if attn.ndim == 2:
            attn = attn.squeeze(0)
        if model_max_length is not None:
            attn = attn[: int(model_max_length)]
        attention_mask = attn.unsqueeze(0).expand(batch_size, -1)
        mm_token_type_ids = None
        if items[0].get("mm_token_type_ids") is not None:
            mm = items[0]["mm_token_type_ids"]
            if mm.ndim == 2:
                mm = mm.squeeze(0)
            if model_max_length is not None:
                mm = mm[: int(model_max_length)]
            mm_token_type_ids = mm.unsqueeze(0).expand(batch_size, -1)
    else:
        input_ids = [
            x["input_ids"].squeeze(0) if x["input_ids"].ndim == 2 else x["input_ids"]
            for x in items
        ]
        input_ids = pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)
        if model_max_length is not None:
            input_ids = input_ids[:, : int(model_max_length)]
        attention_mask = input_ids.ne(pad_token_id)

        mm_token_type_ids = None
        if items[0].get("mm_token_type_ids") is not None:
            mm_rows = [
                x["mm_token_type_ids"].squeeze(0)
                if x["mm_token_type_ids"].ndim == 2
                else x["mm_token_type_ids"]
                for x in items
            ]
            mm_token_type_ids = pad_sequence(mm_rows, batch_first=True, padding_value=0)
            if model_max_length is not None:
                mm_token_type_ids = mm_token_type_ids[:, : int(model_max_length)]

    out = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
    }
    if "pixel_values" in keep_keys:
        pixel_values = [x["pixel_values"] for x in items]
        if isinstance(pixel_values[0], torch.Tensor):
            pixel_values = torch.stack(pixel_values)
        else:
            pixel_values = {k: torch.stack([pv[k] for pv in pixel_values]) for k in pixel_values[0]}
        out["pixel_values"] = pixel_values

    if "image_grid_thw" in keep_keys:
        grid_rows = []
        for x in items:
            grid = x["image_grid_thw"]
            if grid.ndim == 3 and grid.shape[0] == 1:
                grid = grid.squeeze(0)
            grid_rows.append(grid.reshape(-1, 3))
        out["image_grid_thw"] = torch.cat(grid_rows, dim=0)

    if mm_token_type_ids is not None:
        out["mm_token_type_ids"] = mm_token_type_ids
    return out


def vlm_images_per_sample(vlm_inputs: Dict[str, torch.Tensor]) -> int:
    """Images (views) per batch row in collated ``image_grid_thw`` / ``pixel_values``."""
    batch_size = int(vlm_inputs["input_ids"].shape[0])
    total_rows = int(vlm_inputs["image_grid_thw"].shape[0])
    if total_rows % batch_size != 0:
        raise ValueError(
            f"image_grid_thw rows {total_rows} not divisible by batch {batch_size}"
        )
    return total_rows // batch_size


def slice_vlm_batch_indices(
    vlm_inputs: Dict[str, torch.Tensor],
    indices: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    """Select batch rows; keeps ``pixel_values`` / ``image_grid_thw`` aligned."""
    idx = indices.to(dtype=torch.long)
    out: Dict[str, torch.Tensor] = {
        "input_ids": vlm_inputs["input_ids"].index_select(0, idx),
        "attention_mask": vlm_inputs["attention_mask"].index_select(0, idx),
    }
    if "pixel_values" in vlm_inputs and "image_grid_thw" in vlm_inputs:
        imgs_per = vlm_images_per_sample(vlm_inputs)
        batch_size = int(vlm_inputs["input_ids"].shape[0])
        grid_idx = torch.cat(
            [torch.arange(i * imgs_per, (i + 1) * imgs_per, dtype=torch.long) for i in idx.tolist()]
        )
        grid_dev = vlm_inputs["image_grid_thw"].device
        out["image_grid_thw"] = vlm_inputs["image_grid_thw"].index_select(
            0, grid_idx.to(grid_dev)
        )
        pixel_values = vlm_inputs["pixel_values"]
        if isinstance(pixel_values, torch.Tensor):
            # Qwen3 collate: dim0 is batch; each row already packs all views' patches.
            if int(pixel_values.shape[0]) == batch_size:
                out["pixel_values"] = pixel_values.index_select(0, idx.to(pixel_values.device))
            elif int(pixel_values.shape[0]) == int(vlm_inputs["image_grid_thw"].shape[0]):
                out["pixel_values"] = pixel_values.index_select(
                    0, grid_idx.to(pixel_values.device)
                )
            else:
                raise ValueError(
                    "pixel_values dim0 must match batch size or image_grid_thw rows: "
                    f"{int(pixel_values.shape[0])} vs batch={batch_size} "
                    f"grid={int(vlm_inputs['image_grid_thw'].shape[0])}"
                )
        else:
            raise TypeError("Dict pixel_values batch slicing not implemented")
    if vlm_inputs.get("mm_token_type_ids") is not None:
        out["mm_token_type_ids"] = vlm_inputs["mm_token_type_ids"].index_select(0, idx)
    return out


def merge_action_context_batches(
    batch_size: int,
    groups: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    *,
    hidden_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scatter variable-length VLM hidden states back into a padded batch."""
    max_seq = max(int(hidden.shape[1]) for _, hidden, _ in groups)
    hidden = torch.zeros(batch_size, max_seq, hidden_dim, device=device, dtype=dtype)
    mask = torch.zeros(batch_size, max_seq, device=device, dtype=torch.bool)
    for batch_idx, ctx, ctx_mask in groups:
        seq = int(ctx.shape[1])
        hidden[batch_idx, :seq] = ctx
        mask[batch_idx, :seq] = ctx_mask.to(dtype=torch.bool)
    return hidden, mask


def build_text_only_vlm_chat_inputs(
    processor,
    instructions: Sequence[str],
    *,
    model_max_length: int | None = None,
) -> Dict[str, torch.Tensor]:
    """Qwen3-VL text-only path: one batched ``processor`` call (starVLA Qwen2.5 style)."""
    conversations = _build_text_only_conversations(instructions)
    normed = [normalize_vlm_instruction(i) for i in instructions]
    uniform = len(set(normed)) == 1
    chat_text: str | None = None
    if uniform and len(normed) > 0:
        key = (id(processor), _UniformInstructionKey(normed[0], 0))
        chat_text = _UNIFORM_CHAT_TEXT.get(key)
        if chat_text is None:
            chat_text = processor.apply_chat_template(
                conversations[0],
                tokenize=False,
                add_generation_prompt=True,
            )
            _UNIFORM_CHAT_TEXT[key] = chat_text
    if chat_text is not None:
        texts = [chat_text] * len(conversations)
    else:
        texts = [
            processor.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
            for m in conversations
        ]
    batch = _processor_batch_to_dict(
        processor(text=texts, padding=True, return_tensors="pt")
    )
    keep_keys = {"input_ids", "attention_mask", "mm_token_type_ids"}
    return _trim_vlm_batch(batch, model_max_length=model_max_length, keep_keys=keep_keys)


def _vlm_tokenize_workers() -> int:
    import os

    raw = os.environ.get("HERON_E0_VLM_TOKENIZE_WORKERS", "8")
    try:
        return max(0, int(raw))
    except ValueError:
        return 8


def build_vlm_chat_inputs(
    processor,
    images: Sequence[Sequence[Image.Image]],
    instructions: Sequence[str],
    *,
    model_max_length: int | None = None,
    tokenize_workers: int | None = None,
    labels: Sequence[str] | None = None,
) -> Dict[str, torch.Tensor]:
    """Build batched Qwen3-VL tensors (starVLA batch ``apply_chat_template`` path)."""
    del tokenize_workers  # legacy arg; batch path replaces per-sample workers
    if len(images) != len(instructions):
        raise ValueError("images and instructions must have the same batch size")
    conversations = _build_batch_conversations(images, instructions, labels=labels)
    return batch_tokenize_vlm_conversations(
        processor,
        conversations,
        model_max_length=model_max_length,
    )


def build_vlm_inputs_from_pixel_batch(
    processor,
    pixel: torch.Tensor,
    instructions: Sequence[str],
    *,
    vlm_image_size: Tuple[int, int],
    frame_index: int = 0,
    img_aug: bool = False,
    training: bool = True,
    model_max_length: int | None = None,
    transform=None,
    chest_pixel: torch.Tensor | None = None,
    wrist_pixel: torch.Tensor | None = None,
    vlm_video_delta_indices: Sequence[int] | None = None,
) -> Dict[str, torch.Tensor]:
    """Resize/crop observation frame(s) Psi0-style, then tokenize with Qwen3-VL processor.

    ``chest_pixel`` is the second view (disk key often ``left_wrist``, actually chest-forward).
    ``wrist_pixel`` is a deprecated alias for ``chest_pixel``.

    When ``vlm_video_delta_indices`` has length > 1 (or ``pixel`` has T>1 with hist
    packing), images are ordered time-outer × view-inner: past_ego, past_chest, …, cur.
    Default T=1 keeps gold dual labels.
    """
    if chest_pixel is None:
        chest_pixel = wrist_pixel
    if pixel.ndim == 6:
        if pixel.shape[1] < 1:
            raise ValueError(f"Expected at least one camera in pixel batch, got {tuple(pixel.shape)}")
        if chest_pixel is None and pixel.shape[1] >= 2:
            chest_pixel = pixel[:, 1]
        pixel = pixel[:, 0]
    if pixel.ndim != 5:
        raise ValueError(f"Expected [B,T,C,H,W], got {tuple(pixel.shape)}")

    if transform is None:
        transform = make_psi0_vlm_image_transform(
            vlm_image_size,
            img_aug=img_aug,
            training=training,
        )

    use_hist = (
        vlm_video_delta_indices is not None and len(list(vlm_video_delta_indices)) > 1
    )

    if not use_hist:
        idx = int(frame_index)
        if idx < 0:
            idx = pixel.shape[1] + idx
        if idx < 0 or idx >= pixel.shape[1]:
            raise ValueError(
                f"frame_index {frame_index} out of range for T={pixel.shape[1]}"
            )
        if chest_pixel is not None:
            if chest_pixel.ndim != 5:
                raise ValueError(
                    f"Expected chest_pixel [B,T,C,H,W], got {tuple(chest_pixel.shape)}"
                )
            if chest_pixel.shape[0] != pixel.shape[0] or chest_pixel.shape[1] != pixel.shape[1]:
                raise ValueError(
                    "chest_pixel batch/time dims must match pixel: "
                    f"{tuple(chest_pixel.shape)} vs {tuple(pixel.shape)}"
                )
        main_pils = preprocess_frames_batch_for_vlm(pixel[:, idx], transform)
        chest_pils: List[Image.Image] | None = None
        if chest_pixel is not None:
            chest_pils = preprocess_frames_batch_for_vlm(chest_pixel[:, idx], transform)
        images: List[List[Image.Image]] = []
        for b, main_pil in enumerate(main_pils):
            view_pils = [main_pil]
            if chest_pils is not None:
                view_pils.append(chest_pils[b])
            images.append(view_pils)
        return build_vlm_chat_inputs(
            processor,
            images,
            instructions,
            model_max_length=model_max_length,
            labels=VIEW_LABELS,
        )

    # History: use full T; order = time-outer, view-inner (GR00T).
    deltas = [int(d) for d in vlm_video_delta_indices]  # type: ignore[arg-type]
    t_len = int(pixel.shape[1])
    if t_len != len(deltas):
        raise ValueError(
            f"pixel T={t_len} must equal len(vlm_video_delta_indices)={len(deltas)}"
        )
    if chest_pixel is not None:
        if chest_pixel.ndim != 5:
            raise ValueError(f"Expected chest_pixel [B,T,C,H,W], got {tuple(chest_pixel.shape)}")
        if chest_pixel.shape[0] != pixel.shape[0] or int(chest_pixel.shape[1]) != t_len:
            raise ValueError(
                "chest_pixel batch/time dims must match pixel: "
                f"{tuple(chest_pixel.shape)} vs {tuple(pixel.shape)}"
            )
    labels = dual_view_vlm_labels(deltas if chest_pixel is not None else None)
    if chest_pixel is None:
        labels = tuple(
            ("Ego view:" if d == 0 else f"Ego view (t{d}):") for d in deltas
        )

    images = []
    bsz = int(pixel.shape[0])
    for b in range(bsz):
        view_pils: List[Image.Image] = []
        for t in range(t_len):
            view_pils.append(preprocess_frame_for_vlm(pixel[b, t], transform))
            if chest_pixel is not None:
                view_pils.append(preprocess_frame_for_vlm(chest_pixel[b, t], transform))
        images.append(view_pils)
    return build_vlm_chat_inputs(
        processor,
        images,
        instructions,
        model_max_length=model_max_length,
        labels=labels,
    )


def video_bcthw_to_pixel_batch(
    video: torch.Tensor,
    *,
    past_action_window_size: int = 1,
    subsampled_control_indices: Sequence[int] | None = None,
) -> torch.Tensor:
    """``[B,3,T,H,W]`` in ``[-1,1]`` -> ``[B,1,3,H,W]`` in ``[0,1]`` (proprio-aligned frame)."""
    from e0core.models.vlm.contract import (
        resolve_vlm_observation_frame_index,
        slice_vlm_observation_pixel,
    )

    if video.ndim != 5:
        raise ValueError(f"Expected [B,3,T,H,W], got {tuple(video.shape)}")
    pixel = (video + 1.0) * 0.5
    pixel = pixel.permute(0, 2, 1, 3, 4).contiguous()
    fi = resolve_vlm_observation_frame_index(
        pixel_time=int(pixel.shape[1]),
        past_action_window_size=int(past_action_window_size),
        subsampled_control_indices=subsampled_control_indices,
    )
    return slice_vlm_observation_pixel(pixel, fi)


def build_training_vlm_inputs_from_pixels(
    vlm_processor,
    e0core_processor: Any,
    pixel: torch.Tensor,
    instructions: Sequence[str],
    *,
    model_max_length: int | None = None,
    chest_pixel: torch.Tensor | None = None,
    wrist_pixel: torch.Tensor | None = None,
    vlm_video_delta_indices: Sequence[int] | None = None,
) -> Dict[str, torch.Tensor]:
    """Training-path VLM tokenization (respects processor aug + train/eval mode)."""
    if chest_pixel is None:
        chest_pixel = wrist_pixel
    return build_vlm_inputs_from_pixel_batch(
        vlm_processor,
        pixel,
        instructions,
        vlm_image_size=e0core_processor.vlm_image_size,
        frame_index=0,
        img_aug=e0core_processor.vlm_img_aug,
        training=e0core_processor._is_train,
        model_max_length=model_max_length,
        transform=e0core_processor.vlm_image_transform(),
        chest_pixel=chest_pixel,
        vlm_video_delta_indices=vlm_video_delta_indices,
    )


def build_deploy_vlm_inputs_from_pixels(
    vlm_processor,
    e0core_processor: Any | None,
    pixel: torch.Tensor,
    instructions: Sequence[str],
    *,
    model_max_length: int | None = None,
    chest_pixel: torch.Tensor | None = None,
    wrist_pixel: torch.Tensor | None = None,
    vlm_video_delta_indices: Sequence[int] | None = None,
) -> Dict[str, torch.Tensor]:
    """Deterministic deploy VLM inputs aligned with training resize/crop (no ColorJitter)."""
    if chest_pixel is None:
        chest_pixel = wrist_pixel
    from e0core.models.vlm.tower import DEFAULT_VLM_IMAGE_SIZE_HW

    vlm_size = getattr(e0core_processor, "vlm_image_size", DEFAULT_VLM_IMAGE_SIZE_HW)
    # Live towers expose HF AutoProcessor only; HeronE0Processor has
    # ``vlm_image_transform``. Fall back to the same psi0 resize/crop.
    transform_fn = getattr(e0core_processor, "vlm_image_transform", None)
    if callable(transform_fn):
        transform = transform_fn()
    else:
        transform = make_psi0_vlm_image_transform(
            vlm_size, img_aug=False, training=False
        )
    return build_vlm_inputs_from_pixel_batch(
        vlm_processor,
        pixel,
        instructions,
        vlm_image_size=vlm_size,
        frame_index=0,
        img_aug=False,
        training=False,
        model_max_length=model_max_length,
        transform=transform,
        chest_pixel=chest_pixel,
        vlm_video_delta_indices=vlm_video_delta_indices,
    )


def build_deploy_vlm_inputs_from_hwc(
    vlm_processor,
    e0core_processor: Any | None,
    ego_hwc: np.ndarray,
    instructions: Sequence[str],
    *,
    model_max_length: int | None = None,
) -> Dict[str, torch.Tensor]:
    """Deploy VLM inputs from uint8 HWC ego frame (Psi0-style, stays on CPU until processor)."""
    from e0core.models.vlm.tower import DEFAULT_VLM_IMAGE_SIZE_HW

    vlm_size = getattr(e0core_processor, "vlm_image_size", DEFAULT_VLM_IMAGE_SIZE_HW)
    transform_fn = getattr(e0core_processor, "vlm_image_transform", None)
    if callable(transform_fn):
        transform = transform_fn()
    else:
        transform = make_psi0_vlm_image_transform(
            vlm_size, img_aug=False, training=False
        )
    images: List[List[Image.Image]] = []
    for _ in instructions:
        images.append([preprocess_hwc_uint8_for_vlm(ego_hwc, transform)])
    return build_vlm_chat_inputs(
        vlm_processor,
        images,
        instructions,
        model_max_length=model_max_length,
    )
