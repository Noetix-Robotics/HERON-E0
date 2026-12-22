"""Shared VLM and flow-matching action expert for Heron-E0."""

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file

from .models.action_fm_dit import ActionFMDiT
from .models.groot_fm.cross_attention_dit import require_action_attention_fp32


@dataclass(frozen=True)
class Profile:
    name: str
    state: int
    horizon: int
    steps: int
    image_hw: tuple[int, int]


HUMANO = Profile("humano", 46, 40, 4, (192, 320))
G1 = Profile("g1", 43, 32, 8, (256, 256))
PROFILES = {p.name: p for p in (HUMANO, G1)}
ACTION = 78
DTYPE = torch.bfloat16
NORM_KEYS = ("state_mean", "state_std", "action_mean", "action_std")


def load_head(base, profile=None, *, trained=None):
    """Strict base load, or expand five parameter shapes for post-training."""
    base = Path(base)
    cfg = json.loads((base / "architecture.json").read_text())
    if profile:
        cfg.update(
            proprio_dim=64, raw_action_dim=256, num_root_goals=5, max_seq_len=profile.horizon + 6
        )
    head = ActionFMDiT(**cfg)
    require_action_attention_fp32(head, where="Heron-E0")
    if trained is not None:
        head.load_state_dict(trained, strict=True)
        return head
    weights = load_file(base / "action.safetensors")
    if not profile:
        head.load_state_dict(weights, strict=True)
        return head
    target = head.state_dict()
    if target.keys() - weights.keys() != {"goal_encoder.weight"} or weights.keys() - target.keys():
        raise ValueError("Incompatible base checkpoint")
    expandable = {
        "flow_action_encoder.layer1.weight",
        "proprio_encoder.weight",
        "action_decoder.layer2.weight",
        "action_decoder.layer2.bias",
        "position_embedding.weight",
    }
    for name, value in weights.items():
        dst = target[name]
        if value.shape != dst.shape:
            if (
                name not in expandable
                or value.ndim != dst.ndim
                or any(a > b for a, b in zip(value.shape, dst.shape))
            ):
                raise ValueError(f"Unexpected shape for {name}")
            dst = dst[tuple(slice(0, n) for n in value.shape)]
        dst.copy_(value)
    return head


def prepare_rgb(rgb, profile):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected an HWC uint8 RGB image")
    if profile == HUMANO and rgb.shape[:2] != (360, 640):
        raise ValueError("HUMANO expects 640 x 360 pixels")
    size = (320, 180) if profile == HUMANO else (256, 256)
    return Image.fromarray(rgb).resize(size, Image.Resampling.LANCZOS)


class Encoder:
    def __init__(self, base, profile, device="cuda", attention="flash_attention_2"):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        root = Path(base) / "vlm"
        self.profile, self.device = profile, device
        self.processor = AutoProcessor.from_pretrained(root, local_files_only=True)
        self.model, info = Qwen3VLForConditionalGeneration.from_pretrained(
            root,
            local_files_only=True,
            use_safetensors=True,
            dtype=DTYPE,
            attn_implementation=attention,
            output_loading_info=True,
        )
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
            if info.get(key):
                raise RuntimeError(f"{key}: {info[key]}")
        self.model.to(device).eval().requires_grad_(False)

    @torch.no_grad()
    def __call__(self, images, instructions):
        prompts = []
        h, w = self.profile.image_hw
        for text in instructions:
            if not text.strip():
                raise ValueError("Instruction cannot be empty")
            content = [
                {"type": "text", "text": "Ego view:"},
                {"type": "image"},
                {"type": "text", "text": text.strip()},
            ]
            prompts.append(
                self.processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=False,
                    add_generation_prompt=True,
                    add_vision_id=True,
                )
            )
        # The image grid determines the number of placeholder tokens.
        tokens = self.processor(
            text=prompts,
            images=[np.zeros((h, w, 3), dtype=np.uint8)] * len(prompts),
            padding=True,
            return_tensors="pt",
            do_resize=False,
        )
        opts = (
            dict(do_resize=True, size=dict(shortest_edge=1024, longest_edge=129600))
            if self.profile == HUMANO
            else dict(do_resize=False)
        )
        visual = self.processor.image_processor(images=images, return_tensors="pt", **opts)
        if visual["image_grid_thw"].tolist() != [[1, h // 16, w // 16]] * len(prompts):
            raise ValueError("Wrong image grid")
        kwargs = {
            k: tokens[k].to(self.device)
            for k in ("input_ids", "attention_mask", "mm_token_type_ids")
            if k in tokens
        }
        output = self.model(
            **kwargs,
            pixel_values=visual["pixel_values"].float().to(self.device),
            image_grid_thw=visual["image_grid_thw"].to(self.device),
            output_hidden_states=True,
            return_dict=True,
            use_cache=False,
            logits_to_keep=torch.empty(0, device=self.device, dtype=torch.long),
        )
        context = output.hidden_states[-1].to(DTYPE)
        if not torch.isfinite(context).all():
            warnings.warn("Replaced non-finite VLM features with zeros", RuntimeWarning, stacklevel=2)
        context = torch.nan_to_num(context, nan=0.0, posinf=0.0, neginf=0.0)
        return context, kwargs["attention_mask"].bool()


def validate_norm(norm, profile):
    for k in NORM_KEYS:
        x = norm[k]
        if (
            x.shape != (profile.state if k.startswith("state") else ACTION,)
            or not torch.isfinite(x).all()
            or (k.endswith("std") and (x <= 0).any())
        ):
            raise ValueError(f"Invalid normalization: {k}")


class Policy:
    def __init__(self, base, checkpoint, profile, attention="flash_attention_2"):
        self.profile = profile
        with safe_open(checkpoint, framework="pt") as f:
            metadata = f.metadata() or {}
        if metadata.get("profile") != profile.name or metadata.get("model") != "Heron-E0":
            raise ValueError(f"Expected a Heron-E0 {profile.name} checkpoint")
        state = load_file(checkpoint)
        self.norm = {k: state.pop("norm." + k).float() for k in NORM_KEYS}
        validate_norm(self.norm, profile)
        self.head = (
            load_head(base, profile, trained=state).to("cuda", DTYPE).eval().requires_grad_(False)
        )
        self.encoder = Encoder(base, profile, attention=attention)

    @torch.inference_mode()
    def generate(self, rgb, instruction, state, seed, prefix=None):
        p = self.profile
        q = torch.as_tensor(state, dtype=torch.float32)
        if q.shape != (p.state,) or not torch.isfinite(q).all():
            raise ValueError(f"Expected {p.state} finite state values")
        q = (q - self.norm["state_mean"]) / self.norm["state_std"]
        obs = F.pad(q, (0, 64 - p.state)).view(1, 1, 64).to("cuda", DTYPE)
        goals = torch.zeros(1, 5, 54, device="cuda", dtype=DTYPE)
        rng = torch.Generator(device="cuda").manual_seed(int(seed))
        with torch.autocast("cuda", dtype=DTYPE):
            ctx, mask = self.encoder([np.array(prepare_rgb(rgb, p))], [instruction])
            z = torch.randn(1, p.horizon, 256, device="cuda", dtype=DTYPE, generator=rng)
            if prefix is not None:
                if p != G1 or prefix.shape != (1, 6, 256):
                    raise ValueError("Only G1 accepts a six-frame prefix")
                z[:, :6] = prefix
            for step in range(p.steps):
                t = torch.full((1,), step * 1000 // p.steps, device="cuda", dtype=torch.long)
                if prefix is not None:
                    t = t[:, None].repeat(1, p.horizon)
                    t[:, :6] = 1000
                z = z + self.head(z, t, ctx, mask, proprio_tokens=obs, goal_tokens=goals) / p.steps
                if prefix is not None:
                    z[:, :6] = prefix
        action = z[0, :, :ACTION].float().cpu() * self.norm["action_std"] + self.norm["action_mean"]
        if not torch.isfinite(action).all():
            raise RuntimeError("Non-finite action")
        return action.numpy(), z[:, -6:].clone()
