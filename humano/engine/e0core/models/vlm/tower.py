"""Qwen3-VL tower: frozen VLM backbone → action cross-attention context + optional AR text."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)

# 2B = 2048; 4B (starVLA RoboCasa) typically 2560 — always read from loaded config.
QWEN3VL_HIDDEN_DIM = 2048
DEFAULT_VLM_VARIANT = "Qwen/Qwen3-VL-4B-Instruct"
OFFICIAL_QWEN3VL_INSTRUCT = DEFAULT_VLM_VARIANT
# starVLA RoboCasa obs size.
DEFAULT_VLM_IMAGE_SIZE_HW = (224, 224)

# Align with starVLA train_starvln LoRA recipe (r=64, alpha=128, q/k/v/o).
# QwenGR00T robot training default is full FT; LoRA is the memory-saving switch.
DEFAULT_VLM_LORA_R = 64
DEFAULT_VLM_LORA_ALPHA = 128
DEFAULT_VLM_LORA_DROPOUT = 0.05
VLM_LORA_TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")

# VLM train modes (HeronE0): full | lora | freeze
VLM_TRAIN_MODE_FULL = "full"
VLM_TRAIN_MODE_LORA = "lora"
VLM_TRAIN_MODE_FREEZE = "freeze"


@dataclass(frozen=True)
class GenerateTextConfig:
    """HF ``generate`` knobs for agent speech (Qwen3-VL official path)."""

    max_new_tokens: int = 256
    do_sample: bool = False
    temperature: float = 0.7
    top_p: float = 0.9
    repetition_penalty: float = 1.0
    suppress_mm_tokens: bool = True


def _text_only_suppress_token_ids(vlm_model, *, first_special: int = 151644) -> list[int]:
    """Block vision/chat special tokens so AR emits plain text (Psi0 HE ckpt otherwise emits MM ids)."""
    vocab = int(getattr(vlm_model, "lm_head").out_features)
    return list(range(int(first_special), vocab))


def _vlm_forward_kwargs(
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor,
    mm_token_type_ids: torch.Tensor | None,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
    }
    if mm_token_type_ids is not None:
        out["mm_token_type_ids"] = mm_token_type_ids
    return out


def decode_generated_text(
    processor,
    input_ids: torch.Tensor,
    generated_ids: torch.Tensor,
    *,
    skip_special_tokens: bool = True,
) -> List[str]:
    """Trim prompt tokens and batch-decode (Qwen3-VL web_demo / README pattern)."""
    prompt_len = int(input_ids.shape[1])
    new_tokens = generated_ids[:, prompt_len:]
    decode_fn = getattr(processor, "batch_decode", None)
    if decode_fn is not None:
        return decode_fn(
            new_tokens,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=False,
        )
    tok = getattr(processor, "tokenizer", processor)
    return tok.batch_decode(new_tokens, skip_special_tokens=skip_special_tokens)


class Qwen3VLTower(nn.Module):
    """Psi0-style VLM tower: last-layer hidden states as action context."""

    action_context_dim: int = QWEN3VL_HIDDEN_DIM

    def __init__(
        self,
        model_path: str,
        *,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        freeze: bool = True,
        attn_implementation: str = "flash_attention_2",
        local_files_only: bool = False,
    ) -> None:
        super().__init__()
        if not str(device).startswith("cuda"):
            raise RuntimeError(f"VLM tower requires CUDA, got device={device!r}")
        from e0core.models.vlm.attn import require_vlm_flash_attn

        self.model_path = str(model_path)
        self.device = torch.device(device)
        # Default bf16; allow fp32 when caller asks (HERON_E0_ACTION_DTYPE=fp32 A/B).
        if torch_dtype in (torch.float16, torch.bfloat16, torch.float32):
            want = torch_dtype
        else:
            want = torch.bfloat16
        self.torch_dtype = want
        self.freeze = bool(freeze)
        self.attn_implementation = require_vlm_flash_attn(attn_implementation)

        from e0core.compat import apply_compat

        apply_compat()
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        load_kwargs = {
            "dtype": self.torch_dtype,
            "attn_implementation": self.attn_implementation,
            "local_files_only": local_files_only,
        }
        path = Path(self.model_path)
        if path.is_dir():
            load_kwargs["local_files_only"] = True
            self.vlm_model = Qwen3VLForConditionalGeneration.from_pretrained(
                str(path),
                **load_kwargs,
            )
            self.processor = AutoProcessor.from_pretrained(
                str(path),
                local_files_only=True,
            )
        else:
            self.vlm_model = Qwen3VLForConditionalGeneration.from_pretrained(
                self.model_path,
                **load_kwargs,
            )
            self.processor = AutoProcessor.from_pretrained(
                self.model_path,
                local_files_only=local_files_only,
            )

        self.vlm_model.to(device=self.device)
        # Align cross-attn width to the loaded backbone (2B=2048, 4B≈2560).
        cfg = getattr(self.vlm_model, "config", None)
        hidden = None
        if cfg is not None:
            hidden = getattr(cfg, "hidden_size", None)
            if hidden is None:
                tc = getattr(cfg, "text_config", None)
                hidden = getattr(tc, "hidden_size", None) if tc is not None else None
        self.action_context_dim = int(hidden or QWEN3VL_HIDDEN_DIM)
        self.lora_enabled = False
        self.lora_config: Dict[str, Any] | None = None
        if self.freeze:
            self.vlm_model.eval()
            for param in self.vlm_model.parameters():
                param.requires_grad = False

        total = sum(p.numel() for p in self.vlm_model.parameters())
        logger.info(
            "Loaded Qwen3-VL from %s (%d params, freeze=%s, dtype=%s, attn=%s, "
            "action_ctx_dim=%d)",
            self.model_path,
            total,
            self.freeze,
            self.torch_dtype,
            self.attn_implementation,
            int(self.action_context_dim),
        )

    @classmethod
    def from_pretrained(
        cls,
        *,
        model_path: str | None = None,
        checkpoints_dir: str | None = None,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        freeze: bool = True,
        attn_implementation: str = "flash_attention_2",
        local_files_only: bool = False,
    ) -> "Qwen3VLTower":
        resolved = model_path
        if resolved is None:
            if checkpoints_dir is None:
                resolved = DEFAULT_VLM_VARIANT
            else:
                root = Path(checkpoints_dir)
                candidates = list(root.glob("**/config.json"))
                if candidates:
                    resolved = str(candidates[0].parent)
                else:
                    resolved = DEFAULT_VLM_VARIANT
        from e0core.paths import resolve_vlm_model_path

        resolved = resolve_vlm_model_path(str(resolved)) or DEFAULT_VLM_VARIANT
        return cls(
            str(resolved),
            device=device,
            torch_dtype=torch_dtype,
            freeze=freeze,
            attn_implementation=attn_implementation,
            local_files_only=local_files_only,
        )

    def set_trainable(self, tune: bool) -> None:
        """Toggle full-tower fine-tuning (default frozen). Incompatible with LoRA."""
        if self.lora_enabled:
            # Either True (full tune) or False (would zero adapter requires_grad).
            raise RuntimeError(
                "VLM LoRA is enabled; refuse set_trainable(...). "
                "Adapters stay trainable; base stays frozen (Psi0)."
            )
        self.freeze = not bool(tune)
        for param in self.vlm_model.parameters():
            param.requires_grad = bool(tune)
        self.vlm_model.train(bool(tune))

    def apply_vlm_lora(
        self,
        *,
        r: int = DEFAULT_VLM_LORA_R,
        alpha: int = DEFAULT_VLM_LORA_ALPHA,
        dropout: float = DEFAULT_VLM_LORA_DROPOUT,
    ) -> None:
        """Psi0-style PEFT LoRA: freeze base, adapters on q/k/v/o only."""
        if self.lora_enabled:
            return
        if not self.freeze:
            raise RuntimeError(
                "vlm.lora requires freeze=true (base frozen + adapters only). "
                "Refuse full-tower tune + LoRA."
            )
        from peft import LoraConfig, TaskType, get_peft_model

        for p in self.vlm_model.parameters():
            p.requires_grad = False
        lora_cfg = LoraConfig(
            r=int(r),
            lora_alpha=int(alpha),
            lora_dropout=float(dropout),
            target_modules=list(VLM_LORA_TARGET_MODULES),
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        self.vlm_model = get_peft_model(self.vlm_model, lora_cfg)
        self.lora_enabled = True
        self.lora_config = {
            "r": int(r),
            "lora_alpha": int(alpha),
            "lora_dropout": float(dropout),
            "target_modules": list(VLM_LORA_TARGET_MODULES),
        }
        trainable = sum(p.numel() for p in self.vlm_model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.vlm_model.parameters())
        logger.info(
            "VLM LoRA enabled (r=%d alpha=%d dropout=%.3f targets=%s) "
            "trainable=%.2fM / %.2fM",
            int(r),
            int(alpha),
            float(dropout),
            list(VLM_LORA_TARGET_MODULES),
            trainable / 1e6,
            total / 1e6,
        )

    def vlm_lora_state_dict(self) -> Dict[str, torch.Tensor]:
        if not self.lora_enabled:
            return {}
        from peft import get_peft_model_state_dict

        return {
            k: v.detach().cpu()
            for k, v in get_peft_model_state_dict(self.vlm_model).items()
        }

    def load_vlm_lora_state_dict(self, state_dict: Dict[str, torch.Tensor]) -> None:
        if not self.lora_enabled:
            raise RuntimeError("load_vlm_lora_state_dict requires apply_vlm_lora first")
        from peft import set_peft_model_state_dict

        set_peft_model_state_dict(self.vlm_model, state_dict)

    def set_lora_trainable(self, trainable: bool) -> None:
        """Keep adapters loaded but optionally freeze them (SFT reads LoRA, does not update it)."""
        if not self.lora_enabled:
            raise RuntimeError("set_lora_trainable requires apply_vlm_lora first")
        flag = bool(trainable)
        n = 0
        for name, param in self.vlm_model.named_parameters():
            if "lora_" in name:
                param.requires_grad = flag
                n += 1
        if n == 0:
            raise RuntimeError("LoRA is enabled but no lora_ parameters were found")

    def extract_action_context(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        mm_token_type_ids: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return VLM hidden states ``[B,S,D]`` and bool mask ``[B,S]``.

        Gradients flow when LoRA (or full-tower tune) is active; otherwise no_grad.
        """
        ctx = (
            torch.enable_grad()
            if self.lora_enabled or not self.freeze
            else torch.no_grad()
        )
        with ctx:
            return self._extract_action_context_impl(
                input_ids,
                attention_mask,
                pixel_values,
                image_grid_thw,
                mm_token_type_ids,
            )

    def _extract_action_context_impl(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor | None,
        image_grid_thw: torch.Tensor | None,
        mm_token_type_ids: torch.Tensor | None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        input_ids = input_ids.to(device=self.device, non_blocking=True)
        attention_mask = attention_mask.to(device=self.device, non_blocking=True)
        if mm_token_type_ids is not None:
            mm_token_type_ids = mm_token_type_ids.to(device=self.device, non_blocking=True)

        amp_enabled = self.device.type == "cuda" and self.torch_dtype in {
            torch.float16,
            torch.bfloat16,
        }
        model_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "output_hidden_states": True,
            "return_dict": True,
        }
        # Text-only embodiment samples deliberately collate to empty visual
        # tensors.  Treat that representation as an absent modality instead
        # of calling Qwen's vision tower with an empty grid.  The text tokens
        # still run through the language backbone and condition the action
        # model; only visual conditioning is masked for these samples.
        has_pixels = pixel_values is not None and pixel_values.numel() > 0
        has_image_grid = image_grid_thw is not None and image_grid_thw.numel() > 0
        if has_pixels != has_image_grid:
            raise ValueError(
                "pixel_values and image_grid_thw must both be non-empty or both be empty"
            )
        if has_pixels:
            assert pixel_values is not None
            assert image_grid_thw is not None
            model_kwargs["pixel_values"] = pixel_values.to(device=self.device, non_blocking=True)
            model_kwargs["image_grid_thw"] = image_grid_thw.to(
                device=self.device, non_blocking=True
            )
            if mm_token_type_ids is not None:
                model_kwargs["mm_token_type_ids"] = mm_token_type_ids
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.torch_dtype,
            enabled=amp_enabled,
        ):
            # Action-only full tuning needs the backbone context, not vocabulary
            # logits or autoregressive KV cache. Keep the exact hidden-state tap.
            # Keep the generation/LoRA paths and parameter registration unchanged.
            context_fast = (
                os.environ.get("HERON_E0_VLM_CONTEXT_FAST", "0") == "1"
                and not self.lora_enabled
            )
            if context_fast:
                model_kwargs["use_cache"] = False
                # Keep the outer Transformers wrapper: its output-recording
                # hooks define the existing hidden_states[-1] semantics.
                # An empty token selection produces no vocabulary logits.
                model_kwargs["logits_to_keep"] = torch.empty(
                    0, dtype=torch.long, device=input_ids.device
                )
                output = self.vlm_model(**model_kwargs)
                hidden = output.hidden_states[-1]
            else:
                output = self.vlm_model(**model_kwargs)
                hidden = output.hidden_states[-1]
        ctx_mask = attention_mask.to(dtype=torch.bool)
        return hidden, ctx_mask

    @torch.no_grad()
    def generate_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        mm_token_type_ids: torch.Tensor | None = None,
        *,
        gen_cfg: GenerateTextConfig | None = None,
        **generate_kwargs: Any,
    ) -> List[str]:
        """Eval-only AR decode via HF ``generate``; not used in action train/infer."""
        gen_cfg = gen_cfg or GenerateTextConfig()
        input_ids = input_ids.to(device=self.device, non_blocking=True)
        attention_mask = attention_mask.to(device=self.device, non_blocking=True)
        pixel_values = pixel_values.to(device=self.device, non_blocking=True)
        image_grid_thw = image_grid_thw.to(device=self.device, non_blocking=True)
        if mm_token_type_ids is not None:
            mm_token_type_ids = mm_token_type_ids.to(device=self.device, non_blocking=True)

        model_kwargs = _vlm_forward_kwargs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
        )
        hf_gen: Dict[str, Any] = {
            "max_new_tokens": int(gen_cfg.max_new_tokens),
            "do_sample": bool(gen_cfg.do_sample),
            "repetition_penalty": float(gen_cfg.repetition_penalty),
        }
        if gen_cfg.do_sample:
            hf_gen["temperature"] = float(gen_cfg.temperature)
            hf_gen["top_p"] = float(gen_cfg.top_p)
        hf_gen.update(generate_kwargs)
        if bool(gen_cfg.suppress_mm_tokens) and "suppress_tokens" not in hf_gen:
            hf_gen["suppress_tokens"] = _text_only_suppress_token_ids(self.vlm_model)

        amp_enabled = self.device.type == "cuda" and self.torch_dtype in {
            torch.float16,
            torch.bfloat16,
        }
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.torch_dtype,
            enabled=amp_enabled,
        ):
            generated_ids = self.vlm_model.generate(**model_kwargs, **hf_gen)
        return decode_generated_text(
            self.processor,
            input_ids,
            generated_ids,
        )

    def generate_text_from_vlm_batch(
        self,
        vlm_inputs: Dict[str, torch.Tensor],
        *,
        gen_cfg: GenerateTextConfig | None = None,
        **generate_kwargs: Any,
    ) -> List[str]:
        """Decode from a processor batch (same tensors as ``extract_action_context``)."""
        return self.generate_text(
            vlm_inputs["input_ids"],
            vlm_inputs["attention_mask"],
            vlm_inputs["pixel_values"],
            vlm_inputs["image_grid_thw"],
            vlm_inputs.get("mm_token_type_ids"),
            gen_cfg=gen_cfg,
            **generate_kwargs,
        )


class SmokeVLMTower(nn.Module):
    """CPU smoke tower without HuggingFace weights."""

    action_context_dim: int = QWEN3VL_HIDDEN_DIM

    def __init__(
        self,
        *,
        num_context_tokens: int = 80,
        action_context_dim: int = QWEN3VL_HIDDEN_DIM,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.num_context_tokens = int(num_context_tokens)
        self.action_context_dim = int(action_context_dim)
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.processor = None
        self.freeze = True
        self.lora_enabled = False
        self.lora_config = None

    @torch.no_grad()
    def extract_action_context(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        mm_token_type_ids: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch = int(input_ids.shape[0])
        seq = int(attention_mask.shape[1]) if attention_mask.ndim == 2 else self.num_context_tokens
        bias = (
            float(pixel_values.float().mean())
            if torch.is_tensor(pixel_values) and pixel_values is not None
            else 0.0
        )
        del image_grid_thw, mm_token_type_ids
        hidden = torch.full(
            (batch, seq, self.action_context_dim),
            bias,
            device=self.device,
            dtype=self.torch_dtype,
        )
        mask = attention_mask.to(device=self.device, dtype=torch.bool)
        return hidden, mask

    @torch.no_grad()
    def generate_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        pixel_values: torch.Tensor,
        image_grid_thw: torch.Tensor,
        mm_token_type_ids: torch.Tensor | None = None,
        *,
        gen_cfg: GenerateTextConfig | None = None,
        **generate_kwargs: Any,
    ) -> List[str]:
        del gen_cfg, generate_kwargs, mm_token_type_ids
        batch = int(input_ids.shape[0])
        return [f"smoke_vlm_reply_{i}" for i in range(batch)]

    def generate_text_from_vlm_batch(
        self,
        vlm_inputs: Dict[str, torch.Tensor],
        *,
        gen_cfg: GenerateTextConfig | None = None,
        **generate_kwargs: Any,
    ) -> List[str]:
        return self.generate_text(
            vlm_inputs["input_ids"],
            vlm_inputs["attention_mask"],
            vlm_inputs["pixel_values"],
            vlm_inputs["image_grid_thw"],
            vlm_inputs.get("mm_token_type_ids"),
            gen_cfg=gen_cfg,
            **generate_kwargs,
        )


def load_agent_speech_tower(
    model_path: str,
    *,
    device: str = "cuda",
    torch_dtype: torch.dtype = torch.float16,
    attn_implementation: str = "flash_attention_2",
    local_files_only: bool = False,
) -> Qwen3VLTower:
    """Eval-only tower for agent AR. Forward is FP16 + flash_attention_2."""
    del torch_dtype
    return Qwen3VLTower.from_pretrained(
        model_path=model_path,
        device=device,
        torch_dtype=torch.float16,
        freeze=True,
        attn_implementation=attn_implementation,
        local_files_only=local_files_only,
    )
