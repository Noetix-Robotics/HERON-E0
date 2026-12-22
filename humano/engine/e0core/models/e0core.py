"""HeronE0 world-action model: Qwen3-VL tower + ACT/FM action head.

VGGT dual tower removed (no vggt_tower / dual_vlm_vggt).
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Union

import torch
import torch.nn.functional as F


from e0core.models.adaln_exec import clocks_from_steps, needs_exec_clocks
from e0core.models.action_cross_attn import resolve_action_cross_attn_mode
from e0core.models.action_fm_dit import ActionFMDiT
from e0core.models.action_fm_scheduler import (
    ActionFMConfig,
    ActionFlowMatching,
    action_fm_config_from_mapping,
)
from e0core.models.vlm.tower import Qwen3VLTower, SmokeVLMTower
from e0core.schema.draw_schema import D_RAW
from e0core.losses.bone import (
    bone_direction_loss,
    bone_length_loss,
    hand_bone_length_loss,
    hand_keypoints_mse_loss,
)
from e0core.checkpoint_utils import load_action_expert_state_dict, load_model_state_dict
from e0core.distributed import unwrap_ddp_module
from e0core.models.action_history import (
    history_to_flow_source,
    split_history_future,
    split_history_future_dim_pad,
    split_history_future_pad,
)
from e0core.models.action_proprio import (
    split_proprio_future,
    split_proprio_future_dim_pad,
    split_proprio_future_pad,
)
from e0core.models.action_placeholder import make_future_action_placeholder

import logging

logger = logging.getLogger(__name__)

ActionExpert = ActionFMDiT


def build_action_expert(
    action_head: str,
    action_dit_config: dict[str, Any],
    *,
    raw_action_dim: int,
    device: str,
    torch_dtype: torch.dtype,
) -> ActionExpert:
    head = str(action_head).strip().lower()
    if head == "fm":
        return ActionFMDiT.from_action_dit_config(
            action_dit_config=action_dit_config,
            raw_action_dim=raw_action_dim,
            device=device,
            torch_dtype=torch_dtype,
        )
    raise ValueError("This training profile requires the flow head")

class HeronE0(torch.nn.Module):
    """Qwen3-VL VLM tower for observation encoding; ACT/FM action head."""

    def __init__(
        self,
        action_expert: ActionExpert,
        vlm_tower: Optional[Union[Qwen3VLTower, SmokeVLMTower]] = None,
        device: str = "cpu",
        torch_dtype: torch.dtype = torch.float32,
        loss_lambda_video: float = 1.0,
        loss_lambda_action: float = 1.0,
        loss_lambda_bone: float = 0.0,
        loss_lambda_bone_hand: float = 0.0,
        loss_lambda_bone_dir: float = 0.0,
        loss_lambda_hand_mse: float = 0.0,
        prompt_max_length: int = 512,
        action_head: str = "fm",
        action_fm_config: ActionFMConfig | None = None,
        past_action_window_size: int = 1,
        action_history_window: int | None = None,
        action_future_horizon: int | None = None,
    ):
        super().__init__()
        self.vlm_tower = vlm_tower
        # Backward-compatible alias for legacy scripts.
        self.video_tower = vlm_tower
        self.action_expert = action_expert
        self.action_cross_attn_mode = resolve_action_cross_attn_mode(
            getattr(action_expert, "action_cross_attn_mode", None),
            interleave_self_attention=getattr(action_expert, "interleave_self_attention", True),
        )
        self.action_head = str(action_head).strip().lower()
        if self.action_head not in {"fm", "act"}:
            raise ValueError(f"Unknown action_head={action_head!r}; expected 'fm' or 'act'.")
        self.text_dim = int(action_expert.text_dim)
        self.device = torch.device(device)
        self.torch_dtype = torch_dtype
        self.loss_lambda_video = float(loss_lambda_video)
        self.loss_lambda_action = float(loss_lambda_action)
        self.loss_lambda_bone = float(loss_lambda_bone)
        self.loss_lambda_bone_hand = float(loss_lambda_bone_hand)
        self.loss_lambda_bone_dir = float(loss_lambda_bone_dir)
        self.loss_lambda_hand_mse = float(loss_lambda_hand_mse)
        self.prompt_max_length = int(prompt_max_length)
        self.past_action_window_size = int(past_action_window_size)
        self.action_history_window = (
            int(action_history_window) if action_history_window is not None else None
        )
        self.action_future_horizon = (
            int(action_future_horizon)
            if action_future_horizon is not None
            else (
                int(self.action_history_window)
                if self.action_history_window is not None
                else None
            )
        )
        self.repeated_action_steps = 1
        self.action_fm = (
            ActionFlowMatching(action_fm_config or ActionFMConfig())
            if self.action_head == "fm"
            else None
        )
        self.rtc_enabled = False
        self.rtc_max_delay = 8
        self.rtc_inference_delay = 6
        self.rtc_execution_horizon = 25
        self.rtc_schedule = "exponential"
        self.deploy_align_proprio_prefix = False
        self.deploy_align_exclude_body_root = False
        self.deploy_align_prefix_prev_sonic_latent = False
        self.unified_supervision_dataset = "g1_sonic_zmq"
        self.state_dropout_prob = 0.0
        self.vision_dropout_prob = 0.0
        _norm_dim = int(getattr(action_expert, "raw_action_dim", D_RAW))
        self.register_buffer("action_norm_mean", torch.zeros(_norm_dim), persistent=False)
        self.register_buffer("action_norm_std", torch.ones(_norm_dim), persistent=False)
        self.register_buffer("action_norm_q01", torch.zeros(_norm_dim), persistent=False)
        self.register_buffer("action_norm_q99", torch.ones(_norm_dim), persistent=False)
        self.action_norm_mode: str = "z-score"
        self.action_normalize_gripper: bool = True
        self.robot_action_loss_type: str = "mse"
        self.action_loss_exclude_slices: tuple[str, ...] = ()
        self.to(self.device)

    def uses_vlm_tower(self) -> bool:
        return self.vlm_tower is not None

    def vlm_lora_enabled(self) -> bool:
        return bool(getattr(self.vlm_tower, "lora_enabled", False)) if self.vlm_tower is not None else False

    def uses_dual_vggt_cross_attn(self) -> bool:
        # VGGT tower removed; session still queries this before VLM prefill.
        return False

    def uses_cross_attn_context(self) -> bool:
        return self.action_cross_attn_mode != "self_only"

    def uses_history_action_input(self) -> bool:
        """Ablation path: symmetric history window + dit4dit_prefix_query encoder."""
        encoder = getattr(self.action_expert, "action_token_encoder", "linear")
        return str(encoder).strip().lower() == "dit4dit_prefix_query"

    def set_action_norm_stats(
        self,
        mean: torch.Tensor,
        std: torch.Tensor,
        *,
        q01: Optional[torch.Tensor] = None,
        q99: Optional[torch.Tensor] = None,
        norm_mode: str = "z-score",
        normalize_gripper: bool = True,
    ) -> None:
        mean = mean.to(dtype=torch.float32).view(-1)
        std = std.to(dtype=torch.float32).view(-1).clamp(min=1e-6)
        n = mean.numel()
        if n > self.action_norm_mean.numel():
            raise ValueError(
                f"Stats dim {n} exceeds action_norm buffer {self.action_norm_mean.numel()}"
            )
        self.action_norm_mean[:n].copy_(mean)
        self.action_norm_std[:n].copy_(std)
        if q01 is not None:
            q01_t = q01.to(dtype=torch.float32).view(-1)
            self.action_norm_q01[:n].copy_(q01_t)
        else:
            self.action_norm_q01[:n].copy_(self.action_norm_mean[:n])
        if q99 is not None:
            q99_t = q99.to(dtype=torch.float32).view(-1)
            self.action_norm_q99[:n].copy_(q99_t)
        else:
            self.action_norm_q99[:n].copy_(self.action_norm_mean[:n])
        self.action_norm_mode = str(norm_mode).strip().lower()
        self.action_normalize_gripper = bool(normalize_gripper)

    def _robot_action_norm_stats(self) -> dict[str, Any]:
        return {
            "norm_mode": self.action_norm_mode,
            "mean": self.action_norm_mean.detach().cpu().tolist(),
            "std": self.action_norm_std.detach().cpu().tolist(),
            "q01": self.action_norm_q01.detach().cpu().tolist(),
            "q99": self.action_norm_q99.detach().cpu().tolist(),
        }

    @classmethod
    def from_vlm_pretrained(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        vlm_model_path: str | None = None,
        checkpoints_dir: str | None = None,
        local_files_only: bool = False,
        freeze_vlm: bool = True,
        vlm_lora: bool = False,
        vlm_lora_r: int = 64,
        vlm_lora_alpha: int = 128,
        vlm_lora_dropout: float = 0.05,
        attn_implementation: str = "flash_attention_2",
        action_dit_config: dict[str, Any] | None = None,
        action_head: str = "fm",
        action_fm_config: dict[str, Any] | None = None,
        raw_action_dim: int = D_RAW,
        loss_lambda_video: float = 0.0,
        loss_lambda_action: float = 1.0,
        loss_lambda_bone: float = 0.0,
        loss_lambda_bone_hand: float = 0.0,
        loss_lambda_bone_dir: float = 0.0,
        loss_lambda_hand_mse: float = 0.0,
        prompt_max_length: int = 512,
        past_action_window_size: int = 1,
        action_history_window: int | None = None,
        action_future_horizon: int | None = None,
        **kwargs,
    ):
        del kwargs, loss_lambda_video
        if action_dit_config is None:
            raise ValueError("`action_dit_config` is required.")
        if bool(vlm_lora) and not bool(freeze_vlm):
            raise ValueError(
                "vlm_lora=True requires freeze_vlm=True (Psi0: base frozen, adapters only)."
            )
        # FlashAttention path needs bf16/fp16; keep VLM bf16 even when action is fp32.
        vlm_dtype = (
            torch.bfloat16
            if torch_dtype not in (torch.float16, torch.bfloat16)
            else torch_dtype
        )
        vlm_tower = Qwen3VLTower.from_pretrained(
            model_path=vlm_model_path,
            checkpoints_dir=checkpoints_dir,
            device=device,
            torch_dtype=vlm_dtype,
            freeze=freeze_vlm,
            attn_implementation=attn_implementation,
            local_files_only=local_files_only,
        )
        if bool(vlm_lora):
            vlm_tower.apply_vlm_lora(
                r=int(vlm_lora_r),
                alpha=int(vlm_lora_alpha),
                dropout=float(vlm_lora_dropout),
            )
        action_cfg = dict(action_dit_config)
        action_cfg["text_dim"] = int(vlm_tower.action_context_dim)
        resolved_past_window = int(past_action_window_size)
        encoder = str(action_cfg.get("action_token_encoder", "linear")).strip().lower()
        if encoder == "dit4dit_prefix_query":
            resolved_history = (
                int(action_history_window)
                if action_history_window is not None
                else resolved_past_window
            )
            resolved_future_horizon = (
                int(action_future_horizon)
                if action_future_horizon is not None
                else resolved_history
            )
            action_cfg.setdefault("action_future_horizon", resolved_future_horizon)
        else:
            action_cfg["proprio_window"] = resolved_past_window
            resolved_history = None
            resolved_future_horizon = None

        action_expert = build_action_expert(
            action_head,
            action_cfg,
            raw_action_dim=raw_action_dim,
            device=device,
            torch_dtype=torch_dtype,
        )
        fm_cfg = (
            action_fm_config_from_mapping(dict(action_fm_config or {}))
            if action_head == "fm"
            else None
        )
        return cls(
            action_expert=action_expert,
            vlm_tower=vlm_tower,
            device=device,
            torch_dtype=torch_dtype,
            loss_lambda_video=0.0,
            loss_lambda_action=loss_lambda_action,
            loss_lambda_bone=loss_lambda_bone,
            loss_lambda_bone_hand=loss_lambda_bone_hand,
            loss_lambda_bone_dir=loss_lambda_bone_dir,
            loss_lambda_hand_mse=loss_lambda_hand_mse,
            prompt_max_length=prompt_max_length,
            action_head=action_head,
            action_fm_config=fm_cfg,
            past_action_window_size=resolved_past_window,
            action_history_window=resolved_history,
            action_future_horizon=resolved_future_horizon,
        )

    @classmethod
    def from_action_only(
        cls,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
        action_dit_config: dict[str, Any] | None = None,
        action_head: str = "fm",
        action_fm_config: dict[str, Any] | None = None,
        raw_action_dim: int = D_RAW,
        loss_lambda_action: float = 1.0,
        loss_lambda_bone: float = 0.0,
        loss_lambda_bone_hand: float = 0.0,
        loss_lambda_bone_dir: float = 0.0,
        loss_lambda_hand_mse: float = 0.0,
        prompt_max_length: int = 512,
        past_action_window_size: int = 1,
        action_history_window: int | None = None,
        action_future_horizon: int | None = None,
    ):
        """Build HeronE0 with action head only (no VLM tower loaded)."""
        if action_dit_config is None:
            raise ValueError("`action_dit_config` is required.")
        action_cfg = dict(action_dit_config)
        if "text_dim" not in action_cfg:
            raise ValueError("action_dit_config.text_dim is required when VLM is disabled.")
        resolved_past_window = int(past_action_window_size)
        encoder = str(action_cfg.get("action_token_encoder", "linear")).strip().lower()
        if encoder == "dit4dit_prefix_query":
            resolved_history = (
                int(action_history_window)
                if action_history_window is not None
                else resolved_past_window
            )
            resolved_future_horizon = (
                int(action_future_horizon)
                if action_future_horizon is not None
                else resolved_history
            )
            action_cfg.setdefault("action_future_horizon", resolved_future_horizon)
        else:
            action_cfg["proprio_window"] = resolved_past_window
            resolved_history = None
            resolved_future_horizon = None

        action_expert = build_action_expert(
            action_head,
            action_cfg,
            raw_action_dim=raw_action_dim,
            device=device,
            torch_dtype=torch_dtype,
        )
        fm_cfg = (
            action_fm_config_from_mapping(dict(action_fm_config or {}))
            if action_head == "fm"
            else None
        )
        return cls(
            action_expert=action_expert,
            vlm_tower=None,
            device=device,
            torch_dtype=torch_dtype,
            loss_lambda_video=0.0,
            loss_lambda_action=loss_lambda_action,
            loss_lambda_bone=loss_lambda_bone,
            loss_lambda_bone_hand=loss_lambda_bone_hand,
            loss_lambda_bone_dir=loss_lambda_bone_dir,
            loss_lambda_hand_mse=loss_lambda_hand_mse,
            prompt_max_length=prompt_max_length,
            action_head=action_head,
            action_fm_config=fm_cfg,
            past_action_window_size=resolved_past_window,
            action_history_window=resolved_history,
            action_future_horizon=resolved_future_horizon,
        )

    @staticmethod
    def _dummy_action_context(
        batch_size: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        text_dim: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx = torch.zeros(batch_size, 1, text_dim, device=device, dtype=dtype)
        mask = torch.ones(batch_size, 1, dtype=torch.bool, device=device)
        return ctx, mask

    @staticmethod
    def _repeat_batch_dim0(tensor: Optional[torch.Tensor], repeats: int) -> Optional[torch.Tensor]:
        if tensor is None or repeats <= 1:
            return tensor
        return tensor.repeat(repeats, *([1] * (tensor.ndim - 1)))

    def _repeat_action_batch(
        self,
        repeats: int,
        action_ctx: torch.Tensor,
        action_ctx_mask: torch.Tensor,
        action: torch.Tensor,
        action_is_pad: Optional[torch.Tensor],
        action_dim_is_pad: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if repeats <= 1:
            return action_ctx, action_ctx_mask, action, action_is_pad, action_dim_is_pad
        return (
            self._repeat_batch_dim0(action_ctx, repeats),
            self._repeat_batch_dim0(action_ctx_mask, repeats),
            self._repeat_batch_dim0(action, repeats),
            self._repeat_batch_dim0(action_is_pad, repeats),
            self._repeat_batch_dim0(action_dim_is_pad, repeats),
        )

    def build_inputs(self, sample, tiled: bool = False):
        del tiled
        action = sample["action"]
        if action.ndim != 3:
            raise ValueError(f"`action` must be [B,T,D], got {tuple(action.shape)}")

        action = action.to(device=self.device, dtype=self.torch_dtype)

        vlm_keys = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
        vlm_inputs: Dict[str, Any] = {}
        if self.uses_vlm_tower():
            vlm_inputs = {
                key: sample[key].to(device=self.device, non_blocking=True)
                for key in vlm_keys
                if key in sample
            }
            if len(vlm_inputs) != len(vlm_keys):
                raise ValueError(f"Sample missing VLM keys; expected {vlm_keys}")

        proprio = sample.get("proprio")
        if proprio is not None:
            proprio = proprio.to(device=self.device, dtype=self.torch_dtype)

        return {
            **vlm_inputs,
            "action": action,
            "proprio": proprio,
            "action_is_pad": sample.get("action_is_pad"),
            "action_dim_is_pad": sample.get("action_dim_is_pad"),
            "image_is_pad": sample.get("image_is_pad"),
            **{
                key: sample[key]
                for key in (
                    "action_ctx",
                    "action_ctx_mask",
                )
                if key in sample
            },
        }

    def set_frozen_towers_eval(self) -> None:
        """Keep frozen VLM in eval while action_expert trains.

        LoRA: keep tower in train() so adapter dropout is active; base stays frozen.
        """
        if self.vlm_tower is not None:
            if self.vlm_lora_enabled():
                self.vlm_tower.train()
            elif getattr(self.vlm_tower, "freeze", True):
                self.vlm_tower.eval()
        self.action_expert.train()

    def uses_robot7d_action(self) -> bool:
        """Legacy LIBERO 7D head — removed; always False."""
        return False

    def uses_robot_lowdim_action(self) -> bool:
        """Legacy 7/36/100-d robot heads — removed; always False."""
        return False

    def _embed_action_contexts(
        self,
        action_ctx: torch.Tensor,
        vggt_ctx: Optional[torch.Tensor] = None,
        *,
        context_emb: Optional[torch.Tensor] = None,
        vggt_context_emb: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Project VLM hidden states once (train + cached eval)."""
        # VGGT tower removed; keep kwargs so dual-hwc session still unpacks.
        del vggt_ctx
        action_expert = unwrap_ddp_module(self.action_expert)
        if context_emb is None:
            embed = getattr(action_expert, "text_embedding", None)
            # LoRA needs grads through action_ctx → text_embedding; frozen path detaches.
            if self.vlm_lora_enabled():
                ctx = action_ctx
            else:
                ctx = action_ctx.detach().clone()
            context_emb = ctx if embed is None else embed(ctx)
        return context_emb, vggt_context_emb

    def _resolve_action_context(
        self,
        *,
        inputs: Optional[Dict[str, Any]] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if inputs is not None and "action_ctx" in inputs and "action_ctx_mask" in inputs:
            return inputs["action_ctx"].detach().clone(), inputs["action_ctx_mask"]
        if not self.uses_vlm_tower():
            batch_size = int(inputs["action"].shape[0]) if inputs is not None else 1
            return self._dummy_action_context(
                batch_size,
                device=self.device,
                dtype=self.torch_dtype,
                text_dim=self.text_dim,
            )
        required = ("input_ids", "attention_mask", "pixel_values", "image_grid_thw")
        if inputs is None or any(k not in inputs for k in required):
            raise ValueError(f"VLM action context requires inputs {required}")
        return self.vlm_tower.extract_action_context(
            inputs["input_ids"],
            inputs["attention_mask"],
            inputs["pixel_values"],
            inputs["image_grid_thw"],
            inputs.get("mm_token_type_ids"),
        )

    @staticmethod
    def _dim_valid_mask(
        action_dim_is_pad: Optional[torch.Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Optional[torch.Tensor]:
        if action_dim_is_pad is None:
            return None
        pad = action_dim_is_pad.to(device=device)
        if pad.ndim == 1:
            return (~pad).to(dtype=dtype).view(1, 1, -1)
        if pad.ndim == 2:
            return (~pad).to(dtype=dtype).unsqueeze(0)
        return (~pad).to(dtype=dtype)

    def configure_rtc(
        self,
        *,
        enabled: bool = False,
        max_delay: int = 8,
        inference_delay: int = 6,
        execution_horizon: int = 25,
        schedule: str = "exponential",
    ) -> None:
        self.rtc_enabled = bool(enabled)
        self.rtc_max_delay = max(1, int(max_delay))
        self.rtc_inference_delay = max(1, int(inference_delay))
        self.rtc_execution_horizon = max(1, int(execution_horizon))
        self.rtc_schedule = str(schedule)

    def configure_deploy_proprio_align(
        self,
        *,
        enabled: bool = False,
        exclude_body_root: bool = False,
        include_prev_sonic_latent: bool = False,
    ) -> None:
        """Train/infer prefix with only G1-observable unified dims (SMPL zeroed)."""
        self.deploy_align_proprio_prefix = bool(enabled)
        self.deploy_align_exclude_body_root = bool(exclude_body_root)
        self.deploy_align_prefix_prev_sonic_latent = bool(include_prev_sonic_latent)

    def configure_state_dropout(self, prob: float) -> None:
        """GR00T-style: zero entire proprio/prefix conditioning per sample while training."""
        self.state_dropout_prob = max(0.0, min(1.0, float(prob)))

    def configure_vision_dropout(self, prob: float) -> None:
        """When state is kept: omit Qwen3-VL vision inputs for a random subset (text-only forward)."""
        self.vision_dropout_prob = max(0.0, min(1.0, float(prob)))

    def _sample_training_dropout_masks(
        self,
        batch_size: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self.training:
            zeros = torch.zeros(batch_size, dtype=torch.bool, device=device)
            return zeros, zeros
        if self.state_dropout_prob > 0:
            state_drop = torch.rand(batch_size, device=device) < self.state_dropout_prob
        else:
            state_drop = torch.zeros(batch_size, dtype=torch.bool, device=device)
        vision_drop = torch.zeros(batch_size, dtype=torch.bool, device=device)
        if self.vision_dropout_prob > 0:
            eligible = ~state_drop
            if bool(eligible.any()):
                trial = torch.rand(batch_size, device=device) < self.vision_dropout_prob
                vision_drop = eligible & trial
        return state_drop, vision_drop

    def _apply_state_dropout(
        self,
        state: torch.Tensor,
        dropout_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Zero full proprio/prefix tensor for a random subset of batch samples (train only)."""
        if not self.training or self.state_dropout_prob <= 0 or state.ndim < 2:
            return state
        batch_size = int(state.shape[0])
        if dropout_mask is None:
            dropout_mask = torch.rand(batch_size, device=state.device) < self.state_dropout_prob
        else:
            dropout_mask = dropout_mask.to(device=state.device, dtype=torch.bool)
        if not bool(dropout_mask.any()):
            return state
        out = state.clone()
        out[dropout_mask] = 0
        return out

    def _extract_action_context_with_dropout(
        self,
        vlm_inputs: Dict[str, Any],
        text_only_vlm_inputs: Optional[Dict[str, Any]],
        *,
        state_dropout_mask: Optional[torch.Tensor] = None,
        vision_dropout_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Vision/state dropout encode. Grad policy comes from ``extract_action_context``.

        Do not wrap this in ``@torch.no_grad``: LoRA needs grads through the tower.
        Frozen towers still no-grad inside ``extract_action_context``.
        """
        from e0core.models.vlm.preprocess import (
            merge_action_context_batches,
            slice_vlm_batch_indices,
        )

        batch_size = int(vlm_inputs["input_ids"].shape[0])
        device = vlm_inputs["input_ids"].device
        if state_dropout_mask is None or vision_dropout_mask is None:
            state_dropout_mask, vision_dropout_mask = self._sample_training_dropout_masks(
                batch_size, device
            )

        use_vision_dropout = (
            self.training
            and self.vision_dropout_prob > 0
            and text_only_vlm_inputs is not None
            and bool(vision_dropout_mask.any())
        )
        if not use_vision_dropout:
            ctx, mask = self.vlm_tower.extract_action_context(
                vlm_inputs["input_ids"],
                vlm_inputs["attention_mask"],
                vlm_inputs.get("pixel_values"),
                vlm_inputs.get("image_grid_thw"),
                vlm_inputs.get("mm_token_type_ids"),
            )
            return ctx, mask, state_dropout_mask, vision_dropout_mask

        keep_idx = (~vision_dropout_mask).nonzero(as_tuple=True)[0]
        drop_idx = vision_dropout_mask.nonzero(as_tuple=True)[0]
        groups: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        if keep_idx.numel() > 0:
            vis = slice_vlm_batch_indices(vlm_inputs, keep_idx)
            hidden, ctx_mask = self.vlm_tower.extract_action_context(
                vis["input_ids"],
                vis["attention_mask"],
                vis["pixel_values"],
                vis["image_grid_thw"],
                vis.get("mm_token_type_ids"),
            )
            groups.append((keep_idx, hidden, ctx_mask))
        if drop_idx.numel() > 0:
            text = slice_vlm_batch_indices(text_only_vlm_inputs, drop_idx)
            hidden, ctx_mask = self.vlm_tower.extract_action_context(
                text["input_ids"],
                text["attention_mask"],
                pixel_values=None,
                image_grid_thw=None,
                mm_token_type_ids=text.get("mm_token_type_ids"),
            )
            groups.append((drop_idx, hidden, ctx_mask))

        hidden_dim = int(groups[0][1].shape[-1])
        ctx, mask = merge_action_context_batches(
            batch_size,
            groups,
            hidden_dim=hidden_dim,
            device=device,
            dtype=groups[0][1].dtype,
        )
        return ctx, mask, state_dropout_mask, vision_dropout_mask

    def _training_prefix_steps(self) -> int:
        if self.uses_history_action_input():
            return int(self.action_history_window or 0)
        return int(self.past_action_window_size)

    def _mask_training_action_prefix(self, action: torch.Tensor) -> torch.Tensor:
        if not self.deploy_align_proprio_prefix:
            return action
        w = self._training_prefix_steps()
        if w <= 0:
            return action
        from e0core.inference.deploy_proprio import mask_action_prefix_to_deploy_robot_observable

        return mask_action_prefix_to_deploy_robot_observable(
            action,
            prefix_steps=w,
            mean=self.action_norm_mean,
            std=self.action_norm_std,
            exclude_body_root=bool(getattr(self, "deploy_align_exclude_body_root", False)),
            include_prev_sonic_latent=bool(
                getattr(self, "deploy_align_prefix_prev_sonic_latent", False)
            ),
        )


    def _fm_train_forward(
        self,
        future_action: torch.Tensor,
        action_ctx: torch.Tensor,
        action_ctx_mask: torch.Tensor,
        *,
        context_emb=None,
        proprio_tokens=None,
        flow_source=None,
        adaln_kw=None,
    ):
        """Corrupt + optional hard-prefix RTC + velocity predict for FM training_loss."""
        from e0core.inference.rtc import (
            apply_fm_rtc_prefix_timestep,
            apply_fm_rtc_train_prefix,
            sample_rtc_delay,
            sample_rtc_postfix_mask,
        )

        adaln_kw = dict(adaln_kw or {})
        batch_size = int(future_action.shape[0])
        horizon = int(future_action.shape[1])
        # starVLA QwenGR00T: expand clean/ctx first, then sample independent noise/t.
        R = max(1, int(getattr(self.action_fm.cfg, "repeated_diffusion_steps", 1) or 1))
        if R > 1:
            def _rep(x):
                if x is None:
                    return None
                return x.repeat(R, *([1] * (x.ndim - 1)))

            future_action = _rep(future_action)
            action_ctx = _rep(action_ctx)
            action_ctx_mask = _rep(action_ctx_mask)
            context_emb = _rep(context_emb)
            proprio_tokens = _rep(proprio_tokens)
            for k in list(adaln_kw.keys()):
                adaln_kw[k] = _rep(adaln_kw[k])
            if flow_source is not None:
                flow_source = _rep(flow_source)
            batch_size = int(future_action.shape[0])
        noise = (
            flow_source
            if flow_source is not None
            else torch.randn_like(future_action)
        )
        t_cont = self.action_fm.sample_training_t(
            batch_size, future_action.device, future_action.dtype
        )
        noisy_action = self.action_fm.corrupt(future_action, noise, t_cont)
        target_velocity = self.action_fm.training_target(future_action, noise)
        t_disc = self.action_fm.discretize_t(t_cont)
        rtc_postfix = None
        if self.rtc_enabled:
            delay = sample_rtc_delay(
                batch_size,
                horizon,
                int(self.rtc_max_delay),
                device=future_action.device,
            )
            noisy_action = apply_fm_rtc_train_prefix(noisy_action, future_action, delay)
            t_disc = apply_fm_rtc_prefix_timestep(
                t_disc,
                delay,
                horizon,
                clean_t=self.action_fm.clean_timestep_bucket(),
            )
            rtc_postfix = sample_rtc_postfix_mask(
                batch_size,
                horizon,
                int(self.rtc_max_delay),
                device=future_action.device,
                delay=delay,
            ).squeeze(-1)
        pred_velocity = self._predict_velocity(
            noisy_action,
            t_disc,
            action_ctx,
            action_ctx_mask,
            context_emb=context_emb,
            proprio_tokens=proprio_tokens,
            **adaln_kw,
        )
        action_est = self.action_fm.estimate_clean(noisy_action, pred_velocity, t_cont)
        return pred_velocity, target_velocity, action_est, rtc_postfix

    def _rtc_postfix_mask(
        self,
        batch_size: int,
        horizon: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        """Psi0-style training RTC: random prefix delay, supervise postfix only."""
        if not self.rtc_enabled:
            return None
        from e0core.inference.rtc import sample_rtc_postfix_mask

        return sample_rtc_postfix_mask(
            int(batch_size),
            int(horizon),
            int(self.rtc_max_delay),
            device=device,
        )

    def _compute_action_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        action_is_pad: Optional[torch.Tensor],
        action_dim_is_pad: Optional[torch.Tensor],
        *,
        rtc_postfix_mask: Optional[torch.Tensor] = None,
        apply_excludes: bool = True,
    ) -> torch.Tensor:
        if apply_excludes:
            action_dim_is_pad = self._mask_excluded_action_dims(action_dim_is_pad, pred)
        loss = F.mse_loss(pred.float(), target.float(), reduction="none")
        dim_valid = self._dim_valid_mask(action_dim_is_pad, loss.device, loss.dtype)
        if dim_valid is not None:
            loss = loss * dim_valid
        if action_is_pad is not None:
            token_valid = (~action_is_pad).to(device=loss.device, dtype=loss.dtype).unsqueeze(-1)
            loss = loss * token_valid
        if rtc_postfix_mask is not None:
            loss = loss * rtc_postfix_mask.to(device=loss.device, dtype=loss.dtype)
        if dim_valid is not None and action_is_pad is not None:
            token_valid = (~action_is_pad).float().unsqueeze(-1)
            denom = (dim_valid * token_valid).sum().clamp(min=1.0)
            if rtc_postfix_mask is not None:
                denom = (dim_valid * token_valid * rtc_postfix_mask.to(dtype=loss.dtype)).sum().clamp(
                    min=1.0
                )
            return loss.sum() / denom
        if dim_valid is not None:
            denom = dim_valid.sum().clamp(min=1.0)
            if rtc_postfix_mask is not None:
                denom = (dim_valid * rtc_postfix_mask.to(dtype=loss.dtype)).sum().clamp(min=1.0)
            return loss.sum() / denom
        if action_is_pad is not None:
            token_valid = (~action_is_pad).float().unsqueeze(-1)
            if rtc_postfix_mask is not None:
                denom = (
                    token_valid * rtc_postfix_mask.to(device=loss.device, dtype=loss.dtype)
                ).expand_as(loss).sum().clamp(min=1.0)
            else:
                denom = token_valid.expand_as(loss).sum().clamp(min=1.0)
            return loss.sum() / denom
        if rtc_postfix_mask is not None:
            denom = rtc_postfix_mask.to(device=loss.device, dtype=loss.dtype).expand_as(loss).sum().clamp(
                min=1.0
            )
            return loss.sum() / denom
        return loss.mean()

    def configure_action_loss_exclude_slices(self, names: Sequence[str] | None) -> None:
        """Dims to drop from train ``loss_action`` (also skipped in slice logs)."""
        self.action_loss_exclude_slices = tuple(
            str(n).strip() for n in (names or ()) if str(n).strip()
        )

    def _mask_excluded_action_dims(
        self,
        action_dim_is_pad: Optional[torch.Tensor],
        ref: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        """OR-in ``action_loss_exclude_slices`` as pad (ignored by MSE)."""
        names = getattr(self, "action_loss_exclude_slices", ()) or ()
        if not names:
            return action_dim_is_pad
        from e0core.schema.unified_action_schema import D_UNIFIED, SLICES

        if action_dim_is_pad is None:
            d = int(ref.shape[-1])
            pad = torch.zeros(
                *ref.shape[:-1], d, dtype=torch.bool, device=ref.device
            )
        else:
            pad = action_dim_is_pad.to(device=ref.device).clone()
        for name in names:
            if name not in SLICES:
                raise KeyError(f"unknown action slice {name!r}")
            s, e = SLICES[name]
            if e > pad.shape[-1]:
                raise ValueError(
                    f"slice {name} [{s}:{e}) exceeds action dim {pad.shape[-1]}"
                )
            pad[..., s:e] = True
        del D_UNIFIED
        return pad

    def _unified_slice_loss_logs(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        action_is_pad: Optional[torch.Tensor],
        action_dim_is_pad: Optional[torch.Tensor],
        *,
        rtc_postfix_mask: Optional[torch.Tensor] = None,
    ) -> dict[str, float]:
        """Log masked MSE only for slices that still contribute to train loss."""
        from e0core.schema.unified_action_schema import SLICES

        excluded = set(getattr(self, "action_loss_exclude_slices", ()) or ())
        out: dict[str, float] = {}
        for name, key in (
            ("loss_qpos", "g1_body_qpos_36"),
            ("loss_sonic", "sonic_motion_token_64"),
            ("loss_revo2", "revo2_hand_12"),
            ("loss_gravity", "projected_gravity_xyz"),
        ):
            if key in excluded:
                continue
            s, e = SLICES[key]
            dim_pad = (
                None if action_dim_is_pad is None else action_dim_is_pad[..., s:e]
            )
            out[name] = float(
                self._compute_action_loss(
                    pred[..., s:e],
                    target[..., s:e],
                    action_is_pad,
                    dim_pad,
                    rtc_postfix_mask=rtc_postfix_mask,
                    apply_excludes=False,
                ).item()
            )
        return out

    def _compute_robot_action_decoder_loss(
        self,
        pred_norm_7d: torch.Tensor,
        target_norm_7d: torch.Tensor,
        action_is_pad: Optional[torch.Tensor],
        *,
        rtc_postfix_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """L1/MSE on normalized 7D controls (VLA-Adapter ``L1Loss(pred, gt_norm)``)."""
        pred = pred_norm_7d
        target = target_norm_7d.to(device=pred.device, dtype=pred.dtype)
        loss_type = str(getattr(self, "robot_action_loss_type", "mse")).strip().lower()
        if loss_type == "l1":
            loss_fn = F.l1_loss
        else:
            loss_fn = F.mse_loss
        loss = loss_fn(pred, target, reduction="none")
        if action_is_pad is not None:
            token_valid = (~action_is_pad).to(device=loss.device, dtype=loss.dtype).unsqueeze(-1)
            loss = loss * token_valid
            if rtc_postfix_mask is not None:
                loss = loss * rtc_postfix_mask.to(device=loss.device, dtype=loss.dtype)
                denom = (token_valid * rtc_postfix_mask.to(dtype=loss.dtype)).sum().clamp(min=1.0)
            else:
                denom = token_valid.sum().clamp(min=1.0)
            return loss.sum() / (denom * float(pred.shape[-1]))
        if rtc_postfix_mask is not None:
            denom = rtc_postfix_mask.to(dtype=loss.dtype).sum().clamp(min=1.0) * float(pred.shape[-1])
            return (loss * rtc_postfix_mask.to(dtype=loss.dtype)).sum() / denom
        return loss.mean()

    def _action_proprio_future(
        self,
        action: torch.Tensor,
        action_is_pad: Optional[torch.Tensor],
        action_dim_is_pad: Optional[torch.Tensor] = None,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        w = self.past_action_window_size
        proprio, future = split_proprio_future(action, w)
        future_pad = split_proprio_future_pad(action_is_pad, w)
        future_dim_pad = split_proprio_future_dim_pad(action_dim_is_pad, w)
        return proprio, future, future_pad, future_dim_pad

    def _action_history_future(
        self,
        action: torch.Tensor,
        action_is_pad: Optional[torch.Tensor],
        action_dim_is_pad: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if self.action_history_window is None:
            raise RuntimeError("action_history_window is required for history-mode training.")
        w = self.action_history_window
        future_horizon = self.action_future_horizon
        history, future = split_history_future(action, w, future_horizon=future_horizon)
        future_pad = split_history_future_pad(action_is_pad, w)
        future_dim_pad = split_history_future_dim_pad(action_dim_is_pad, w)
        return history, future, future_pad, future_dim_pad

    def _predict_velocity(
        self,
        noisy_action: torch.Tensor,
        timestep_disc: torch.Tensor,
        action_context: torch.Tensor,
        action_context_mask: torch.Tensor,
        *,
        context_emb: Optional[torch.Tensor] = None,
        proprio_tokens: Optional[torch.Tensor] = None,
        goal_tokens: Optional[torch.Tensor] = None,
        goal_mask: Optional[torch.Tensor] = None,
        vlm_age: Optional[torch.Tensor] = None,
        offset: Optional[torch.Tensor] = None,
        task_is_nav: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.action_head != "fm":
            raise RuntimeError("_predict_velocity requires action_head='fm'.")
        return self.action_expert(
            noisy_action,
            timestep_disc,
            action_context,
            action_context_mask,
            context_emb=context_emb,
            proprio_tokens=proprio_tokens,
            goal_tokens=goal_tokens,
            goal_mask=goal_mask,
            vlm_age=vlm_age,
            offset=offset,
            task_is_nav=task_is_nav,
        )

    def _exec_adaln_kwargs(self, sample: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        if not needs_exec_clocks(self):
            return {}
        raw = sample.get("exec_step")
        if raw is None:
            raw = sample.get("frame_index")
        if raw is None:
            raise ValueError(
                "offset AdaLN requires sample['exec_step'] or sample['frame_index']"
            )
        steps = raw.to(device=self.device, dtype=torch.long).reshape(-1)
        offset, vlm_age = clocks_from_steps(steps)
        return {"offset": offset, "vlm_age": vlm_age}

    def _predict_action_chunk(
        self,
        action_tokens: torch.Tensor,
        action_context: torch.Tensor,
        action_context_mask: torch.Tensor,
        *,
        context_emb: Optional[torch.Tensor] = None,
        proprio_tokens: Optional[torch.Tensor] = None,
        goal_tokens: Optional[torch.Tensor] = None,
        goal_mask: Optional[torch.Tensor] = None,
        vlm_age: Optional[torch.Tensor] = None,
        offset: Optional[torch.Tensor] = None,
        rtc_delay: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.action_head == "act":
            return self.action_expert(
                action_tokens,
                action_context,
                action_context_mask,
                context_emb=context_emb,
                proprio_tokens=proprio_tokens,
                goal_tokens=goal_tokens,
                goal_mask=goal_mask,
                vlm_age=vlm_age,
                offset=offset,
                rtc_delay=rtc_delay,
            )
        raise RuntimeError("_predict_action_chunk for ACT requires action_head='act'.")

    def training_loss(self, sample, tiled: bool = False):
        inputs = self.build_inputs(sample, tiled=tiled)
        action = inputs["action"]
        action_is_pad = inputs["action_is_pad"]
        action_dim_is_pad = inputs["action_dim_is_pad"]
        loss_dict: Dict[str, float] = {}
        # skip D2H loss logs unless runtime sets _host_loss_logs (log steps)
        host_loss_logs = bool(sample.get("_host_loss_logs", True))
        state_dropout_mask = sample.get("state_dropout_mask")
        if state_dropout_mask is not None:
            state_dropout_mask = state_dropout_mask.to(device=self.device)

        if "action_ctx" in inputs and "action_ctx_mask" in inputs:
            if self.vlm_lora_enabled():
                raise RuntimeError(
                    "vlm.lora=True forbids precomputed action_ctx (no VLM frame-latent cache). "
                    "Use live dual-view encode via input_ids/pixel_values."
                )
            action_ctx = inputs["action_ctx"]
            action_ctx_mask = inputs["action_ctx_mask"]
        elif self.uses_vlm_tower():
            lora_on = self.vlm_lora_enabled()
            encode_ctx = torch.enable_grad() if lora_on else torch.inference_mode()
            with encode_ctx:
                text_only = sample.get("vlm_inputs_text_only")
                if (
                    self.training
                    and text_only is not None
                    and (
                        self.state_dropout_prob > 0
                        or self.vision_dropout_prob > 0
                    )
                ):
                    text_only_gpu = {
                        k: v.to(device=self.device, non_blocking=True)
                        for k, v in text_only.items()
                        if torch.is_tensor(v)
                    }
                    vlm_inputs = {
                        k: inputs[k]
                        for k in (
                            "input_ids",
                            "attention_mask",
                            "pixel_values",
                            "image_grid_thw",
                            "mm_token_type_ids",
                        )
                        if k in inputs
                    }
                    action_ctx, action_ctx_mask, state_dropout_mask, _ = (
                        self._extract_action_context_with_dropout(
                            vlm_inputs,
                            text_only_gpu,
                            state_dropout_mask=state_dropout_mask,
                        )
                    )
                else:
                    action_ctx, action_ctx_mask = self._resolve_action_context(inputs=inputs)
            if not lora_on:
                action_ctx = action_ctx.detach().clone()
                action_ctx_mask = action_ctx_mask.detach().clone()
        else:
            action_ctx, action_ctx_mask = self._dummy_action_context(
                action.shape[0],
                device=action.device,
                dtype=action.dtype,
                text_dim=self.text_dim,
            )

        repeats = max(1, int(getattr(self, "repeated_action_steps", 1)))
        action_ctx, action_ctx_mask, action, action_is_pad, action_dim_is_pad = (
            self._repeat_action_batch(
                repeats, action_ctx, action_ctx_mask, action, action_is_pad, action_dim_is_pad
            )
        )
        if state_dropout_mask is not None and repeats > 1:
            state_dropout_mask = self._repeat_batch_dim0(
                state_dropout_mask.unsqueeze(-1), repeats
            ).squeeze(-1)

        # When batch supplies proprio41, skip 512-d deploy_align prefix mask.
        external_proprio = inputs.get("proprio")
        if external_proprio is None:
            action = self._mask_training_action_prefix(action)
        else:
            external_proprio = self._repeat_batch_dim0(external_proprio, repeats)

        context_emb = (
            self._embed_action_contexts(action_ctx)[0]
            if self.uses_cross_attn_context()
            else None
        )

        if self.uses_history_action_input():

            history, future_action, future_pad, future_dim_pad = self._action_history_future(

                action, action_is_pad, action_dim_is_pad

            )
            history_cond = self._apply_state_dropout(history, dropout_mask=state_dropout_mask)
            adaln_kw = self._exec_adaln_kwargs(sample)

            if self.action_head == "act":

                pred_action = self._predict_action_chunk(

                    history_cond,

                    action_ctx,

                    action_ctx_mask,

                    context_emb=context_emb,


                    **adaln_kw,

                )

                loss_action = self._compute_action_loss(

                    pred_action, future_action, future_pad, future_dim_pad,

                    rtc_postfix_mask=self._rtc_postfix_mask(

                        future_action.shape[0], future_action.shape[1], future_action.device

                    ),

                )

                action_est = pred_action

            else:

                flow_source = history_to_flow_source(history, future_action.shape[1])

                pred_velocity, target_velocity, action_est, rtc_postfix = self._fm_train_forward(

                    future_action,

                    action_ctx,

                    action_ctx_mask,

                    context_emb=context_emb,

                    flow_source=flow_source,

                    adaln_kw=adaln_kw,

                )

                loss_action = self._compute_action_loss(

                    pred_velocity, target_velocity, future_pad, future_dim_pad,

                    rtc_postfix_mask=rtc_postfix,

                )

        else:

            if external_proprio is not None:
                w = int(external_proprio.shape[1])
                proprio = external_proprio
                future_action = action[:, w:]
                future_pad = (
                    None if action_is_pad is None else action_is_pad[:, w:]
                )
                future_dim_pad = (
                    None if action_dim_is_pad is None else action_dim_is_pad[:, w:]
                )
            else:
                proprio, future_action, future_pad, future_dim_pad = self._action_proprio_future(
                    action, action_is_pad, action_dim_is_pad
                )
            proprio = self._apply_state_dropout(proprio, dropout_mask=state_dropout_mask)
            adaln_kw = self._exec_adaln_kwargs(sample)

            if self.action_head == "act":

                placeholder = make_future_action_placeholder(

                    future_action.shape[0],

                    future_action.shape[1],

                    future_action.shape[2],

                    device=future_action.device,

                    dtype=future_action.dtype,

                )

                pred_action = self._predict_action_chunk(

                    placeholder,

                    action_ctx,

                    action_ctx_mask,

                    context_emb=context_emb,


                    proprio_tokens=proprio,

                    **adaln_kw,

                )

                if (

                    inputs.get("robot_action_7d") is not None

                    or inputs.get("robot_future_delta_7d") is not None

                    or inputs.get("robot_future_36d") is not None

                    or inputs.get("robot_future_100d") is not None

                ) and self.uses_robot_lowdim_action():

                    loss_action = self._compute_robot_action_decoder_loss(

                        pred_action,

                        future_action,

                        future_pad,

                        rtc_postfix_mask=self._rtc_postfix_mask(

                            future_action.shape[0], future_action.shape[1], future_action.device

                        ),

                    )

                else:

                    loss_action = self._compute_action_loss(

                        pred_action, future_action, future_pad, future_dim_pad,

                        rtc_postfix_mask=self._rtc_postfix_mask(

                            future_action.shape[0], future_action.shape[1], future_action.device

                        ),

                    )

                action_est = pred_action

            else:

                pred_velocity, target_velocity, action_est, rtc_postfix = self._fm_train_forward(

                    future_action,

                    action_ctx,

                    action_ctx_mask,

                    context_emb=context_emb,

                    proprio_tokens=proprio,

                    adaln_kw=self._exec_adaln_kwargs(sample),

                )

                loss_action = self._compute_action_loss(

                    pred_velocity, target_velocity, future_pad, future_dim_pad,

                    rtc_postfix_mask=rtc_postfix,

                )

        need_bone = (

            self.loss_lambda_bone > 0

            or self.loss_lambda_bone_hand > 0

            or self.loss_lambda_bone_dir > 0

            or self.loss_lambda_hand_mse > 0

        )

        if need_bone:

            loss_bone = bone_length_loss(

                action_est,

                future_action,

                action_is_pad=future_pad,

                action_dim_is_pad=future_dim_pad,

                norm_mean=self.action_norm_mean,

                norm_std=self.action_norm_std,

            )

            loss_bone_dir = bone_direction_loss(

                action_est,

                future_action,

                action_is_pad=future_pad,

                action_dim_is_pad=future_dim_pad,

                norm_mean=self.action_norm_mean,

                norm_std=self.action_norm_std,

            )

            loss_bone_hand = hand_bone_length_loss(

                action_est,

                future_action,

                action_is_pad=future_pad,

                action_dim_is_pad=future_dim_pad,

                norm_mean=self.action_norm_mean,

                norm_std=self.action_norm_std,

            )

            loss_hand_mse = hand_keypoints_mse_loss(

                action_est,

                future_action,

                action_is_pad=future_pad,

                action_dim_is_pad=future_dim_pad,

            )

        else:

            loss_bone = loss_bone_dir = loss_bone_hand = loss_hand_mse = loss_action.new_zeros(())
        if host_loss_logs:
            with torch.no_grad():
                loss_parts: list[tuple[str, torch.Tensor]] = [
                    ("loss_action", self.loss_lambda_action * loss_action),
                ]
                if self.loss_lambda_bone > 0:
                    loss_parts.append(("loss_bone", self.loss_lambda_bone * loss_bone))
                if self.loss_lambda_bone_hand > 0:
                    loss_parts.append(
                        ("loss_bone_hand", self.loss_lambda_bone_hand * loss_bone_hand)
                    )
                if self.loss_lambda_bone_dir > 0:
                    loss_parts.append(
                        ("loss_bone_dir", self.loss_lambda_bone_dir * loss_bone_dir)
                    )
                if self.loss_lambda_hand_mse > 0:
                    loss_parts.append(
                        ("loss_hand_mse", self.loss_lambda_hand_mse * loss_hand_mse)
                    )
                scaled = torch.stack([part.reshape(()) for _, part in loss_parts])
                for (name, _), value in zip(loss_parts, scaled.cpu().tolist()):
                    loss_dict[name] = float(value)
                # supervised slices only (excluded dims omitted from log)
                if (
                    action_est is not None
                    and future_action is not None
                    and tuple(action_est.shape) == tuple(future_action.shape)
                ):
                    loss_dict.update(
                        self._unified_slice_loss_logs(
                            action_est,
                            future_action,
                            future_pad,
                            future_dim_pad,
                            rtc_postfix_mask=self._rtc_postfix_mask(
                                future_action.shape[0],
                                future_action.shape[1],
                                future_action.device,
                            ),
                        )
                    )
        loss_total = (
            self.loss_lambda_action * loss_action
            + self.loss_lambda_bone * loss_bone
            + self.loss_lambda_bone_hand * loss_bone_hand
            + self.loss_lambda_bone_dir * loss_bone_dir
            + self.loss_lambda_hand_mse * loss_hand_mse
        )
        return loss_total, loss_dict

    @torch.no_grad()
    def predict_action_fm(
        self,
        action_context: torch.Tensor,
        action_context_mask: torch.Tensor,
        num_frames: int,
        *,
        batch_size: int = 1,
        context_emb: Optional[torch.Tensor] = None,
        proprio_tokens: Optional[torch.Tensor] = None,
        history: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Euler FM denoise: returns normalized actions [B, T, D]."""
        if self.action_head != "fm" or self.action_fm is None:
            raise RuntimeError("predict_action_fm requires action_head='fm'.")
        if context_emb is None:
            te = getattr(self.action_expert, "text_embedding", None)
            context_emb = te(action_context) if te is not None else action_context

        def _predict_velocity(noisy: torch.Tensor, t_disc: torch.Tensor) -> torch.Tensor:
            return self._predict_velocity(
                noisy,
                t_disc,
                action_context,
                action_context_mask,
                context_emb=context_emb,
                proprio_tokens=proprio_tokens,
            )

        initial_state: Optional[torch.Tensor] = None
        if self.uses_history_action_input():
            if history is None:
                raise ValueError("history is required for FM predict when uses_history_action_input=True")
            initial_state = history_to_flow_source(history, int(num_frames))

        return self.action_fm.denoise_euler(
            _predict_velocity,
            initial_state=initial_state,
            batch_size=int(batch_size),
            seq_len=int(num_frames),
            action_dim=self.action_expert.raw_action_dim,
            device=self.device,
            dtype=self.torch_dtype,
        )

    @torch.no_grad()
    def predict_action_fm_rtc_prefix(
        self,
        action_context: torch.Tensor,
        action_context_mask: torch.Tensor,
        num_frames: int,
        prev_actions: torch.Tensor,
        *,
        inference_delay: int,
        batch_size: int = 1,
        context_emb: Optional[torch.Tensor] = None,
        proprio_tokens: Optional[torch.Tensor] = None,
        history: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """FM denoise with frozen prefix (GR00T clean-end RTC)."""
        if self.action_head != "fm" or self.action_fm is None:
            raise RuntimeError("predict_action_fm_rtc_prefix requires action_head='fm'.")
        if context_emb is None:
            te = getattr(self.action_expert, "text_embedding", None)
            context_emb = te(action_context) if te is not None else action_context

        def _predict_velocity(noisy: torch.Tensor, t_disc: torch.Tensor) -> torch.Tensor:
            return self._predict_velocity(
                noisy,
                t_disc,
                action_context,
                action_context_mask,
                context_emb=context_emb,
                proprio_tokens=proprio_tokens,
            )

        initial_state: Optional[torch.Tensor] = None
        if self.uses_history_action_input():
            if history is None:
                raise ValueError("history is required for FM RTC when uses_history_action_input=True")
            initial_state = history_to_flow_source(history, int(num_frames))

        return self.action_fm.denoise_euler_rtc_prefix(
            _predict_velocity,
            prev_actions=prev_actions,
            inference_delay=int(inference_delay),
            initial_state=initial_state,
            batch_size=int(batch_size),
            seq_len=int(num_frames),
            action_dim=self.action_expert.raw_action_dim,
            device=self.device,
            dtype=self.torch_dtype,
        )

    @torch.no_grad()
    def predict_action_act(
        self,
        action_context: torch.Tensor,
        action_context_mask: torch.Tensor,
        num_frames: int,
        *,
        batch_size: int = 1,
        context_emb: Optional[torch.Tensor] = None,
        proprio_tokens: Optional[torch.Tensor] = None,
        history: Optional[torch.Tensor] = None,
        vlm_age: Optional[torch.Tensor] = None,
        offset: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Direct regression: returns normalized actions [B, T, D]."""
        if self.uses_history_action_input():
            if history is None:
                raise ValueError("history is required when uses_history_action_input=True")
            pred = self._predict_action_chunk(
                history,
                action_context,
                action_context_mask,
                context_emb=context_emb,
                vlm_age=vlm_age,
                offset=offset,
            )
            return pred[:, : int(num_frames)]
        placeholder = make_future_action_placeholder(
            int(batch_size),
            int(num_frames),
            self.action_expert.raw_action_dim,
            device=self.device,
            dtype=self.torch_dtype,
        )
        return self._predict_action_chunk(
            placeholder,
            action_context,
            action_context_mask,
            context_emb=context_emb,
            proprio_tokens=proprio_tokens,
            vlm_age=vlm_age,
            offset=offset,
        )

    @torch.no_grad()
    def predict_action(
        self,
        action_context: torch.Tensor,
        action_context_mask: torch.Tensor,
        num_frames: int,
        *,
        batch_size: int = 1,
        context_emb: Optional[torch.Tensor] = None,
        vggt_context: Optional[torch.Tensor] = None,
        vggt_context_mask: Optional[torch.Tensor] = None,
        vggt_context_emb: Optional[torch.Tensor] = None,
        proprio_tokens: Optional[torch.Tensor] = None,
        history: Optional[torch.Tensor] = None,
        vlm_age: Optional[torch.Tensor] = None,
        offset: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # VGGT tower removed; dual-hwc session still passes these as None.
        del vggt_context, vggt_context_mask, vggt_context_emb
        if self.action_head == "act":
            return self.predict_action_act(
                action_context,
                action_context_mask,
                num_frames,
                batch_size=batch_size,
                context_emb=context_emb,
                proprio_tokens=proprio_tokens,
                history=history,
                vlm_age=vlm_age,
                offset=offset,
            )
        return self.predict_action_fm(
            action_context,
            action_context_mask,
            num_frames,
            batch_size=batch_size,
            context_emb=context_emb,
            proprio_tokens=proprio_tokens,
            history=history,
        )

    @torch.no_grad()
    def predict_video(self, *args, **kwargs):
        raise NotImplementedError("Video generation removed; HeronE0 uses Qwen3-VL observation tower only.")

    @torch.no_grad()
    def predict_action_chunk(self, inputs: Dict[str, Any]) -> torch.Tensor:
        """Eval helper: predict future horizon (FM denoise or ACT regression)."""
        action_ctx, action_ctx_mask = self._resolve_action_context(inputs=inputs)
        action = inputs["action"]
        batch_size = int(action_ctx.shape[0])
        context_emb = inputs.get("context_emb")
        if context_emb is None:
            context_emb = self._embed_action_contexts(
                action_ctx,
                context_emb=context_emb,
            )[0]
        if self.uses_history_action_input():
            history, future, _, _ = self._action_history_future(
                action, inputs.get("action_is_pad"), inputs.get("action_dim_is_pad")
            )
            return self.predict_action(
                action_ctx,
                action_ctx_mask,
                future.shape[1],
                batch_size=batch_size,
                context_emb=context_emb,
                history=history,
            )
        external_proprio = inputs.get("proprio")
        if external_proprio is not None:
            w = int(external_proprio.shape[1])
            proprio = external_proprio.to(device=self.device, dtype=self.torch_dtype)
            future_h = int(action.shape[1] - w)
        else:
            proprio, future, _, _ = self._action_proprio_future(
                action, inputs.get("action_is_pad"), inputs.get("action_dim_is_pad")
            )
            future_h = int(future.shape[1])
        return self.predict_action(
            action_ctx,
            action_ctx_mask,
            future_h,
            batch_size=batch_size,
            context_emb=context_emb,
            proprio_tokens=proprio,
        )

    @torch.no_grad()
    def predict_action_fm_chunk(self, inputs: Dict[str, Any]) -> torch.Tensor:
        """Eval helper: full FM denoise on the clip future action horizon."""
        if self.action_head != "fm":
            raise RuntimeError("predict_action_fm_chunk requires action_head='fm'.")
        return self.predict_action_chunk(inputs)

    @torch.no_grad()
    def infer_action_sequence(
        self,
        input_image: torch.Tensor,
        prompt: str,
        num_frames: int,
        *,
        prompt_cache: Optional[Any] = None,
        processor: Optional[Any] = None,
        denormalize: bool = False,
    ) -> torch.Tensor:
        """Deploy FM chunk prediction (see ``ActionInferenceSession``)."""
        from e0core.inference.session import ActionInferenceSession

        session = ActionInferenceSession(self, processor=processor)
        session.prefill_from_image(input_image, prompt, prompt_cache=prompt_cache)
        return session.predict(num_frames, denormalize=denormalize)

    def load_checkpoint(self, path: str, optimizer=None, strict_mot: bool = False) -> dict:
        del strict_mot
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and "action_expert" in payload:
            load_action_expert_state_dict(self, payload["action_expert"], source=path)
            logger.info("Loaded action_expert-only checkpoint from %s", path)
            if isinstance(payload.get("vlm_lora"), dict) and payload["vlm_lora"]:
                self._load_vlm_lora_from_payload(payload, source=path)
        elif isinstance(payload, dict) and "model" in payload:
            load_model_state_dict(self, payload["model"], strict=False, source=path)
            logger.info("Loaded HeronE0 training checkpoint from %s", path)
            if isinstance(payload.get("vlm_lora"), dict) and payload["vlm_lora"]:
                self._load_vlm_lora_from_payload(payload, source=path)
        elif isinstance(payload, dict) and "mot" in payload:
            logger.warning(
                "FastWAM MoT checkpoint detected; loading action expert weights only (video tower unchanged)."
            )
            action_sd = {}
            for k, v in payload["mot"].items():
                if k.startswith("action."):
                    action_sd[k.replace("action.", "", 1)] = v
            if action_sd:
                self.action_expert.load_state_dict(action_sd, strict=False)
        elif isinstance(payload, dict) and "dit" in payload:
            logger.warning("Legacy Wan `dit` checkpoint ignored (VLM tower unchanged).")
        else:
            raise ValueError(f"Checkpoint missing `model`, `action_expert`, or compatible keys: {path}")
        if optimizer is not None and isinstance(payload, dict) and "optimizer" in payload:
            try:
                optimizer.load_state_dict(payload["optimizer"])
            except ValueError as exc:
                logger.warning(
                    "Skipping optimizer state from %s (%s); using freshly initialized optimizer.",
                    path,
                    exc,
                )
        return payload

    def _load_vlm_lora_from_payload(self, payload: dict, *, source: str = "") -> None:
        """Apply PEFT LoRA (if needed) then load adapter weights from checkpoint."""
        if self.vlm_tower is None or not hasattr(self.vlm_tower, "apply_vlm_lora"):
            raise RuntimeError(f"Checkpoint has vlm_lora but model has no Qwen3VLTower: {source}")
        cfg = payload.get("vlm_lora_config") or {}
        if not self.vlm_lora_enabled():
            self.vlm_tower.apply_vlm_lora(
                r=int(cfg.get("r", 8)),
                alpha=int(cfg.get("lora_alpha", 16)),
                dropout=float(cfg.get("lora_dropout", 0.05)),
            )
        self.vlm_tower.load_vlm_lora_state_dict(payload["vlm_lora"])
        logger.info(
            "Loaded vlm_lora (%d tensors) from %s",
            len(payload["vlm_lora"]),
            source or "checkpoint",
        )

    def save_checkpoint(self, path: str, optimizer=None, step=None) -> None:
        payload = {
            "model": self.state_dict(),
            "step": step,
            "torch_dtype": str(self.torch_dtype),
        }
        if self.vlm_lora_enabled() and self.vlm_tower is not None:
            payload["vlm_lora"] = self.vlm_tower.vlm_lora_state_dict()
            payload["vlm_lora_config"] = dict(getattr(self.vlm_tower, "lora_config", None) or {})
            payload["checkpoint_kind"] = "full_plus_vlm_lora"
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        torch.save(payload, path)

    def forward(self, *args, **kwargs):
        return self.training_loss(*args, **kwargs)
