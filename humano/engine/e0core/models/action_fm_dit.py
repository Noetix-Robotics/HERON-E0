"""GR00T / starVLA-style flow-matching Action DiT (2-way AdaLN + interleaved cross/self).

Structure matches ``FlowmatchingActionHead`` + ``cross_attention_dit.DiT``.
HeronE0 I/O preserved: VLM context, proprio/goal prefixes, exec ``offset``, done head.
AdaLN extension: ``temb = fuse(cat(t_emb, e_off))`` when ``adaln_mode=offset_only``.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from e0core.models.action_cross_attn import resolve_action_cross_attn_mode
from e0core.models.action_dit_config import resolve_action_dit_config
from e0core.models.groot_fm.action_encoder import ActionEncoder
from e0core.models.groot_fm.cross_attention_dit import DiT
from e0core.online.exec_time import (
    ADALN_MODE_NONE,
    ADALN_MODE_OFFSET_ONLY,
    ADALN_MODE_OFFSET_VLM_AGE,
    ADALN_MODE_VLM_AGE,
    OFFSET_BINS,
    VLM_AGE_PERIOD,
    fourier_progress,
)


class _MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer2(F.relu(self.layer1(x)))


class ActionFMDiT(nn.Module):
    """Predict FM velocity on an action chunk; conditions on VLM tokens via cross-attn."""

    def __init__(
        self,
        hidden_dim: int,
        raw_action_dim: int,
        ffn_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
        num_heads: int,
        attn_head_dim: int,
        num_layers: int,
        max_seq_len: int = 1024,
        use_gradient_checkpointing: bool = False,
        interleave_self_attention: bool = True,
        action_cross_attn_mode: Optional[str] = None,
        add_pos_embed: bool = True,
        proprio_window: int = 0,
        proprio_dim: int | None = None,
        input_embedding_dim: int | None = None,
        output_hidden_dim: int | None = None,
        num_root_goals: int | None = None,
        root_goal_dim: int | None = None,
        use_rope: bool = True,
        vlm_age_h: int = 0,
        age_freq_dim: int = 256,
        adaln_mode: str | None = None,
        offset_bins: int = OFFSET_BINS,
        vlm_age_period: int = VLM_AGE_PERIOD,
        enable_done_head: bool = False,
        num_target_vision_tokens: int = 32,
        dropout: float = 0.2,
        num_timestep_buckets: int = 1000,
        # Accepted for config/API compat; GR00T trunk is a single pass.
        recur_train_min: int = 1,
        recur_train_max: int = 1,
        recur_eval_depth: int = 1,
        recur_mid_layers: int = 2,
        **kwargs,
    ):
        super().__init__()
        del ffn_dim, eps, use_rope, kwargs
        dit_dim = int(input_embedding_dim or hidden_dim)
        dec_dim = int(output_hidden_dim) if output_hidden_dim is not None else dit_dim
        self.input_embedding_dim = dit_dim
        self.output_hidden_dim = dec_dim
        self.hidden_dim = dit_dim
        self.raw_action_dim = int(raw_action_dim)
        self.action_dim = self.raw_action_dim
        self.text_dim = int(text_dim)
        self.freq_dim = int(freq_dim)
        self.num_heads = int(num_heads)
        self.attn_head_dim = int(attn_head_dim)
        self.max_seq_len = int(max_seq_len)
        self.num_layers = int(num_layers)
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)
        self.recur_train_min = max(1, int(recur_train_min))
        self.recur_train_max = max(self.recur_train_min, int(recur_train_max))
        self.recur_eval_depth = max(1, int(recur_eval_depth))
        self.recur_mid_layers = max(0, int(recur_mid_layers))

        self.action_cross_attn_mode = resolve_action_cross_attn_mode(
            action_cross_attn_mode,
            interleave_self_attention=interleave_self_attention,
        )
        self.interleave_self_attention = self.action_cross_attn_mode == "interleave_vlm"
        self.add_pos_embed = bool(add_pos_embed)
        self.proprio_window = int(proprio_window)
        self.proprio_dim = (
            int(proprio_dim) if proprio_dim is not None else int(raw_action_dim)
        )
        self.num_root_goals = max(0, int(num_root_goals or 0))
        self.root_goal_dim = int(3 if root_goal_dim is None else root_goal_dim)
        self.num_target_vision_tokens = max(0, int(num_target_vision_tokens))
        self.use_learnable_action_query = False
        self.action_token_encoder = "linear"
        self.register_parameter("action_query", None)

        # GR00T DiT inner_dim = heads × head_dim. Prefer embedding width; adjust head_dim.
        if dit_dim % self.num_heads != 0:
            raise ValueError(
                f"input_embedding_dim/hidden_dim={dit_dim} must be divisible by "
                f"num_heads={self.num_heads}"
            )
        if dit_dim != self.num_heads * self.attn_head_dim:
            self.attn_head_dim = dit_dim // self.num_heads

        self.flow_action_encoder = ActionEncoder(self.raw_action_dim, dit_dim)
        self.proprio_encoder = (
            nn.Linear(self.proprio_dim, dit_dim) if self.proprio_window > 0 else None
        )
        self.goal_encoder = (
            nn.Linear(self.root_goal_dim, dit_dim, bias=False)
            if self.num_root_goals > 0
            else None
        )
        self.future_tokens = (
            nn.Embedding(self.num_target_vision_tokens, dit_dim)
            if self.num_target_vision_tokens > 0
            else None
        )
        if self.future_tokens is not None:
            nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)

        self.action_decoder = _MLP(dec_dim, dec_dim, self.raw_action_dim)
        # Compat: post-DiT features already at dec_dim; decoder maps to action.
        self.dit_out_proj = nn.Identity()
        self.enable_done_head = bool(enable_done_head)
        self.done_head = nn.Linear(dec_dim, 1) if self.enable_done_head else None

        # VLM tokens stay at text_dim for cross-attn (GR00T-style); no project-to-dit.
        self.text_embedding = None
        self.cross_attention_dim = int(text_dim)

        self._init_adaln(
            dit_dim,
            adaln_mode=adaln_mode,
            vlm_age_h=vlm_age_h,
            age_freq_dim=age_freq_dim,
            offset_bins=offset_bins,
            vlm_age_period=vlm_age_period,
        )

        if self.add_pos_embed:
            self.position_embedding = nn.Embedding(max_seq_len, dit_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        else:
            self.position_embedding = None

        self.model = DiT(
            num_attention_heads=self.num_heads,
            attention_head_dim=self.attn_head_dim,
            output_dim=dec_dim,
            num_layers=self.num_layers,
            dropout=float(dropout),
            attention_bias=True,
            activation_fn="gelu-approximate",
            norm_type="ada_norm",
            norm_elementwise_affine=False,
            final_dropout=True,
            positional_embeddings=None,
            interleave_self_attention=self.interleave_self_attention,
            cross_attention_dim=self.cross_attention_dim,
            max_num_positional_embeddings=max_seq_len,
        )
        # Checkpoints also reference the DiT layers through this alias.
        self.blocks = self.model.transformer_blocks
        self.task_trunk_from = -1
        self.blocks_nav = None
        self.blocks_wbc = None
        self.freqs = None
        self.time_embedding = None
        self.time_projection = None
        self.num_timestep_buckets = max(1, int(num_timestep_buckets))

    @property
    def output_proj(self) -> nn.Module:
        """Final action Linear (student re-inits ``.weight`` / ``.bias``)."""
        return self.action_decoder.layer2

    def _init_adaln(
        self,
        dit_dim: int,
        *,
        adaln_mode: str | None,
        vlm_age_h: int,
        age_freq_dim: int,
        offset_bins: int,
        vlm_age_period: int,
    ) -> None:
        """none: AdaLN is diffusion t only.

        offset_only: ``fourier_progress(offset) → Linear → cat(t_emb) → Linear → D``.
        """
        mode_in = str(adaln_mode or "").strip().lower()
        if mode_in == "offset":
            mode_in = ADALN_MODE_OFFSET_ONLY
        if not mode_in:
            mode_in = ADALN_MODE_NONE
        if mode_in == ADALN_MODE_VLM_AGE:
            raise ValueError("adaln_mode=vlm_age removed; use none|offset_only")
        if mode_in == ADALN_MODE_OFFSET_VLM_AGE:
            raise ValueError(
                "FM offset AdaLN is offset_only "
                "(fourier_progress || diffusion t); "
                "offset_vlm_age is not wired on this head"
            )
        if mode_in not in (ADALN_MODE_NONE, ADALN_MODE_OFFSET_ONLY):
            raise ValueError(
                f"adaln_mode must be none|offset_only, got {adaln_mode!r}"
            )
        self.adaln_mode = mode_in
        self.age_freq_dim = max(2, int(age_freq_dim))
        if self.age_freq_dim % 2 != 0:
            self.age_freq_dim += 1
        self.offset_bins = max(1, int(offset_bins))
        self.offset_max = self.offset_bins - 1
        self.vlm_age_period = max(1, int(vlm_age_period))
        self.vlm_age_h = 0 if mode_in == ADALN_MODE_OFFSET_ONLY else max(0, int(vlm_age_h))
        self.offset_embed = None
        self.offset_lift = None
        self.temb_fuse = None
        if mode_in == ADALN_MODE_OFFSET_ONLY:
            self.offset_lift = nn.Linear(self.age_freq_dim, dit_dim)
            self.temb_fuse = nn.Sequential(
                nn.SiLU(), nn.Linear(dit_dim * 2, dit_dim)
            )

    @classmethod
    def from_action_dit_config(
        cls,
        action_dit_config: dict[str, Any],
        raw_action_dim: int,
        device: str = "cuda",
        torch_dtype: torch.dtype = torch.bfloat16,
    ) -> "ActionFMDiT":
        cfg = resolve_action_dit_config(dict(action_dit_config))
        cfg.pop("action_dim", None)
        cfg.pop("backbone_embedding_dim", None)
        for legacy_key in (
            "use_action_query",
            "use_learnable_action_query",
            "num_action_queries",
            "num_query_adapter_layers",
            "num_query_refine_blocks",
            "query_adapter_heads",
            "future_placeholder_noise_std",
            "action_token_encoder",
            "action_future_horizon",
        ):
            cfg.pop(legacy_key, None)
        cfg.setdefault("interleave_self_attention", True)
        cfg.setdefault("add_pos_embed", True)
        cfg.setdefault("proprio_window", 0)
        cfg.setdefault("num_target_vision_tokens", 32)
        if str(cfg.get("adaln_mode", "")).strip().lower() == ADALN_MODE_OFFSET_VLM_AGE:
            cfg["adaln_mode"] = ADALN_MODE_OFFSET_ONLY
        return cls(raw_action_dim=raw_action_dim, **cfg).to(device=device, dtype=torch_dtype)

    def _batch_float(
        self,
        value: Optional[torch.Tensor],
        *,
        batch_size: int,
        device: torch.device,
        name: str,
    ) -> torch.Tensor:
        if value is None:
            raise ValueError(f"{name} is required for adaln_mode={self.adaln_mode!r}")
        t = value.reshape(-1).to(dtype=torch.float32)
        if t.device != device:
            t = t.to(device=device, non_blocking=True)
        if t.numel() == 1 and batch_size > 1:
            t = t.expand(batch_size)
        if t.shape[0] != batch_size:
            raise ValueError(f"{name} B={t.shape[0]} != batch {batch_size}")
        return t

    def _embed_vlm_context(self, context: torch.Tensor) -> torch.Tensor:
        if self.text_embedding is None:
            return context
        return self.text_embedding(context)

    def _normalize_fm_timestep(
        self,
        timestep: torch.Tensor,
        *,
        batch_size: int,
        seq_len: int,
    ) -> torch.Tensor:
        """Accept ``[B]`` or per-token ``[B,H]`` (RTC prefix t)."""
        if timestep.ndim == 1:
            if timestep.shape[0] not in (1, batch_size):
                raise ValueError(
                    f"`timestep` length must be 1 or batch_size={batch_size}, "
                    f"got {tuple(timestep.shape)}"
                )
            if timestep.shape[0] == 1 and batch_size > 1:
                if self.training:
                    raise ValueError(
                        "During training, FM timestep length must match batch_size."
                    )
                timestep = timestep.expand(batch_size)
            return timestep
        if timestep.ndim == 2:
            if tuple(timestep.shape) != (batch_size, seq_len):
                if timestep.shape[0] == 1 and batch_size > 1 and timestep.shape[1] == seq_len:
                    if self.training:
                        raise ValueError(
                            "During training, FM timestep batch must match batch_size."
                        )
                    timestep = timestep.expand(batch_size, -1)
                else:
                    raise ValueError(
                        f"`timestep` must be [B] or [B,H]=[{batch_size},{seq_len}], "
                        f"got {tuple(timestep.shape)}"
                    )
            return timestep
        raise ValueError(f"`timestep` must be [B] or [B,H], got {tuple(timestep.shape)}")

    def _fuse_offset_into_temb(
        self,
        temb: torch.Tensor,
        *,
        offset: Optional[torch.Tensor],
        batch_size: int,
    ) -> torch.Tensor:
        """``temb`` is ``[B,D]`` or ``[N,D]`` flat rows; fuse optional offset."""
        if self.adaln_mode == ADALN_MODE_NONE:
            return temb
        if self.offset_lift is None or self.temb_fuse is None:
            raise RuntimeError(
                f"adaln_mode={self.adaln_mode!r} missing offset_lift/temb_fuse"
            )
        steps_f = self._batch_float(
            offset, batch_size=batch_size, device=temb.device, name="offset"
        )
        if bool((steps_f < 0).any()):
            raise ValueError(
                f"offset/exec_steps must be >=0, min={float(steps_f.min())}"
            )
        if int(temb.shape[0]) != int(batch_size):
            # Per-token flat rows: repeat offset per action token.
            n = int(temb.shape[0])
            if n % batch_size != 0:
                raise RuntimeError(
                    f"temb rows {n} not divisible by batch {batch_size}"
                )
            steps_f = steps_f.repeat_interleave(n // batch_size, dim=0)
        feat = fourier_progress(
            steps_f, t_scale=self.offset_bins, freq_dim=self.age_freq_dim
        ).to(device=temb.device, dtype=temb.dtype)
        e_off = self.offset_lift(feat)
        return self.temb_fuse(torch.cat([temb, e_off], dim=-1))

    def _temb_from_timestep(
        self,
        timestep: torch.Tensor,
        *,
        offset: Optional[torch.Tensor],
        dtype: torch.dtype,
        prefix_len: int = 0,
        clean_timestep_bucket: int | None = None,
    ) -> torch.Tensor:
        """Build AdaLN temb: ``[B,D]`` or per-token ``[B,S,D]`` (RTC).

        When ``timestep`` is ``[B,H]``, action tokens get per-token temb; proprio /
        goal / future prefixes use the GR00T clean-end bucket temb.
        """
        batch_size = int(timestep.shape[0])
        if timestep.ndim == 1:
            t = timestep.long() if timestep.dtype != torch.long else timestep
            temb = self.model.timestep_encoder(t).to(dtype=dtype)
            return self._fuse_offset_into_temb(
                temb, offset=offset, batch_size=batch_size
            )

        # [B, H] → action temb [B, H, D], then prepend clean temb for prefixes.
        h = int(timestep.shape[1])
        t_flat = timestep.reshape(-1)
        if t_flat.dtype != torch.long:
            t_flat = t_flat.long()
        act_temb = self.model.timestep_encoder(t_flat).to(dtype=dtype)
        act_temb = self._fuse_offset_into_temb(
            act_temb, offset=offset, batch_size=batch_size
        ).view(batch_size, h, -1)

        pref = max(0, int(prefix_len))
        if pref <= 0:
            return act_temb

        if clean_timestep_bucket is not None:
            t_clean = torch.full(
                (batch_size,), int(clean_timestep_bucket), device=timestep.device, dtype=torch.long
            )
        else:
            t_clean = timestep[:, 0].long()
        clean_temb = self.model.timestep_encoder(t_clean).to(dtype=dtype)
        clean_temb = self._fuse_offset_into_temb(
            clean_temb, offset=offset, batch_size=batch_size
        )
        pref_temb = clean_temb.unsqueeze(1).expand(-1, pref, -1)
        return torch.cat([pref_temb, act_temb], dim=1)

    def pre_dit(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        *,
        context_emb: Optional[torch.Tensor] = None,
        proprio_tokens: Optional[torch.Tensor] = None,
        goal_tokens: Optional[torch.Tensor] = None,
        goal_mask: Optional[torch.Tensor] = None,
        vlm_age: Optional[torch.Tensor] = None,
        offset: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """Pack tokens + AdaLN temb (debug / unit-test hook)."""
        del vlm_age
        if action_tokens.ndim != 3:
            raise ValueError(f"`action_tokens` must be [B,T,D], got {tuple(action_tokens.shape)}")
        batch_size, seq_len, _ = action_tokens.shape
        timestep = self._normalize_fm_timestep(timestep, batch_size=batch_size, seq_len=seq_len)
        if self.proprio_encoder is None:
            proprio_tokens = None
        tokens, meta = self._encode_fm_action_tokens(
            action_tokens,
            timestep,
            proprio_tokens,
            goal_tokens=goal_tokens,
            goal_mask=goal_mask,
        )
        if context_emb is None:
            context_emb = self._embed_vlm_context(context)
        prefix_len = int(meta["proprio_len"]) + int(meta["goal_len"]) + int(
            meta.get("future_len", 0)
        )
        temb = self._temb_from_timestep(
            timestep,
            offset=offset,
            dtype=tokens.dtype,
            prefix_len=prefix_len,
            clean_timestep_bucket=self.num_timestep_buckets,
        )
        return {
            "tokens": tokens,
            "temb": temb,
            # Legacy name: 2-way AdaLN uses temb; expose same tensor as t_mod.
            "t_mod": temb,
            "context": context_emb,
            "context_mask": context_mask,
            "meta": meta,
        }

    def _encode_fm_action_tokens(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        proprio_tokens: Optional[torch.Tensor],
        goal_tokens: Optional[torch.Tensor] = None,
        goal_mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Dict[str, Any]]:
        batch_size, action_seq_len, _ = action_tokens.shape
        action_emb = self.flow_action_encoder(action_tokens, timestep)
        if self.add_pos_embed and self.position_embedding is not None:
            pos_ids = torch.arange(action_seq_len, device=action_emb.device, dtype=torch.long)
            action_emb = action_emb + self.position_embedding(pos_ids).unsqueeze(0)

        prefix: list[torch.Tensor] = []
        proprio_len = 0
        if proprio_tokens is not None and proprio_tokens.shape[1] > 0:
            if self.proprio_encoder is None:
                raise ValueError("proprio_tokens provided but proprio_window is 0")
            if proprio_tokens.shape[-1] != self.proprio_dim:
                raise ValueError(
                    f"proprio dim {proprio_tokens.shape[-1]} != proprio_dim {self.proprio_dim}"
                )
            prefix.append(self.proprio_encoder(proprio_tokens))
            proprio_len = int(proprio_tokens.shape[1])

        goal_len = 0
        kg = int(self.num_root_goals)
        if kg > 0 and self.goal_encoder is not None:
            _ = goal_mask
            if goal_tokens is None:
                g = torch.zeros(
                    batch_size,
                    kg,
                    self.root_goal_dim,
                    device=action_emb.device,
                    dtype=action_emb.dtype,
                )
            else:
                g = goal_tokens.to(device=action_emb.device, dtype=action_emb.dtype)
                if g.shape != (batch_size, kg, self.root_goal_dim):
                    raise ValueError(
                        f"goal_tokens expected {[batch_size, kg, self.root_goal_dim]}, "
                        f"got {tuple(g.shape)}"
                    )
            prefix.append(self.goal_encoder(g))
            goal_len = kg

        future_len = 0
        if self.future_tokens is not None:
            future = self.future_tokens.weight.unsqueeze(0).expand(batch_size, -1, -1)
            prefix.append(future)
            future_len = int(self.num_target_vision_tokens)

        tokens = torch.cat([*prefix, action_emb], dim=1) if prefix else action_emb
        meta = {
            "batch_size": batch_size,
            "action_seq_len": action_seq_len,
            "proprio_len": proprio_len,
            "goal_len": goal_len,
            "future_len": future_len,
            "total_seq_len": tokens.shape[1],
        }
        return tokens, meta

    def _encoder_attention_mask(
        self,
        context_mask: Optional[torch.Tensor],
        *,
        batch_size: int,
        ctx_len: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if context_mask is None:
            return None
        # Bool [B,S] → pass through; Attention handles additive masks when needed.
        if context_mask.dtype == torch.bool:
            if not bool(context_mask.any()):
                # All-false mask: treat as no mask (avoid empty KV).
                return None
            return context_mask
        return context_mask.to(device=device)

    def _run_dit(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        *,
        context_emb: Optional[torch.Tensor] = None,
        proprio_tokens: Optional[torch.Tensor] = None,
        goal_tokens: Optional[torch.Tensor] = None,
        goal_mask: Optional[torch.Tensor] = None,
        vlm_age: Optional[torch.Tensor] = None,
        offset: Optional[torch.Tensor] = None,
        recur_depth: int | None = None,
        task_is_nav: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, Dict[str, Any]]:
        del vlm_age, recur_depth, task_is_nav
        if action_tokens.ndim != 3:
            raise ValueError(f"`action_tokens` must be [B,T,D], got {tuple(action_tokens.shape)}")
        if action_tokens.shape[2] != self.raw_action_dim:
            raise ValueError(
                f"Expected raw_action_dim={self.raw_action_dim}, got {action_tokens.shape[2]}"
            )

        batch_size, seq_len, _ = action_tokens.shape
        timestep = self._normalize_fm_timestep(timestep, batch_size=batch_size, seq_len=seq_len)

        if self.proprio_encoder is None:
            proprio_tokens = None
        elif proprio_tokens is None and self.proprio_window > 0:
            raise ValueError("proprio_tokens required when proprio_window > 0")

        tokens, meta = self._encode_fm_action_tokens(
            action_tokens,
            timestep,
            proprio_tokens,
            goal_tokens=goal_tokens,
            goal_mask=goal_mask,
        )

        if context_emb is None:
            context_emb = self._embed_vlm_context(context)
        # A frozen VLM forward is an inference tensor. Clone it into a normal
        # tensor so the action expert can still backpropagate.
        if torch.is_inference(context_emb):
            context_emb = context_emb.clone()
        if context_emb.shape[-1] != self.cross_attention_dim:
            raise ValueError(
                f"VLM context dim {context_emb.shape[-1]} != "
                f"cross_attention_dim {self.cross_attention_dim}"
            )

        enc_mask = self._encoder_attention_mask(
            context_mask,
            batch_size=batch_size,
            ctx_len=int(context_emb.shape[1]),
            device=tokens.device,
        )
        prefix_len = int(meta["proprio_len"]) + int(meta["goal_len"]) + int(
            meta.get("future_len", 0)
        )
        temb = self._temb_from_timestep(
            timestep,
            offset=offset,
            dtype=tokens.dtype,
            prefix_len=prefix_len,
            clean_timestep_bucket=self.num_timestep_buckets,
        )
        hidden = self.model(
            hidden_states=tokens,
            encoder_hidden_states=context_emb,
            encoder_attention_mask=enc_mask,
            temb=temb,
            return_all_hidden_states=False,
        )
        pre = {"meta": meta, "temb": temb}
        return hidden, pre

    def post_dit(self, tokens: torch.Tensor, pre_state: Dict[str, Any]) -> torch.Tensor:
        action_seq_len = int(pre_state["meta"]["action_seq_len"])
        return self.action_decoder(tokens[:, -action_seq_len:])

    def _action_hiddens(
        self, tokens: torch.Tensor, pre_state: Dict[str, Any]
    ) -> torch.Tensor:
        action_seq_len = int(pre_state["meta"]["action_seq_len"])
        return tokens[:, -action_seq_len:]

    def forward(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        *,
        context_emb: Optional[torch.Tensor] = None,
        proprio_tokens: Optional[torch.Tensor] = None,
        goal_tokens: Optional[torch.Tensor] = None,
        goal_mask: Optional[torch.Tensor] = None,
        vlm_age: Optional[torch.Tensor] = None,
        offset: Optional[torch.Tensor] = None,
        recur_depth: int | None = None,
        task_is_nav: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x, pre = self._run_dit(
            action_tokens,
            timestep,
            context,
            context_mask,
            context_emb=context_emb,
            proprio_tokens=proprio_tokens,
            goal_tokens=goal_tokens,
            goal_mask=goal_mask,
            vlm_age=vlm_age,
            offset=offset,
            recur_depth=recur_depth,
            task_is_nav=task_is_nav,
        )
        return self.post_dit(x, pre)

    def forward_with_done(
        self,
        action_tokens: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
        *,
        context_emb: Optional[torch.Tensor] = None,
        proprio_tokens: Optional[torch.Tensor] = None,
        goal_tokens: Optional[torch.Tensor] = None,
        goal_mask: Optional[torch.Tensor] = None,
        vlm_age: Optional[torch.Tensor] = None,
        offset: Optional[torch.Tensor] = None,
        task_is_nav: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One DiT pass → ``(velocity [B,H,Da], done_logits [B,H])``."""
        if self.done_head is None:
            raise RuntimeError("forward_with_done requires enable_done_head=True")
        x, pre = self._run_dit(
            action_tokens,
            timestep,
            context,
            context_mask,
            context_emb=context_emb,
            proprio_tokens=proprio_tokens,
            goal_tokens=goal_tokens,
            goal_mask=goal_mask,
            vlm_age=vlm_age,
            offset=offset,
            task_is_nav=task_is_nav,
        )
        h = self._action_hiddens(x, pre)
        vel = self.action_decoder(h)
        done_logits = self.done_head(h).squeeze(-1)
        return vel, done_logits
