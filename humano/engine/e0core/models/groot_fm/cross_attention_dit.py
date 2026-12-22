# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Local copy from starVLA flow_matching_head/cross_attention_dit.py.
# Local changes include the policy wrapper for FP32 attention.
# Extension: optional precomputed ``temb`` (for offset∥t AdaLN fusion).

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F
from diffusers import ConfigMixin, ModelMixin
from diffusers.configuration_utils import register_to_config
from diffusers.models.attention import Attention, FeedForward
from diffusers.models.embeddings import (
    SinusoidalPositionalEmbedding,
    TimestepEmbedding,
    Timesteps,
)
from torch import nn


class Fp32SDPAAttnProcessor:
    """DeepSpeed-safe FP32 attention: keep bf16 params, compute SDPA in float32.

    Q/K/V and ``to_out`` use ``weight.float()`` views (no permanent param cast), so
    ZeRO-2 bf16 master/param bookkeeping stays intact.
    """

    def __call__(
        self,
        attn: Attention,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        del args, kwargs, temb
        residual = hidden_states
        out_dtype = hidden_states.dtype
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(
                1, 2
            )

        batch_size, sequence_length, _ = (
            hidden_states.shape
            if encoder_hidden_states is None
            else encoder_hidden_states.shape
        )

        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(
                attention_mask, sequence_length, batch_size
            )
            attention_mask = attention_mask.view(
                batch_size, attn.heads, -1, attention_mask.shape[-1]
            )
            if attention_mask.is_floating_point():
                attention_mask = attention_mask.float()

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        def _lin(linear: nn.Linear, x: torch.Tensor) -> torch.Tensor:
            bias = None if linear.bias is None else linear.bias.float()
            return F.linear(x.float(), linear.weight.float(), bias)

        query = _lin(attn.to_q, hidden_states)
        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
        key = _lin(attn.to_k, encoder_hidden_states)
        value = _lin(attn.to_v, encoder_hidden_states)

        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)

        if attn.norm_q is not None:
            query = attn.norm_q(query.float()).float()
        if attn.norm_k is not None:
            key = attn.norm_k(key.float()).float()

        device_type = "cuda" if query.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            hidden_states = F.scaled_dot_product_attention(
                query.float(),
                key.float(),
                value.float(),
                attn_mask=attention_mask,
                dropout_p=0.0,
                is_causal=False,
            )
        hidden_states = hidden_states.transpose(1, 2).reshape(
            batch_size, -1, attn.heads * head_dim
        )
        hidden_states = _lin(attn.to_out[0], hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        hidden_states = hidden_states.to(dtype=out_dtype)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(
                batch_size, channel, height, width
            )
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        hidden_states = hidden_states / attn.rescale_output_factor
        return hidden_states


def enable_action_attention_fp32(module: nn.Module) -> int:
    """Install FP32 SDPA processors on every DiT self/cross-attn block.

    Always-on for train/finetune/eval: param storage may stay bf16 (DeepSpeed),
    but SDPA compute is float32. Safe to call before or after
    ``accelerator.prepare`` (re-install after prepare; processors are plain
    Python objects and may not survive the wrap).
    """
    n = 0
    for m in module.modules():
        if isinstance(m, BasicTransformerBlock):
            m.attn_compute_fp32 = True  # type: ignore[attr-defined]
            m.attn1.set_processor(Fp32SDPAAttnProcessor())
            n += 1
    return n


def count_action_attention_fp32(module: nn.Module) -> tuple[int, int]:
    """Return ``(marked_blocks, processors_installed)``."""
    marked = 0
    procs = 0
    for m in module.modules():
        if isinstance(m, BasicTransformerBlock) and bool(
            getattr(m, "attn_compute_fp32", False)
        ):
            marked += 1
            if isinstance(getattr(m.attn1, "processor", None), Fp32SDPAAttnProcessor):
                procs += 1
    return marked, procs


def require_action_attention_fp32(module: nn.Module, *, where: str = "") -> tuple[int, int]:
    """Force FP32 attention processors on groot DiT blocks.

    No-op when the module has no ``BasicTransformerBlock`` (e.g. ACT Wan
    blocks). If a groot ``DiT`` is present, every block must get a processor.
    """
    n = enable_action_attention_fp32(module)
    marked, procs = count_action_attention_fp32(module)
    loc = f" ({where})" if where else ""
    if n <= 0:
        has_groot_dit = any(isinstance(m, DiT) for m in module.modules())
        if has_groot_dit:
            raise RuntimeError(
                "groot DiT present but no BasicTransformerBlock for FP32 attn"
                f"{loc}"
            )
        return 0, 0
    if marked <= 0 or procs <= 0 or marked != procs or marked != n:
        raise RuntimeError(
            "action DiT attention must run in FP32"
            f"{loc}: enabled={n} marked={marked} procs={procs}"
        )
    return marked, procs


def require_policy_action_attention_fp32(
    policy: nn.Module, *, where: str = ""
) -> tuple[int, int]:
    """Unwrap Accelerate/DeepSpeed policy and force action-head attn FP32."""
    try:
        from accelerate.utils import extract_model_from_parallel

        bare = extract_model_from_parallel(policy)
    except Exception:
        bare = policy
    if hasattr(bare, "e0core"):
        ae = bare.e0core.action_expert
    elif hasattr(bare, "action_expert"):
        ae = bare.action_expert
    else:
        loc = f" ({where})" if where else ""
        raise RuntimeError(f"cannot locate action_expert on policy{loc}: {type(bare)!r}")
    return require_action_attention_fp32(ae, where=where)


class TimestepEncoder(nn.Module):
    def __init__(self, embedding_dim: int, compute_dtype=torch.float32):
        super().__init__()
        del compute_dtype
        self.time_proj = Timesteps(num_channels=256, flip_sin_to_cos=True, downscale_freq_shift=1)
        self.timestep_embedder = TimestepEmbedding(in_channels=256, time_embed_dim=embedding_dim)

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        dtype = next(self.parameters()).dtype
        timesteps_proj = self.time_proj(timesteps).to(dtype)
        return self.timestep_embedder(timesteps_proj)


class AdaLayerNorm(nn.Module):
    """2-way AdaLN (scale, shift) — GR00T / starVLA ``ada_norm``."""

    def __init__(
        self,
        embedding_dim: int,
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        chunk_dim: int = 0,
    ):
        super().__init__()
        self.chunk_dim = chunk_dim
        output_dim = embedding_dim * 2
        self.silu = nn.SiLU()
        self.linear = nn.Linear(embedding_dim, output_dim)
        self.norm = nn.LayerNorm(output_dim // 2, norm_eps, norm_elementwise_affine)

    def forward(
        self,
        x: torch.Tensor,
        temb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """AdaLN with ``temb`` ``[B,D]`` (GR00T) or ``[B,S,D]`` (per-token RTC)."""
        if temb is None:
            raise ValueError("AdaLayerNorm requires temb")
        if temb.ndim == 2:
            temb2 = self.linear(self.silu(temb))
            scale, shift = temb2.chunk(2, dim=-1)
            return self.norm(x) * (1 + scale[:, None]) + shift[:, None]
        if temb.ndim == 3:
            if int(temb.shape[1]) != int(x.shape[1]):
                raise ValueError(
                    f"per-token temb seq {temb.shape[1]} != hidden seq {x.shape[1]}"
                )
            b, s, d = temb.shape
            flat = temb.reshape(b * s, d)
            flat = self.linear(self.silu(flat)).view(b, s, -1)
            scale, shift = flat.chunk(2, dim=-1)
            return self.norm(x) * (1 + scale) + shift
        raise ValueError(f"temb must be [B,D] or [B,S,D], got {tuple(temb.shape)}")


class BasicTransformerBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        num_attention_heads: int,
        attention_head_dim: int,
        dropout=0.0,
        cross_attention_dim: Optional[int] = None,
        activation_fn: str = "geglu",
        attention_bias: bool = False,
        upcast_attention: bool = False,
        norm_elementwise_affine: bool = True,
        norm_type: str = "layer_norm",
        norm_eps: float = 1e-5,
        final_dropout: bool = False,
        attention_type: str = "default",
        positional_embeddings: Optional[str] = None,
        num_positional_embeddings: Optional[int] = None,
        ff_inner_dim: Optional[int] = None,
        ff_bias: bool = True,
        attention_out_bias: bool = True,
    ):
        super().__init__()
        del attention_type
        self.dim = dim
        self.num_attention_heads = num_attention_heads
        self.attention_head_dim = attention_head_dim
        self.dropout = dropout
        self.cross_attention_dim = cross_attention_dim
        self.activation_fn = activation_fn
        self.attention_bias = attention_bias
        self.norm_elementwise_affine = norm_elementwise_affine
        self.positional_embeddings = positional_embeddings
        self.num_positional_embeddings = num_positional_embeddings
        self.norm_type = norm_type

        if positional_embeddings and (num_positional_embeddings is None):
            raise ValueError(
                "If positional_embeddings is set, num_positional_embeddings must be set."
            )

        if positional_embeddings == "sinusoidal":
            self.pos_embed = SinusoidalPositionalEmbedding(dim, max_seq_length=num_positional_embeddings)
        else:
            self.pos_embed = None

        if norm_type == "ada_norm":
            self.norm1 = AdaLayerNorm(dim)
        else:
            self.norm1 = nn.LayerNorm(dim, elementwise_affine=norm_elementwise_affine, eps=norm_eps)

        self.attn1 = Attention(
            query_dim=dim,
            heads=num_attention_heads,
            dim_head=attention_head_dim,
            dropout=dropout,
            bias=attention_bias,
            cross_attention_dim=cross_attention_dim,
            upcast_attention=upcast_attention,
            out_bias=attention_out_bias,
        )
        # Always FP32 SDPA compute; re-assert after accelerator.prepare.
        self.attn_compute_fp32 = True
        self.attn1.set_processor(Fp32SDPAAttnProcessor())

        self.norm3 = nn.LayerNorm(dim, norm_eps, norm_elementwise_affine)
        self.ff = FeedForward(
            dim,
            dropout=dropout,
            activation_fn=activation_fn,
            final_dropout=final_dropout,
            inner_dim=ff_inner_dim,
            bias=ff_bias,
        )
        self.final_dropout = nn.Dropout(dropout) if final_dropout else None

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        encoder_attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        del attention_mask
        if self.norm_type == "ada_norm":
            norm_hidden_states = self.norm1(hidden_states, temb)
        else:
            norm_hidden_states = self.norm1(hidden_states)

        if self.pos_embed is not None:
            norm_hidden_states = self.pos_embed(norm_hidden_states)

        # Attn uses Fp32SDPAAttnProcessor; residual/FF stay in stream dtype.
        stream_dtype = hidden_states.dtype
        attn_output = self.attn1(
            norm_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask,
        )
        if self.final_dropout is not None:
            attn_output = self.final_dropout(attn_output)
        if attn_output.dtype != stream_dtype:
            attn_output = attn_output.to(dtype=stream_dtype)

        hidden_states = attn_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)

        norm_hidden_states = self.norm3(hidden_states)
        ff_output = self.ff(norm_hidden_states)
        if ff_output.dtype != stream_dtype:
            ff_output = ff_output.to(dtype=stream_dtype)
        hidden_states = ff_output + hidden_states
        if hidden_states.ndim == 4:
            hidden_states = hidden_states.squeeze(1)
        return hidden_states


class DiT(ModelMixin, ConfigMixin):
    _supports_gradient_checkpointing = True

    @register_to_config
    def __init__(
        self,
        num_attention_heads: int = 8,
        attention_head_dim: int = 64,
        output_dim: int = 26,
        num_layers: int = 12,
        dropout: float = 0.1,
        attention_bias: bool = True,
        activation_fn: str = "gelu-approximate",
        num_embeds_ada_norm: Optional[int] = 1000,
        upcast_attention: bool = False,
        norm_type: str = "ada_norm",
        norm_elementwise_affine: bool = False,
        norm_eps: float = 1e-5,
        max_num_positional_embeddings: int = 512,
        compute_dtype=torch.float32,
        final_dropout: bool = True,
        positional_embeddings: Optional[str] = "sinusoidal",
        interleave_self_attention: bool = False,
        cross_attention_dim: Optional[int] = None,
        **kwargs,
    ):
        super().__init__()
        del num_embeds_ada_norm, kwargs
        self.attention_head_dim = attention_head_dim
        self.inner_dim = int(num_attention_heads) * int(attention_head_dim)
        self.gradient_checkpointing = False

        compute_dtype = getattr(self.config, "compute_dtype", compute_dtype)
        self.timestep_encoder = TimestepEncoder(
            embedding_dim=self.inner_dim, compute_dtype=compute_dtype
        )

        all_blocks = []
        for idx in range(int(num_layers)):
            use_self_attn = idx % 2 == 1 and bool(interleave_self_attention)
            curr_cross_attention_dim = None if use_self_attn else cross_attention_dim
            all_blocks.append(
                BasicTransformerBlock(
                    self.inner_dim,
                    int(num_attention_heads),
                    int(attention_head_dim),
                    dropout=float(dropout),
                    activation_fn=activation_fn,
                    attention_bias=attention_bias,
                    upcast_attention=upcast_attention,
                    norm_type=norm_type,
                    norm_elementwise_affine=norm_elementwise_affine,
                    norm_eps=norm_eps,
                    positional_embeddings=positional_embeddings,
                    num_positional_embeddings=int(max_num_positional_embeddings),
                    final_dropout=final_dropout,
                    cross_attention_dim=curr_cross_attention_dim,
                )
            )
        self.transformer_blocks = nn.ModuleList(all_blocks)

        self.norm_out = nn.LayerNorm(self.inner_dim, elementwise_affine=False, eps=1e-6)
        self.proj_out_1 = nn.Linear(self.inner_dim, 2 * self.inner_dim)
        self.proj_out_2 = nn.Linear(self.inner_dim, int(output_dim))

    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: Optional[torch.Tensor] = None,
        return_all_hidden_states: bool = False,
        encoder_attention_mask=None,
        temb: Optional[torch.Tensor] = None,
    ):
        """
        Args:
            temb: Optional AdaLN conditioning ``[B, D]`` or per-token ``[B, S, D]``.
                  When set, ``timestep`` is ignored (offset∥t fusion / RTC).
        """
        if temb is None:
            if timestep is None:
                raise ValueError("DiT.forward requires timestep or temb")
            temb = self.timestep_encoder(timestep)

        hidden_states = hidden_states.contiguous()
        encoder_hidden_states = encoder_hidden_states.contiguous()
        all_hidden_states = [hidden_states]

        for idx, block in enumerate(self.transformer_blocks):
            if idx % 2 == 1 and self.config.interleave_self_attention:
                hidden_states = block(
                    hidden_states,
                    attention_mask=None,
                    encoder_hidden_states=None,
                    encoder_attention_mask=None,
                    temb=temb,
                )
            else:
                hidden_states = block(
                    hidden_states,
                    attention_mask=None,
                    encoder_hidden_states=encoder_hidden_states,
                    encoder_attention_mask=encoder_attention_mask,
                    temb=temb,
                )
            all_hidden_states.append(hidden_states)

        if temb.ndim == 2:
            shift, scale = self.proj_out_1(F.silu(temb)).chunk(2, dim=-1)
            hidden_states = self.norm_out(hidden_states) * (1 + scale[:, None]) + shift[:, None]
        elif temb.ndim == 3:
            if int(temb.shape[1]) != int(hidden_states.shape[1]):
                raise ValueError(
                    f"per-token temb seq {temb.shape[1]} != hidden seq {hidden_states.shape[1]}"
                )
            b, s, d = temb.shape
            flat = self.proj_out_1(F.silu(temb.reshape(b * s, d))).view(b, s, -1)
            shift, scale = flat.chunk(2, dim=-1)
            hidden_states = self.norm_out(hidden_states) * (1 + scale) + shift
        else:
            raise ValueError(f"temb must be [B,D] or [B,S,D], got {tuple(temb.shape)}")
        out = self.proj_out_2(hidden_states)
        if return_all_hidden_states:
            return out, all_hidden_states
        return out
