"""GR00T / starVLA Beta flow-matching schedule for action FM.

Convention (matches starVLA ``FlowmatchingActionHead``):

- sample ``u ~ Beta(α, β)``, clamp to ``noise_s``, then ``t = (noise_s - u) / noise_s``
- train: ``x_t = (1-t)·noise + t·clean``, ``v* = clean - noise``
- infer: Euler ``x ← x + dt·v`` with ``t_cont = i/N``, ``t_disc = int(t_cont * buckets)``
- clean endpoint for RTC prefix: ``t → 1`` (bucket = ``num_timestep_buckets``)
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch.distributions import Beta


@dataclass
class ActionFMConfig:
    num_timestep_buckets: int = 1000
    num_inference_timesteps: int = 4
    noise_beta_alpha: float = 1.5
    noise_beta_beta: float = 1.0
    noise_s: float = 0.999
    # starVLA QwenGR00T: repeat noise samples along batch after one VLM forward.
    repeated_diffusion_steps: int = 8


FM_CONVENTION = "groot_beta"

_ACTION_FM_FIELD_NAMES = {f.name for f in fields(ActionFMConfig)}


def action_fm_config_from_mapping(raw: dict | None) -> ActionFMConfig:
    """Build config; ignore yaml-only keys like ``fm_convention``."""
    if not raw:
        return ActionFMConfig()
    return ActionFMConfig(**{k: v for k, v in dict(raw).items() if k in _ACTION_FM_FIELD_NAMES})


class ActionFlowMatching:
    """GR00T Beta FM: noise → clean along t∈[0,1] (v* = clean − noise)."""

    def __init__(self, cfg: ActionFMConfig | None = None):
        self.cfg = cfg or ActionFMConfig()
        self.beta_dist = Beta(
            float(self.cfg.noise_beta_alpha), float(self.cfg.noise_beta_beta)
        )

    def sample_training_t(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Sample continuous ``t∈[0,1]``: ``t = (noise_s - Beta(α,β).clamp(max=noise_s)) / noise_s``."""
        sample = (
            self.beta_dist.sample([int(batch_size)])
            .to(device=device, dtype=dtype)
            .clamp(max=float(self.cfg.noise_s))
        )
        return (float(self.cfg.noise_s) - sample) / float(self.cfg.noise_s)

    sample_training_sigma = sample_training_t

    @staticmethod
    def _broadcast_t(t: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        if t.ndim == 1:
            return t.view(-1, *([1] * (ref.ndim - 1)))
        if t.ndim == 2 and ref.ndim == 3:
            return t.unsqueeze(-1)
        return t

    @staticmethod
    def corrupt(clean: torch.Tensor, source: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """``x = (1-t)·noise + t·clean`` (``source`` = noise)."""
        t_b = ActionFlowMatching._broadcast_t(t, clean)
        return (1.0 - t_b) * source + t_b * clean

    @staticmethod
    def training_target(clean: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        """Velocity ``v* = clean - noise``."""
        return clean - source

    @staticmethod
    def estimate_clean(
        noisy: torch.Tensor, velocity: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """``clean = x + (1-t)·v`` when ``v ≈ clean - noise``."""
        t_b = ActionFlowMatching._broadcast_t(t, noisy)
        return noisy + (1.0 - t_b) * velocity

    def discretize_t(self, t_cont: torch.Tensor) -> torch.Tensor:
        """Map continuous t∈[0,1] → bucket index (long), matching starVLA."""
        buckets = float(self.cfg.num_timestep_buckets)
        return (t_cont * buckets).long()

    def clean_timestep_bucket(self) -> int:
        """GR00T clean endpoint t→1 → max bucket."""
        return int(self.cfg.num_timestep_buckets)

    def denoise_euler(
        self,
        predict_velocity,
        *,
        initial_state: torch.Tensor | None = None,
        batch_size: int = 1,
        seq_len: int = 1,
        action_dim: int = 1,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Hand-written Euler from noise → clean (starVLA ``predict_action``)."""
        if initial_state is None:
            if device is None:
                raise ValueError("denoise_euler requires device when initial_state is None")
            actions = torch.randn(
                int(batch_size),
                int(seq_len),
                int(action_dim),
                device=device,
                dtype=dtype,
            )
        else:
            actions = initial_state.clone()
        batch_size = int(actions.shape[0])
        num_steps = max(1, int(self.cfg.num_inference_timesteps))
        dt = 1.0 / float(num_steps)
        buckets = int(self.cfg.num_timestep_buckets)
        for step in range(num_steps):
            t_cont = step / float(num_steps)
            t_disc = int(t_cont * buckets)
            timesteps = torch.full(
                (batch_size,), t_disc, device=actions.device, dtype=torch.long
            )
            pred_v = predict_velocity(actions, timesteps)
            actions = actions + dt * pred_v
        return actions

    def denoise_euler_rtc_prefix(
        self,
        predict_velocity,
        *,
        prev_actions: torch.Tensor,
        inference_delay: int,
        initial_state: torch.Tensor | None = None,
        batch_size: int = 1,
        seq_len: int = 1,
        action_dim: int = 1,
        device: torch.device | str | None = None,
        dtype: torch.dtype = torch.float32,
        exclude_last_dims: int = 0,
    ) -> torch.Tensor:
        """RTC hard-prefix denoise under GR00T time semantics.

        Prefix tokens use the clean endpoint ``t→1`` (max bucket); postfix uses
        the current Euler ``t_cont``.
        """
        d = int(inference_delay)
        if d <= 0:
            raise ValueError("inference_delay must be > 0 for RTC prefix denoise")
        h = int(prev_actions.shape[-2])
        if d >= h:
            raise ValueError(f"inference_delay {d} must be < horizon {h}")
        if initial_state is None:
            if device is None:
                raise ValueError(
                    "denoise_euler_rtc_prefix requires device when initial_state is None"
                )
            actions = torch.randn(
                int(batch_size), int(seq_len), int(action_dim), device=device, dtype=dtype
            )
        else:
            actions = initial_state.clone()
        prefix_mask = torch.arange(h, device=actions.device)[None, :] < d
        prev = prev_actions.to(device=actions.device, dtype=actions.dtype)
        batch_size = int(actions.shape[0])
        num_steps = max(1, int(self.cfg.num_inference_timesteps))
        dt = 1.0 / float(num_steps)
        buckets = int(self.cfg.num_timestep_buckets)
        clean_t = self.clean_timestep_bucket()
        n_ex = max(0, int(exclude_last_dims))
        adim = int(actions.shape[-1])

        def _freeze_prefix(cur: torch.Tensor) -> torch.Tensor:
            if n_ex <= 0:
                return torch.where(prefix_mask[:, :, None], prev, cur)
            if n_ex >= adim:
                return cur
            out = cur.clone()
            freeze = prefix_mask[:, :, None]
            out[..., : adim - n_ex] = torch.where(
                freeze, prev[..., : adim - n_ex], cur[..., : adim - n_ex]
            )
            return out

        for step in range(num_steps):
            actions = _freeze_prefix(actions)
            t_cont = step / float(num_steps)
            t_disc = int(t_cont * buckets)
            t_tok = torch.full(
                (batch_size, h), t_disc, device=actions.device, dtype=torch.long
            )
            t_tok = torch.where(
                prefix_mask, torch.full_like(t_tok, clean_t), t_tok
            )
            pred_v = predict_velocity(actions, t_tok)
            actions = actions + dt * pred_v
        return actions
