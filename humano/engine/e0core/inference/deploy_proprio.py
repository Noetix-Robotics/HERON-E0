"""Deploy-aligned proprio prefix: keep only robot-observable unified dims."""

from __future__ import annotations

import torch

from e0core.schema.unified_action_schema import (
    D_UNIFIED,
    deploy_robot_proprio_observable_dim_mask,
)


def mask_proprio_to_deploy_robot_observable(
    proprio_norm: torch.Tensor,
    *,
    mean: torch.Tensor,
    std: torch.Tensor,
    exclude_body_root: bool = False,
    include_prev_sonic_latent: bool = False,
) -> torch.Tensor:
    """Zero non-robot prefix dims in **normalized** space (prefix only).

    Masked dims (SMPL, motion_token, reserved; and ``360:367`` when
    ``exclude_body_root``) must be literal ``0`` at the ACT input — not
    ``-mean/std`` from a denorm-zero → re-norm round trip.

    ``proprio_norm`` shape ``[..., D]`` (typically ``[B, W, D_UNIFIED]``).
    """
    del mean, std  # kept for call-site compatibility with training/infer paths
    if int(proprio_norm.shape[-1]) != D_UNIFIED:
        return proprio_norm
    obs = torch.from_numpy(
        deploy_robot_proprio_observable_dim_mask(
            exclude_body_root=exclude_body_root,
            include_prev_sonic_latent=include_prev_sonic_latent,
        )
    ).to(device=proprio_norm.device)
    out = proprio_norm.clone()
    out[..., ~obs] = 0.0
    return out


def mask_action_prefix_to_deploy_robot_observable(
    action_norm: torch.Tensor,
    *,
    prefix_steps: int,
    mean: torch.Tensor,
    std: torch.Tensor,
    exclude_body_root: bool = False,
    include_prev_sonic_latent: bool = False,
) -> torch.Tensor:
    """Mask only the first ``prefix_steps`` along dim=1; future targets stay GT."""
    w = int(prefix_steps)
    if w <= 0 or action_norm.ndim != 3 or int(action_norm.shape[-1]) != D_UNIFIED:
        return action_norm
    if w >= int(action_norm.shape[1]):
        w = int(action_norm.shape[1])
    out = action_norm.clone()
    out[:, :w] = mask_proprio_to_deploy_robot_observable(
        out[:, :w],
        mean=mean,
        std=std,
        exclude_body_root=exclude_body_root,
        include_prev_sonic_latent=include_prev_sonic_latent,
    )
    return out


if __name__ == "__main__":
    m = torch.zeros(D_UNIFIED)
    m[363] = 0.75
    s = torch.ones(D_UNIFIED)
    x = torch.zeros(1, 1, D_UNIFIED)
    x[..., 363] = 2.0
    y = mask_proprio_to_deploy_robot_observable(
        x, mean=m, std=s, exclude_body_root=True
    )
    assert torch.allclose(y[..., 360:367], torch.zeros(1, 1, 7)), y[..., 360:367]
    print("deploy_proprio mask ok: root xyz+quat norm == 0")
