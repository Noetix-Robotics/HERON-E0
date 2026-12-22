"""VLA-Adapter-style torchrun / DDP helpers (PartialState + DDP wrap)."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

logger = logging.getLogger(__name__)

# Lazily created so importing e0core does not require an active process group.
_PARTIAL_STATE = None


@dataclass(frozen=True)
class DistributedContext:
    enabled: bool
    rank: int
    world_size: int
    local_rank: int

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def device(self) -> str:
        if torch.cuda.is_available():
            return f"cuda:{self.local_rank}"
        return "cpu"


def _partial_state():
    """Return HuggingFace Accelerate PartialState (same entry point as VLA-Adapter)."""
    global _PARTIAL_STATE
    if _PARTIAL_STATE is None:
        from accelerate import PartialState

        _PARTIAL_STATE = PartialState()
    return _PARTIAL_STATE


def distributed_context_from_cfg(cfg) -> DistributedContext:
    """Resolve distributed settings from Hydra config + torchrun env."""
    explicit = cfg.get("distributed")
    if explicit is not None and not bool(explicit):
        return DistributedContext(enabled=False, rank=0, world_size=1, local_rank=0)

    state = _partial_state()
    if state.num_processes <= 1:
        return DistributedContext(enabled=False, rank=0, world_size=1, local_rank=0)

    return DistributedContext(
        enabled=True,
        rank=int(state.process_index),
        world_size=int(state.num_processes),
        local_rank=int(state.local_process_index),
    )


def setup_process_device(dist_ctx: DistributedContext) -> None:
    """Match VLA-Adapter: bind each rank to its local GPU and clear cache."""
    if not torch.cuda.is_available():
        return
    torch.cuda.set_device(dist_ctx.local_rank)
    if dist_ctx.enabled:
        torch.cuda.empty_cache()


def init_distributed() -> DistributedContext:
    """Backward-compatible helper for tests / manual calls."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return DistributedContext(enabled=False, rank=0, world_size=1, local_rank=0)
    return distributed_context_from_cfg({"distributed": True})


def barrier(dist_ctx: Optional[DistributedContext] = None) -> None:
    if dist.is_initialized():
        dist.barrier()


def ddp_any_rank_true(
    dist_ctx: Optional[DistributedContext],
    local_flag: bool,
    device: torch.device,
) -> bool:
    """True if any rank reports ``local_flag`` (MAX all_reduce). Prevents DDP desync exit."""
    if dist_ctx is None or not dist_ctx.enabled or not dist.is_initialized():
        return bool(local_flag)
    t = torch.tensor([1 if local_flag else 0], device=device, dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return bool(t.item())


def cleanup_distributed(dist_ctx: Optional[DistributedContext] = None) -> None:
    """Tear down torch.distributed process group (avoids NCCL exit warning)."""
    if not dist.is_initialized():
        return
    if dist_ctx is None or dist_ctx.enabled:
        try:
            dist.barrier()
        except Exception:
            logger.debug("barrier during distributed cleanup failed", exc_info=True)
    dist.destroy_process_group()


def unwrap_ddp_module(module: nn.Module) -> nn.Module:
    """Return inner module when wrapped by DDP or ``torch.compile``."""
    from e0core.checkpoint_utils import unwrap_compiled_module

    module = unwrap_compiled_module(module)
    if isinstance(module, DDP):
        return module.module
    return module


def wrap_ddp(
    module: nn.Module,
    *,
    device_id: int,
    find_unused: bool = False,
) -> DDP:
    """Wrap ``module`` with DDP (VLA-Adapter ``wrap_ddp`` defaults)."""
    if not torch.cuda.is_available():
        raise RuntimeError("DDP training requires CUDA.")
    return DDP(
        module,
        device_ids=[device_id],
        output_device=device_id,
        find_unused_parameters=find_unused,
        gradient_as_bucket_view=True,
    )


def only_action_expert_trainable(module: nn.Module) -> bool:
    """True when every trainable param lives under action_expert."""
    trainable = [(n, p) for n, p in module.named_parameters() if p.requires_grad]
    return bool(trainable) and all(n.startswith("action_expert.") for n, _ in trainable)


def apply_training_ddp_wrap(
    model: nn.Module,
    dist_ctx: DistributedContext,
    *,
    find_unused: bool = False,
) -> nn.Module:
    """Wrap full HeronE0 for DDP; frozen VLM params are skipped (requires_grad=False)."""
    if not dist_ctx.enabled:
        return model
    wrapped = wrap_ddp(
        model,
        device_id=dist_ctx.local_rank,
        find_unused=find_unused,
    )
    if dist_ctx.is_main:
        logger.info("DDP wrap full model (find_unused_parameters=%s)", find_unused)
    return wrapped


def ddp_gradient_params(module: nn.Module):
    """Parameters that receive DDP gradient sync (for clip_grad_norm_)."""
    from e0core.checkpoint_utils import unwrap_compiled_module

    module = unwrap_compiled_module(module)
    if isinstance(module, DDP):
        return [p for p in module.parameters() if p.requires_grad]
    return [p for p in module.parameters() if p.requires_grad]


def configure_logging_for_rank(dist_ctx: DistributedContext) -> None:
    """Only rank 0 emits INFO logs during multi-GPU training."""
    if dist_ctx.is_main:
        return
    logging.getLogger().setLevel(logging.WARNING)
    for name in ("e0core", "e0core.runtime", "e0core.models", "e0core.data"):
        logging.getLogger(name).setLevel(logging.WARNING)
