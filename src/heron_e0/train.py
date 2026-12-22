"""Train the flow head with an immutable vision-language encoder."""

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors.torch import save_file
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader

from .dataset import Windows, index
from .model import ACTION, DTYPE, G1, PROFILES, Encoder, load_head, validate_norm


def lr_at(step, warmup, lr):
    return lr * min(1.0, step / max(1, warmup))


def objective(head, profile, features, q, a, repeat, dropout):
    ctx, mask = features
    clean = F.pad(a, (0, 256 - ACTION)).repeat(repeat, 1, 1)
    b, h, _ = clean.shape
    state = F.pad(q, (0, 64 - profile.state))[:, None, :].repeat(repeat, 1, 1)
    state = state.masked_fill(torch.rand(b, 1, 1, device=q.device) < dropout, 0)
    noise = torch.randn_like(clean)
    u = torch.rand(b, 1, device=q.device).pow(1 / 1.5)
    t = (0.999 - u.clamp(max=0.999)) / 0.999
    # Mix cold starts with G1 replans. Clean prefix frames are context only.
    if profile == G1:
        prefix = (torch.rand(b, 1, device=q.device) < 0.5) & (torch.arange(h, device=q.device) < 6)
        t = t.expand(b, h).masked_fill(prefix, 1.0)
        valid = (~prefix).float()
    else:
        valid = torch.ones(b, h, device=q.device)
    noisy = torch.lerp(noise, clean, t.unsqueeze(-1))
    pred = head(
        noisy.to(DTYPE),
        (1000 * t).long().squeeze(1),
        ctx.repeat(repeat, 1, 1),
        mask.repeat(repeat, 1),
        proprio_tokens=state.to(DTYPE),
        goal_tokens=state.new_zeros(b, 5, 54, dtype=DTYPE),
    )
    error = (pred[..., :ACTION].float() - (clean - noise)[..., :ACTION]).square()
    per_frame = 0.5 * (error[..., :64].mean(-1) + error[..., 64:].mean(-1))
    return (per_frame * valid).sum() / valid.sum()


def save(head, norm, profile, out, step):
    tensors = {k: v.detach().cpu().contiguous() for k, v in head.state_dict().items()}
    tensors.update({"norm." + k: v.cpu() for k, v in norm.items()})
    path = out / f"step-{step:06}.safetensors"
    tmp = path.with_suffix(".tmp")
    save_file(tensors, tmp, metadata=dict(model="Heron-E0", profile=profile.name, step=str(step)))
    tmp.replace(path)
    print(f"Saved {path}", flush=True)


def train(args):
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", device_id=device)
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    torch.manual_seed(args.seed)
    p = PROFILES[args.profile]
    episodes, norm = index(args.data, p)
    validate_norm(norm, p)
    data = Windows(
        episodes,
        p,
        args.steps * args.batch_size * args.accumulate,
        args.seed * world + rank,
        args.augment,
    )
    batches = iter(
        DataLoader(
            data,
            batch_size=args.batch_size,
            num_workers=args.workers,
            multiprocessing_context="spawn" if args.workers else None,
            pin_memory=True,
        )
    )
    head = load_head(args.base, p).to(device).train()
    model = DistributedDataParallel(head, device_ids=[device.index]) if world > 1 else head
    encoder = Encoder(args.base, p, device, args.attention)
    optim = torch.optim.AdamW(head.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=1e-5)
    torch.manual_seed(args.seed + rank)
    stats = {k: v.to(device) for k, v in norm.items()}
    if rank == 0:
        print(
            f"{p.name} | {len(episodes)} episodes | global batch {world * args.batch_size * args.accumulate}",
            flush=True,
        )
    for step in range(1, args.steps + 1):
        lr = lr_at(step, args.warmup, args.lr)
        optim.param_groups[0]["lr"] = lr
        optim.zero_grad(set_to_none=True)
        total = torch.zeros((), device=device)
        for microstep in range(args.accumulate):
            if world > 1:
                model.require_backward_grad_sync = microstep + 1 == args.accumulate
            rgb, text, state, action = next(batches)
            q = (state.to(device) - stats["state_mean"]) / stats["state_std"]
            a = (action.to(device) - stats["action_mean"]) / stats["action_std"]
            with torch.autocast("cuda", dtype=DTYPE):
                features = encoder(list(rgb.numpy()), text)
                loss = (
                    objective(model, p, features, q, a, args.repeats, args.state_dropout)
                    / args.accumulate
                )
            loss.backward()
            total += loss.detach()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 0.5, error_if_nonfinite=True)
        optim.step()
        if step == 1 or step % 10 == 0 or step == args.steps:
            if world > 1:
                dist.all_reduce(total)
            if rank == 0:
                print(f"step={step} lr={lr:.6g} loss={total.item() / world:.6f}", flush=True)
        if rank == 0 and (step % args.save_every == 0 or step == args.steps):
            save(head, norm, p, args.output, step)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--profile", choices=("g1",), required=True, help="For HUMANO run python humano/launch.py"
    )
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", type=Path, default=Path("checkpoints/base"))
    parser.add_argument(
        "--attention", choices=("flash_attention_2", "sdpa"), default="flash_attention_2"
    )
    for name, default in [
        ("steps", 20000),
        ("warmup", 1000),
        ("batch-size", 2),
        ("accumulate", 1),
        ("repeats", 8),
        ("save-every", 5000),
        ("workers", 2),
        ("seed", 42),
    ]:
        parser.add_argument("--" + name, type=int, default=default)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--state-dropout", type=float, default=0.2)
    parser.add_argument("--augment", type=float, default=None)
    args = parser.parse_args()
    if args.augment is None:
        args.augment = 0.0
    if (
        min(args.steps, args.batch_size, args.accumulate, args.repeats, args.save_every) < 1
        or min(args.workers, args.seed, args.warmup) < 0
        or not 0 < args.lr <= 1
        or not 0 <= args.state_dropout <= 1
        or not 0 <= args.augment <= 1
    ):
        parser.error("Invalid training settings")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("A BF16 CUDA GPU is required")
    try:
        train(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
