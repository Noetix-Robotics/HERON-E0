"""Run the archived HUMANO recipes with portable paths and network settings."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from integrity import verify_base

HERE = Path(__file__).resolve().parent
ENGINE = HERE / "engine"
SUITES = (
    "basic",
    "advanced",
    "spatial",
    "object",
    "movement",
    "goal",
    "long",
    "condition",
    "joint",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument(
        "--data", required=True, type=Path, help="ID train root containing suite directories"
    )
    parser.add_argument("--cache", type=Path, default=Path("outputs/frames"))
    parser.add_argument("--base", type=Path, default=Path("checkpoints/base"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--master-addr")
    parser.add_argument("--port", type=int, default=29500)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--check", action="store_true", help="Full index, normalization and frame alignment"
    )
    modes.add_argument(
        "--smoke",
        action="store_true",
        help="Two training steps, one GPU, single observation per step",
    )
    modes.add_argument(
        "--dry-run", action="store_true", help="Print resolved experiment without executing"
    )
    args = parser.parse_args()
    cfg = json.loads((HERE / "configs" / (args.suite + ".json")).read_text())
    data = args.data.resolve()
    base = args.base.resolve()
    cache = args.cache.resolve()
    if args.dry_run:
        print(json.dumps(cfg, indent=2))
        return
    layout = "masked" if cfg["masked"] else "raw"
    if not data.is_dir() or not (base / "vlm/config.json").is_file():
        parser.error("Check --data and --base")
    if not __debug__:
        parser.error("Python optimization disables required training checks")
    # Ambient training switches can change the run, including skipped optimizer updates.
    env = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("HERON_E0_") or k == "HERON_E0_SITE_DEFAULTS"
    }
    env.update(
        PYTHONPATH=os.pathsep.join([str(ENGINE / layout), str(ENGINE)]),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUNBUFFERED="1",
        PYTHONNOUSERSITE="1",
        HUMANO_SUITE=args.suite,
        HUMANO_DATA=str(data),
        HUMANO_MIX=cfg["mix"],
        HUMANO_CLEAN=str(cache),
        RGB_ROOT=str(cache / "rgb"),
        HUMANO_SOURCE=str(base),
        HUMANO_HEAD_INIT="pretrained",
        FOV_MODE="A",
        AUG=cfg["augmentation"],
        HUMANO_DIAGNOSTIC=str(int(args.smoke)),
        USE_TF="0",
        USE_FLAX="0",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        WANDB_MODE="disabled",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="1",
    )
    if cfg["masked"] and not any((cache / (s + ".ready")).is_file() for s in ("joint", args.suite)):
        parser.error("Run humano/prepare.py for this suite first")
    if args.check:
        env["CUDA_VISIBLE_DEVICES"] = ""
        subprocess.run([sys.executable, str(ENGINE / "check_inputs.py")], env=env, check=True)
        return
    if not args.output:
        parser.error("Specify --output with a fresh directory")
    out = args.output.resolve()
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("Existing training output")
    world = 1 if args.smoke else cfg["world_size"]
    nodes = max(1, world // 8)
    if not 0 <= args.rank < nodes or (nodes > 1 and not args.master_addr):
        parser.error("Set --master-addr and the correct --rank for two-node runs")
    verify_base(base)
    params = dict(
        STRUCTURED_ROUTES=0,
        PRETRAIN_STATE_DROPOUT=cfg["state_dropout"],
        ADALN_MODE="none",
        ACTION_DIM=256,
        BATCH_INDEX_LOG=1,
        BATCH_INDEX_LOG_EVERY=10,
        BATCH_INDEX_FLUSH_EVERY=1,
        VLM_CE_SCALE=0,
        VLM_CONTEXT_FAST=1,
        FM_ACTION79=0,
        DISTILL_RTC=0,
        USE_GRADIENT_CHECKPOINTING=1,
        DIT_MODEL_TYPE="DiT-B",
        GRIPPER_LOSS_WEIGHT=4.571429,
        ACTION_LR=cfg["action_lr"],
        NUM_WARMUP_STEPS=cfg["num_warmup_steps"],
        ADAMW_BETAS="0.9,0.95",
        ADAMW_EPS="1e-8",
        GRAD_CLIP_NORM=0.5,
        ACTION_DTYPE="bf16",
        VLM_TRAIN_MODE="freeze",
        VLM_FT_LR=0,
        PRETRAIN_LOG_REDUCE=int(cfg["masked"]),
    )
    env.update({"HERON_E0_" + k: str(v) for k, v in params.items()})
    env.update(
        ACCELERATE_MIXED_PRECISION="bf16",
        ACCELERATE_NUM_PROCESSES=str(world),
        PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
        NCCL_NVLS_ENABLE="0",
        HISTORICAL_FLOOR=str(cfg["min_lr"]),
    )
    cmd = [
        sys.executable,
        "-m",
        "accelerate.commands.launch",
        "--config_file",
        "accelerate_zero2.yaml",
        "--num_machines",
        str(nodes),
        "--num_processes",
        str(world),
        "--machine_rank",
        str(args.rank),
        "--main_process_port",
        str(args.port),
    ]
    if nodes > 1:
        cmd += ["--main_process_ip", args.master_addr]
    cmd += [
        str(ENGINE / "tr_vla_ft.py"),
        "--data-root",
        str(data if args.suite == "joint" else data / args.suite),
        "--mix",
        cfg["mix"],
        "--output-dir",
        str(out),
        "--batch-size",
        str(1 if args.smoke else cfg["per_device_batch_size"]),
        "--grad-accum",
        "1",
        "--num-workers",
        str(0 if args.smoke else cfg["workers"]),
        "--max-steps",
        str(2 if args.smoke else cfg["max_train_steps"]),
        "--save-every",
        str(2 if args.smoke else cfg["save_every"]),
        "--state-save-every",
        "0",
        "--val-every",
        "0",
        "--val-windows",
        "0",
        "--log-every",
        "1" if args.smoke else "10",
        "--image-size",
        "192",
        "320",
        "--dit-model-type",
        "DiT-B",
        "--vlm-path",
        str(base / "vlm"),
        "--resume-weights",
        str(base),
    ]
    print(
        "HUMANO", args.suite, "smoke" if args.smoke else "reproduction", world, "GPUs", flush=True
    )
    os.chdir(HERE / "configs")
    os.execvpe("bash", ["bash", str(HERE / "run.sh"), *cmd], env)


if __name__ == "__main__":
    main()
