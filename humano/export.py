"""Export the trained head and its normalization, checking the selected suite and step."""

import argparse
import json
from pathlib import Path

import torch
from launch import HERE, SUITES
from safetensors.torch import save_file


def convert(checkpoint, cfg, smoke=False):
    artifact = torch.load(checkpoint, map_location="cpu", mmap=True, weights_only=True)
    expected = {
        "mix": cfg["mix"],
        "horizon": 40,
        "step": 2 if smoke else cfg["checkpoint"],
        "raw_action_dim": 256,
        "supervised_action_dim": 78,
        "qpos_dim": 46,
        "base_sha256": "6b2d2ad3e172dfc9b4a229e17e605ef13a24fbba46ac3fe54fe4167cc2d10fed",
        "vlm_patch_sha": "22958c8dbb9cf7d811e569a8fbd50f37956e34dbf040cdf5b951670fb1cf5a3b",
    }
    if not smoke:
        expected.update(
            world_size=cfg["world_size"], per_device_batch_size=cfg["per_device_batch_size"]
        )
    for key, value in expected.items():
        if artifact[key] != value:
            raise ValueError(f"{key}: expected {value}, found {artifact[key]}")
    result = {}
    for k, v in artifact["student"].items():
        _, sep, name = k.partition(".action_expert.")
        if not sep or not name or name in result or not torch.isfinite(v).all():
            raise ValueError(k)
        result[name] = v.contiguous()
    if len(result) != 471:
        raise ValueError("Incomplete action head")
    if not smoke:
        ref = json.loads((HERE / "data_specs" / (cfg["suite"] + ".norm.json")).read_text())
    for key in ("qpos_mean", "qpos_std", "sonic_mean", "sonic_std"):
        stats = torch.tensor(artifact["norm_data"][key], dtype=torch.float32)
        if not smoke:
            torch.testing.assert_close(stats, torch.tensor(ref[key]), atol=1e-7, rtol=1e-5)
        result["norm." + key.replace("qpos", "state").replace("sonic", "action")] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = json.loads((HERE / "configs" / (args.suite + ".json")).read_text())
    step = 2 if args.smoke else cfg["checkpoint"]
    path = args.run / "checkpoints" / f"steps_{step}_pytorch_model.pt"
    tensors = convert(path, cfg, args.smoke)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    save_file(
        tensors,
        args.output,
        metadata=dict(model="Heron-E0", profile="humano", suite=args.suite, step=str(step)),
    )
    print(args.output, step)


if __name__ == "__main__":
    main()
