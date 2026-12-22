"""Recreate the two-episode trainer check using local HUMANO data and one GPU."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from launch import HERE
from prepare import reconstruct

TASK = Path("basic/G1WholebodyGroundBottlePickTeleop")
EXPECTED = {
    "basic": "60f75a1f3a1e62ff327820f4741ff21db1086a4671ef401b43c133b27597a47a",
    "joint": "53a2a958d61c967840ce93f550c319b4924bf4d93f15b307f4fe12149b4bd1f0",
}


def fixture(source, work):
    data = work / "train"
    cache = work / "frames"
    meta = source / TASK / "meta"
    target = data / TASK / "meta"
    target.mkdir(parents=True)
    for name in ("info.json", "tasks.jsonl"):
        shutil.copyfile(meta / name, target / name)
    info = json.loads((meta / "info.json").read_text())
    rows = [json.loads(s) for s in (meta / "episodes.jsonl").read_text().splitlines() if s.strip()]
    episodes = {row["episode_index"]: row for row in rows}
    (target / "episodes.jsonl").write_text("".join(json.dumps(episodes[i]) + "\n" for i in (0, 1)))
    manifest = json.loads((HERE / "data_specs/manifest.json").read_text())
    for index in (0, 1):
        args = dict(
            episode_index=index,
            episode_chunk=index // info["chunks_size"],
            video_key="observation.images.ego_view",
        )
        for kind in ("video_path", "data_path"):
            rel = TASK / info[kind].format(**args)
            (data / rel).parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source / rel, data / rel)
        name = str(TASK / info["data_path"].format(**args))
        reconstruct(data, cache, (name, manifest[name]))
    (cache / "joint.ready").write_text(json.dumps({"diagnostic": True}))
    return data, cache


def fingerprint(folder):
    weights = torch.load(folder / "ckpt_last.pt", map_location="cpu", mmap=True, weights_only=True)[
        "student"
    ]
    if len(weights) != 471:
        raise ValueError("Incomplete action head")
    digest = hashlib.sha256()
    for key, tensor in sorted(weights.items()):
        digest.update(key.split(".action_expert.")[1].encode())
        digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--require-exact", action="store_true", help="Fail on any difference from the reference GPU"
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    data, cache = fixture(args.data, args.output)
    results = {}
    for suite, expected in EXPECTED.items():
        out = args.output / suite
        subprocess.run(
            [
                sys.executable,
                str(HERE / "launch.py"),
                suite,
                "--data",
                str(data),
                "--cache",
                str(cache),
                "--output",
                str(out),
                "--smoke",
            ],
            check=True,
        )
        actual = fingerprint(out)
        losses = [
            json.loads(line)["action_dit_loss"]
            for line in (out / "train_metrics.jsonl").read_text().splitlines()
        ]
        results[suite] = dict(
            losses=losses, actual=actual, expected=expected, exact=actual == expected
        )
    report = json.dumps(results, indent=2)
    (args.output / "parity.json").write_text(report + "\n")
    print(report)
    if args.require_exact and not all(x["exact"] for x in results.values()):
        raise SystemExit(
            "Weights differ from the reference GPU. Check package and device versions."
        )


if __name__ == "__main__":
    main()
