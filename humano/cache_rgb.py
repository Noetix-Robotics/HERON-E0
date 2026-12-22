"""Optional disk cache of exactly the RGB tensors used before stochastic color jitter."""

import argparse
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import av
from engine.aligned_rgb import transform
from engine.rgb_integrity import FRAME_BYTES, source_digest, stamp, valid
from launch import HERE, SUITES


def cache_episode(root, cache, policy, digest, item):
    from engine.fov_rgb import full_rgb

    name, record = item
    suite, task = name.split("/")[:2]
    directory = root / suite / task
    info = json.loads((directory / "meta/info.json").read_text())
    index = int(Path(name).stem.split("_")[-1])
    template = dict(
        episode_chunk=index // info["chunks_size"],
        episode_index=index,
        video_key="observation.images.ego_view",
    )
    source = directory / info["video_path"].format(**template)
    rel = source.relative_to(root).with_suffix(".rgb")
    if ".." in rel.parts or not rel.is_relative_to(suite, task, "videos"):
        raise ValueError(f"Unexpected video path: {rel}")
    axis, value = policy["routes"][suite + "/" + task][index]
    files = {cache / rel: False}
    if axis != "color":
        files[cache / "augmented" / digest / rel] = True
    size = record["n"] * FRAME_BYTES
    video_hash = source_digest(source)
    missing = {
        p: aug
        for p, aug in files.items()
        if not valid(p, video_hash, digest if aug else "original", record["n"])
    }
    if not missing:
        return 0
    temp = {}
    try:
        for p in missing:
            p.parent.mkdir(parents=True, exist_ok=True)
            temp[p] = tempfile.NamedTemporaryFile(dir=p.parent, delete=False)
        with av.open(str(source)) as reader:
            stream = reader.streams.video[0]
            stream.thread_count = 1
            for i, frame in enumerate(reader.decode(video=0)):
                if round((frame.pts - (stream.start_time or 0)) * stream.time_base * 50) != i:
                    raise ValueError(f"Frame timestamp mismatch: {source} at {i}")
                rgb = frame.to_ndarray(format="rgb24")
                for path, augmented in missing.items():
                    image = (
                        transform(rgb, axis, value, HERE / "data_specs/ood_sensor_noise.py")
                        if augmented
                        else full_rgb(rgb)
                    )
                    temp[path].write(image.tobytes())
        for path, handle in temp.items():
            handle.close()
            if Path(handle.name).stat().st_size != size:
                raise ValueError(f"Frame count mismatch: {source}")
            os.replace(handle.name, path)
            stamp(path, video_hash, digest if missing[path] else "original")
    finally:
        for handle in temp.values():
            handle.close()
            Path(handle.name).unlink(missing_ok=True)
    return len(missing) * size


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--suite", choices=SUITES, default="joint")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    os.environ["FOV_MODE"] = "A"
    raw = (HERE / "data_specs/policy.json").read_bytes()
    digest = sha256(raw).hexdigest()
    if (
        digest
        != json.loads((HERE / "configs/joint.json").read_text())["input_recipe"][
            "vision_policy_sha256"
        ]
    ):
        raise ValueError("Invalid augmentation policy")
    policy = json.loads(raw)
    manifest = json.loads((HERE / "data_specs/manifest.json").read_text())
    items = [
        item
        for item in manifest.items()
        if args.suite == "joint" or item[0].startswith(args.suite + "/")
    ]

    def run(item):
        return cache_episode(args.data, args.cache / "rgb", policy, digest, item)

    with ThreadPoolExecutor(args.workers) as pool:
        print("Bytes written", sum(pool.map(run, items)))


if __name__ == "__main__":
    main()
