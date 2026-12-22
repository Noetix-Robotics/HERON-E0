"""Reconstruct the approved frame sequences from an extracted HUMANO train tree."""

import argparse
import hashlib
import io
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

SPECS = Path(__file__).resolve().parent / "data_specs"
COLUMNS = [
    "observation.state",
    "observation.projected_gravity",
    "action.motion_token",
    "teleop.left_hand_joints",
    "teleop.right_hand_joints",
]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reconstruct(root, cache, row):
    name, record = row
    contents = (root / name).read_bytes()
    if digest(contents) != record["sha256"]:
        raise ValueError(f"Unexpected input file: {name}")
    table = pq.read_table(io.BytesIO(contents), columns=COLUMNS, use_threads=False)
    n = record["n"]
    values = np.column_stack(
        [table[c].combine_chunks().values.to_numpy().reshape(n, -1) for c in COLUMNS]
    ).astype("<f4")
    keep = np.zeros(n, bool)
    for lo, hi in record["segments"]:
        keep[lo:hi] = True
    starts = np.convolve(np.pad(keep, (0, 39), mode="edge"), np.ones(40, int), "valid") == 40
    if (
        len(table) != n
        or keep.sum() != record["kept"]
        or starts.sum() != record["windows"]
        or values.shape != (n, 124)
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"Invalid temporal mask or values for {name}")
    x = values[keep]
    buffer = io.BytesIO()
    np.save(buffer, x, allow_pickle=False)
    raw = buffer.getvalue()
    if digest(raw) != record["array_sha256"]:
        raise ValueError(f"Unexpected training array: {name}")
    dest = cache / "arrays" / Path(name).with_suffix(".npy")
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix(f".{os.getpid()}.tmp")
    temp.write_bytes(raw)
    temp.replace(dest)
    return n, len(x), int(starts.sum())


def prepare(data, cache, suite, workers):
    raw = (SPECS / "manifest.json").read_bytes()
    if digest(raw) != "76fcc1f02704d4e006e83f2da0c2f9cdcb56aa36f72cf3c9e1ff9af218e4a256":
        raise ValueError("Invalid frame manifest")
    items = [
        (p, v) for p, v in json.loads(raw).items() if suite == "joint" or p.split("/")[0] == suite
    ]
    if not items:
        raise ValueError(suite)
    cache.mkdir(exist_ok=True, parents=True)
    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(lambda row: reconstruct(data, cache, row), items))
    summary = dict(zip(("frames", "kept", "windows"), map(sum, zip(*rows))))
    summary["episodes"] = len(items)
    print(suite, summary, flush=True)
    (cache / f"{suite}.ready").write_text(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--suite", default="joint")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    prepare(args.data, args.cache, args.suite, args.workers)
