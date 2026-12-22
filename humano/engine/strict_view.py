"""Training-only time map. Sample a window ordinal, return compact feature row + unmodified video PTS index."""

import hashlib
import io
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from experiment import SPECS


def digest(data):
    return hashlib.sha256(data).hexdigest()


DIR = Path(os.environ["HUMANO_CLEAN"])
SOURCE = Path(os.environ["HUMANO_DATA"])


def checked(path, expected):
    data = path.read_bytes()
    if digest(data) != expected:
        raise ValueError(f"Checksum mismatch: {path}")
    return data


@lru_cache(1)
def registry():
    return json.loads(checked(SPECS / "manifest.json", MANIFEST_SHA))


@lru_cache(1)
def normalization():
    return json.loads(checked(SPECS / "norms.json", NORMS_SHA))


@lru_cache(6000)
def row(path):
    return registry()[str(Path(path).relative_to(SOURCE))]


def read_arrays(path, validate=False):
    r = row(path)
    data = checked(DIR / "arrays" / Path(r["file"]).with_suffix(".npy"), r["array_sha256"])
    x = np.load(io.BytesIO(data), allow_pickle=False)
    if x.shape != (r["kept"], 124) or x.dtype != np.float32:
        raise ValueError(str(path))
    a = [x[:, :43], x[:, 43:46], x[:, 46:110], x[:, 110:117], x[:, 117:124]]
    return (a, r["task_index"]) if validate else a


def coordinates(path, slot):
    r = row(path)
    if not 0 <= slot < r["windows"]:
        raise IndexError(slot)
    offset = 0
    for lo, hi in r["segments"]:
        length = hi - lo
        valid = length - (39 if hi < r["n"] else 0)
        if slot < valid:
            return offset + slot, lo + slot
        slot -= valid
        offset += length
    raise ValueError(f"Corrupt window index: {path}")


MANIFEST_SHA = "76fcc1f02704d4e006e83f2da0c2f9cdcb56aa36f72cf3c9e1ff9af218e4a256"
NORMS_SHA = "c832fc6fb4e72bf8ff3b59263bf9a99e7e6123e1340ba6c6518d82751e90bed4"


def verify_record(rec, frames):
    """Reject a changed source even if its length and cached arrays still match."""
    path = rec.data_path()
    expected = row(path)
    if expected["n"] != frames or digest(path.read_bytes()) != expected["sha256"]:
        raise ValueError(f"Unexpected demonstration: {path}")
    video = rec.video_path()
    expected_video = (
        path.parents[2]
        / "videos"
        / path.parent.name
        / "observation.images.ego_view"
        / path.with_suffix(".mp4").name
    )
    if video != expected_video:
        raise ValueError(f"Video does not correspond to the recorded episode: {video}")
