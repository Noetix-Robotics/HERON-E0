"""Bind resized frames to the video and transform that produced them."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

FRAME_BYTES = 180 * 320 * 3
FORMAT = "rgb24-lanczos-v1"


def source_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def signature(path, digest, route):
    stat = path.stat()
    return dict(
        format=FORMAT,
        source_sha256=digest,
        transform=route,
        bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
    )


def valid(path, digest, route, frames):
    try:
        stamp = json.loads(path.with_suffix(".rgb.json").read_text())
        return path.stat().st_size == frames * FRAME_BYTES and stamp == signature(
            path, digest, route
        )
    except (FileNotFoundError, ValueError):
        return False


def stamp(path, digest, route):
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(signature(path, digest, route), stream)
    os.replace(stream.name, path.with_suffix(".rgb.json"))


def verify_cached_frames(source, frames, policy):
    root = Path(os.environ["RGB_ROOT"])
    rel = source.relative_to(os.environ["HUMANO_DATA"]).with_suffix(".rgb")
    candidates = [(root / rel, "original")]
    if policy:
        candidates.append((root / "augmented" / policy / rel, policy))
    digest = None
    for path, route in candidates:
        if path.exists():
            digest = digest or source_digest(source)
            if not valid(path, digest, route, frames):
                raise ValueError(f"Unverified RGB cache {path}. Rebuild with humano/cache_rgb.py")
