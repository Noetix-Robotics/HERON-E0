"""Integrity checks for frozen assets shared by training and evaluation."""

from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def file_digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_base(base, manifest=ROOT / "docs/base.sha256"):
    listed = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        asset = Path(name)
        if asset.is_absolute() or ".." in asset.parts or asset in listed:
            raise ValueError(f"Invalid base manifest entry {name}")
        listed[asset] = digest
    if Path("action.safetensors") not in listed or Path("vlm/config.json") not in listed:
        raise ValueError("Incomplete base manifest")
    for asset, digest in listed.items():
        if file_digest(base / asset) != digest:
            raise ValueError(f"Base file mismatch: {asset}")
    # Transformers can prefer a standalone file over the intended shards.
    for path in (base / "vlm").iterdir():
        if path.is_file() and path.relative_to(base) not in listed:
            raise ValueError(f"Unexpected file in frozen model directory: {path.name}")
