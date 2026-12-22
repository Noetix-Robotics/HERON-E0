"""Verify the published manifest and the expanded state/action projections on CPU."""

import argparse
import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file

from heron_e0.model import G1, HUMANO, load_head


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("checkpoints/base"))
    parser.add_argument("--manifest", type=Path, default=Path("docs/base.sha256"))
    args = parser.parse_args()
    for line in args.manifest.read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        h = hashlib.sha256()
        with (args.base / name).open("rb") as file:
            for block in iter(lambda: file.read(2**23), b""):
                h.update(block)
        if h.hexdigest() != digest:
            raise ValueError(f"Wrong checksum: {name}")
    print("Base file hashes verified")
    state = load_file(args.base / "action.safetensors")
    for profile in (None, HUMANO, G1):
        model = load_head(args.base, profile)
        target = model.state_dict()
        for k, w in state.items():
            if not torch.equal(w, target[k][tuple(slice(n) for n in w.shape)]):
                raise ValueError(f"Mismatch in {k}")
        print(profile.name if profile else "base", len(target), "tensors checked")
        del target, model


if __name__ == "__main__":
    main()
