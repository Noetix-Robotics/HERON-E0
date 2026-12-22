"""Serve a trained HUMANO policy using the benchmark HTTP protocol."""

import argparse
import hashlib
import os

import numpy as np

from .model import HUMANO, Policy
from .server import PolicyServer, serve_server


class HumanoServer(PolicyServer):
    """Include the loaded policy identity for the local evaluation driver."""

    def __init__(self, adapter, digest):
        super().__init__(adapter, name="Heron-E0", hand_type="dex3")
        self.digest = digest

    def health(self):
        return {**super().health(), "checkpoint_sha256": self.digest, "pid": os.getpid()}


class HumanoPolicy:
    def __init__(self, policy):
        self.policy = policy
        self.reset()

    def reset(self):
        self.calls = 0

    def predict(self, observation):
        order = (
            "left_leg",
            "right_leg",
            "waist",
            "left_arm",
            "right_arm",
            "left_hand",
            "right_hand",
            "projected_gravity",
        )
        state = np.concatenate([observation["state"][k] for k in order]).astype("f")
        actions, _ = self.policy.generate(
            observation["image"]["ego_view"],
            observation["instruction"],
            state,
            observation.get("inference_seed", 42 + self.calls),
        )
        self.calls += 1
        return actions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="checkpoints/base")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=22085)
    parser.add_argument(
        "--attention", choices=("flash_attention_2", "sdpa"), default="flash_attention_2"
    )
    args = parser.parse_args()
    digest = hashlib.sha256()
    with open(args.checkpoint, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    adapter = HumanoPolicy(Policy(args.base, args.checkpoint, HUMANO, args.attention))
    serve_server(HumanoServer(adapter, digest.hexdigest()), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
