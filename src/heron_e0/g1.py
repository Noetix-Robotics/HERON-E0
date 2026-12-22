"""Single-session G1 policy service. Returns predictions to the requesting process."""

import argparse
import json

import msgpack
import numpy as np
import zmq

from .model import G1, Policy

HAND_ORDER = [4, 5, 6, 0, 1, 2, 3]
STRIDE = 26


def sonic_frame(action, index):
    """Pack one policy-order row for a SONIC v4 receiver with a 1280-byte header."""
    row = np.asarray(action, dtype="<f4")
    if row.shape != (78,) or not np.isfinite(row).all() or index < 0:
        raise ValueError("Invalid SONIC row")
    parts = {
        "token_state": row[None, :64],
        "frame_index": np.array([index], dtype="<i8"),
        "left_hand_joints": row[64:71][HAND_ORDER][None],
        "right_hand_joints": row[71:][HAND_ORDER][None],
    }
    fields = [
        dict(name=name, dtype="i64" if name == "frame_index" else "f32", shape=list(array.shape))
        for name, array in parts.items()
    ]
    header = json.dumps(
        dict(v=4, endian="le", count=1, fields=fields), separators=(",", ":")
    ).encode()
    return b"pose" + header.ljust(1280, b"\0") + b"".join(a.tobytes() for a in parts.values())


class Session:
    """A session advances by 26 frames. Reset on a new trajectory or instruction."""

    def __init__(self, policy):
        self.policy = policy
        self.reset()

    def reset(self):
        self.prefix = None
        self.frame = 0
        self.instruction = None

    def predict(self, rgb, state, instruction, frame):
        if frame != self.frame or self.instruction not in (None, instruction):
            raise ValueError("Frame or instruction changed unexpectedly. Reset the session.")
        chunk, prefix = self.policy.generate(rgb, instruction, state, 42 + frame, self.prefix)
        self.frame += STRIDE
        self.prefix = prefix
        self.instruction = instruction
        return chunk

    def handle(self, request):
        if not isinstance(request, dict):
            raise ValueError("Expected a MessagePack map")
        if request["op"] == "reset":
            self.reset()
            return {"ok": True}
        if request["op"] != "predict":
            raise ValueError("Expected reset or predict")
        rgb = np.frombuffer(request["rgb"], dtype=np.uint8).reshape(256, 256, 3)
        state = np.asarray(request["state"], dtype="f")
        frame = request["frame"]
        instruction = request["instruction"]
        if type(frame) is not int or not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("Invalid frame or instruction")
        actions = self.predict(rgb, state, instruction, frame)
        return {"ok": True, "frame": frame, "next": self.frame, "actions": actions.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="checkpoints/base")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--endpoint", default="tcp://127.0.0.1:22100")
    parser.add_argument(
        "--attention", choices=("flash_attention_2", "sdpa"), default="flash_attention_2"
    )
    args = parser.parse_args()
    session = Session(Policy(args.base, args.checkpoint, G1, args.attention))
    with zmq.Context() as ctx, ctx.socket(zmq.REP) as sock:
        sock.setsockopt(zmq.MAXMSGSIZE, 2**20)
        sock.bind(args.endpoint)
        print(f"Heron-E0 G1 ready at {args.endpoint}", flush=True)
        while True:
            data = sock.recv()
            try:
                reply = session.handle(msgpack.unpackb(data, raw=False))
            except (
                KeyError,
                ValueError,
                TypeError,
                OverflowError,
                msgpack.exceptions.UnpackException,
            ) as e:
                reply = {"ok": False, "error": str(e)}
            sock.send(msgpack.packb(reply, use_bin_type=True))


if __name__ == "__main__":
    main()
