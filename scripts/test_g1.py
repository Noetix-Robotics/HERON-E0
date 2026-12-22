"""Exercise two replans via local ZeroMQ without connecting to a robot."""

import argparse

import numpy as np

from heron_e0.g1 import sonic_frame
from heron_e0.g1_client import G1Client


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", default="tcp://127.0.0.1:22100")
    args = parser.parse_args()
    with G1Client(args.endpoint) as client:
        tail = None
        for frame in (0, 26):
            actions = client.predict(
                np.full((256, 256, 3), frame, np.uint8), np.zeros(43), "Look forward."
            )
            if tail is not None:
                np.testing.assert_array_equal(actions[:6], tail)
            tail = actions[-6:]
            packets = [sonic_frame(row, frame + i) for i, row in enumerate(actions[:26])]
            assert all(p.startswith(b"pose") for p in packets)
        client.reset()
        print("PASS G1 | reset, two chunks, six-frame overlap, packet encoding")


if __name__ == "__main__":
    main()
