"""Create a synthetic, nonphysical episode for exercising the G1 data path."""

import argparse
from pathlib import Path

import av
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    root.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(17)
    n = 64
    t = np.arange(n)[:, None] / 50
    signal = np.sin(2 * np.pi * t + rng.uniform(0, 2 * np.pi, (1, 121))).astype("f")
    np.savez(
        root / "example.npz",
        fps=50,
        instruction="Look forward.",
        state=signal[:, :43],
        action=signal[:, 43:],
    )
    with av.open(str(root / "example.mp4"), "w") as f:
        stream = f.add_stream("mpeg4", rate=50)
        stream.width = stream.height = 256
        stream.pix_fmt = "yuv420p"
        for i in range(n):
            rgb = np.full((256, 256, 3), i * 3, np.uint8)
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            for packet in stream.encode(frame):
                f.mux(packet)
        for packet in stream.encode():
            f.mux(packet)


if __name__ == "__main__":
    main()
