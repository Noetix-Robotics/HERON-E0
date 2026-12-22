"""Run a synthetic observation through the official client and a running Heron-E0 server."""

import argparse
import os

import numpy as np
import requests

from heron_e0.client import HttpActionClient
from heron_e0.server import state_parts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=22085)
    args = parser.parse_args()
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = args.host
    response = requests.get(f"http://{args.host}:{args.port}/health", timeout=10)
    response.raise_for_status()
    status = response.json()
    if status["status"] != "ok" or status["action_shape"] != [40, 78]:
        raise RuntimeError(status)
    if status["baseline"] != "Heron-E0":
        raise RuntimeError(f"Unexpected policy: {status}")
    client = HttpActionClient(args.host, args.port, timeout_s=120)
    state = {k: np.linspace(-0.12, 0.14, n, dtype=np.float32) for k, n in state_parts()}
    state["projected_gravity"] = np.array([0, 0, -1], np.float32)
    image = np.random.default_rng(17).integers(0, 256, (360, 640, 3), dtype=np.uint8)
    client.reset_session()
    action, error, _ = client.query_action(
        {"ego_view": image},
        "Pick up the bottle.",
        state,
        {},
        history={"reset": True, "session_generation": 1},
        inference_seed=42,
    )
    if (
        error
        or action.shape != (40, 78)
        or action.dtype != np.float32
        or not np.isfinite(action).all()
    ):
        raise RuntimeError(f"Bad prediction: {error}, {action.shape}, {action.dtype}")
    print(
        f"PASS {status['baseline']} | /health /reset /act | {action.shape} {action.dtype}, all finite"
    )


if __name__ == "__main__":
    main()
