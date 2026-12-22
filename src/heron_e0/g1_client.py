"""Synchronous G1 policy client. A single client owns one inference session."""

import msgpack
import numpy as np
import zmq


class G1Client:
    def __init__(self, endpoint="tcp://127.0.0.1:22100", timeout_ms=60000):
        self.endpoint = endpoint
        self.timeout_ms = timeout_ms
        self.frame = None
        self.socket = None

    def __enter__(self):
        self.socket = zmq.Context.instance().socket(zmq.REQ)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.setsockopt(zmq.RCVTIMEO, self.timeout_ms)
        self.socket.setsockopt(zmq.SNDTIMEO, self.timeout_ms)
        self.socket.connect(self.endpoint)
        try:
            self.reset()
        except Exception:
            self.socket.close()
            raise
        return self

    def __exit__(self, *args):
        self.socket.close()
        self.socket = None

    def _request(self, **payload):
        if self.socket is None:
            raise RuntimeError("Use G1Client as a context manager")
        self.socket.send(msgpack.packb(payload, use_bin_type=True))
        reply = msgpack.unpackb(self.socket.recv(), raw=False)
        if not reply["ok"]:
            raise RuntimeError(reply["error"])
        return reply

    def reset(self):
        self._request(op="reset")
        self.frame = 0

    def predict(self, rgb, state, instruction):
        if rgb.dtype != np.uint8 or rgb.shape != (256, 256, 3):
            raise ValueError("Expected uint8 RGB [256,256,3]")
        q = np.asarray(state, dtype=np.float32)
        if q.shape != (43,) or not np.isfinite(q).all():
            raise ValueError("Expected 43 finite state values")
        reply = self._request(
            op="predict",
            frame=self.frame,
            state=q.tolist(),
            instruction=instruction,
            rgb=rgb.tobytes(),
        )
        a = np.asarray(reply["actions"], dtype=np.float32)
        if (
            a.shape != (32, 78)
            or not np.isfinite(a).all()
            or reply["frame"] != self.frame
            or reply["next"] != self.frame + 26
        ):
            raise ValueError("Bad prediction or unexpected session index")
        self.frame = reply["next"]
        return a
