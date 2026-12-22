"""HUMANO LeRobot. All observations are eligible, including the episode's last frame."""

import numpy as np


def action_window(token, left, right, t, horizon=40):
    n = len(token)
    if not (0 <= t < n and n == len(left) == len(right) and horizon > 0):
        raise ValueError((t, n, len(left), len(right), horizon))
    indices = np.minimum(np.arange(t, t + horizon, dtype=np.int64), n - 1)
    return np.concatenate([a[indices] for a in (token, left, right)], axis=-1)
