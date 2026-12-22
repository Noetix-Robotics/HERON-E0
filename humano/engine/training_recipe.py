"""HUMANO augmentation settings and reference learning rates."""

import hashlib
import math

RECIPE = dict(
    vision="camblur19",
    vision_policy_sha256="36ca9cdcf1b6a6a4aafc86be0985ac20f6a81dba36ccc4027583b03490df0470",
    state_dropout=0.20,
    noise_std=0.0,
    perspective_prob=0.0,
    original_prob=0.50,
    preserved=["G1WholebodyBallKickTeleop", "G1WholebodyDollyPushTeleop"],
)


def draw_mode(task, epoch, index):
    if task in RECIPE["preserved"]:
        return "legacy"
    # The original seed prefix keeps augmentation choices reproducible.
    h = hashlib.sha256(f"humano18/42/{epoch}/{index}".encode()).digest()
    return "original" if h[0] < 256 * RECIPE["original_prob"] else "legacy"


def decay_start(cap):
    return {30000: 20000, 100000: 65000}[int(cap)]


def expected_lr(step, cap):
    start = decay_start(cap)
    if step <= start:
        return 1e-4 * min(1, step / 1000)
    return 1e-5 + 4.5e-5 * (1 + math.cos(math.pi * min(1, (step - start) / (cap - start))))
