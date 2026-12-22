"""Episode readers. Keep state, action and RGB on the same 50 Hz timeline."""

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset
from torchvision.transforms import ColorJitter

from .model import ACTION, HUMANO, prepare_rgb

COLUMNS = [
    "observation.state",
    "observation.projected_gravity",
    "action.motion_token",
    "teleop.left_hand_joints",
    "teleop.right_hand_joints",
]


@dataclass(frozen=True)
class Episode:
    path: Path
    video: Path
    task: str
    length: int


def humano_state(joints, gravity):
    # File order interleaves each hand after its own arm.
    return np.concatenate(
        (joints[..., :22], joints[..., 29:36], joints[..., 22:29], joints[..., 36:43], gravity),
        axis=-1,
    )


def read_humano(path):
    table = pq.ParquetFile(path).read(
        columns=COLUMNS + ["task_index", "frame_index", "timestamp"], use_threads=False
    )
    n = len(table)
    ids = table["task_index"].to_numpy()
    if (
        not n
        or not np.all(ids == ids[0])
        or not np.array_equal(table["frame_index"].to_numpy(), np.arange(n))
        or not np.allclose(table["timestamp"].to_numpy(), np.arange(n) / 50, atol=1e-4)
    ):
        raise ValueError(f"Inconsistent time or task: {path}")
    arrays = [
        table[c].combine_chunks().values.to_numpy().reshape(n, -1).astype("f") for c in COLUMNS
    ]
    if [a.shape[1] for a in arrays] != [43, 3, 64, 7, 7]:
        raise ValueError(f"Unexpected HUMANO columns: {path}")
    return humano_state(*arrays[:2]), np.hstack(arrays[2:]), int(ids[0])


def read_g1(path):
    with np.load(path, allow_pickle=False) as z:
        q = z["state"].astype("f")
        action = z["action"].astype("f")
        instruction = z["instruction"].item()
        if z["fps"].item() != 50 or not isinstance(instruction, str):
            raise ValueError(f"Expected a 50 Hz episode with a text instruction: {path}")
    return q, action, instruction


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def records(root, profile):
    root = Path(root)
    if profile == HUMANO:
        for info in sorted(root.rglob("meta/info.json")):
            meta = json.loads(info.read_text())
            tasks = {t["task_index"]: t["task"] for t in lines(info.parent / "tasks.jsonl")}
            rows = lines(info.parent / "episodes.jsonl")
            if (
                meta["fps"] != 50
                or len(rows) != meta["total_episodes"]
                or len({r["episode_index"] for r in rows}) != len(rows)
            ):
                raise ValueError(f"Invalid episode manifest: {info}")
            for row in rows:
                i = row["episode_index"]
                fields = dict(
                    episode_index=i,
                    episode_chunk=i // meta["chunks_size"],
                    video_key="observation.images.ego_view",
                )
                data = info.parents[1] / meta["data_path"].format(**fields)
                video = info.parents[1] / meta["video_path"].format(**fields)
                q, a, k = read_humano(data)
                yield Episode(data, video, tasks[k], row["length"]), q, a
    else:
        for data in sorted(root.rglob("*.npz")):
            q, a, task = read_g1(data)
            yield Episode(data, data.with_suffix(".mp4"), task, len(q)), q, a


def index(root, profile):
    episodes = []
    total = np.zeros(profile.state + ACTION, np.float64)
    squares = np.zeros_like(total)
    for ep, q, a in records(root, profile):
        if (
            not ep.task.strip()
            or ep.length < 1
            or q.shape != (ep.length, profile.state)
            or a.shape != (ep.length, ACTION)
            or not ep.video.is_file()
        ):
            raise ValueError(f"Invalid record or missing video: {ep.path}")
        x = np.hstack((q, a)).astype(np.float64)
        if not np.isfinite(x).all():
            raise ValueError(f"Non-finite numbers: {ep.path}")
        total += x.sum(0)
        squares += (x * x).sum(0)
        episodes.append(ep)
    n = sum(e.length for e in episodes)
    if not n:
        raise ValueError(f"No {profile.name} episodes under {root}")
    mean = total / n
    std = np.sqrt(np.maximum(0, squares / n - mean**2)).clip(1e-3)
    d = profile.state
    return episodes, {
        k: torch.tensor(v, dtype=torch.float32)
        for k, v in dict(
            state_mean=mean[:d], state_std=std[:d], action_mean=mean[d:], action_std=std[d:]
        ).items()
    }


def read_rgb(path, frame):
    with av.open(str(path)) as f:
        stream = f.streams.video[0]
        stream.thread_count = 1
        if stream.average_rate != 50:
            raise ValueError(f"Expected 50 Hz video: {path}")
        start = stream.start_time or 0
        f.seek(start + int(frame / (50 * stream.time_base)), stream=stream, backward=True)
        for img in f.decode(stream):
            idx = round((img.pts - start) * stream.time_base * 50)
            if idx == frame:
                return img.to_ndarray(format="rgb24")
            if idx > frame:
                break
    raise ValueError(f"Missing frame {frame} of {path}")


def action_window(action, t, horizon):
    return action[np.minimum(t + np.arange(horizon), len(action) - 1)]


@lru_cache(maxsize=32)
def arrays(path):
    return (read_humano if path.suffix == ".parquet" else read_g1)(path)[:2]


class Windows(Dataset):
    def __init__(self, episodes, profile, count, seed, augmentation):
        self.episodes = episodes
        self.profile = profile
        self.count = count
        self.seed = seed
        self.augmentation = augmentation
        self.color = ColorJitter(0.3, 0.4, 0.5, 0.08)

    def __len__(self):
        return self.count

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, i])
        ep = self.episodes[int(rng.integers(len(self.episodes)))]
        t = int(rng.integers(ep.length))
        q, a = arrays(ep.path)
        img = prepare_rgb(read_rgb(ep.video, t), self.profile)
        if rng.random() < self.augmentation:
            img = self.color(img)
        return np.array(img), ep.task, q[t], action_window(a, t, self.profile.horizon)
