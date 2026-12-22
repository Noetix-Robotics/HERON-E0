"""LeRobot windows for sonic-latent pretraining.

One sample is the image and ``observation.qpos`` at time ``t``, plus
``action.sonic_latent_v1_1[t+1 : t+1+horizon]``. The target is the next 32
steps, the same future horizon as SFT (``seq_len=33``, past window 1).
``observation.qpos`` is 29 joint angles and has no root. The image is always
``observation.images.head``. Any other qpos width or a dataset without that
camera is left out. Columns are not padded or sliced to force the qpos width.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT_DEFAULT = Path("./data")
MIXES = ("ego:robot=1:1", "ego:robot=1:2", "ego:robot=2:1")
QPOS_DIM = 29
SONIC_DIM = 64
HORIZON = 32
FPS = 50
QPOS_KEY = "observation.qpos"
SONIC_KEY = "action.sonic_latent_v1_1"
SONIC_VALID_KEY = "action.sonic_latent_v1_1_valid"
IMAGE_HW = (224, 224)
HEAD_IMAGE_KEY = "observation.images.head"
STD_FLOOR = 1.0e-6


def is_holdout(dataset_id: str, episode: int) -> bool:
    """About one episode in a thousand. Stable for a dataset id and episode."""
    digest = hashlib.sha256(f"{dataset_id}:{int(episode)}".encode()).hexdigest()[:8]
    return int(digest, 16) % 1000 == 0


def choose_camera(feature_names: Any) -> str | None:
    """The only training view is ``observation.images.head``."""
    if HEAD_IMAGE_KEY in set(feature_names):
        return HEAD_IMAGE_KEY
    return None


def safe_hash(value: tuple) -> int:
    """128-bit seed, same construction as starVLA ``safe_hash``."""
    digest = hashlib.sha256(repr(value).encode("utf-8")).hexdigest()
    return int(digest, 16) & ((1 << 128) - 1)


def sample_train_step(
    window_lengths: np.ndarray,
    *,
    seed: int,
    epoch: int,
    index: int,
) -> tuple[int, int]:
    """One ``(episode, t0)`` draw using starVLA's random-episode/random-frame rule.

    The loader index is only a seed. Each draw picks an episode with equal
    probability, then a window start uniformly inside that episode. The next
    index is an independent draw. This mixture is already flattened into
    episodes: unlike upstream's configurable mixture sampler there is no
    extra weighted dataset draw, so its exact RNG sequence is not reproduced.
    """
    lengths = np.asarray(window_lengths, dtype=np.int64)
    n_episodes = int(lengths.shape[0])
    if n_episodes <= 0:
        raise RuntimeError("no train episodes")
    rng = np.random.default_rng(safe_hash((int(epoch), int(index), int(seed))))
    episode = int(rng.choice(n_episodes))
    n_windows = int(lengths[episode])
    if n_windows <= 0:
        raise RuntimeError(f"episode {episode} has no windows")
    return episode, int(rng.choice(n_windows))


def _feature_shape(features: dict, key: str) -> tuple[int, ...] | None:
    feat = features.get(key)
    if not isinstance(feat, dict) or "shape" not in feat:
        return None
    return tuple(int(v) for v in feat["shape"])


def _count_per_dim(raw: Any, dim: int) -> np.ndarray:
    if isinstance(raw, (int, float)):
        return np.full(dim, float(raw), dtype=np.float64)
    arr = np.asarray(raw, dtype=np.float64).reshape(-1)
    if arr.size == 1:
        return np.full(dim, float(arr[0]), dtype=np.float64)
    if arr.size != dim:
        raise ValueError(f"stat count length {arr.size} != dim {dim}")
    return arr


def pool_feature_stats(rows: list[tuple[np.ndarray, np.ndarray, Any]], dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean/std from per-episode ``(mean, std, count)`` rows."""
    sum_c = np.zeros(dim, dtype=np.float64)
    sum_cx = np.zeros(dim, dtype=np.float64)
    sum_cx2 = np.zeros(dim, dtype=np.float64)
    for mean, std, count in rows:
        mu = np.asarray(mean, dtype=np.float64).reshape(-1)
        sig = np.asarray(std, dtype=np.float64).reshape(-1)
        if mu.size != dim or sig.size != dim:
            raise ValueError(f"stat width mean={mu.size} std={sig.size} != {dim}")
        c = _count_per_dim(count, dim)
        if np.any(c < 0):
            raise ValueError("negative stat count")
        sum_c += c
        sum_cx += c * mu
        sum_cx2 += c * (sig * sig + mu * mu)
    if not np.any(sum_c > 0):
        raise ValueError(f"no positive counts for dim {dim}")
    safe = np.maximum(sum_c, 1.0)
    mean = sum_cx / safe
    var = np.maximum(sum_cx2 / safe - mean * mean, 0.0)
    # A dim with no frames stays at std floor and mean 0.
    mean = np.where(sum_c > 0, mean, 0.0)
    std = np.maximum(np.sqrt(var), STD_FLOOR).astype(np.float32)
    return mean.astype(np.float32), std


def apply_norm(values: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (np.asarray(values, dtype=np.float32) - mean) / std


def denorm_torch(values, mean, std):
    return values * std + mean


def slice_window(
    qpos: np.ndarray,
    sonic: np.ndarray,
    valid: np.ndarray,
    t0: int,
    *,
    horizon: int = HORIZON,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Current qpos ``[29]`` and the next ``horizon`` sonic steps, or None.

    The sonic target starts at ``t+1``, matching SFT: the current frame is the
    condition and the loss covers the following 32 steps.
    """
    t0 = int(t0)
    h = int(horizon)
    end = t0 + 1 + h
    if t0 < 0 or end > int(qpos.shape[0]) or end > int(sonic.shape[0]):
        return None
    if int(valid.shape[0]) < end or not bool(valid[t0 + 1 : end].all()):
        return None
    q = np.asarray(qpos[t0], dtype=np.float32)
    z = np.asarray(sonic[t0 + 1 : end], dtype=np.float32)
    if q.shape != (QPOS_DIM,) or z.shape != (h, SONIC_DIM):
        return None
    if not np.isfinite(q).all() or not np.isfinite(z).all():
        return None
    return q, z


def _numpy_column(column, width: int | None) -> np.ndarray:
    import pyarrow as pa

    arr = column.combine_chunks()
    if (
        pa.types.is_list(arr.type)
        or pa.types.is_large_list(arr.type)
        or pa.types.is_fixed_size_list(arr.type)
    ):
        arr = arr.flatten()
    out = np.asarray(arr.to_numpy(zero_copy_only=False))
    if width is None:
        return out
    return np.asarray(out, dtype=np.float32).reshape(-1, int(width))


def _read_table(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq

    table = pq.ParquetFile(path).read(
        columns=[QPOS_KEY, SONIC_KEY, SONIC_VALID_KEY], use_threads=False,
    )
    qpos = _numpy_column(table.column(QPOS_KEY), QPOS_DIM)
    sonic = _numpy_column(table.column(SONIC_KEY), SONIC_DIM)
    valid = np.asarray(_numpy_column(table.column(SONIC_VALID_KEY), None), dtype=bool).reshape(-1)
    if qpos.shape[0] != sonic.shape[0] or valid.shape[0] != qpos.shape[0]:
        raise ValueError(
            f"{path} row mismatch qpos={qpos.shape[0]} sonic={sonic.shape[0]} valid={valid.shape[0]}"
        )
    return qpos, sonic, valid


def _resize_rgb(frame: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    import cv2 as cv

    image = np.asarray(frame)
    if image.ndim != 3 or int(image.shape[-1]) < 3:
        raise ValueError(f"expected HxWx3, got {image.shape}")
    image = np.ascontiguousarray(image[..., :3])
    if image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    h, w = int(size_hw[0]), int(size_hw[1])
    if image.shape[0] != h or image.shape[1] != w:
        image = cv.resize(image, (w, h), interpolation=cv.INTER_AREA)
    return np.ascontiguousarray(image)


def read_rgb_frame(path: Path, frame_index: int, size_hw: tuple[int, int] = IMAGE_HW) -> np.ndarray:
    """One-shot read. Training uses :class:`EpisodeFrameCache` instead of this."""
    frames = decode_episode_rgb(path, size_hw)
    index = min(max(int(frame_index), 0), int(frames.shape[0]) - 1)
    return frames[index]


def decode_episode_rgb(path: Path, size_hw: tuple[int, int]) -> np.ndarray:
    """Open one mp4, decode every frame, return uint8 ``[T,H,W,3]`` at ``size_hw``."""
    import decord

    decord.bridge.set_bridge("native")
    reader = decord.VideoReader(str(path), num_threads=1)
    n = len(reader)
    if n <= 0:
        raise RuntimeError(f"empty video {path}")
    h, w = int(size_hw[0]), int(size_hw[1])
    out = np.empty((n, h, w, 3), dtype=np.uint8)
    step = 32
    for start in range(0, n, step):
        idx = list(range(start, min(n, start + step)))
        batch = reader.get_batch(idx).asnumpy()
        for i, frame in enumerate(batch):
            out[start + i] = _resize_rgb(frame, size_hw)
    return out


class EpisodeFrameCache:
    """Keep resized frames for the episodes a worker is currently reading.

    A worker opens each mp4 once. Episodes that fit in ``max_bytes`` stay as
    uint8 arrays. A longer episode keeps one ``VideoReader`` open instead of
    opening the file on every frame.
    """

    def __init__(
        self,
        *,
        max_bytes: int = 512 * 1024 * 1024,
        decode: Callable[[Path, tuple[int, int]], np.ndarray] | None = None,
    ):
        self.max_bytes = max(1, int(max_bytes))
        self._decode = decode or decode_episode_rgb
        self._frames: OrderedDict[str, np.ndarray] = OrderedDict()
        self._bytes = 0
        self._reader: Any = None
        self._reader_key: str | None = None

    def frame(self, path: Path, frame_index: int, size_hw: tuple[int, int]) -> np.ndarray:
        key = str(path)
        cached = self._frames.get(key)
        if cached is not None:
            self._frames.move_to_end(key)
            index = min(max(int(frame_index), 0), int(cached.shape[0]) - 1)
            return cached[index]
        if self._reader is not None and self._reader_key == key:
            return self._read_one(int(frame_index), size_hw)
        self._open(path, size_hw)
        cached = self._frames.get(key)
        if cached is not None:
            index = min(max(int(frame_index), 0), int(cached.shape[0]) - 1)
            return cached[index]
        return self._read_one(int(frame_index), size_hw)

    def _store(self, key: str, frames: np.ndarray) -> None:
        if int(frames.ndim) != 4 or int(frames.shape[-1]) != 3:
            raise RuntimeError(f"decoded frames for {key} have shape {frames.shape}")
        nbytes = int(frames.nbytes)
        if nbytes > self.max_bytes:
            self._reader_key = key
            self._reader = frames
            return
        self._frames[key] = frames
        self._bytes += nbytes
        while self._bytes > self.max_bytes and len(self._frames) > 1:
            _, old = self._frames.popitem(last=False)
            self._bytes -= int(old.nbytes)

    def _open(self, path: Path, size_hw: tuple[int, int]) -> None:
        key = str(path)
        self._close_reader()
        if self._decode is not decode_episode_rgb:
            self._store(key, self._decode(path, size_hw))
            return
        import decord

        decord.bridge.set_bridge("native")
        reader = decord.VideoReader(str(path), num_threads=1)
        n = len(reader)
        if n <= 0:
            raise RuntimeError(f"empty video {path}")
        h, w = int(size_hw[0]), int(size_hw[1])
        if n * h * w * 3 > self.max_bytes:
            self._reader = reader
            self._reader_key = key
            return
        out = np.empty((n, h, w, 3), dtype=np.uint8)
        step = 32
        for start in range(0, n, step):
            idx = list(range(start, min(n, start + step)))
            batch = reader.get_batch(idx).asnumpy()
            for i, frame in enumerate(batch):
                out[start + i] = _resize_rgb(frame, size_hw)
        self._store(key, out)

    def _read_one(self, frame_index: int, size_hw: tuple[int, int]) -> np.ndarray:
        frames = self._reader
        if frames is None:
            raise RuntimeError("frame cache has no open episode")
        if isinstance(frames, np.ndarray):
            index = min(max(int(frame_index), 0), int(frames.shape[0]) - 1)
            image = frames[index]
            if image.shape[0] != int(size_hw[0]) or image.shape[1] != int(size_hw[1]):
                return _resize_rgb(image, size_hw)
            return image
        n = len(frames)
        index = min(max(int(frame_index), 0), n - 1)
        return _resize_rgb(frames[index].asnumpy(), size_hw)

    def _close_reader(self) -> None:
        self._reader = None
        self._reader_key = None


def one_epoch_steps(n_windows: int, global_batch: int) -> int:
    """Optimizer steps that cover one pass, dropping a trailing partial batch."""
    batch = int(global_batch)
    if batch < 1:
        raise ValueError("global_batch must be positive")
    steps = int(n_windows) // batch
    if steps < 1:
        raise ValueError(f"{n_windows} windows is smaller than global batch {batch}")
    return steps


def contiguous_span(n_items: int, rank: int, world: int, batch: int) -> tuple[int, int]:
    """``(start, count)`` so every rank gets the same multiple of ``batch``."""
    world_n = max(1, int(world))
    batch_n = max(1, int(batch))
    usable = (int(n_items) // (world_n * batch_n)) * world_n * batch_n
    count = usable // world_n
    return int(rank) * count, count


def holdout_window_list(index: "AblationIndex") -> list[tuple[int, int]]:
    windows: list[tuple[int, int]] = []
    for ep_i, rec in enumerate(index.holdout):
        windows.extend((ep_i, t0) for t0 in range(int(rec.n_windows)))
    return windows


@dataclass
class EpisodeRec:
    dataset_id: str
    root: Path
    episode_index: int
    length: int
    n_windows: int
    task: str
    video_key: str
    data_tmpl: str
    video_tmpl: str
    chunks_size: int
    holdout: bool

    def data_path(self) -> Path:
        chunk = int(self.episode_index) // int(self.chunks_size)
        rel = self.data_tmpl.format(
            episode_chunk=chunk,
            episode_index=int(self.episode_index),
        )
        return self.root / rel

    def video_path(self) -> Path:
        chunk = int(self.episode_index) // int(self.chunks_size)
        rel = self.video_tmpl.format(
            episode_chunk=chunk,
            episode_index=int(self.episode_index),
            video_key=self.video_key,
        )
        return self.root / rel


@dataclass
class AblationIndex:
    mix: str
    root: Path
    train: list[EpisodeRec] = field(default_factory=list)
    holdout: list[EpisodeRec] = field(default_factory=list)
    qpos_mean: np.ndarray = field(default_factory=lambda: np.zeros(QPOS_DIM, np.float32))
    qpos_std: np.ndarray = field(default_factory=lambda: np.ones(QPOS_DIM, np.float32))
    sonic_mean: np.ndarray = field(default_factory=lambda: np.zeros(SONIC_DIM, np.float32))
    sonic_std: np.ndarray = field(default_factory=lambda: np.ones(SONIC_DIM, np.float32))
    skipped: list[dict[str, str]] = field(default_factory=list)
    train_cum: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))

    @property
    def n_train_windows(self) -> int:
        return int(self.train_cum[-1]) if self.train_cum.size else 0

    def locate_train(self, window_id: int) -> tuple[EpisodeRec, int]:
        if self.n_train_windows <= 0:
            raise RuntimeError("no train windows")
        wid = int(window_id) % self.n_train_windows
        slot = int(np.searchsorted(self.train_cum, wid, side="right"))
        prev = 0 if slot == 0 else int(self.train_cum[slot - 1])
        rec = self.train[slot]
        return rec, wid - prev

    def summary(self) -> dict[str, Any]:
        def _hours(rows: list[EpisodeRec]) -> float:
            return float(sum(r.length for r in rows)) / float(FPS) / 3600.0

        return {
            "mix": self.mix,
            "train_episodes": len(self.train),
            "holdout_episodes": len(self.holdout),
            "train_windows": self.n_train_windows,
            "train_hours": _hours(self.train),
            "holdout_hours": _hours(self.holdout),
            "skipped": list(self.skipped),
            "qpos_dim": QPOS_DIM,
            "sonic_dim": SONIC_DIM,
            "horizon": HORIZON,
        }

    def norm_dict(self) -> dict[str, Any]:
        return {
            "qpos_mean": self.qpos_mean.tolist(),
            "qpos_std": self.qpos_std.tolist(),
            "sonic_mean": self.sonic_mean.tolist(),
            "sonic_std": self.sonic_std.tolist(),
            **self.summary(),
        }

    def to_payload(self) -> dict[str, Any]:
        def _rec(rec: EpisodeRec) -> dict[str, Any]:
            return {
                "dataset_id": rec.dataset_id,
                "root": str(rec.root),
                "episode_index": int(rec.episode_index),
                "length": int(rec.length),
                "n_windows": int(rec.n_windows),
                "task": rec.task,
                "video_key": rec.video_key,
                "data_tmpl": rec.data_tmpl,
                "video_tmpl": rec.video_tmpl,
                "chunks_size": int(rec.chunks_size),
                "holdout": bool(rec.holdout),
            }

        return {
            "mix": self.mix,
            "root": str(self.root),
            "train": [_rec(rec) for rec in self.train],
            "holdout": [_rec(rec) for rec in self.holdout],
            "skipped": list(self.skipped),
            "qpos_mean": self.qpos_mean.tolist(),
            "qpos_std": self.qpos_std.tolist(),
            "sonic_mean": self.sonic_mean.tolist(),
            "sonic_std": self.sonic_std.tolist(),
        }


def index_from_payload(payload: dict[str, Any]) -> AblationIndex:
    def _rec(row: dict[str, Any]) -> EpisodeRec:
        return EpisodeRec(
            dataset_id=str(row["dataset_id"]),
            root=Path(row["root"]),
            episode_index=int(row["episode_index"]),
            length=int(row["length"]),
            n_windows=int(row["n_windows"]),
            task=str(row["task"]),
            video_key=str(row["video_key"]),
            data_tmpl=str(row["data_tmpl"]),
            video_tmpl=str(row["video_tmpl"]),
            chunks_size=int(row["chunks_size"]),
            holdout=bool(row["holdout"]),
        )

    index = AblationIndex(mix=str(payload["mix"]), root=Path(payload["root"]))
    index.train = [_rec(row) for row in payload["train"]]
    index.holdout = [_rec(row) for row in payload["holdout"]]
    index.skipped = list(payload.get("skipped") or [])
    index.qpos_mean = np.asarray(payload["qpos_mean"], dtype=np.float32)
    index.qpos_std = np.asarray(payload["qpos_std"], dtype=np.float32)
    index.sonic_mean = np.asarray(payload["sonic_mean"], dtype=np.float32)
    index.sonic_std = np.asarray(payload["sonic_std"], dtype=np.float32)
    if index.train:
        lengths = np.asarray([rec.n_windows for rec in index.train], dtype=np.int64)
        index.train_cum = np.cumsum(lengths, dtype=np.int64)
    return index


def _episode_task(row: dict) -> str:
    tasks = row.get("tasks")
    if isinstance(tasks, list) and tasks:
        return str(tasks[0]).strip()
    if isinstance(tasks, str) and tasks.strip():
        return tasks.strip()
    task = row.get("task")
    if isinstance(task, str) and task.strip():
        return task.strip()
    # An empty label falls back to the task index or cache.
    return ""


def _load_info(root: Path) -> dict:
    path = root / "meta" / "info.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _iter_jsonl(path: Path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def _accumulate_stats(root: Path, train_ids: set[int]) -> tuple[list, list]:
    qpos_rows: list = []
    sonic_rows: list = []
    stats_path = root / "meta" / "episodes_stats.jsonl"
    if not stats_path.is_file() or not train_ids:
        return qpos_rows, sonic_rows
    for row in _iter_jsonl(stats_path):
        ep = int(row.get("episode_index", -1))
        if ep not in train_ids:
            continue
        stats = row.get("stats") or {}
        q = stats.get(QPOS_KEY)
        z = stats.get(SONIC_KEY)
        if q is not None:
            qpos_rows.append((q["mean"], q["std"], q["count"]))
        if z is not None:
            sonic_rows.append((z["mean"], z["std"], z["count"]))
    return qpos_rows, sonic_rows


def load_index(
    root: Path | str,
    mix: str,
    *,
    horizon: int = HORIZON,
) -> AblationIndex:
    """Scan one mixture. Datasets without 29-d qpos or ``observation.images.head`` are skipped."""
    mix_name = str(mix).strip()
    if mix_name not in MIXES:
        raise ValueError(f"mix must be one of {MIXES}, got {mix_name!r}")
    base = Path(root) / mix_name
    catalog_path = base / "dataset_catalog.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    index = AblationIndex(mix=mix_name, root=base)
    qpos_rows: list = []
    sonic_rows: list = []
    for entry in catalog.get("datasets") or []:
        ds_root = Path(str(entry.get("root") or base / str(entry.get("path") or "")))
        # A transferred catalog retains absolute paths from the source host.
        # Prefer the explicitly selected data root when its relative dataset exists.
        relative = Path(str(entry.get("path") or ""))
        local_root = base / relative
        if entry.get("path") and not relative.is_absolute() and (local_root / "meta" / "info.json").is_file():
            ds_root = local_root
        dataset_id = str(entry.get("path") or ds_root.name)
        info_path = ds_root / "meta" / "info.json"
        if not info_path.is_file():
            index.skipped.append({"dataset_id": dataset_id, "reason": "missing_info"})
            continue
        info = json.loads(info_path.read_text(encoding="utf-8"))
        features = info.get("features") or {}
        if _feature_shape(features, QPOS_KEY) != (QPOS_DIM,):
            index.skipped.append({"dataset_id": dataset_id, "reason": "no_qpos29"})
            continue
        if _feature_shape(features, SONIC_KEY) != (SONIC_DIM,):
            index.skipped.append({"dataset_id": dataset_id, "reason": "no_sonic64"})
            continue
        camera = choose_camera(features)
        if camera is None:
            index.skipped.append({"dataset_id": dataset_id, "reason": "no_head_camera"})
            continue
        data_tmpl = str(info.get("data_path") or "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")
        video_tmpl = str(
            info.get("video_path")
            or "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        )
        chunks = max(1, int(info.get("chunks_size") or 1000))
        train_ids: set[int] = set()
        episodes_path = ds_root / "meta" / "episodes.jsonl"
        for row in _iter_jsonl(episodes_path):
            ep = int(row["episode_index"])
            length = int(row["length"])
            # Current frame plus the next ``horizon`` steps must fit.
            n_win = length - int(horizon)
            if n_win <= 0:
                continue
            held = is_holdout(dataset_id, ep)
            rec = EpisodeRec(
                dataset_id=dataset_id,
                root=ds_root,
                episode_index=ep,
                length=length,
                n_windows=n_win,
                task=_episode_task(row),
                video_key=camera,
                data_tmpl=data_tmpl,
                video_tmpl=video_tmpl,
                chunks_size=chunks,
                holdout=held,
            )
            if held:
                index.holdout.append(rec)
            else:
                index.train.append(rec)
                train_ids.add(ep)
        q_part, z_part = _accumulate_stats(ds_root, train_ids)
        qpos_rows.extend(q_part)
        sonic_rows.extend(z_part)
    if not index.train:
        raise RuntimeError(f"no train episodes with qpos29 under {base}")
    lengths = np.asarray([rec.n_windows for rec in index.train], dtype=np.int64)
    index.train_cum = np.cumsum(lengths, dtype=np.int64)
    if qpos_rows:
        index.qpos_mean, index.qpos_std = pool_feature_stats(qpos_rows, QPOS_DIM)
    if sonic_rows:
        index.sonic_mean, index.sonic_std = pool_feature_stats(sonic_rows, SONIC_DIM)
    return index


U8_HW = (180, 320)
U8_FRAME_BYTES = 180 * 320 * 3
U8_ROOT_DEFAULT = Path("./data")


def u8_episode_path(cache_root: Path, dataset_id: str, episode: int) -> Path:
    return Path(cache_root) / dataset_id / f"episode_{int(episode):06d}.u8"


class U8FrameStore:
    """Memmap the raw 180x320 ``.u8`` episode files. One open file per episode."""

    def __init__(self, max_open: int = 4):
        self.max_open = max(1, int(max_open))
        self._maps: OrderedDict[str, np.memmap] = OrderedDict()

    def frame(self, path: Path, frame_index: int, size_hw: tuple[int, int]) -> np.ndarray | None:
        mm = self._open(path)
        if mm is None:
            return None
        n = int(mm.shape[0])
        if n <= 0:
            return None
        index = min(max(int(frame_index), 0), n - 1)
        image = np.array(mm[index], dtype=np.uint8, copy=True)
        if int(image.shape[0]) != int(size_hw[0]) or int(image.shape[1]) != int(size_hw[1]):
            image = _resize_rgb(image, size_hw)
        return image

    def _open(self, path: Path) -> np.memmap | None:
        key = str(path)
        cached = self._maps.get(key)
        if cached is not None:
            self._maps.move_to_end(key)
            return cached
        if not path.is_file():
            return None
        size = path.stat().st_size
        if size < U8_FRAME_BYTES or size % U8_FRAME_BYTES != 0:
            return None
        mm = np.memmap(path, dtype=np.uint8, mode="r", shape=(size // U8_FRAME_BYTES, 180, 320, 3))
        self._maps[key] = mm
        while len(self._maps) > self.max_open:
            _, old = self._maps.popitem(last=False)
            del old
        return mm


class AblationWindows:
    """Map-style windows.

    Train indexes follow starVLA ``sample_step``: hash ``(epoch, index, seed)``,
    draw one episode uniformly, then one window start inside it.
    """

    def __init__(
        self,
        index: AblationIndex,
        *,
        epoch_size: int,
        seed: int,
        split: str = "train",
        image_hw: tuple[int, int] = IMAGE_HW,
        frame_reader: Callable[[Path, int, tuple[int, int]], np.ndarray] | None = None,
        holdout_windows: list[tuple[int, int]] | None = None,
        u8_root: Path | None = None,
        processor_cache_root: Path | None = None,
        input_cache_root: Path | None = None,
    ):
        if split not in ("train", "holdout"):
            raise ValueError(f"split must be train or holdout, got {split!r}")
        self.index = index
        self.epoch_size = max(1, int(epoch_size))
        self.seed = int(seed)
        import torch

        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.split = split
        self.image_hw = (int(image_hw[0]), int(image_hw[1]))
        self.frame_reader = frame_reader
        self.holdout_windows = list(holdout_windows or [])
        self.u8_root = None if u8_root is None else Path(u8_root)
        self.processor_cache_root = (
            None if processor_cache_root is None else Path(processor_cache_root)
        )
        self._window_lengths = np.asarray(
            [rec.n_windows for rec in index.train],
            dtype=np.int64,
        )
        self._cache_key: tuple | None = None
        self._cache: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
        self._frames: EpisodeFrameCache | None = None
        self._u8: U8FrameStore | None = None
        self._qwen = None
        self._inputs = None
        self._worker_pid = None
        self._cache_miss_skips = 0
        self.input_cache_root = None if input_cache_root is None else Path(input_cache_root)
        if self.input_cache_root is not None and self.processor_cache_root is not None:
            raise ValueError("Choose complete input cache or legacy processor cache")

    def set_epoch(self, epoch: int) -> None:
        """starVLA mixes the epoch into the ``sample_step`` seed."""
        self._epoch.fill_(int(epoch))

    @property
    def epoch(self) -> int:
        return int(self._epoch.item())

    def __len__(self) -> int:
        if self.split == "holdout":
            return len(self.holdout_windows)
        return self.epoch_size

    def __getstate__(self) -> dict:
        state = dict(self.__dict__)
        state["_cache_key"] = None
        state["_cache"] = None
        state["_frames"] = None
        state["_u8"] = None
        state["_qwen"] = None
        state["_inputs"] = None
        state["_worker_pid"] = None
        return state

    def _arrays(self, rec: EpisodeRec) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        key = (str(rec.root), int(rec.episode_index), rec.dataset_id)
        if self._cache_key == key and self._cache is not None:
            return self._cache
        loaded = _read_table(rec.data_path())
        self._cache_key = key
        self._cache = loaded
        return loaded

    def _window_at(self, rec: EpisodeRec, t0: int) -> dict[str, Any]:
        qpos, sonic, valid = self._arrays(rec)
        got = slice_window(qpos, sonic, valid, int(t0))
        if got is None:
            raise RuntimeError(
                f"no valid window in {rec.dataset_id} episode {rec.episode_index} at {t0}"
            )
        q, z = got
        if self.input_cache_root is not None:
            if self._inputs is None:
                from e0core.data.cached_qwen_inputs import CachedQwenInputs

                self._inputs = CachedQwenInputs(self.input_cache_root)
            inputs, task = self._inputs.frame(
                f"{self.index.mix}/{rec.dataset_id}", rec.episode_index,
                int(t0), self._cache_key_for(rec),
            )
            return {
                "qpos": q, "sonic": z, "vlm_inputs": inputs, "task": task,
                "padding_side": self._inputs.padding_side, "pad_id": self._inputs.pad_id,
                "dataset_id": rec.dataset_id, "episode_index": int(rec.episode_index),
                "t0": int(t0),
            }
        if self.processor_cache_root is not None:
            visual = self._processor().frame(self._cache_key_for(rec), int(t0))
            return {
                "qpos": q,
                "sonic": z,
                "pixel_values": visual["pixel_values"],
                "image_grid_thw": visual["image_grid_thw"],
                "task": rec.task,
                "dataset_id": rec.dataset_id,
                "episode_index": int(rec.episode_index),
                "t0": int(t0),
            }
        image = self._image(rec, int(t0))
        if image.shape != (self.image_hw[0], self.image_hw[1], 3):
            raise RuntimeError(f"image {image.shape} != {self.image_hw}")
        return {
            "qpos": q,
            "sonic": z,
            "image": image,
            "task": rec.task,
            "dataset_id": rec.dataset_id,
            "episode_index": int(rec.episode_index),
            "t0": int(t0),
        }

    def _image(self, rec: EpisodeRec, frame_index: int) -> np.ndarray:
        if self.frame_reader is not None:
            return self.frame_reader(rec.video_path(), int(frame_index), self.image_hw)
        if self.u8_root is not None:
            if self._u8 is None:
                self._u8 = U8FrameStore()
            cached = self._u8.frame(
                u8_episode_path(self.u8_root, rec.dataset_id, rec.episode_index),
                int(frame_index),
                self.image_hw,
            )
            if cached is not None:
                return cached
        if self._frames is None:
            self._frames = EpisodeFrameCache()
        return self._frames.frame(rec.video_path(), int(frame_index), self.image_hw)

    def _cache_key_for(self, rec: EpisodeRec) -> str:
        from e0core.data.qwen_processor_cache import cache_relpath

        return cache_relpath(self.index.mix, rec.dataset_id, rec.root, rec.video_path())

    def _processor(self):
        if self._qwen is None:
            from e0core.data.qwen_processor_cache import QwenProcessorFrameCache

            if self.processor_cache_root is None:
                raise RuntimeError("processor cache root is not set")
            self._qwen = QwenProcessorFrameCache(self.processor_cache_root)
        return self._qwen

    def __getitem__(self, index: int) -> dict[str, Any]:
        # A dataset inspected in the parent may later be forked by DataLoader.
        # Never reuse its SQLite connections or seekable file handles in a child.
        pid = os.getpid()
        if self._worker_pid != pid:
            for reader in (self._inputs, self._qwen):
                if reader is not None:
                    reader.close()
            self._inputs = self._qwen = None
            self._cache_key = self._cache = None
            self._frames = self._u8 = None
            self._worker_pid = pid
            self._cache_miss_skips = 0
        # Missing/corrupt VLM cache must not kill a rank (that desyncs ZeRO AllReduce).
        # Resample another window; keep returning one full sample so batch shapes stay fixed.
        max_tries = max(1, int(os.environ.get("HERON_E0_CACHE_MISS_RETRIES", "64")))
        last_err: BaseException | None = None
        if self.split == "holdout":
            n = len(self.holdout_windows)
            if n <= 0:
                raise RuntimeError("holdout split has no windows")
            for attempt in range(min(max_tries, n)):
                ep_i, t0 = self.holdout_windows[(int(index) + attempt) % n]
                rec = self.index.holdout[ep_i]
                if not rec.video_key:
                    last_err = RuntimeError(
                        f"text-only episode in holdout index: {rec.dataset_id}/{rec.episode_index}"
                    )
                    self._note_cache_miss(last_err, attempt)
                    continue
                try:
                    return self._window_at(rec, t0)
                except (FileNotFoundError, OSError, KeyError) as err:
                    last_err = err
                    self._note_cache_miss(err, attempt)
            raise RuntimeError(
                f"holdout cache miss after {min(max_tries, n)} tries: {last_err}"
            ) from last_err
        for attempt in range(max_tries):
            # attempt 0 keeps the original deterministic draw; later attempts rehash.
            probe = int(index) if attempt == 0 else int(index) + attempt * 1_000_003
            episode, t0 = sample_train_step(
                self._window_lengths,
                seed=self.seed,
                epoch=self.epoch,
                index=probe,
            )
            rec = self.index.train[episode]
            # Text-only rows must not enter ZeRO-2 vision training microbatches.
            if not rec.video_key:
                last_err = RuntimeError(
                    f"text-only episode in train index: {rec.dataset_id}/{rec.episode_index}"
                )
                self._note_cache_miss(last_err, attempt)
                continue
            try:
                return self._window_at(rec, t0)
            except (FileNotFoundError, OSError, KeyError) as err:
                last_err = err
                self._note_cache_miss(err, attempt)
        raise RuntimeError(
            f"train cache miss after {max_tries} tries (index={index}): {last_err}"
        ) from last_err

    def _note_cache_miss(self, err: BaseException, attempt: int) -> None:
        skips = int(getattr(self, "_cache_miss_skips", 0)) + 1
        self._cache_miss_skips = skips
        # Rate-limited so a bad shard does not flood logs.
        if skips <= 8 or skips % 64 == 0 or attempt == 0:
            print(
                f"[AblationWindows] skip missing/corrupt cache (n={skips}, try={attempt}): {err}",
                flush=True,
            )


def sample_holdout_windows(index: AblationIndex, n: int, seed: int = 7) -> list[tuple[int, int]]:
    """``(holdout list index, t0)`` pairs. Empty when the mix has no holdout."""
    if not index.holdout or int(n) <= 0:
        return []
    rng = np.random.default_rng(int(seed))
    picks: list[tuple[int, int]] = []
    for _ in range(int(n)):
        ep_i = int(rng.integers(0, len(index.holdout)))
        rec = index.holdout[ep_i]
        t0 = int(rng.integers(0, rec.n_windows))
        picks.append((ep_i, t0))
    return picks


def keep_cached_episodes(index: AblationIndex, cache_root: Path) -> AblationIndex:
    """Drop episodes whose head video has no processor-cache file."""
    from e0core.data.qwen_processor_cache import QwenProcessorFrameCache, cache_relpath

    cache = QwenProcessorFrameCache(cache_root)

    def _keep(rows: list[EpisodeRec]) -> list[EpisodeRec]:
        kept: list[EpisodeRec] = []
        for rec in rows:
            rel = cache_relpath(index.mix, rec.dataset_id, rec.root, rec.video_path())
            if cache.available(rel):
                kept.append(rec)
        return kept

    try:
        index.train = _keep(index.train)
        index.holdout = _keep(index.holdout)
    finally:
        cache.close()
    if not index.train:
        raise RuntimeError(f"no cached train episodes under {cache_root}")
    lengths = np.asarray([rec.n_windows for rec in index.train], dtype=np.int64)
    index.train_cum = np.cumsum(lengths, dtype=np.int64)
    return index


def collate_ablation(samples: list[dict[str, Any]]) -> dict[str, Any]:
    import torch

    qpos = torch.from_numpy(np.stack([s["qpos"] for s in samples])).unsqueeze(1)
    sonic = torch.from_numpy(np.stack([s["sonic"] for s in samples]))
    prompts = [str(s["task"]) for s in samples]
    if "vlm_inputs" in samples[0]:
        from e0core.data.cached_qwen_inputs import collate_cached_inputs

        side, pad_id = samples[0]["padding_side"], samples[0]["pad_id"]
        if any((s["padding_side"], s["pad_id"]) != (side, pad_id) for s in samples):
            raise ValueError("Mixed tokenizer padding configuration")
        return {
            "qpos": qpos, "sonic": sonic, "prompts": prompts,
            "vlm_inputs": collate_cached_inputs([s["vlm_inputs"] for s in samples], side, pad_id),
        }
    if "pixel_values" in samples[0]:
        pixels = torch.from_numpy(np.stack([s["pixel_values"] for s in samples]))
        grid = torch.from_numpy(np.stack([s["image_grid_thw"] for s in samples]))
        return {
            "qpos": qpos,
            "sonic": sonic,
            "pixel_values": pixels,
            "image_grid_thw": grid,
            "prompts": prompts,
        }
    images = np.stack([s["image"] for s in samples])
    ego = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().float().div_(255.0)
    return {
        "qpos": qpos,
        "sonic": sonic,
        "ego": ego,
        "prompts": prompts,
    }
