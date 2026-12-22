"""Read lossless Qwen image-processor caches. No video decode or resize."""

from __future__ import annotations

import json
import sqlite3
import zlib
from collections import OrderedDict
from pathlib import Path

import numpy as np

HEAD_PROCESSOR_CACHE = Path(
    "./data"
)


def video_folder(root: Path, video_id: int) -> Path:
    return Path(root) / "videos" / f"{int(video_id) % 256:02x}" / str(int(video_id))


def cache_relpath(mix: str, dataset_id: str, dataset_root: Path, video_path: Path) -> str:
    """Path key stored in the cache ``refs`` table."""
    rel = Path(video_path).relative_to(dataset_root).as_posix()
    return f"{mix}/{dataset_id}/{rel}"


class QwenProcessorFrameCache:
    """Read cached processor frames. At most a few ``data.qpc`` handles stay open.

    Episode bytes are not kept in memory. A new episode closes the oldest handle.
    """

    def __init__(self, root: str | Path, max_open: int = 4):
        self.root = Path(root)
        manifest = json.loads((self.root / "MANIFEST.json").read_text(encoding="utf-8"))
        self.fingerprint = str(manifest["processor_fingerprint"])
        self.palette = np.asarray(manifest["float32_palette"], dtype=np.float32)
        self.hiw_override = (manifest.get("camera_overrides") or {}).get(
            "HIW-500/observation.images.head"
        )
        self.max_open = max(1, int(max_open))
        self.handles: OrderedDict[int, tuple] = OrderedDict()
        self.db = sqlite3.connect(
            f"file:{self.root / 'jobs.sqlite'}?mode=ro", uri=True, timeout=60
        )
        self.db.row_factory = sqlite3.Row

    def close(self) -> None:
        for _meta, _index, handle, _checks in self.handles.values():
            handle.close()
        self.handles.clear()
        self.db.close()

    def video_id(self, relpath: str) -> int | None:
        row = self.db.execute(
            "SELECT video_id FROM refs WHERE path=?", (str(relpath),)
        ).fetchone()
        if row is None:
            return None
        return int(row["video_id"])

    def available(self, relpath: str) -> bool:
        video_id = self.video_id(relpath)
        if video_id is None:
            return False
        folder = video_folder(self.root, video_id)
        return all(
            (folder / name).is_file() and (folder / name).stat().st_size > 0
            for name in ("meta.json", "index.npy", "data.qpc")
        )

    def frame(self, relpath: str, frame_index: int) -> dict[str, np.ndarray]:
        video_id = self.video_id(relpath)
        if video_id is None:
            raise KeyError(relpath)
        return self._frame_by_id(video_id, int(frame_index))

    def _evict_oldest(self) -> None:
        _video_id, (_meta, _index, old, _checks) = self.handles.popitem(last=False)
        old.close()

    def _frame_by_id(self, video_id: int, frame_index: int) -> dict[str, np.ndarray]:
        entry = self.handles.get(int(video_id))
        if entry is None:
            folder = video_folder(self.root, video_id)
            meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
            if meta["processor_fingerprint"] != self.fingerprint:
                raise ValueError("processor cache fingerprint mismatch")
            source_parts = Path(str(meta["source"])).parts
            if "HIW-500" in source_parts and source_parts[-2] == "observation.images.head":
                override = self.hiw_override or {}
                version = str(override.get("version") or "")
                got = str((meta.get("view_selection") or {}).get("policy_version") or "")
                if version and got != version:
                    raise ValueError("HIW head cache is not the validated left eye")
            index = np.load(folder / "index.npy", mmap_mode="r", allow_pickle=False)
            handle = (folder / "data.qpc").open("rb")
            checks = None
            checksum_path = folder / "checksums.npy"
            if checksum_path.is_file():
                checks = np.load(checksum_path, mmap_mode="r", allow_pickle=False)
            entry = (meta, index, handle, checks)
            self.handles[int(video_id)] = entry
            while len(self.handles) > self.max_open:
                self._evict_oldest()
            entry = self.handles[int(video_id)]
        self.handles.move_to_end(int(video_id))
        meta, index, handle, checks = entry
        if not 0 <= int(frame_index) < int(meta["frames"]):
            raise IndexError((frame_index, meta["frames"]))
        start, end = int(index[frame_index]), int(index[frame_index + 1])
        handle.seek(start)
        packed = handle.read(end - start)
        if len(packed) != end - start:
            raise OSError("truncated processor cache")
        if checks is not None and zlib.crc32(packed) != int(checks[frame_index]):
            raise OSError("processor cache checksum mismatch")
        if meta.get("codec") == "palette-u8-temporal-dedup":
            codes = np.frombuffer(packed, np.uint8).reshape(meta["stored_shape"])
            half = self.palette[codes]
            pixels = np.repeat(half[:, :, None, :, :], int(meta["temporal_repeat"]), axis=2)
            pixels = pixels.reshape(meta["pixel_values_shape"])
        else:
            import zstandard as zstd

            raw = zstd.ZstdDecompressor().decompress(
                packed, max_output_size=int(meta["frame_bytes"])
            )
            if len(raw) != int(meta["frame_bytes"]):
                raise OSError("processor output size mismatch")
            pixels = np.frombuffer(raw, dtype=np.dtype(meta["dtype"])).reshape(
                meta["pixel_values_shape"]
            )
        grid = np.asarray(meta["image_grid_thw"], dtype=np.int64).reshape(-1)
        return {"pixel_values": np.asarray(pixels, dtype=np.float32), "image_grid_thw": grid}
