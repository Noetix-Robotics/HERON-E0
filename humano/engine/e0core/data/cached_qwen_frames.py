"""Read lossless, frame-addressable Qwen image-processor output caches.

No video decoding, image resizing, normalization or image patchification occurs
in this reader. Float32 processor outputs are recovered exactly from lossless
symbol coding (or the earlier Zstandard format).
"""
from collections import OrderedDict
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np
import zstandard as zstd


def video_folder(root, video_id):
    return Path(root) / 'videos' / f'{video_id % 256:02x}' / str(video_id)


_REQUIRED_ARTIFACTS = ('meta.json', 'index.npy', 'data.qpc')


def artifacts_ready(folder) -> bool:
    """True only when the on-disk processor cache is fully present."""
    root = Path(folder)
    return all((root / name).is_file() and (root / name).stat().st_size > 0 for name in _REQUIRED_ARTIFACTS)


class QwenProcessorCache:
    def __init__(self, root, max_open=8):
        self.root = Path(root)
        self.manifest = json.loads((self.root / 'MANIFEST.json').read_text())
        self.db = sqlite3.connect(f'file:{self.root / "jobs.sqlite"}?mode=ro', uri=True, timeout=60)
        self.db.row_factory = sqlite3.Row
        self.max_open = max(1, int(max_open))
        self.handles = OrderedDict()
        self.decompressor = zstd.ZstdDecompressor()
        self.palette = np.asarray(self.manifest["float32_palette"], dtype=np.float32)

    def available_by_id(self, video_id) -> bool:
        return artifacts_ready(video_folder(self.root, int(video_id)))

    def frame_by_id(self, video_id, frame_index):
        video_id = int(video_id)
        entry = self.handles.get(video_id)
        if entry is None:
            folder = video_folder(self.root, video_id)
            missing = [name for name in _REQUIRED_ARTIFACTS if not (folder / name).is_file()]
            if missing:
                raise FileNotFoundError(f"incomplete VLM cache {folder}: missing {missing}")
            meta = json.loads((folder / 'meta.json').read_text())
            if meta['processor_fingerprint'] != self.manifest['processor_fingerprint']:
                raise ValueError('Processor fingerprint mismatch')
            source_parts = Path(meta['source']).parts
            if 'HIW-500' in source_parts and source_parts[-2] == 'observation.images.head':
                override = self.manifest.get('camera_overrides', {}).get('HIW-500/observation.images.head')
                if override and meta.get('view_selection', {}).get('policy_version') != override['version']:
                    raise ValueError('HIW cache was not validated as the selected left eye')
            index = np.load(folder / 'index.npy', mmap_mode='r', allow_pickle=False)
            handle = (folder / 'data.qpc').open('rb')
            checksums = np.load(folder / 'checksums.npy', mmap_mode='r', allow_pickle=False) if (folder / 'checksums.npy').exists() else None
            entry = (meta, index, handle, checksums)
            self.handles[video_id] = entry
            while len(self.handles) > self.max_open:
                _, (_, _, old, _) = self.handles.popitem(last=False)
                old.close()
        self.handles.move_to_end(video_id)
        meta, index, handle, checksums = entry
        frame_index = int(frame_index)
        if not 0 <= frame_index < meta['frames']:
            raise IndexError((frame_index, meta['frames']))
        start, end = int(index[frame_index]), int(index[frame_index + 1])
        handle.seek(start)
        packed = handle.read(end - start)
        if len(packed) != end - start:
            raise IOError('Truncated processor cache')
        if checksums is not None and zlib.crc32(packed) != int(checksums[frame_index]):
            raise IOError('Processor cache checksum mismatch')
        if meta.get('codec') == 'palette-u8-temporal-dedup-zstd':
            packed = self.decompressor.decompress(packed, max_output_size=256 * 3 * 16 * 16)
            if len(packed) != 256 * 3 * 16 * 16:
                raise IOError('Decompressed palette frame size mismatch')
        if meta.get('codec') in ('palette-u8-temporal-dedup', 'palette-u8-temporal-dedup-zstd'):
            # This is lossless symbol coding of already processed patch values,
            # not quantization or an RGB frame cache. Every symbol names one
            # exact float32 processor output in the validated 256-value table.
            codes = np.frombuffer(packed, np.uint8).reshape(meta['stored_shape'])
            palette = self.palette
            half = palette[codes]
            pixels = np.repeat(half[:, :, None, :, :], meta['temporal_repeat'], axis=2).reshape(meta['pixel_values_shape'])
        else:
            raw = self.decompressor.decompress(packed, max_output_size=meta['frame_bytes'])
            if len(raw) != meta['frame_bytes']:
                raise IOError('Processor output size mismatch')
            pixels = np.frombuffer(raw, dtype=np.dtype(meta['dtype'])).reshape(meta['pixel_values_shape'])
        return {'pixel_values': pixels, 'image_grid_thw': np.asarray([meta['image_grid_thw']], dtype=np.int64)}

    def frame(self, relative_video_path, frame_index):
        row = self.db.execute('SELECT video_id,frames FROM refs WHERE path=?', (str(relative_video_path),)).fetchone()
        if row is None:
            raise KeyError(str(relative_video_path))
        if not 0 <= int(frame_index) < row['frames']:
            raise IndexError((frame_index, row['frames']))
        return self.frame_by_id(row['video_id'], frame_index)

    def close(self):
        for _, _, handle, _ in self.handles.values():
            handle.close()
        self.handles.clear()
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
