"""Complete offline Qwen inputs, aligned by dataset/episode/frame/view.

Only action/proprio columns come from Parquet. No video or processor fallback.
SQLite connections and bounded LRUs belong to the consuming worker process.
"""
from __future__ import annotations

from collections import OrderedDict
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import zlib

import numpy as np
import torch

from e0core.data.cached_qwen_frames import QwenProcessorCache

INPUT_CACHE_ROOT = Path('./data')


def _connect(root):
    db = sqlite3.connect(f'file:{Path(root) / "language.sqlite"}?mode=ro', uri=True)
    db.row_factory = sqlite3.Row
    return db


def validate_input_cache(index, root):
    """Require complete, unambiguous head coverage without changing sampling."""
    from e0core.data.qwen_processor_cache import cache_relpath

    db = _connect(root)
    intervals = {}
    try:
        for row in db.execute('SELECT dataset,episode,start,end,paths FROM samples'):
            paths = json.loads(row['paths'])
            if len(paths) == 1:
                intervals.setdefault((row['dataset'], row['episode'], paths[0]), []).append(
                    (int(row['start']), int(row['end'])))
    finally:
        db.close()
    for rec in index.train + index.holdout:
        path = cache_relpath(index.mix, rec.dataset_id, rec.root, rec.video_path())
        key = (f'{index.mix}/{rec.dataset_id}', rec.episode_index, path)
        end = 0
        for start, stop in sorted(intervals.get(key, [])):
            if start != end or stop <= start:
                raise ValueError(f'Gap/overlap in input cache: {key}, {start}:{stop}, expected {end}')
            end = stop
        if end < rec.n_windows:
            raise ValueError(f'Incomplete input cache: {key}, {end} < {rec.n_windows}')
    return index


class CachedQwenInputs:
    def __init__(self, root, language_limit=4096):
        self.root = Path(root)
        config = json.loads((self.root / 'MANIFEST.json').read_text())['configuration']
        self.padding_side = config.get('tokenizer_padding_side', 'left')
        self.pad_id = config.get('tokenizer_pad_token_id', 0)
        self.visual = QwenProcessorCache(root)
        self.db = _connect(root)
        self.language_limit = language_limit
        self.languages = OrderedDict()

    def _language(self, language_id):
        item = self.languages.get(language_id)
        if item is None:
            row = self.db.execute('SELECT tensors,sha256,key_json FROM language WHERE id=?',
                                  (language_id,)).fetchone()
            if row is None:
                raise KeyError(language_id)
            if hashlib.sha256(row['tensors']).hexdigest() != row['sha256']:
                raise IOError('Language blob checksum mismatch')
            with np.load(io.BytesIO(zlib.decompress(row['tensors'])), allow_pickle=False) as f:
                tensors = {k: torch.from_numpy(f[k].copy()) for k in f.files}
            item = tensors, json.loads(row['key_json'])['grids']
            self.languages[language_id] = item
            if len(self.languages) > self.language_limit:
                self.languages.popitem(last=False)
        self.languages.move_to_end(language_id)
        return item

    def frame(self, dataset, episode, frame, path):
        rows = self.db.execute(
            'SELECT id,paths,video_ids,language_id,raw_instruction FROM samples '
            'WHERE dataset=? AND episode=? AND start<=? AND end>?',
            (dataset, int(episode), int(frame), int(frame)))
        matches = [r for r in rows if json.loads(r['paths']) == [path]]
        if len(matches) != 1:
            raise ValueError(f'Expected one cached head input, got {len(matches)}: '
                             f'{dataset}/{episode} frame={frame} path={path}')
        row = matches[0]
        ids = json.loads(row['video_ids'])
        if len(ids) != 1:
            raise ValueError('Head-only training requires exactly one cached view')
        text, grids = self._language(row['language_id'])
        visual = self.visual.frame_by_id(ids[0], int(frame))
        if visual['image_grid_thw'].tolist() != grids:
            raise ValueError('Visual/language grids differ')
        # Collation copies the immutable, shared language tensors into the batch.
        inputs = dict(text)
        inputs.update({k: torch.from_numpy(v) for k, v in visual.items()})
        return inputs, row['raw_instruction']

    def close(self):
        self.visual.close()
        self.db.close()


def collate_cached_inputs(items, padding_side, pad_id):
    if not items or padding_side not in ('left', 'right'):
        raise ValueError('Invalid cached batch or padding side')
    keys = set(items[0])
    if any(set(x) != keys for x in items):
        raise ValueError('Mixed processor fields')
    maximum = max(x['input_ids'].shape[1] for x in items)
    batch = {}
    for key in keys:
        if key in ('pixel_values', 'image_grid_thw'):
            values = [x[key] for x in items]
            if all(v.shape == values[0].shape for v in values):
                # PyTorch's collator writes directly into shared storage in
                # workers, avoiding a second ~50 MB IPC copy for batch=32.
                from torch.utils.data import default_collate

                batch[key] = default_collate(values).flatten(0, 1)
            else:
                batch[key] = torch.cat(values, dim=0)
            continue
        first = items[0][key]
        result = torch.full((len(items), maximum), pad_id if key == 'input_ids' else 0,
                            dtype=first.dtype)
        for i, item in enumerate(items):
            value = item[key]
            if value.ndim != 2 or value.shape[0] != 1:
                raise ValueError(f'Unexpected cached text shape: {key} {value.shape}')
            n = value.shape[1]
            start = maximum - n if padding_side == 'left' else 0
            result[i, start:start+n] = value[0]
        batch[key] = result
    return batch
