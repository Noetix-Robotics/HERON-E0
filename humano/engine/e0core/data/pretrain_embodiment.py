import torch
_COLLATE_DATASET=None

def _vlm_has_pixels(vlm_inputs: dict) -> bool:
    pv = vlm_inputs.get("pixel_values") if isinstance(vlm_inputs, dict) else None
    return pv is not None and int(pv.shape[0]) > 0


def _unwrap_collate_dataset(dataset):
    """Walk Subset / wrapper datasets until EmbodimentWindows (or None)."""
    seen = set()
    cur = dataset
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if hasattr(cur, "draw_vision_sample"):
            return cur
        cur = getattr(cur, "dataset", None)
    return None


def _collate_dataset():
    info = torch.utils.data.get_worker_info()
    if info is not None and info.dataset is not None:
        found = _unwrap_collate_dataset(info.dataset)
        if found is not None:
            return found
    return _unwrap_collate_dataset(_COLLATE_DATASET)


def ensure_microbatch_has_pixels(samples: list[dict]) -> list[dict]:
    """Guarantee ≥1 vision sample per microbatch via matched resample.

    ZeRO-2 requires every rank to touch Qwen visual params. If a microbatch is
    all native text-only, replace one row by resampling a real vision window
    (action + vision + route from the same episode). Never paste foreign pixels
    onto another sample's actions.
    """
    if any(_vlm_has_pixels(sample["vlm_inputs"]) for sample in samples):
        return samples
    dataset = _collate_dataset()
    if dataset is None:
        raise RuntimeError(
            "all-text microbatch and no EmbodimentWindows available to resample vision"
        )
    probe = 0
    for sample in samples:
        probe ^= int(sample.get("t0", 0)) * 1_000_003
        probe ^= int(sample.get("episode_index", 0))
    replacement = dataset.draw_vision_sample(probe ^ (len(samples) * 9176))
    if not _vlm_has_pixels(replacement["vlm_inputs"]):
        raise RuntimeError("vision resample returned a text-only sample")
    out = list(samples)
    out[0] = replacement
    return out


