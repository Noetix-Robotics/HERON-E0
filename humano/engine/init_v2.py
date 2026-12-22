"""Load the frozen VLM and adapt the pretrained action head for HUMANO."""

import hashlib
import json
from pathlib import Path

import torch

SHA = "6b2d2ad3e172dfc9b4a229e17e605ef13a24fbba46ac3fe54fe4167cc2d10fed"
VLM_SHA = "22958c8dbb9cf7d811e569a8fbd50f37956e34dbf040cdf5b951670fb1cf5a3b"
ACTION_SHA = "a646c4e854a57350eee778c69536cfe1b86a72667fc0f3c62578e35f86acd50d"
RANDOM_SHA = "2408b1e259ab9d3a025f6ba7e16daf3240a797eab29b65209fa03252a93f52db"
prefix = "e0core.action_expert."
vk = "e0core.vlm_tower.vlm_model.model.visual.patch_embed.proj.weight"
ak = prefix + "flow_action_encoder.layer1.weight"
goal = prefix + "goal_encoder.weight"


def digest(x):
    return hashlib.sha256(x.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()


def initialize(student, path, mode, main):
    from safetensors.torch import load_file

    if mode not in ("pretrained", "fresh"):
        raise ValueError(f"Unknown action head initialization: {mode}")
    root = Path(path)
    src = {prefix + k: v for k, v in load_file(root / "action.safetensors").items()}
    # The two tower attributes share parameters, including the language head.
    layout = json.loads((root / "vlm/model.safetensors.index.json").read_text())
    vlm = {}
    for shard in sorted(set(layout["weight_map"].values())):
        vlm.update(load_file(root / "vlm" / shard))
    vlm["lm_head.weight"] = vlm["model.language_model.embed_tokens.weight"]
    for tower in ("video_tower", "vlm_tower"):
        src.update({f"e0core.{tower}.vlm_model.{k}": v for k, v in vlm.items()})
    target = student.state_dict()
    if set(target) != set(src) | {goal} or goal in src:
        raise ValueError("Expected the goal projection to be the only new parameter")
    source_sha = digest(src[ak])
    if digest(src[vk]) != VLM_SHA or source_sha != ACTION_SHA:
        raise ValueError("Unexpected base VLM or action projection")
    head = {k for k in target if k.startswith(prefix)}
    before = digest(target[ak])
    if main and before != RANDOM_SHA:
        raise ValueError(
            "Unexpected initial projection. Check the training seed and library versions."
        )
    expanded = {
        ak: ((768, 64), (768, 256)),
        prefix + "proprio_encoder.weight": ((768, 29), (768, 64)),
        prefix + "action_decoder.layer2.weight": ((64, 768), (256, 768)),
        prefix + "action_decoder.layer2.bias": ((64,), (256,)),
        prefix + "position_embedding.weight": ((33, 768), (46, 768)),
    }
    changed = {
        k: (tuple(t.shape), tuple(target[k].shape))
        for k, t in src.items()
        if t.shape != target[k].shape
    }
    if changed != expanded:
        raise ValueError(f"Unexpected projection shapes: {changed}")
    if mode == "pretrained":
        apply = dict(src)
        for k in expanded:
            old = src[k]
            new = target[k].detach().clone()
            new[tuple(slice(0, n) for n in old.shape)].copy_(old)
            apply[k] = new
        # The base checkpoint has no goal projection.
        apply[goal] = target[goal]
        student.load_state_dict(apply, strict=True)
    else:
        apply = {k: v for k, v in src.items() if k not in head}
        missing, extra = student.load_state_dict(apply, strict=False)
        assert set(missing) == head and not extra and digest(target[ak]) == before
    vlm_sha = digest(target[vk])
    first64 = digest(target[ak][:, :64])
    if vlm_sha != VLM_SHA or (mode == "pretrained" and first64 != source_sha):
        raise ValueError("The initialized model does not match the base projections")
    if main:
        for k, t in src.items():
            if k in head and mode == "fresh":
                continue
            if k.startswith("e0core.video_tower."):
                assert (
                    target[k].data_ptr() == target[k.replace("video_tower", "vlm_tower")].data_ptr()
                )
                continue
            region = target[k][tuple(slice(0, n) for n in t.shape)]
            assert torch.equal(region, t.to(region)), k
    return dict(
        source=str(path),
        sha256=SHA,
        head_init=mode,
        loaded_non_head_keys=len(src.keys() - head),
        train_vlm=False,
        loaded_head_keys=len(src.keys() & head) if mode == "pretrained" else 0,
        head_keys=len(head),
        vlm_patch_sha=vlm_sha,
        action_input_before=before,
        action_input_source=source_sha,
        action_input_after=digest(target[ak]),
        first64=first64,
        expanded=expanded if mode == "pretrained" else {},
        new_key=goal if mode == "pretrained" else None,
    )
