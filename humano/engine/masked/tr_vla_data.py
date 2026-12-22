"""HUMANO 50 Hz windows with source-aligned ego frames and a 40-step action horizon."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import vision
from all_frames import action_window
from e0core.data.pretrain_ablation import AblationIndex, EpisodeRec, sample_train_step
from fov_rgb import DESC, GRID, IMAGE_HW, PIXELS
from raw_humano import MIX, ROOT_DEFAULT, build_index, read_arrays, state
from strict_view import MANIFEST_SHA, coordinates
from torch.utils.data import Dataset

VLM_MODEL = Path(os.environ["HUMANO_SOURCE"]) / "vlm"
FUTURE_GOAL_SLOTS = 5
FUTURE_GOAL_DIM = 54
PROPRIO_LIVE_DIM = 46
ACTION_SUP_DIM = 78
HORIZON = 40


class BasicIndex(AblationIndex):
    def summary(self):
        return {
            **super().summary(),
            "training_view": "strict_v2r2",
            "interval_sha256": MANIFEST_SHA,
            "horizon": 40,
            "qpos_dim": 46,
            "sonic_dim": 78,
            "proprio_layout": "measured_body29_left7_right7_projected_gravity3",
            "action_layout": "motion_token64_left7_right7_absolute",
            "action_start": 0,
            "supervised_action_dim": 78,
            "image": DESC,
            "tail_policy": "repeat final SONIC and both hands, full supervision",
            "fps": 50,
        }


def load_index(data_root, mix, *, horizon=40):
    assert Path(data_root) == ROOT_DEFAULT and mix == MIX and horizon == 40
    return build_index(BasicIndex(mix=MIX, root=ROOT_DEFAULT))


class TrOnlineInputs:
    """Encode the full camera view on the fixed Qwen grid."""

    def __init__(self, model: Path | str):
        from transformers import AutoProcessor

        self.model = Path(model)
        self.processor = AutoProcessor.from_pretrained(self.model, local_files_only=True)
        self.padding_side = self.processor.tokenizer.padding_side
        self.pad_id = self.processor.tokenizer.pad_token_id or 0

    @lru_cache(512)
    def _text_inputs(self, task: str) -> dict:
        content = [
            {"type": "text", "text": "Ego view:"},
            {"type": "image"},
            {"type": "text", "text": task},
        ]
        prompt = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            add_vision_id=True,
        )

        # Token layout is fixed, then populated with pixels for this frame.
        dummy = np.zeros((IMAGE_HW[0], IMAGE_HW[1], 3), dtype=np.uint8)
        result = dict(
            self.processor(
                text=[prompt],
                images=[dummy],
                padding=True,
                return_tensors="pt",
                do_resize=False,
            )
        )
        language = {k: v for k, v in result.items() if k not in ("pixel_values", "image_grid_thw")}
        return language

    def frame(self, index: AblationIndex, rec: EpisodeRec, frame: int, task: str, epoch: int, draw):
        path = rec.video_path()
        rgb = vision.sample_frame(path, int(frame), epoch, draw)
        used = str(task).strip() or "完成操作任务。"
        language = self._text_inputs(used)
        visual = dict(self.processor.image_processor(images=[rgb], return_tensors="pt", **PIXELS))
        if visual.get("image_grid_thw") is not None:
            grid = visual["image_grid_thw"].tolist()
            if grid != [GRID]:
                raise RuntimeError(f"unexpected image_grid_thw {grid} for {path}")
        result = {**language, **visual}
        return result, used, True


@lru_cache(1024)
def episode_data(path):
    return read_arrays(path)


class TrVlaWindows(Dataset):
    """API-compatible with AblationWindows for pretrain_ablation_fm.train()."""

    def __init__(
        self,
        index: AblationIndex,
        *,
        epoch_size: int,
        seed: int,
        split: str = "train",
        image_hw: tuple[int, int] = IMAGE_HW,
        holdout_windows: list[tuple[int, int]] | None = None,
        u8_root: Path | None = None,
        processor_cache_root: Path | None = None,
        input_cache_root: Path | None = None,
        vlm_model: Path | str = VLM_MODEL,
    ):
        if split not in ("train", "holdout"):
            raise ValueError(f"split must be train or holdout, got {split!r}")
        self.index = index
        self.epoch_size = max(1, int(epoch_size))
        self.seed = int(seed)
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()
        self.split = split
        self.image_hw = IMAGE_HW
        if (int(image_hw[0]), int(image_hw[1])) != IMAGE_HW:
            print(
                f"[tr_vla_data] overriding image_hw {tuple(image_hw)} -> {IMAGE_HW} (online RGB)",
                flush=True,
            )
        self.holdout_windows = list(holdout_windows or [])
        self.u8_root = None if u8_root is None else Path(u8_root)
        self.processor_cache_root = (
            None if processor_cache_root is None else Path(processor_cache_root)
        )
        self.input_cache_root = None if input_cache_root is None else Path(input_cache_root)
        self.vlm_model = Path(vlm_model)
        self.structured_routes = False
        self._window_lengths = np.asarray(
            [rec.n_windows for rec in index.train],
            dtype=np.int64,
        )
        self._inputs: TrOnlineInputs | None = None
        assert u8_root is processor_cache_root is input_cache_root is None

    def set_epoch(self, epoch: int) -> None:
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
        state["_inputs"] = None
        return state

    def _sample_train(self, idx: int, *, attempt: int = 0) -> tuple[EpisodeRec, int]:
        # HARD RULE: pretrain/starVLA hash sampler only. NEVER locate_train sequential sweep.
        probe = int(idx) if attempt == 0 else int(idx) + attempt * 1_000_003
        episode, t0 = sample_train_step(
            self._window_lengths,
            seed=self.seed,
            epoch=self.epoch,
            index=probe,
        )
        return self.index.train[int(episode)], int(t0)

    def __getitem__(self, idx: int) -> dict:
        if self.split == "holdout":
            ep_i, t0 = self.holdout_windows[int(idx) % max(1, len(self.holdout_windows))]
            rec = (
                self.index.holdout[int(ep_i)] if self.index.holdout else self.index.train[int(ep_i)]
            )
            t0 = int(t0)
        else:
            # HARD RULE: hash-random episode/frame (pretrain sample_train_step).
            rec, t0 = self._sample_train(int(idx), attempt=0)

        path = rec.data_path()
        t0, source_frame = coordinates(path, t0)
        s, g, sonic, left, right = episode_data(path)
        q = state(s[t0], g[t0])
        z = action_window(sonic, left, right, t0, HORIZON)
        assert q.shape == (46,) and z.shape == (40, 78)
        if self._inputs is None:
            self._inputs = TrOnlineInputs(self.vlm_model)
        inputs, task, visual_valid = self._inputs.frame(
            self.index,
            rec,
            int(source_frame),
            rec.task,
            self.epoch,
            int(idx) if self.split != "holdout" else None,
        )
        goal = np.zeros((FUTURE_GOAL_SLOTS, FUTURE_GOAL_DIM), dtype=np.float32)
        goal_mask = np.zeros((FUTURE_GOAL_SLOTS,), dtype=bool)
        return {
            "qpos": q,  # 46-d: measured body, hands, gravity → pad to body-state 64 in recipe
            "sonic": z,  # 78-d: sonic64|gripper14
            "root_goals": goal,
            "root_goal_mask": goal_mask,
            "vlm_inputs": inputs,
            "task": task,
            "visual_valid": visual_valid,
            "padding_side": self._inputs.padding_side,
            "pad_id": self._inputs.pad_id,
            "dataset_id": rec.dataset_id,
            "episode_index": rec.episode_index,
            "t0": int(source_frame),
            "train_slot": int(idx),
            "sample_index": int(idx),
        }

    def draw_vision_sample(self, probe: int) -> dict:
        return self[int(probe) % max(1, len(self))]


# Alias expected by pretrain_all_fm-style configure
EmbodimentWindows = TrVlaWindows
AblationWindows = TrVlaWindows


def collate_embodiment(samples: list[dict]):
    from e0core.data.cached_qwen_inputs import collate_cached_inputs
    from e0core.data.pretrain_embodiment import ensure_microbatch_has_pixels

    samples = ensure_microbatch_has_pixels(list(samples))
    qpos = torch.from_numpy(np.stack([s["qpos"] for s in samples])).unsqueeze(1)
    sonic = torch.from_numpy(np.stack([s["sonic"] for s in samples]))
    side, pad_id = samples[0]["padding_side"], samples[0]["pad_id"]
    batch = {
        "qpos": qpos,
        "sonic": sonic,
        "root_goals": torch.from_numpy(np.stack([s["root_goals"] for s in samples])),
        "root_goal_mask": torch.from_numpy(np.stack([s["root_goal_mask"] for s in samples])).bool(),
        "prompts": [str(s["task"]) for s in samples],
        "visual_valid": torch.tensor([s["visual_valid"] for s in samples], dtype=torch.bool),
        "vlm_inputs": collate_cached_inputs([s["vlm_inputs"] for s in samples], side, pad_id),
        "t0": torch.tensor([int(s["t0"]) for s in samples], dtype=torch.long),
        "dataset_id": [str(s["dataset_id"]) for s in samples],
        "episode_index": torch.tensor([int(s["episode_index"]) for s in samples], dtype=torch.long),
        "train_slot": torch.tensor(
            [int(s.get("train_slot", -1)) for s in samples], dtype=torch.long
        ),
        "sample_index": torch.tensor(
            [int(s.get("sample_index", -1)) for s in samples], dtype=torch.long
        ),
    }
    return batch


collate_ablation = collate_embodiment
