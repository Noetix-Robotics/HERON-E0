"""CPU checks against the released training and evaluation contracts."""

import hashlib
import importlib
import json
from pathlib import Path

import evaluate
import numpy as np
import pytest
import torch
from e0core.training.optimizer import build_cosine_scheduler
from launch import SUITES

ROOT = Path(__file__).resolve().parents[1] / "humano"


def read(path):
    return json.loads((ROOT / path).read_text())


def test_dataset_and_temporal_mask(monkeypatch, tmp_path):
    monkeypatch.setenv("HUMANO_CLEAN", str(tmp_path))
    monkeypatch.setenv("HUMANO_DATA", str(tmp_path))
    monkeypatch.setenv("HUMANO_SUITE", "joint")
    from strict_view import coordinates, normalization, registry

    manifest = registry()
    assert normalization()
    assert len(manifest) == 5000
    policy = read("data_specs/policy.json")
    assert len(policy["tasks"]) == 100
    assert set(policy["tasks"]) == set(policy["routes"]) == set(policy["per_suite"])
    assert all(len(v) == 50 for v in policy["routes"].values())
    assert sum(r["n"] for r in manifest.values()) == 3664860
    assert sum(r["kept"] for r in manifest.values()) == 3606354
    for name, r in manifest.items():
        path = tmp_path / name
        slot = offset = 0
        for lo, hi in r["segments"]:
            valid = hi - lo - (39 if hi < r["n"] else 0)
            assert valid > 0
            assert coordinates(path, slot) == (offset, lo)
            assert coordinates(path, slot + valid - 1) == (offset + valid - 1, lo + valid - 1)
            slot += valid
            offset += hi - lo
        assert slot == r["windows"] and offset == r["kept"]
        with pytest.raises(IndexError):
            coordinates(path, slot)


@pytest.mark.parametrize("suite", SUITES)
def test_recipes(suite, monkeypatch):
    cfg = read(f"configs/{suite}.json")
    masked = suite not in ("basic", "object", "condition")
    assert cfg["masked"] == masked
    assert (
        cfg["checkpoint"]
        == dict(
            basic=20000,
            object=20000,
            condition=20000,
            advanced=27500,
            spatial=27500,
            movement=25000,
            goal=22500,
            long=30000,
            joint=92500,
        )[suite]
    )
    assert cfg["checkpoint"] % cfg["save_every"] == 0
    assert cfg["total_batch_size"] == 512 == cfg["world_size"] * cfg["per_device_batch_size"]
    assert cfg["epoch_steps"] == cfg["windows"] // 512
    records = [
        r
        for name, r in read("data_specs/manifest.json").items()
        if suite == "joint" or name.startswith(suite + "/")
    ]
    assert len(records) == cfg["episodes"]
    assert sum(r["windows" if masked else "n"] for r in records) == cfg["windows"]
    if masked:
        policy = (ROOT / "data_specs/policy.json").read_bytes()
        assert hashlib.sha256(policy).hexdigest() == cfg["input_recipe"]["vision_policy_sha256"]
    for k, n in (("qpos", 46), ("sonic", 78)):
        norm = read(f"data_specs/{suite}.norm.json")
        assert len(norm[k + "_mean"]) == len(norm[k + "_std"]) == n
        assert min(norm[k + "_std"]) > 0
    monkeypatch.setenv("HUMANO_SUITE", suite)
    monkeypatch.setenv("HUMANO_DIAGNOSTIC", "0")
    import experiment

    importlib.reload(experiment)
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))], lr=cfg["action_lr"])
    cap = cfg["max_train_steps"]
    sched = build_cosine_scheduler(
        opt, num_training_steps=cap, num_warmup_steps=1000, min_lr=cfg["min_lr"]
    )
    from training_recipe import expected_lr

    for step in range(0, cap + 1, 10):
        expected = expected_lr(step, cap) if masked else 0.0002 * min(step / 1000, 1)
        assert np.isclose(
            sched.lr_lambdas[0](step) * cfg["action_lr"], expected, rtol=1e-10, atol=1e-12
        )


def test_score():
    counts = {key: 25 if key[0] == "basic" else 0 for key in evaluate.cells()}
    result = evaluate.aggregate(counts)
    assert len(counts) == 800
    assert result["id_task"] == dict(success=250, episodes=2500, percent=10)
    assert result["id_suite_percent"] == 12.5
    assert result["ood"] == dict(success=1750, episodes=17500, percent=10)
    counts.popitem()
    with pytest.raises(ValueError):
        evaluate.aggregate(counts)


def test_invalid_log(tmp_path):
    group, shift, task = next(evaluate.cells())
    config = dict(
        env_id=f"humano/{task}-v0",
        policy="remote",
        split="eval",
        data_format="lerobot",
        sim_mode="mujoco_isaac",
        num_episodes=25,
        episode_start=0,
        num_workers=1,
        seed=42,
        wbc_controller="sonic",
        success_criteria=0.9,
        max_episode_steps=None,
        data_dir=f"data/eval/id/{group}/{task}",
    )
    (tmp_path / "eval_resume.json").write_text(json.dumps(config))
    path = tmp_path / "eval_metrics.jsonl"
    rows = [json.dumps(dict(episode=f"episode_{i}", success=i < 7)) for i in range(25)]
    path.write_text("\n".join(rows))
    assert evaluate.read_cell(tmp_path, group, shift, task) == 7
    for bad in (rows[:-1], rows + [rows[0]]):
        path.write_text("\n".join(bad))
        with pytest.raises(ValueError):
            evaluate.read_cell(tmp_path, group, shift, task)


def test_policy_identity():
    status = dict(
        status="ok", pid=1234, baseline="Heron-E0", action_shape=[40, 78], checkpoint_sha256="abcd"
    )
    evaluate.check_identity(status, 1234, "abcd")
    with pytest.raises(RuntimeError):
        evaluate.check_identity(status, 1235, "abcd")
    with pytest.raises(RuntimeError):
        evaluate.check_identity(status, 1234, "other")


def test_rgb_binding(tmp_path, monkeypatch):
    from rgb_integrity import FRAME_BYTES, source_digest, stamp, verify_cached_frames

    source = tmp_path / "train" / "episode.mp4"
    cache = tmp_path / "cache" / "episode.rgb"
    source.parent.mkdir()
    cache.parent.mkdir()
    monkeypatch.setenv("HUMANO_DATA", str(source.parent))
    monkeypatch.setenv("RGB_ROOT", str(cache.parent))
    source.write_bytes(b"clip_a")
    verify_cached_frames(source, 1, None)
    cache.write_bytes(bytes(FRAME_BYTES))
    with pytest.raises(ValueError):
        verify_cached_frames(source, 1, None)
    stamp(cache, source_digest(source), "original")
    verify_cached_frames(source, 1, None)
    source.write_bytes(b"clip_b")
    with pytest.raises(ValueError):
        verify_cached_frames(source, 1, None)
    source.write_bytes(b"clip_a")
    with pytest.raises(ValueError):
        verify_cached_frames(source, 2, None)


def test_frozen_assets(tmp_path):
    from integrity import verify_base

    vlm = tmp_path / "vlm"
    vlm.mkdir()
    manifest = tmp_path / "checksums"
    model = tmp_path / "action.safetensors"
    model.write_bytes(b"base")
    (vlm / "config.json").write_bytes(b"base")
    digest = hashlib.sha256(b"base").hexdigest()
    manifest.write_text(f"{digest}  ./action.safetensors\n{digest}  ./vlm/config.json\n")
    verify_base(tmp_path, manifest)
    (vlm / "model.safetensors").touch()
    with pytest.raises(ValueError):
        verify_base(tmp_path, manifest)
    (vlm / "model.safetensors").unlink()
    model.write_bytes(b"other")
    with pytest.raises(ValueError):
        verify_base(tmp_path, manifest)


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf")])
def test_nonfinite_norm_reaches_guard(invalid, monkeypatch):
    from e0core.training.trainer import GradSpikeGuard, _as_float_grad_norm

    monkeypatch.delenv("HERON_E0_GRAD_SPIKE_SKIP", raising=False)
    assert not GradSpikeGuard.from_env().enabled
    monkeypatch.setenv("HERON_E0_GRAD_SPIKE_SKIP", "1")
    guard = GradSpikeGuard.from_env()
    assert _as_float_grad_norm(None) is None
    assert not guard.should_skip(1.0)
    previous = guard.prev, guard.ema
    for norm in (invalid, torch.tensor(invalid)):
        value = _as_float_grad_norm(norm)
        assert value is not None and guard.should_skip(value)
        assert guard.last_reason == "non_finite"
        guard.observe(value, skipped=True)
    assert guard.skips == 2 and guard.updates == 0
    assert (guard.prev, guard.ema) == previous


def test_vlm_features_are_reported_and_replaced():
    from e0core.data.cached_qwen_adapter import sanitize_context

    x = torch.tensor([1.0, float("nan"), float("inf"), -float("inf")], requires_grad=True)
    with pytest.warns(RuntimeWarning, match="VLM features"):
        y = sanitize_context(x)
    torch.testing.assert_close(y, torch.tensor([1.0, 0.0, 0.0, 0.0]))
    y.sum().backward()
    torch.testing.assert_close(x.grad, y.detach())


def test_loss_metrics_do_not_patch_file_io(monkeypatch, tmp_path):
    import sys
    from types import SimpleNamespace

    from e0core.training import trainer as engine

    # Bind a minimal data layout without importing either video loader.
    layout = SimpleNamespace(
        PROPRIO_LIVE_DIM=46,
        ACTION_SUP_DIM=78,
        HORIZON=40,
        MIX="humano_basic",
        ROOT_DEFAULT=tmp_path,
        FUTURE_GOAL_SLOTS=5,
        FUTURE_GOAL_DIM=54,
        load_index=None,
        HumanoWindows=None,
        collate_windows=None,
    )
    monkeypatch.setitem(sys.modules, "dataset", layout)
    spec = importlib.util.spec_from_file_location("ft", ROOT / "engine/finetune.py")
    ft = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ft)
    # Isolate recipe registration from the other tests.
    monkeypatch.setattr(ft, "trainer", SimpleNamespace(ACTION_DIM=256, BODY_STATE_DIM=64))
    original_open = Path.open
    recipe = ft.configure_recipe()
    assert Path.open is original_open

    path = tmp_path / "train_metrics.jsonl"
    for v in (1.0, 3.0):
        sample = torch.full((1, 40, 78), v)
        sample[..., 64:] *= 2
        recipe._supervised_mse(sample, torch.zeros_like(sample))
    engine._write_metrics(path, {"step": 2}, ft._loss_metrics)
    engine._write_metrics(path, {"step": 3, "skip_update": 1}, ft._loss_metrics)
    a, b = [json.loads(line) for line in path.read_text().splitlines()]
    assert a["step"] == 2 and a["loss_body"] == a["loss_sonic"] == 5
    assert a["loss_hand"] == a["loss_gripper"] == 20
    assert b["skip_update"] == 1 and b["loss_sonic"] == b["loss_gripper"] == 0


def test_humano_checkpoint_keys(tmp_path):
    from e0core.models.policy import (
        HeronE0Policy,
        action_head_state_dict,
        load_action_head_state_dict,
    )
    from e0core.training.checkpointing import read_resume_metadata

    core = torch.nn.Module()
    core.action_head = "fm"
    core.vlm_tower = core.video_tower = torch.nn.Linear(2, 2)
    expert = core.action_expert = torch.nn.Linear(2, 2, bias=False)
    expert.vlm_age_h = expert.offset_max = 0
    expert.vlm_age_period = expert.proprio_window = 1
    expert.proprio_dim = 64
    expert.adaln_mode = "none"
    policy = HeronE0Policy(core, horizon=40, use_dense_actions=False)

    key = "e0core.action_expert.weight"
    weights = {key: torch.eye(2)}
    checkpoint = {"student": weights, "step": 2, "horizon": 40}
    path = tmp_path / "ckpt_last.pt"
    torch.save(checkpoint, path)
    meta = read_resume_metadata(str(path), weights_only=True)
    assert meta == {"step": 2, "horizon": 40, "mode": "weights_only"}
    load_action_head_state_dict(policy, torch.load(path, map_location="cpu", weights_only=True))
    torch.testing.assert_close(action_head_state_dict(policy), weights)


def test_action_layout_round_trip():
    from e0core.schema import action_layout as layout

    actions = torch.arange(2 * 40 * 78, dtype=torch.float32).reshape(2, 40, 78)
    packed = layout.pack_action_zh_to_unified(actions)
    torch.testing.assert_close(layout.unpack_unified_to_action_zh(packed), actions)

    done = torch.zeros(2, 40, 1)
    done[:, -1] = 1
    legacy = layout.concat_action79(actions[..., :64], actions[..., 64:], done)
    packed = layout.pack_action79_to_unified(legacy)
    restored = layout.unpack_unified_to_action79(packed)
    torch.testing.assert_close(restored[..., :78], actions)
    torch.testing.assert_close(restored[..., 78:], done)
