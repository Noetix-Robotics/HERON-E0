import json

import numpy as np
import pytest
import torch

from heron_e0.dataset import action_window, humano_state
from heron_e0.g1 import Session, sonic_frame
from heron_e0.humano import HumanoPolicy
from heron_e0.model import G1, HUMANO, prepare_rgb, validate_norm
from heron_e0.server import state_parts
from heron_e0.train import lr_at


def test_file_and_http_state_order():
    q = np.arange(43, dtype="f")
    g = np.array([0, 0, -1], dtype="f")
    parts = {}
    offset = 0
    for k, n in state_parts():
        parts[k] = q[offset : offset + n]
        offset += n
    parts["projected_gravity"] = g
    expected = np.r_[q[:22], q[29:36], q[22:29], q[36:], g]
    np.testing.assert_array_equal(humano_state(q, g), expected)

    class Capture:
        def generate(self, rgb, text, state, seed):
            np.testing.assert_array_equal(state, expected)
            return np.zeros((40, 78)), None

    policy = HumanoPolicy(Capture())
    policy.predict(dict(state=parts, image={"ego_view": None}, instruction="Pick up the bottle."))


def test_last_frame_and_first_frame():
    a = np.arange(3 * 78).reshape(3, 78)
    np.testing.assert_array_equal(action_window(a, 0, 4), a[[0, 1, 2, 2]])
    np.testing.assert_array_equal(action_window(a, 2, 2), a[[2, 2]])


def test_lr_plateau():
    assert [lr_at(i, 2, 1) for i in (1, 2, 3, 100)] == [0.5, 1.0, 1.0, 1.0]
    assert lr_at(1, 0, 0.001) == 0.001


def test_image_shapes():
    x = np.zeros((360, 640, 3), dtype="u1")
    assert prepare_rgb(x, HUMANO).size == (320, 180)
    assert prepare_rgb(x, G1).size == (256, 256)
    with pytest.raises(ValueError):
        prepare_rgb(x[:256], HUMANO)


def test_invalid_norm():
    norm = dict(
        state_mean=torch.zeros(43),
        state_std=torch.ones(43),
        action_mean=torch.zeros(78),
        action_std=torch.ones(78),
    )
    validate_norm(norm, G1)
    with pytest.raises(ValueError):
        validate_norm(norm, HUMANO)
    norm["action_std"][5] = 0.0
    with pytest.raises(ValueError):
        validate_norm(norm, G1)


def test_sonic_layout():
    a = np.arange(78, dtype="f")
    payload = sonic_frame(a, 19)
    assert payload[:4] == b"pose" and len(payload) == 1604
    assert json.loads(payload[4:1284].rstrip(b"\0"))["v"] == 4
    assert np.frombuffer(payload[1540:1548], dtype="<i8")[0] == 19
    np.testing.assert_array_equal(
        np.frombuffer(payload[1548:], dtype="<f4"),
        [68, 69, 70, 64, 65, 66, 67, 75, 76, 77, 71, 72, 73, 74],
    )
    a[0] = np.nan
    with pytest.raises(ValueError):
        sonic_frame(a, 0)


def test_session_continuity():
    class Fake:
        def generate(self, im, instruction, q, seed, prefix):
            assert (seed == 42) == (prefix is None)
            return np.zeros((32, 78)), object()

    s = Session(Fake())
    s.predict(None, None, "test", 0)
    with pytest.raises(ValueError):
        s.predict(None, None, "test", 0)
    with pytest.raises(ValueError):
        s.predict(None, None, "changed", 26)
    s.predict(None, None, "test", 26)
    s.reset()
    s.predict(None, None, "changed", 0)
