import json
import numpy as np
import torch
import harvest_ops as ho
import steer
from test_ops import fixture
from ops_exam import Ops


def test_directions_are_unit_and_slow_tracks_planted_operation():
    d = Ops(fixture())
    dirs, notes, r = steer.directions(d, "L21")
    assert r > 0
    for v in dirs.values():
        assert abs(np.linalg.norm(v) - 1) < 1e-4
    np.testing.assert_allclose(dirs["slow0+"], -dirs["slow0-"])
    assert notes["slow0"]["plus_side"] != notes["slow0"]["minus_side"]


def test_hook_adds_vector_and_is_removed():
    from tiny import tiny_qwen
    q = tiny_qwen()
    x, m, _ = steer.batch_ids(q, ["a b c", "d"])
    assert m[1].sum() == 1 and m[1, -1] == 1  # left padded
    vec = np.zeros(64, dtype=np.float32)
    a = steer.generate(q, 3, vec, x, m, 5, seed=0)
    b = steer.generate(q, 3, None, x, m, 5, seed=0)
    np.testing.assert_array_equal(a, b)  # zero push changes nothing
    assert not q.model.model.layers[3]._forward_hooks  # hook removed
    c = steer.generate(q, 3, vec + 50, x, m, 5, seed=0)
    assert c.shape == a.shape


def test_end_to_end_tiny(tmp_path):
    from tiny import tiny_qwen
    q = tiny_qwen()
    h = ho.harvest(q, n_new=30, out=tmp_path / "h.npz", n_bank=50, log=lambda *a, **k: None)
    rep = steer.run(q, h, layer="L14", alphas=(1.0,), n_new=8, seeds=(0,), out=tmp_path, log=lambda *a, **k: None)
    assert "none" in rep["conditions"] and "slow0+ @ 1.0" in rep["conditions"]
    assert all(c["n"] > 0 for c in rep["conditions"].values())
    json.loads((tmp_path / "steer_report.json").read_text())
    assert (tmp_path / "summary.md").read_text(encoding="utf-8").startswith("# Steering summary")
