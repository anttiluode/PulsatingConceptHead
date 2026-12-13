import numpy as np
import harvest_ops as ho
import frame_loop as fl
from ops_exam import Ops
from test_ops import fixture


def test_slow_axis_separates_planted_operations():
    axis = fl.slow_axis(Ops(fixture()), "L21")
    vals = sorted(axis["by_op"].values())
    assert vals[-1] - vals[0] > axis["sd"]  # planted operations sit apart along the slow axis
    assert abs(np.linalg.norm(axis["v"]) - 1) < 1e-4


def test_heads_on_tiny_model():
    from tiny import tiny_qwen
    q = tiny_qwen()
    rng = np.random.default_rng(0)
    axis = dict(mu=np.zeros(64, np.float32), w=rng.standard_normal(64).astype(np.float32),
                v=np.ones(64, np.float32) / 8, sd=1.0, r=10.0, by_op={})
    x, m, _ = fl.batch_ids(q, ["a b c", "d e"])
    base = fl.generate(q, 5, None, x, m, 6, seed=0)
    # Thermostat already past an unreachable-low target pushes nothing, so text is unchanged.
    th = fl.FrameHead(q, axis, "thermostat", target=-1e9, away=-2e9, batch=2)
    np.testing.assert_array_equal(fl.generate(q, 5, th, x, m, 6, seed=0), base)
    assert len(th.alphas) == 5 and np.all(np.stack(th.alphas) == 0)  # 6 tokens: 1 prompt pass + 5 steps
    co = fl.FrameHead(q, axis, "coupler", target=1.0, away=0.0, batch=2)
    fl.generate(q, 5, co, x, m, 6, seed=0)
    assert len(co.couplers[0].regimes) == 5
    assert not q.model.model.layers[5]._forward_hooks


def test_end_to_end_tiny(tmp_path):
    from tiny import tiny_qwen
    q = tiny_qwen()
    h = ho.harvest(q, n_new=30, out=tmp_path / "h.npz", n_bank=50, log=lambda *a, **k: None)
    rep = fl.run(q, h, layer="L14", n_new=16, seeds=(0,), out=tmp_path, log=lambda *a, **k: None)
    keys = rep["conditions"]
    assert {"none", "calculate · thermostat", "recall · same budget", "calculate · coupler"} <= set(keys)
    assert keys["calculate · constant"]["mean_alpha"] == fl.ALPHA_MAX
    assert (tmp_path / "summary.md").read_text(encoding="utf-8").startswith("# Frame loop summary")
