import numpy as np
import harvest_ops as ho
import switch_loop as sl


def test_regulate_coupler_is_a_thermostat():
    c = sl.RegulateCoupler()
    assert c.c.mode == "regulate" and c.c.integral_state == 0.0
    push = lambda e, cc: sl.GAIN * (cc.want(cc.sp - e * sl.SCALE) - (cc.sp - e * sl.SCALE))
    assert push(0.2, sl.RegulateCoupler()) == 0.0          # inside the dead zone
    assert push(1.0, sl.RegulateCoupler()) > 0 > push(-1.0, sl.RegulateCoupler())
    c = sl.RegulateCoupler()
    first, later = push(1.0, c), [push(1.0, c) for _ in range(20)][-1]
    assert later > first                                    # the integral closes a standing gap


def test_heads_switch_and_clean_up():
    from tiny import tiny_qwen
    q = tiny_qwen()
    rng = np.random.default_rng(0)
    axis = dict(mu=np.zeros(64, np.float32), w=rng.standard_normal(64).astype(np.float32),
                v=np.ones(64, np.float32) / 8, sd=1.0, r=10.0)
    x, m, _ = sl.batch_ids(q, ["a b c", "d e"])
    head = sl.SwitchHead(q, axis, "constant", goals=(1.0, -1.0), switch_at=3, batch=2)
    sl.generate(q, 5, head, x, m, 7, seed=0)
    u = np.stack(head.us)[:, 0]
    assert np.all(u[:3] > 0) and np.all(u[3:] < 0)        # pushes toward goal 1, then goal 2
    for mode in ("P", "PI", "coupler"):
        hd = sl.SwitchHead(q, axis, mode, goals=(1.0, -1.0), switch_at=3, batch=2)
        sl.generate(q, 5, hd, x, m, 7, seed=0)
        assert np.all(np.abs(np.stack(hd.us)) <= sl.ALPHA_MAX + 1e-9)
    assert not q.model.model.layers[5]._forward_hooks


def test_end_to_end_tiny(tmp_path):
    from tiny import tiny_qwen
    q = tiny_qwen()
    h = ho.harvest(q, n_new=30, out=tmp_path / "h.npz", n_bank=50, log=lambda *a, **k: None)
    rep = sl.run(q, h, n_new=40, switch_at=20, seeds=(0,), out=tmp_path, log=lambda *a, **k: None)
    assert len(rep["conditions"]) == 10
    assert rep["conditions"]["calculate → recall · PI"]["n"] > 0
    assert (tmp_path / "summary.md").read_text(encoding="utf-8").startswith("# Switch loop summary")
