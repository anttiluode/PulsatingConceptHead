import json
import sys
import numpy as np
import harvest_ops as ho
import ops_exam as ox


def fixture(seed=0, n_tok=40, d=48, op_gain=3.0):
    """96 passages with a planted operation direction that does not depend on template wording."""
    rng = np.random.default_rng(seed)
    rows = ho.grid()
    op_vec = rng.standard_normal((4, d))
    open_vec = {}
    X, passage, token, gen = [], [], [], []
    meta = {k: [] for k in ("subject", "operation", "template", "seed")}
    for j, (s, o, t, sd, text) in enumerate(rows):
        oi = ho.OPERATIONS.index(o)
        key = (s, o, t)
        open_vec.setdefault(key, rng.standard_normal(d))
        slow = np.cumsum(rng.standard_normal((n_tok, d)) * .1, axis=0)
        X.append(rng.standard_normal((n_tok, d)) + op_gain * op_vec[oi] + open_vec[key] + slow)
        passage.append(np.full(n_tok, j))
        token.append(rng.integers(0, 500, n_tok))
        g = np.ones(n_tok, bool)
        g[:4] = False
        gen.append(g)
        for k, v in zip(meta, (s, o, t, sd)):
            meta[k].append(v)
    X = np.concatenate(X).astype(np.float16)
    h = dict(X_L21=X, X_final=X, passage=np.concatenate(passage), token=np.concatenate(token),
             generated=np.concatenate(gen), subjects=np.array(ho.SUBJECTS), operations=np.array(ho.OPERATIONS),
             U=rng.standard_normal((30, d)).astype(np.float16), words=np.array([f"w{i}" for i in range(30)]),
             p_repeat4=np.zeros(len(rows)))
    h["token_str"] = np.array([f" t{i}" for i in h["token"]])
    for k, v in meta.items():
        h["p_" + k] = np.array(v)
    return h


def test_grid_is_crossed_and_wordings_differ():
    rows = ho.grid()
    assert len(rows) == 96
    assert len({(s, o, t, sd) for s, o, t, sd, _ in rows}) == 96
    for o in ho.OPERATIONS:
        a = [ho.OPENINGS[s][o][0] for s in ho.SUBJECTS]
        b = [ho.OPENINGS[s][o][1] for s in ho.SUBJECTS]
        assert len(set(a + b)) == 12
        # The two wordings of one operation share no 4-word phrase across subjects.
        grams = lambda t: {tuple(t.lower().split()[i:i + 4]) for i in range(len(t.split()) - 3)}
        common_a = set.intersection(*map(grams, a))
        common_b = set.intersection(*map(grams, b))
        assert not (common_a & common_b), (o, common_a & common_b)


def test_ema_and_bag_are_causal():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((50, 3)).astype(np.float32)
    rows = [np.arange(50)]
    a = ox.ema(x, rows)
    b = ox.ema(np.r_[x[:20], rng.standard_normal((30, 3)).astype(np.float32)], rows)
    np.testing.assert_allclose(a[:20], b[:20])
    bag = ox.Bag(np.arange(10)).fit([np.arange(5), np.arange(5, 10)], np.array([0, 1]), 2)
    t = rng.integers(0, 10, 30)
    np.testing.assert_allclose(bag.cumulative(t)[:12], bag.cumulative(np.r_[t[:12], t[::-1][:18]])[:12])


def test_planted_operation_is_found(tmp_path, monkeypatch):
    h = fixture()
    np.savez(tmp_path / "h.npz", **h)
    monkeypatch.setattr(sys, "argv", ["ops_exam.py", "--harvest", str(tmp_path / "h.npz"), "--out", str(tmp_path),
                                      "--layers", "L21"])
    ox.main()
    r = json.loads((tmp_path / "ops_report.json").read_text())["layers"]["L21"]
    op = r["operation_transfer"]
    assert op["slow"]["cross"] > .9 and op["fast"]["cross"] > .9
    assert op["words"]["cross"] < .5  # tokens are random
    assert r["subject_transfer"]["slow"]["cross"] < .45  # no subject signal was planted
    rc = r["recognition"]
    assert rc["slow"]["accuracy"] > .5
    dirs = r["slow"]["taus"]["16"]["directions"]
    assert max(dd["eta2"]["operation"] for dd in dirs[:4]) > .5
    assert (tmp_path / "summary.md").read_text(encoding="utf-8").startswith("# Ops exam summary")


def test_tiny_model_end_to_end(tmp_path, monkeypatch):
    from tiny import tiny_qwen
    path = tmp_path / "h.npz"
    data = ho.harvest(tiny_qwen(), n_new=30, out=path, n_bank=50, log=lambda *a, **k: None)
    assert data["X_L21"].shape[0] == len(data["passage"]) and data["X_L21"].dtype == np.float16
    assert 0 < data["generated"].sum() <= 96 * 30
    monkeypatch.setattr(sys, "argv", ["ops_exam.py", "--harvest", str(path), "--out", str(tmp_path), "--layers", "final"])
    ox.main()
    assert (tmp_path / "ops_report.json").exists()
