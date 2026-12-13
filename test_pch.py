"""Tests. python -m pytest -q   (the last one runs the whole pipeline on a tiny random Qwen, ~2 min)"""

import os
import re
from pathlib import Path
import numpy as np
import synthetic as syn
from tree import Tree
from head import Lockpick, Readings, random_reader
import gnloop

HERE = Path(__file__).parent


def synthetic_head(n=2048):
    dirs, words = syn.bank(n, 256, levels=(8, 8))
    tree = Tree(dirs, words)
    cal = syn.scores(dirs, syn.states(dirs, [-1] * 800, seed=2))
    return dirs, tree, Readings(tree, cal)


def test_the_original_loop_still_beats_every_59_ticks():
    table = gnloop.ecg.response_table(256)
    res = gnloop.listen(table)
    assert res["period"] == 59 and res["transient"] == 80


def test_a_flat_stream_stops_the_beat():
    """Noble's clamp, again: with nothing varying under the pick the loop comes to rest."""
    res = gnloop.listen({q: 0.0 for q in gnloop.Q_RANGE})
    assert res["beats"] == 0 and res["period"] == 1


def test_tree_covers_every_word_four_children_at_most():
    dirs, tree, _ = synthetic_head(600)
    assert sorted(tree.word[tree.leaf_of[w]] for w in range(600)) == list(range(600))
    assert max(len(c) for c in tree.children) <= 4
    for mode in ("box", "soft"):
        W = tree.weights(mode)
        assert np.allclose(W.sum(1), 1, atol=1e-4)
    soft = tree.weights("soft")
    spread = 1 / (soft.astype(np.float64) ** 2).sum(1)
    size = np.array([len(m) for m in tree.members])
    assert np.median(np.abs(spread - size) / size) < 0.05  # the blur spreads over about as many words as the group holds


def test_lockpick_finds_the_word_with_few_reads():
    dirs, tree, R = synthetic_head()
    rng = np.random.default_rng(0)
    which = rng.choice(2048, 150)
    Z = R.z(syn.scores(dirs, syn.states(dirs, which, strength=1.0, seed=3)))
    ZW = R.word_z(Z)
    hits = greedy = rand = reads = 0
    for i in range(len(which)):
        truth = int(np.argmax(ZW[i]))
        h = Lockpick(tree).run(Z[i])
        hits += h["word"] == truth
        reads += h["reads"]
        greedy += Lockpick(tree, backtrack=False).run(Z[i])["word"] == truth
        rand += random_reader(ZW[i], h["reads"], rng) == truth
    n = len(which)
    assert hits / n >= 0.7 and reads / n < 40
    assert hits >= greedy and hits / n > 10 * max(rand, 1) / n


def test_lockpick_pulses_when_the_stream_moves_on():
    dirs, tree, R = synthetic_head()
    plan = [5] * 12 + [900] * 12 + [1500] * 12
    Z = R.z(syn.scores(dirs, syn.states(dirs, plan, strength=2.0, seed=5)))
    h = Lockpick(tree)
    pulses_at = []
    for i in range(len(plan)):
        p0 = h.pulses
        for _ in range(4):
            h.tick(Z[i])
        pulses_at.append(h.pulses > p0)
        if i in (11, 23, 35):
            assert h.word == plan[i]
    assert pulses_at[12] and pulses_at[24]  # a pulse right where the thought changed
    assert sum(pulses_at[2:12]) == 0  # quiet while it holds


def test_riddles_never_name_an_answer():
    import riddles
    names = list(riddles.RIDDLES)
    for _, r in riddles.riddle_list():
        toks = re.findall(r"[a-z]+", r.lower())
        for v in names:
            assert v not in toks and not any(t.startswith(v) and len(v) > 3 for t in toks), (v, r)


def test_whole_pipeline_on_a_tiny_random_qwen(tmp_path):
    import argparse
    import tiny
    import harvest
    import exam
    import live
    q = tiny.tiny_qwen()
    out = tmp_path / "h.npz"
    harvest.harvest(q, n_new=16, out=out, n_bank=300, log=lambda *a, **k: None)
    exam_out = tmp_path / "exam"
    import sys
    argv = sys.argv
    sys.argv = ["exam.py", "--harvest", str(out), "--out", str(exam_out), "--stream-positions", "60", "--blur", "box"]
    try:
        exam.main()
    finally:
        sys.argv = argv
    import json
    rep = json.loads((exam_out / "exam_report.json").read_text())
    assert set(rep["layers"]) == {"L7", "L14", "L21", "final"}
    assert rep["layers"]["final"]["lens_top1_agrees_with_final"] == 1.0
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    shot = tmp_path / "live.png"
    live.Scope(argparse.Namespace(harvest=str(out), layer="L21", prompt="The dog ran", ticks=4, tick_seconds=0.12,
                                  max_tokens=50, shot=str(shot), frames=60, qwen=q)).run()
    assert shot.stat().st_size > 10_000
