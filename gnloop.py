"""The original ecg.json loop, with Qwen's residual stream as the surface it listens to.

The archived loop (origin/): the Homeostatic Coupler's output u sets the checkerboard's square
size q = int(5 + 50u); the picture is sampled by four splitter taps; their sum r goes back to
the coupler through a four-tick pipeline. The causal reduction showed the whole picture branch
is one curve r = F(q), and the loop beats every 59 ticks.

Here only that curve changes. The square size becomes GRAIN in the concept tree:

    q >= 64          blind   (the original sensor also went blind above q = 64)
    5 <= q < 64      depth d = D - floor((q - 5) D / 59): large squares = coarse groups,
                     small squares = single words
    q < 5            finest  (single words)

At depth d the four taps are the four sibling groups at that depth on the path to the head's
focus concept, in their fixed order, each tap = clip(z / 4, 0, 1), a reading above baseline
squashed into a pixel-like 0..1. r is their sum, 0..4, like four pixels.

The coupler, its 50-sample window, its edge-of-chaos switch and the four-tick delay are the
archived code, untouched.
"""

import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "origin" / "experiments"))
import ecg_causal_reduction as ecg  # noqa: E402

Q_RANGE = ecg.Q_RANGE
BLIND_Q = 64


def depth_of_q(q, D):
    if q >= BLIND_Q:
        return 0
    if q < 5:
        return D
    return max(1, D - int((q - 5) * D / 59))


def taps(tree, z, focus, d):
    """The four sibling groups at depth d on the path to the focus, as pixel-like 0..1 values."""
    if d <= 0:
        return [0.0, 0.0, 0.0, 0.0]
    path = tree.path(focus)
    d = min(d, len(path) - 1)
    group = tree.children[path[d - 1]][:4]
    vals = [float(np.clip(z[c] / 4.0, 0.0, 1.0)) for c in group]
    return vals + [0.0] * (4 - len(vals))


def curve(tree, z, focus):
    """The stream's response curve r(q): what replaces the checkerboard's F(q)."""
    D = len(tree.path(focus)) - 1
    return {q: float(sum(taps(tree, z, focus, depth_of_q(q, D)))) for q in Q_RANGE}


def loop(table):
    """The archived coupler on a response table, with the original four-tick pipeline."""
    return ecg.Reduced(table)


def listen(table, ticks=600):
    """Run the loop on one static curve. Period of the exact cycle (1 = it settled), beats, trace."""
    transient, period, trace = ecg.find_cycle(loop(table), max_ticks=4000)
    tr = np.array(trace[-ticks:]) if trace else np.zeros((0, 3))
    regime = tr[:, 2]
    beats = int(np.sum((regime[1:] > 0) & (regime[:-1] <= 0)))  # damping -> exciting: one beat
    flat = len({round(v, 9) for v in table.values()}) == 1
    return dict(period=period, transient=transient, beats=beats, flat_curve=flat,
                amplify_share=float(np.mean(regime > 0)) if len(regime) else 0.0,
                trace=tr)


class LiveLoop:
    """The same loop, stepped one tick at a time on a curve that may change every tick."""

    def __init__(self):
        self.sim = loop({q: 0.0 for q in Q_RANGE})
        self.history = []

    def step(self, table):
        self.sim.table = table
        r, u, regime = self.sim.step()
        q = self.sim.q_of(u)
        self.history.append((r, u, regime, q))
        self.history = self.history[-400:]
        return r, u, regime, q
