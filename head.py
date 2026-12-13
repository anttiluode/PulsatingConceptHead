"""The scanning concept head: a lockpick over Qwen's residual stream.

The head holds one place in the concept tree (its focus). Each tick it reads the four children
of the focus, four numbers like ecg.json's four splitter taps, each a z-score: how far that
probe reads above what it usually reads there (its baseline over calibration text).

  descend  one child stands out (z > theta, ahead of the next by margin): move the pick into it
  lock     the child that stands out is a single word: the lock is open, the head goes quiet
  slip     nothing stands out: a PULSE. Mark this group as tried and back up one level.
  hold     while locked, it re-reads the locked word's siblings each tick. It expects the word
           to read about as strongly as when the lock opened (a slowly updated expectation).
           If the word falls below half that expectation, or below theta, or a sibling
           overtakes it, the expectation has failed: it slips (a pulse) and searches again.

So it pulses while searching and goes quiet when the lock opens, and on a live stream it pulses
again when the thought moves on. Reads are counted: the point is to find the concept Qwen is
holding with a few dozen reads instead of one per word in the bank.

Offline, all node readings are computed at once for speed; the head only looks at the ones it
asks for, and only those count as reads.
"""

import numpy as np

HEADLINE = dict(theta=1.0, margin=0.25, keep=0.5)  # fixed before any real-Qwen run


class Lockpick:
    def __init__(self, tree, theta=HEADLINE["theta"], margin=HEADLINE["margin"], keep=HEADLINE["keep"], backtrack=True):
        self.t, self.theta, self.margin, self.keep, self.backtrack = tree, theta, margin, keep, backtrack
        self.reset()

    def reset(self):
        self.node, self.locked, self.expect = 0, None, 0.0
        self.tabu = set()
        self.reads = self.pulses = self.ticks = 0
        self.last_taps = []
        self.event = "start"

    def _leaf(self, n):
        return self.t.word[n] >= 0

    def tick(self, z):
        """One tick on node readings z (array over tree nodes). Returns the event name."""
        t = self.t
        self.ticks += 1
        if self.locked is not None:
            group = t.children[t.parent[self.locked]]
            self.reads += len(group)
            self.last_taps = [(c, float(z[c])) for c in group]
            best = max(group, key=lambda c: z[c])
            now = float(z[self.locked])
            if best == self.locked and now > self.theta and now >= self.keep * self.expect:
                self.expect = 0.8 * self.expect + 0.2 * now
                self.event = "hold"
                return self.event
            self.pulses += 1
            self.node, self.locked = t.parent[self.locked], None
            self.tabu.clear()
            self.event = "slip"
            return self.event

        kids = [c for c in t.children[self.node] if c not in self.tabu]
        if not kids:
            return self._slip()
        self.reads += len(kids)
        self.last_taps = [(c, float(z[c])) for c in kids]
        order = sorted(kids, key=lambda c: -z[c])
        best = order[0]
        gap = z[best] - z[order[1]] if len(order) > 1 else np.inf
        # groups: enough that one reads above baseline (related siblings read alike, so no margin);
        # words: it must also stand clear of its siblings
        clear = z[best] > self.theta and (gap >= self.margin or not self._leaf(best))
        if clear or not self.backtrack or self.node == 0:
            if self._leaf(best):
                if clear or not self.backtrack:
                    self.locked, self.expect = best, float(z[best])
                    self.event = "lock"
                    return self.event
                return self._slip()
            self.node = best
            self.event = "descend"
            return self.event
        return self._slip()

    def _slip(self):
        t = self.t
        self.pulses += 1
        if self.node == 0:
            self.tabu.clear()
        else:
            self.tabu.add(self.node)
            self.node = t.parent[self.node]
        self.event = "slip"
        return self.event

    @property
    def word(self):
        return None if self.locked is None else self.t.word[self.locked]

    def run(self, z, max_ticks=60):
        """Static stream state: tick until the lock opens or ticks run out."""
        self.reset()
        while self.ticks < max_ticks:
            if self.tick(z) == "lock":
                break
        return dict(word=self.word, ticks=self.ticks, reads=self.reads, pulses=self.pulses)


def random_reader(zw, reads, rng):
    """Baseline with the same budget: read `reads` random words, keep the strongest."""
    n = min(reads, len(zw))
    pick = rng.choice(len(zw), n, replace=False)
    return int(pick[np.argmax(zw[pick])])


class Readings:
    """Word scores -> node z-scores, with baselines from calibration positions."""

    def __init__(self, tree, calib_scores, mode="box"):
        self.tree = tree
        self.W = tree.weights(mode)
        R = calib_scores.astype(np.float32) @ self.W.T  # (P, nodes)
        self.mu = R.mean(0)
        self.sd = R.std(0) + 1e-6

    def z(self, scores):
        """scores: (N,) or (P, N) word scores -> node z-scores."""
        return ((scores.astype(np.float32) @ self.W.T) - self.mu) / self.sd

    def word_z(self, z):
        return z[..., self.tree.leaf_of]
