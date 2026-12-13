"""The concept tree: coarse-to-fine groups of Qwen concept directions, four children per node.

Every node is a probe: a weighted average of word readings. A word's reading at a stream state
x is s_w(x) = d_w . x + c_w, so a node's reading is sum_w a_nw s_w(x), which is also one
direction in the residual stream (sum_w a_nw d_w). Two ways to weight:

  box   the node's own members, equally. Rakeisuus: the average of siblings acts like their
        category, so a box node is "tool", "animal", ...
  soft  ephaptic blur: every word in the bank, weighted by exp(cos(d_w, centre) / tau), with
        tau set per node so the blur spreads over about as many words as the node has members.
        Neighbouring groups bleed into each other, as fields do.

Four children per node, because ecg.json's splitter fed back four taps.
"""

import numpy as np

BRANCH = 4


class Tree:
    def __init__(self, dirs, words, branch=BRANCH, seed=0, iters=12):
        """dirs: (N, d) concept directions used for grouping (the final-layer unembedding rows)."""
        self.words = list(words)
        self.N = len(words)
        unit = dirs / np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-9)
        self.unit = unit.astype(np.float32)
        self.rng = np.random.default_rng(seed)
        self.branch, self.iters = branch, iters
        self.members, self.children, self.parent, self.depth, self.word = [], [], [], [], []
        self.leaf_of = np.zeros(self.N, dtype=int)
        self._build(np.arange(self.N), -1, 0)
        self.members = [np.asarray(m) for m in self.members]
        self.size = len(self.members)
        self.max_depth = max(self.depth)
        self.centre = np.stack([self.unit[m].mean(0) for m in self.members])
        self.centre /= np.maximum(np.linalg.norm(self.centre, axis=1, keepdims=True), 1e-9)
        self.label = [self._label(i) for i in range(self.size)]

    # ---------------------------------------------------------------- building
    def _new(self, members, parent, depth, word=-1):
        i = len(self.members)
        self.members.append(members)
        self.children.append([])
        self.parent.append(parent)
        self.depth.append(depth)
        self.word.append(word)
        if parent >= 0:
            self.children[parent].append(i)
        return i

    def _build(self, members, parent, depth):
        if len(members) == 1:
            i = self._new(members, parent, depth, word=int(members[0]))
            self.leaf_of[members[0]] = i
            return i
        i = self._new(members, parent, depth)
        if len(members) <= self.branch:
            groups = [members[k:k + 1] for k in range(len(members))]
        else:
            groups = self._split(members)
        for g in groups:
            self._build(g, i, depth + 1)
        return i

    def _split(self, members):
        """Spherical k-means into `branch` groups, kept roughly balanced so the tree stays shallow."""
        X = self.unit[members]
        k = self.branch
        cent = X[self.rng.choice(len(X), k, replace=False)]
        for _ in range(self.iters):
            sim = X @ cent.T
            lab = self._balanced(sim)
            for j in range(k):
                pts = X[lab == j]
                if len(pts):
                    c = pts.mean(0)
                    cent[j] = c / max(np.linalg.norm(c), 1e-9)
        lab = self._balanced(X @ cent.T)
        groups = [members[lab == j] for j in range(k)]
        return [g for g in groups if len(g)]

    def _balanced(self, sim):
        """Assign by similarity, but no group may take more than 1.6x its fair share."""
        n, k = sim.shape
        cap = int(np.ceil(1.6 * n / k))
        lab = np.full(n, -1)
        load = np.zeros(k, dtype=int)
        order = np.argsort(-sim.max(1))
        for p in order:
            for j in np.argsort(-sim[p]):
                if load[j] < cap:
                    lab[p] = j
                    load[j] += 1
                    break
        return lab

    def _label(self, i):
        m = self.members[i]
        if len(m) == 1:
            return self.words[m[0]]
        best = m[np.argmax(self.unit[m] @ self.centre[i])]
        return self.words[best] + ("…" if len(m) > 1 else "")

    # ---------------------------------------------------------------- probes
    def weights(self, mode="box"):
        """(nodes, N) probe weights; each row sums to 1."""
        if mode == "box":
            W = np.zeros((self.size, self.N), dtype=np.float32)
            for i, m in enumerate(self.members):
                W[i, m] = 1.0 / len(m)
            return W
        cos = self.centre @ self.unit.T  # (nodes, N)
        target = np.array([len(m) for m in self.members], dtype=np.float64)
        lo, hi = np.full(self.size, 1e-3), np.full(self.size, 10.0)
        for _ in range(40):  # bisection on tau: blur spread (participation ratio) = member count
            tau = np.sqrt(lo * hi)
            w = np.exp((cos - 1.0) / tau[:, None])
            w /= w.sum(1, keepdims=True)
            spread = 1.0 / (w ** 2).sum(1)
            too_wide = spread > target
            hi = np.where(too_wide, tau, hi)
            lo = np.where(too_wide, lo, tau)
        tau = np.sqrt(lo * hi)
        w = np.exp((cos - 1.0) / tau[:, None])
        return (w / w.sum(1, keepdims=True)).astype(np.float32)

    def path(self, node):
        out = []
        while node >= 0:
            out.append(node)
            node = self.parent[node]
        return out[::-1]

    def ancestor_at(self, node, depth):
        p = self.path(node)
        return p[min(depth, len(p) - 1)]
