"""A synthetic concept bank with known answers, for tests and for checking the head without Qwen.

Concept directions are grown as a hierarchy (themes -> topics -> words), so related words point
the same way. A stream state is one word's direction plus noise; calibration states are noise.
"""

import numpy as np


def bank(n_words=1024, dim=256, levels=(8, 8), spread=(1.0, 0.6, 0.45), seed=0):
    rng = np.random.default_rng(seed)
    centres = [np.zeros(dim)]
    for k, s in zip(levels, spread):
        centres = [c + s * rng.standard_normal(dim) / np.sqrt(dim) * np.sqrt(dim) for c in centres for _ in range(k)]
    per = int(np.ceil(n_words / len(centres)))
    dirs = np.stack([c + spread[-1] * rng.standard_normal(dim) for c in centres for _ in range(per)])[:n_words]
    words = [f"w{i}" for i in range(n_words)]
    return dirs.astype(np.float32), words


def states(dirs, which, noise=1.0, strength=1.0, seed=1):
    """Stream states: for each word index in `which` (or -1 for pure noise)."""
    rng = np.random.default_rng(seed)
    dim = dirs.shape[1]
    unit = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    X = noise * rng.standard_normal((len(which), dim)) / np.sqrt(dim)
    for i, w in enumerate(which):
        if w >= 0:
            X[i] += strength * unit[w]
    return X.astype(np.float32)


def scores(dirs, X):
    unit = dirs / np.linalg.norm(dirs, axis=1, keepdims=True)
    return X @ unit.T
