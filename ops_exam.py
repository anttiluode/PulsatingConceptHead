"""Third exam, CPU only: what Qwen is doing versus what it is about. See OPS.md.

python3.13 ops_exam.py          reads runs/harvest_ops.npz, writes runs/ops/ops_report.json and summary.md
"""
import argparse
import json
import os
from pathlib import Path

if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ.setdefault(key, "4")

import numpy as np

HALF_LIFE = 8  # tokens, for the slow (EMA) state
WARM = 8       # generated tokens skipped before scoring


# ---------------------------------------------------------------- data

class Ops:
    """Generated positions of the crossed harvest, one layer at a time."""

    def __init__(self, h):
        self.h = h
        self.gen = h["generated"].astype(bool)
        self.passage = h["passage"][self.gen]
        self.token = h["token"][self.gen]
        self.token_str = h["token_str"][self.gen]
        self.P = len(h["p_subject"])
        self.subjects = list(h["subjects"])
        self.operations = list(h["operations"])
        self.subj = np.array([self.subjects.index(s) for s in h["p_subject"]])
        self.op = np.array([self.operations.index(o) for o in h["p_operation"]])
        self.tmpl = h["p_template"].astype(int)
        self.seed = h["p_seed"].astype(int)
        self.rows = [np.flatnonzero(self.passage == p) for p in range(self.P)]
        if min(map(len, self.rows)) <= WARM + 16:
            raise ValueError("Every passage needs more than 24 generated tokens")
        prompt = ~self.gen
        self.prompt_tokens = [h["token"][prompt & (h["passage"] == p)] for p in range(self.P)]

    def X(self, layer):
        return self.h["X_" + layer][self.gen].astype(np.float32)

    def all_X(self, layer):
        return self.h["X_" + layer].astype(np.float32)


def ema(x, rows, half_life=HALF_LIFE):
    """Causal exponential average inside each passage. Row t never sees t+1."""
    a = 1 - 0.5 ** (1 / half_life)
    out = np.empty_like(x)
    for r in rows:
        acc = x[r[0]].copy()
        for i in r:
            acc = (1 - a) * acc + a * x[i]
            out[i] = acc
    return out


# ---------------------------------------------------------------- classifiers

class Ridge:
    """Centre, PCA to k dims (train only), standardize, ridge to one-hot."""

    def __init__(self, k=64, lam=1.0, seed=0):
        self.k, self.lam, self.seed = k, lam, seed

    def fit(self, X, y, n_cls):
        self.mu = X.mean(0)
        rng = np.random.default_rng(self.seed)
        sub = X[rng.choice(len(X), min(len(X), 4000), replace=False)] - self.mu
        _, _, vt = np.linalg.svd(sub, full_matrices=False)
        self.Pm = vt[: min(self.k, len(vt))].T
        Z = (X - self.mu) @ self.Pm
        self.sd = Z.std(0) + 1e-6
        Z /= self.sd
        Y = np.eye(n_cls)[y]
        G = Z.T @ Z
        G[np.diag_indices_from(G)] += self.lam * len(Z)
        self.W = np.linalg.solve(G, Z.T @ (Y - Y.mean(0)))
        self.b = Y.mean(0)
        return self

    def scores(self, X):
        return ((X - self.mu) @ self.Pm / self.sd) @ self.W + self.b


class Bag:
    """Tf-idf token centroids per class. Prediction on cumulative counts is causal."""

    def __init__(self, vocab):
        self.ix = {t: i for i, t in enumerate(vocab)}
        self.V = len(vocab)

    def counts(self, toks):
        c = np.zeros(self.V)
        for t in toks:
            if t in self.ix:
                c[self.ix[t]] += 1
        return c

    def fit(self, docs, y, n_cls):
        C = np.stack([self.counts(d) for d in docs])
        df = (C > 0).sum(0)
        self.idf = np.log((1 + len(C)) / (1 + df)) + 1
        cent = np.stack([C[y == c].sum(0) for c in range(n_cls)]) * self.idf
        self.cent = cent / np.maximum(np.linalg.norm(cent, axis=1, keepdims=True), 1e-9)
        return self

    def cumulative(self, toks):
        out, c = [], np.zeros(self.V)
        for t in toks:
            if t in self.ix:
                c[self.ix[t]] += 1
            v = c * self.idf
            out.append(self.cent @ (v / max(np.linalg.norm(v), 1e-9)))
        return np.array(out)

    def whole(self, toks):
        v = self.counts(toks) * self.idf
        return self.cent @ (v / max(np.linalg.norm(v), 1e-9))


def per_passage_accuracy(pred_rows, truth):
    """Average accuracy inside each passage first, after warm-up, then across passages."""
    return float(np.mean([np.mean(p[WARM:] == t) for p, t in zip(pred_rows, truth)]))


# ---------------------------------------------------------------- A/B: transfer across a factor

def transfer(d, X, Xs, label, held_by, n_cls, n_held):
    """Train on template 0 of every group except one, test on the held group.

    label: per-passage class (operation or subject). held_by: per-passage group to hold out.
    Cross-template test (template 1 of the held group) is the primary score; same-template
    (template 0 of the held group) shows how much the instruction wording carries.
    """
    vocab = np.unique(d.token)
    out = {m: {"cross": [], "same": []} for m in ("fast", "slow", "mean", "words", "prompt_words")}
    conf = np.zeros((n_cls, n_cls))
    for g in range(n_held):
        tr = [p for p in range(d.P) if held_by[p] != g and d.tmpl[p] == 0]
        tr_rows = np.concatenate([d.rows[p] for p in tr])
        ytok = np.concatenate([np.full(len(d.rows[p]), label[p]) for p in tr])
        fast = Ridge().fit(X[tr_rows], ytok, n_cls)
        slow = Ridge().fit(Xs[tr_rows], ytok, n_cls)
        mean = Ridge(k=min(32, len(tr) - 1)).fit(np.stack([X[d.rows[p]].mean(0) for p in tr]),
                                                 label[tr], n_cls)
        words = Bag(vocab).fit([d.token[d.rows[p]] for p in tr], label[tr], n_cls)
        prompt = Bag(np.unique(np.concatenate(d.prompt_tokens))).fit([d.prompt_tokens[p] for p in tr],
                                                                     label[tr], n_cls)
        for kind, t in (("cross", 1), ("same", 0)):
            te = [p for p in range(d.P) if held_by[p] == g and d.tmpl[p] == t]
            for p in te:
                r = d.rows[p]
                preds = {"fast": fast.scores(X[r]).argmax(1), "slow": slow.scores(Xs[r]).argmax(1),
                         "mean": np.full(len(r), mean.scores(X[r].mean(0, keepdims=True)).argmax()),
                         "words": words.cumulative(d.token[r]).argmax(1),
                         "prompt_words": np.full(len(r), prompt.whole(d.prompt_tokens[p]).argmax())}
                for m, pr in preds.items():
                    out[m][kind].append(float(np.mean(pr[WARM:] == label[p])))
                if kind == "cross":
                    conf[label[p]] += np.bincount(preds["slow"][WARM:], minlength=n_cls) / (len(r) - WARM)
    res = {m: {k: float(np.mean(v)) for k, v in kinds.items()} for m, kinds in out.items()}
    res["chance"] = 1 / n_cls
    res["slow_confusion_cross"] = (conf / np.maximum(conf.sum(1, keepdims=True), 1e-9)).round(3).tolist()
    return res


# ---------------------------------------------------------------- C: which opening wrote this?

def recognition(d, X, Xs):
    """Seed 0 of each opening is the reference, seed 1 the query. Chance 1/48.

    Errors are split by what the wrong opening shares with the right one. If errors land on
    the same operation more often than its share of wrong options, Qwen's state groups by what
    it is doing; if on the same subject, by what it is about.
    """
    openings = sorted({(d.subj[p], d.op[p], d.tmpl[p]) for p in range(d.P)})
    key = {o: i for i, o in enumerate(openings)}
    ref = {key[(d.subj[p], d.op[p], d.tmpl[p])]: p for p in range(d.P) if d.seed[p] == 0}
    qry = {key[(d.subj[p], d.op[p], d.tmpl[p])]: p for p in range(d.P) if d.seed[p] == 1}
    n = len(openings)
    means = np.stack([X[d.rows[ref[i]]].mean(0) for i in range(n)])
    centre = means.mean(0)
    keys = means - centre
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    vocab = np.unique(d.token)
    bag = Bag(vocab).fit([d.token[d.rows[ref[i]]] for i in range(n)], np.arange(n), n)

    def kind(i, j):
        a, b = openings[i], openings[j]
        if a[0] == b[0] and a[1] == b[1]:
            return "same_subject_and_operation"
        if a[0] == b[0]:
            return "same_subject"
        if a[1] == b[1]:
            # Same template shares the instruction wording across subjects; other template does not.
            return "same_operation_same_wording" if a[2] == b[2] else "same_operation_other_wording"
        return "neither"

    kinds = ("same_subject_and_operation", "same_subject", "same_operation_same_wording",
             "same_operation_other_wording", "neither")
    wrong = {k: sum(kind(0, j) == k for j in range(1, n)) / (n - 1) for k in kinds}
    res = {"chance": 1 / n, "expected_error_share": wrong}
    for name in ("fast", "slow", "words"):
        acc, errs = [], dict.fromkeys(kinds, 0)
        for i in range(n):
            r = d.rows[qry[i]]
            if name == "words":
                s = bag.cumulative(d.token[r])
            else:
                x = (X if name == "fast" else Xs)[r] - centre
                s = x @ keys.T
            pred = s.argmax(1)[WARM:]
            acc.append(np.mean(pred == i))
            for j in pred[pred != i]:
                errs[kind(i, j)] += 1
        tot = max(sum(errs.values()), 1)
        res[name] = {"accuracy": float(np.mean(acc)), "error_share": {k: v / tot for k, v in errs.items()},
                     "errors": int(sum(errs.values()))}
    return res


# ---------------------------------------------------------------- D: slow directions

def eta2(f, groups):
    """Fraction of the feature's variance explained by group means."""
    total = f.var()
    if total <= 0:
        return 0.0
    m = np.zeros_like(f)
    for g in np.unique(groups):
        m[groups == g] = f[groups == g].mean()
    return float(m.var() / total)


def lagged_pairs(rows, tau):
    a, b = [], []
    for r in rows:
        if len(r) > tau:
            a.append(r[:-tau])
            b.append(r[tau:])
    return np.concatenate(a), np.concatenate(b)


def autocorr(f, rows, tau):
    a, b = lagged_pairs(rows, tau)
    return float(np.corrcoef(f[a], f[b])[0, 1])


def ridge_lens(Xb, Y, lam=1e-2):
    """Block residual -> final normed state, as in harvest.py."""
    mx = Xb.mean(0)
    Xc = (Xb - mx).astype(np.float64)
    Yc = (Y - Y.mean(0)).astype(np.float64)
    G = Xc.T @ Xc
    G[np.diag_indices_from(G)] += lam * np.trace(G) / len(G)
    return np.linalg.solve(G, Xc.T @ Yc).astype(np.float32)


def slow_directions(d, X, layer, U, words, lens, taus=(1, 4, 16), k=128, top=8, seed=0):
    """Time-lagged component analysis. Fit on seed-0 passages, score on seed-1 passages.

    Whiten the stream (PCA, k dims), then find directions w maximizing corr(f_t, f_{t+tau}).
    No subject or operation label is used to find them. Labels are only used afterwards to ask
    what each direction carries.
    """
    tr = [p for p in range(d.P) if d.seed[p] == 0]
    te = [p for p in range(d.P) if d.seed[p] == 1]
    tr_rows = [d.rows[p] for p in tr]
    te_rows = [d.rows[p] for p in te]
    idx_tr = np.concatenate(tr_rows)
    mu = X[idx_tr].mean(0)
    _, s, vt = np.linalg.svd(X[idx_tr] - mu, full_matrices=False)
    k = min(k, len(s))
    Wh = vt[:k].T / (s[:k] / np.sqrt(len(idx_tr)))  # residual -> whitened
    Z = (X - mu) @ Wh
    rng = np.random.default_rng(seed)
    out = {"k": k, "taus": {}}
    for tau in taus:
        a, b = lagged_pairs(tr_rows, tau)
        C = (Z[a].T @ Z[b] + Z[b].T @ Z[a]) / (2 * len(a))
        lam, V = np.linalg.eigh(C)
        order = np.argsort(-lam)[:top]
        feats = Z @ V[:, order]
        test_ac = [autocorr(feats[:, i], te_rows, tau) for i in range(len(order))]
        null = [autocorr(Z @ w, te_rows, tau) for w in rng.standard_normal((200, k))]
        pcs = [autocorr(Z[:, i], te_rows, tau) for i in range(top)]
        info = {"train_autocorr": lam[order].round(4).tolist(), "test_autocorr": np.round(test_ac, 4).tolist(),
                "random_test_autocorr_p95": float(np.percentile(null, 95)),
                "random_test_autocorr_median": float(np.median(null)),
                "top_variance_pcs_test_autocorr": np.round(pcs, 4).tolist()}
        if tau == max(taus):
            te_idx = np.concatenate(te_rows)
            pidx = d.passage[te_idx]
            dirs = []
            for i in range(len(order)):
                f = feats[:, i]
                ft = f[te_idx]
                # Pattern: how the residual moves with the feature (train), mapped to words.
                fc = f[idx_tr] - f[idx_tr].mean()
                pattern = (X[idx_tr] - mu).T @ fc / len(idx_tr)
                w = U @ (pattern @ lens if lens is not None else pattern)
                hi = np.argsort(-ft)[:6]
                ctx = []
                for j in hi:
                    g = te_idx[j]
                    r = d.rows[d.passage[g]]
                    pos = np.searchsorted(r, g)
                    ctx.append("".join(d.token_str[r[max(0, pos - 4):pos + 2]]).replace("\n", " "))
                dirs.append({
                    "test_autocorr": round(test_ac[i], 4),
                    "eta2": {"passage": eta2(ft, pidx), "subject": eta2(ft, d.subj[pidx]),
                             "operation": eta2(ft, d.op[pidx]), "template": eta2(ft, d.tmpl[pidx])},
                    "words_plus": [words[j] for j in np.argsort(-w)[:12]],
                    "words_minus": [words[j] for j in np.argsort(w)[:12]],
                    "top_contexts": ctx})
            info["directions"] = dirs
        out["taus"][str(tau)] = info
    return out


# ---------------------------------------------------------------- run

def run_layer(d, layer, U, words):
    X = d.X(layer)
    Xs = ema(X, d.rows)
    res = {}
    res["operation_transfer"] = transfer(d, X, Xs, d.op, d.subj, len(d.operations), len(d.subjects))
    res["subject_transfer"] = transfer(d, X, Xs, d.subj, d.op, len(d.subjects), len(d.operations))
    res["recognition"] = recognition(d, X, Xs)
    lens = None
    if layer != "final":
        tr = np.isin(d.h["passage"], [p for p in range(d.P) if d.seed[p] == 0])
        lens = ridge_lens(d.all_X(layer)[tr], d.all_X("final")[tr])
    res["slow"] = slow_directions(d, X, layer, U, words, lens)
    return res


def summary(report):
    lines = ["# Ops exam summary", "",
             f"Passages: {report['passages']}. Mean 4-gram repeat rate in generated text: "
             f"{report['repeat4_mean']:.3f} (per operation: {report['repeat4_by_operation']}).", ""]
    for layer, r in report["layers"].items():
        lines += [f"## {layer}", ""]
        for name, title in (("operation_transfer", "Operation, held-out subject"),
                            ("subject_transfer", "Subject, held-out operation")):
            t = r[name]
            lines += [f"**{title}** (chance {t['chance']:.3f}). Cross template is primary; same template "
                      "shows what the instruction wording adds.", "",
                      "| method | cross template | same template |", "|---|---:|---:|"]
            for m in ("slow", "fast", "mean", "words", "prompt_words"):
                lines.append(f"| {m} | {t[m]['cross']:.3f} | {t[m]['same']:.3f} |")
            lines.append("")
        rc = r["recognition"]
        lines += [f"**Which opening wrote this?** (48 openings, chance {rc['chance']:.3f}). Where do the errors go?", "",
                  "| method | accuracy | same operation, other wording | same operation, same wording | "
                  "same subject | same subject and operation | neither |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        cols = ("same_operation_other_wording", "same_operation_same_wording", "same_subject",
                "same_subject_and_operation", "neither")
        e = rc["expected_error_share"]
        lines.append("| random errors | – | " + " | ".join(f"{e[c]:.3f}" for c in cols) + " |")
        for m in ("slow", "fast", "words"):
            s = rc[m]["error_share"]
            lines.append(f"| {m} | {rc[m]['accuracy']:.3f} | " + " | ".join(f"{s[c]:.3f}" for c in cols) + " |")
        lines.append("")
        sl = r["slow"]["taus"]
        lines += ["**Slow directions** (fit on seed 0, autocorrelation on seed 1):", "",
                  "| lag | top-8 test autocorr | random p95 | top variance PCs |", "|---:|---|---:|---|"]
        for tau, info in sl.items():
            lines.append(f"| {tau} | {', '.join(f'{v:.2f}' for v in info['test_autocorr'])} | "
                         f"{info['random_test_autocorr_p95']:.2f} | "
                         f"{', '.join(f'{v:.2f}' for v in info['top_variance_pcs_test_autocorr'])} |")
        lines.append("")
        dirs = sl[max(sl, key=int)].get("directions", [])
        if dirs:
            lines += ["| # | autocorr | η² operation | η² subject | η² template | η² passage | + words | − words |",
                      "|---:|---:|---:|---:|---:|---:|---|---|"]
            for i, dd in enumerate(dirs):
                n = dd["eta2"]
                lines.append(f"| {i} | {dd['test_autocorr']:.2f} | {n['operation']:.2f} | {n['subject']:.2f} | "
                             f"{n['template']:.2f} | {n['passage']:.2f} | {' '.join(dd['words_plus'][:6])} | "
                             f"{' '.join(dd['words_minus'][:6])} |")
            lines.append("")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--harvest", default="runs/harvest_ops.npz")
    p.add_argument("--out", default="runs/ops")
    p.add_argument("--layers", nargs="+", default=["L14", "L21", "final"], choices=["L7", "L14", "L21", "final"])
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(args.harvest, allow_pickle=False) as npz:
        h = {k: npz[k] for k in npz.files}
    d = Ops(h)
    U = h["U"].astype(np.float32)
    words = h["words"].tolist()
    rep = h["p_repeat4"]
    report = {"passages": d.P, "repeat4_mean": float(rep.mean()),
              "repeat4_by_operation": {str(o): round(float(rep[d.op == i].mean()), 3) for i, o in enumerate(d.operations)},
              "layers": {}}
    for layer in args.layers:
        print("Reading", layer, flush=True)
        report["layers"][layer] = r = run_layer(d, layer, U, words)
        print("  operation (held subject, cross template):",
              {m: round(r["operation_transfer"][m]["cross"], 3) for m in ("slow", "fast", "words", "prompt_words")})
        print("  recognition:", {m: round(r["recognition"][m]["accuracy"], 3) for m in ("slow", "fast", "words")})
    (out / "ops_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / "summary.md").write_text(summary(report), encoding="utf-8")
    print("Saved", out / "ops_report.json", "and", out / "summary.md")


if __name__ == "__main__":
    main()
