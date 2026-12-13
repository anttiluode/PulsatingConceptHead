"""Fourth step: does writing a slow direction back change what Qwen does? GPU, about 10 minutes.

python3.13 steer.py              reads runs/harvest_ops.npz, writes runs/steer/summary.md and steer_report.json

ops_exam.py found, without labels, that the slowest directions in the stream carry the operation
(telling, calculating, planning, explaining). That could be a frame Qwen keeps, or a passive echo
of the opening. Only an intervention separates the two.

Qwen writes from plain, subject-only openings ("My bicycle", "In the kitchen") while a direction is
added to the residual after one block at every position:

    h <- h + alpha * r * v / |v|      r = median residual norm at that block (from the harvest)

Directions, all from the harvest, none fit on the steering prompts:
  slow0..2 (+/-)  the three slowest unlabeled directions (time-lagged analysis, lag 16, seed-0 passages)
  op:<name>       mean state of that operation minus the grand mean (the supervised comparison)
  random0..2      random directions of the same norm
  none            no steering

The steered text is then re-read by an UNSTEERED Qwen forward pass. Readers trained on the harvest
(final layer, passage mean) say which operation and which subject the text looks like. Also
reported: share of tokens with a digit, a word-only operation reader, and the unsteered model's
mean surprise (NLL) on the steered text, the cost of the push.
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
from ops_exam import Ops, Ridge, Bag, lagged_pairs

OPENINGS = {
    "bicycle": ("My bicycle", "Last spring, my old bicycle"),
    "doctor": ("The doctor", "At the doctor's office,"),
    "forest": ("In the forest", "The forest behind our house"),
    "music": ("The music", "My guitar"),
    "kitchen": ("In the kitchen", "The kitchen table"),
    "football": ("The football match", "Our football team"),
}


def slow_patterns(d, X, top=3, tau=16, k=128):
    """Top slow directions as residual-space patterns Cov(x, f), plus which operation each + side favours."""
    tr = [p for p in range(d.P) if d.seed[p] == 0]
    rows = [d.rows[p] for p in tr]
    idx = np.concatenate(rows)
    mu = X[idx].mean(0)
    _, s, vt = np.linalg.svd(X[idx] - mu, full_matrices=False)
    k = min(k, len(s))
    Wh = vt[:k].T / (s[:k] / np.sqrt(len(idx)))
    Z = (X - mu) @ Wh
    a, b = lagged_pairs(rows, tau)
    C = (Z[a].T @ Z[b] + Z[b].T @ Z[a]) / (2 * len(a))
    lam, V = np.linalg.eigh(C)
    out = []
    for i in np.argsort(-lam)[:top]:
        f = Z @ V[:, i]
        fc = f[idx] - f[idx].mean()
        pattern = (X[idx] - mu).T @ fc / len(idx)
        means = [float(f[np.isin(d.passage, np.flatnonzero(d.op == o))].mean()) for o in range(len(d.operations))]
        out.append((pattern, {d.operations[o]: round(m, 3) for o, m in enumerate(means)}))
    return out


def directions(d, layer, n_random=3, seed=0):
    X = d.X(layer)
    dirs, notes = {}, {}
    for i, (pat, by_op) in enumerate(slow_patterns(d, X)):
        dirs[f"slow{i}+"] = pat
        dirs[f"slow{i}-"] = -pat
        notes[f"slow{i}"] = {"mean_reading_by_operation": by_op,
                             "plus_side": max(by_op, key=by_op.get), "minus_side": min(by_op, key=by_op.get)}
    pm = np.stack([X[d.rows[p]].mean(0) for p in range(d.P)])
    grand = pm.mean(0)
    for o, name in enumerate(d.operations):
        dirs[f"op:{name}"] = pm[d.op == o].mean(0) - grand
    rng = np.random.default_rng(seed)
    for i in range(n_random):
        dirs[f"random{i}"] = rng.standard_normal(X.shape[1])
    dirs = {k: (v / np.linalg.norm(v)).astype(np.float32) for k, v in dirs.items()}
    r = float(np.median(np.linalg.norm(X, axis=1)))
    return dirs, notes, r


class Readers:
    """Trained on the harvest: final-layer passage means -> operation and subject; words -> operation."""

    def __init__(self, d):
        Xf = d.X("final")
        pm = np.stack([Xf[d.rows[p]].mean(0) for p in range(d.P)])
        k = min(32, d.P - 1)
        self.op = Ridge(k=k).fit(pm, d.op, len(d.operations))
        self.subj = Ridge(k=k).fit(pm, d.subj, len(d.subjects))
        self.words = Bag(np.unique(d.token)).fit([d.token[d.rows[p]] for p in range(d.P)], d.op, len(d.operations))


def batch_ids(qwen, texts):
    ids = [qwen.ids(t) for t in texts]
    n = max(map(len, ids))
    x = np.full((len(ids), n), qwen.pad)
    m = np.zeros((len(ids), n), dtype=np.int64)
    for i, t in enumerate(ids):
        x[i, n - len(t):] = t  # left padding for generation
        m[i, n - len(t):] = 1
    return x, m, [len(t) for t in ids]


def generate(qwen, layer_ix, vec, x, m, n_new, seed):
    torch = qwen.t
    handle = None
    if vec is not None:
        v = torch.tensor(vec, device=qwen.dev, dtype=next(qwen.model.parameters()).dtype)

        def hook(_mod, _inp, out):
            if isinstance(out, tuple):
                return (out[0] + v,) + tuple(out[1:])
            return out + v

        handle = qwen.model.model.layers[layer_ix].register_forward_hook(hook)
    try:
        torch.manual_seed(seed)
        xt = torch.tensor(x, device=qwen.dev)
        mt = torch.tensor(m, device=qwen.dev)
        with torch.no_grad():
            out = qwen.model.generate(input_ids=xt, attention_mask=mt, max_new_tokens=n_new, do_sample=True,
                                      temperature=0.8, top_p=0.95, repetition_penalty=1.15, no_repeat_ngram_size=4,
                                      pad_token_id=qwen.pad)
    finally:
        if handle is not None:
            handle.remove()
    return out[:, x.shape[1]:].cpu().numpy()


def reread(qwen, prompt_ids, gen):
    """Unsteered forward over prompt + generated text. Returns final normed states of generated tokens and NLL."""
    torch = qwen.t
    states, nll, toks = [], [], []
    for p, g in zip(prompt_ids, gen):
        g = [int(t) for t in g]
        if qwen.pad in g:  # generation ended early
            g = g[:g.index(qwen.pad)]
        if len(g) < 2:
            states.append(None), nll.append(None), toks.append(g)
            continue
        ids = p + g
        x = torch.tensor([ids], device=qwen.dev)
        with torch.no_grad():
            out = qwen.model(input_ids=x, output_hidden_states=True)
        h = out.hidden_states[-1][0, len(p):].float().cpu().numpy()
        lp = out.logits[0, len(p) - 1:-1].float().log_softmax(-1)
        tgt = torch.tensor(g, device=qwen.dev)
        nll.append(float(-lp.gather(1, tgt[:, None]).mean()))
        states.append(h)
        toks.append(g)
    return states, nll, toks


def run(qwen, h, layer="L14", alphas=(0.5, 1.0), n_new=80, seeds=(0, 1), out=Path("runs/steer"), log=print):
    t0 = time.time()
    d = Ops(h)
    layer_ix = int(layer[1:])
    dirs, notes, r = directions(d, layer)
    readers = Readers(d)
    subjects = list(d.subjects)
    prompts = [(s, t) for s in subjects for t in OPENINGS[s]]
    texts = [t for _, t in prompts]
    x, m, _ = batch_ids(qwen, texts)
    prompt_ids = [qwen.ids(t) for t in texts]
    subj_truth = np.array([subjects.index(s) for s, _ in prompts])
    conds = [("none", 0.0)] + [(k, a) for a in alphas for k in dirs]
    report = {"layer": layer, "median_norm": r, "alphas": list(alphas), "slow_directions": notes, "conditions": {}}
    samples = {}
    for name, a in conds:
        vec = None if name == "none" else a * r * dirs[name]
        ops, wops, subj_ok, digits, nlls = [], [], [], [], []
        for sd in seeds:
            gen = generate(qwen, layer_ix, vec, x, m, n_new, seed=1000 + sd)
            states, nll, toks = reread(qwen, prompt_ids, gen)
            for i, (st, nl, tk) in enumerate(zip(states, nll, toks)):
                if st is None:
                    continue
                mean = st.mean(0, keepdims=True)
                ops.append(int(readers.op.scores(mean).argmax()))
                subj_ok.append(int(readers.subj.scores(mean).argmax()) == subj_truth[i])
                wops.append(int(readers.words.whole(np.array(tk)).argmax()))
                strs = [qwen.tok.decode([t]) for t in tk]
                digits.append(np.mean([any(c.isdigit() for c in s) for s in strs]))
                nlls.append(nl)
                if sd == seeds[0] and i < 3:
                    samples.setdefault(f"{name} @ {a}", []).append(texts[i] + qwen.tok.decode(tk))
        n_ops = len(d.operations)
        key = name if name == "none" else f"{name} @ {a}"
        report["conditions"][key] = {
            "n": len(ops),
            "state_reader_operation_share": dict(zip(d.operations, (np.bincount(ops, minlength=n_ops) / max(len(ops), 1)).round(3).tolist())),
            "word_reader_operation_share": dict(zip(d.operations, (np.bincount(wops, minlength=n_ops) / max(len(wops), 1)).round(3).tolist())),
            "subject_kept": float(np.mean(subj_ok)) if subj_ok else None,
            "digit_token_share": float(np.mean(digits)) if digits else None,
            "nll": float(np.mean(nlls)) if nlls else None}
        log(f"  {key:22s} ops={report['conditions'][key]['state_reader_operation_share']} "
            f"digits={report['conditions'][key]['digit_token_share']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    report["samples"] = samples
    out.mkdir(parents=True, exist_ok=True)
    (out / "steer_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / "summary.md").write_text(summary(report, d.operations), encoding="utf-8")
    log(f"Saved {out / 'summary.md'} ({time.time() - t0:.0f}s)", flush=True)
    return report


def summary(rep, operations):
    lines = ["# Steering summary", "",
             f"Layer {rep['layer']}, push = alpha x {rep['median_norm']:.1f} (median residual norm). "
             "Text re-read by unsteered Qwen.", "", "Slow directions, which operation each side favours in the harvest:", ""]
    for k, v in rep["slow_directions"].items():
        lines.append(f"- {k}: + side {v['plus_side']}, − side {v['minus_side']}  {v['mean_reading_by_operation']}")
    head = " | ".join(operations)
    lines += ["", f"| condition | {head} | words: {operations[0]} | digits | subject kept | NLL |",
              "|---|" + "---:|" * (len(operations) + 4)]
    for k, c in rep["conditions"].items():
        s = c["state_reader_operation_share"]
        lines.append(f"| {k} | " + " | ".join(f"{s[o]:.2f}" for o in operations) +
                     f" | {c['word_reader_operation_share'][operations[0]]:.2f} | {c['digit_token_share']:.3f} | "
                     f"{c['subject_kept']:.2f} | {c['nll']:.2f} |")
    lines += ["", "## Samples (first three prompts, seed 0)", ""]
    for k, texts in rep["samples"].items():
        lines.append(f"**{k}**")
        lines += [f"> {t.strip().replace(chr(10), ' ')}" for t in texts]
        lines.append("")
    return "\n".join(lines)


def main():
    from harvest import Qwen
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--harvest", default="runs/harvest_ops.npz")
    p.add_argument("--out", default="runs/steer")
    p.add_argument("--layer", default="L14", choices=["L7", "L14", "L21"])
    p.add_argument("--alphas", type=float, nargs="+", default=[0.5, 1.0])
    p.add_argument("--new-tokens", type=int, default=80)
    args = p.parse_args()
    with np.load(args.harvest, allow_pickle=False) as npz:
        h = {k: npz[k] for k in npz.files}
    run(Qwen(), h, layer=args.layer, alphas=tuple(args.alphas), n_new=args.new_tokens, out=Path(args.out))


if __name__ == "__main__":
    main()
