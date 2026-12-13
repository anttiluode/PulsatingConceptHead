"""Fifth step: a head that reads the slow frame and writes it back. GPU, about 10 minutes.

python3.13 frame_loop.py          reads runs/harvest_ops.npz, writes runs/loop/summary.md and loop_report.json

steer.py showed slow direction 0 is a handle: pushed one way Qwen calculates, the other way it
tells a remembered story. A constant push works but costs fluency. Here the head closes the loop:
at every new token it READS where the stream sits along slow direction 0 (after block 14), compares
that with a target, and WRITES back only what's needed. Qwen writes 200 tokens from plain openings
("My bicycle", "In the kitchen"), long enough for it to wander.

Controllers, each aiming at "calculate" (the + side) and at "recall" (the - side):

  none          no push
  constant      push 0.5 x median norm at every generated token (steer.py's usable strength)
  thermostat    push = k * (distance to target, in reading SDs), clipped to 0..0.5; nothing when on target
  same budget   constant push at the thermostat's own average strength: does WHEN matter, or only how much?
  coupler       the archived ecg.json Homeostatic Coupler, unchanged, edge-of-chaos mode as in the graph.
                Its input is how close the frame is to target (0..4, like four pixels); its output u sets
                push = 0.5 x clip(u, 0, 1). Pulses are its regime flips.

The prompt itself is never pushed; only generated tokens. The text is then re-read by UNSTEERED
Qwen: operation share in the first and second 100 tokens, subject kept, mean surprise (NLL), plus
the head's own reading of the frame over time and the push it spent.
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
from ops_exam import Ops, lagged_pairs
from steer import Readers, OPENINGS, batch_ids, reread

ALPHA_MAX = 0.5


def slow_axis(d, layer, tau=16, k=128):
    """Slow direction 0: reading filter (residual -> scalar), push pattern, and its calibration."""
    X = d.X(layer)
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
    w = Wh @ V[:, np.argmax(lam)]                     # reading: f = (x - mu) . w
    f_all = (X - mu) @ w
    fc = f_all[idx] - f_all[idx].mean()
    pattern = (X[idx] - mu).T @ fc / len(idx)         # how the residual moves with f
    by_op = {name: float(f_all[np.isin(d.passage, np.flatnonzero(d.op == o))].mean())
             for o, name in enumerate(d.operations)}
    r = float(np.median(np.linalg.norm(X, axis=1)))
    return dict(mu=mu.astype(np.float32), w=w.astype(np.float32), v=(pattern / np.linalg.norm(pattern)).astype(np.float32),
                sd=float(f_all.std()), by_op=by_op, r=r)


class Coupler:
    """One archived Homeostatic Coupler per row, configured exactly as in ecg.json."""

    def __init__(self):
        import gnloop
        sim = gnloop.loop({q: 0.0 for q in gnloop.Q_RANGE})
        self.c, self.const, self.coupling = sim.c, sim.const, sim.coupling
        self.regimes = []

    def step(self, r):
        c = self.c
        c.pre_step()
        c.set_input("setpoint_mod", self.const.get_output("signal"), "signal", self.coupling)
        c.input_data["signal_in"].append(float(r))
        c.step()
        self.regimes.append(float(c.regime_value))
        return float(c.output_value)

    def pulses(self):
        g = np.array(self.regimes)
        return int(np.sum((g[1:] > 0) & (g[:-1] <= 0))) if len(g) > 1 else 0


class FrameHead:
    """Forward hook on one block: read the frame at the newest token, write a push back."""

    def __init__(self, qwen, axis, mode, target, away, batch, k=0.5, alpha=ALPHA_MAX):
        t = qwen.t
        dt = next(qwen.model.parameters()).dtype
        self.t, self.dt = t, dt
        self.mu = t.tensor(axis["mu"], device=qwen.dev)
        self.w = t.tensor(axis["w"], device=qwen.dev)
        sign = 1.0 if target > away else -1.0
        self.push = t.tensor(sign * axis["r"] * axis["v"], device=qwen.dev, dtype=dt)
        self.sd, self.target, self.away, self.sign = axis["sd"], target, away, sign
        self.mode, self.k, self.alpha = mode, k, alpha
        self.couplers = [Coupler() for _ in range(batch)] if mode == "coupler" else None
        self.reads, self.alphas = [], []
        self.calls = 0

    def __call__(self, _mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        self.calls += 1
        if self.calls == 1:                     # the prompt pass: read nothing, write nothing
            return out
        f = ((h[:, -1, :].float() - self.mu) @ self.w).cpu().numpy()
        gap = self.sign * (self.target - f) / self.sd      # >0: not yet at target
        if self.mode == "constant":
            a = np.full(len(f), self.alpha)
        elif self.mode == "thermostat":
            a = np.clip(self.k * gap, 0, self.alpha)
        elif self.mode == "coupler":
            prog = np.clip((f - self.away) / (self.target - self.away), 0, 1)
            a = np.array([self.alpha * np.clip(c.step(4 * p), 0, 1) for c, p in zip(self.couplers, prog)])
        else:
            a = np.zeros(len(f))
        self.reads.append(f)
        self.alphas.append(a)
        add = self.t.tensor(a, device=h.device, dtype=self.dt)[:, None, None] * self.push
        h = h + add
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


def generate(qwen, layer_ix, head, x, m, n_new, seed):
    torch = qwen.t
    handle = qwen.model.model.layers[layer_ix].register_forward_hook(head) if head is not None else None
    try:
        torch.manual_seed(seed)
        with torch.no_grad():
            out = qwen.model.generate(input_ids=torch.tensor(x, device=qwen.dev),
                                      attention_mask=torch.tensor(m, device=qwen.dev), max_new_tokens=n_new,
                                      do_sample=True, temperature=0.8, top_p=0.95, repetition_penalty=1.15,
                                      no_repeat_ngram_size=4, pad_token_id=qwen.pad)
    finally:
        if handle is not None:
            handle.remove()
    return out[:, x.shape[1]:].cpu().numpy()


def run(qwen, h, layer="L14", n_new=200, seeds=(0, 1), out=Path("runs/loop"), log=print, k=0.5):
    t0 = time.time()
    d = Ops(h)
    ops = list(d.operations)
    axis = slow_axis(d, layer)
    readers = Readers(d)
    prompts = [(s, t) for s in d.subjects for t in OPENINGS[s]]
    texts = [t for _, t in prompts]
    x, m, _ = batch_ids(qwen, texts)
    prompt_ids = [qwen.ids(t) for t in texts]
    subj_truth = np.array([list(d.subjects).index(s) for s, _ in prompts])
    half = n_new // 2
    goals = {"calculate": "recall", "recall": "calculate"}
    report = {"layer": layer, "reading_by_operation": axis["by_op"], "reading_sd": axis["sd"],
              "median_norm": axis["r"], "alpha_max": ALPHA_MAX, "k": k, "conditions": {}}
    samples = {}

    def condition(key, goal, mode, alpha=ALPHA_MAX):
        res = {"op_first": [], "op_second": [], "subject": [], "nll": [], "alpha": [], "reads": [], "pulses": []}
        for sd in seeds:
            head = None
            if mode != "none":
                head = FrameHead(qwen, axis, mode, axis["by_op"][goal], axis["by_op"][goals[goal]], len(texts),
                                 k=k, alpha=alpha)
            gen = generate(qwen, int(layer[1:]), head, x, m, n_new, seed=2000 + sd)
            states, nll, toks = reread(qwen, prompt_ids, gen)
            for i, (st, nl, tk) in enumerate(zip(states, nll, toks)):
                if st is None or len(st) < 8:
                    continue
                first, second = st[:half], st[half:] if len(st) > half + 4 else st[-4:]
                res["op_first"].append(int(readers.op.scores(first.mean(0, keepdims=True)).argmax()))
                res["op_second"].append(int(readers.op.scores(second.mean(0, keepdims=True)).argmax()))
                res["subject"].append(int(readers.subj.scores(st.mean(0, keepdims=True)).argmax()) == subj_truth[i])
                res["nll"].append(nl)
                if sd == seeds[0] and i < 2:
                    samples.setdefault(key, []).append(texts[i] + qwen.tok.decode(tk))
            if head is not None and head.alphas:
                A = np.stack(head.alphas)
                R = np.stack(head.reads)
                res["alpha"].append(float(A.mean()))
                res["reads"].append((head.sign * (axis["by_op"][goal] - R) / axis["sd"]).mean(1))  # >0: short of target
                if head.couplers:
                    res["pulses"] += [c.pulses() for c in head.couplers]
        share = lambda v: dict(zip(ops, (np.bincount(v, minlength=len(ops)) / max(len(v), 1)).round(3).tolist()))
        g = ops.index(goal) if goal else None
        rec = {"goal": goal, "mode": mode, "n": len(res["nll"]),
               "goal_share_first_half": None if g is None else float(np.mean(np.array(res["op_first"]) == g)),
               "goal_share_second_half": None if g is None else float(np.mean(np.array(res["op_second"]) == g)),
               "ops_first_half": share(res["op_first"]), "ops_second_half": share(res["op_second"]),
               "subject_kept": float(np.mean(res["subject"])), "nll": float(np.mean(res["nll"])),
               "mean_alpha": float(np.mean(res["alpha"])) if res["alpha"] else 0.0,
               "coupler_pulses_per_passage": float(np.mean(res["pulses"])) if res["pulses"] else None}
        if res["reads"]:
            tr = np.mean(np.stack([r[: min(map(len, res["reads"]))] for r in res["reads"]]), 0)
            w = max(1, min(20, len(tr) // 5))
            mid = len(tr) // 2
            rec["distance_to_target_sd"] = {"start": float(tr[:w].mean()), "middle": float(tr[mid - w // 2: mid - w // 2 + w].mean()),
                                            "end": float(tr[-w:].mean())}
        report["conditions"][key] = rec
        log(f"  {key:28s} goal 1st/2nd half={rec['goal_share_first_half']}/{rec['goal_share_second_half']} "
            f"alpha={rec['mean_alpha']:.3f} nll={rec['nll']:.2f} ({time.time() - t0:.0f}s)", flush=True)
        return rec

    base = condition("none", None, "none")
    for goal in goals:
        report["conditions"]["none"][f"{goal}_share_first_half"] = base["ops_first_half"][goal]
        report["conditions"]["none"][f"{goal}_share_second_half"] = base["ops_second_half"][goal]
        condition(f"{goal} · constant", goal, "constant")
        th = condition(f"{goal} · thermostat", goal, "thermostat")
        condition(f"{goal} · same budget", goal, "constant", alpha=max(th["mean_alpha"], 1e-3))
        condition(f"{goal} · coupler", goal, "coupler")
    report["samples"] = samples
    out.mkdir(parents=True, exist_ok=True)
    (out / "loop_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / "summary.md").write_text(summary(report), encoding="utf-8")
    log(f"Saved {out / 'summary.md'} ({time.time() - t0:.0f}s)", flush=True)
    return report


def summary(rep):
    lines = ["# Frame loop summary", "",
             f"Slow direction 0 at {rep['layer']}. Reading by operation in the harvest: "
             + ", ".join(f"{k} {v:+.2f}" for k, v in rep["reading_by_operation"].items())
             + f" (SD {rep['reading_sd']:.2f}). Max push {rep['alpha_max']} × {rep['median_norm']:.0f}. "
             "Operation shares are from unsteered Qwen re-reading the text.", "",
             "| condition | goal share, first half | goal share, second half | subject kept | NLL | mean push | "
             "gap to target in SD (>0 short of it): start → mid → end | coupler pulses |",
             "|---|---:|---:|---:|---:|---:|---|---:|"]
    none = rep["conditions"]["none"]
    for k, c in rep["conditions"].items():
        if k == "none":
            for goal in ("calculate", "recall"):
                lines.append(f"| none (as {goal}) | {none[f'{goal}_share_first_half']:.2f} | "
                             f"{none[f'{goal}_share_second_half']:.2f} | {none['subject_kept']:.2f} | {none['nll']:.2f} | 0 | – | – |")
            continue
        dist = c.get("distance_to_target_sd")
        ds = "–" if not dist else f"{dist['start']:+.2f} → {dist['middle']:+.2f} → {dist['end']:+.2f}"
        pul = "–" if c["coupler_pulses_per_passage"] is None else f"{c['coupler_pulses_per_passage']:.1f}"
        lines.append(f"| {k} | {c['goal_share_first_half']:.2f} | {c['goal_share_second_half']:.2f} | "
                     f"{c['subject_kept']:.2f} | {c['nll']:.2f} | {c['mean_alpha']:.3f} | {ds} | {pul} |")
    lines += ["", "## Samples (first two openings, seed 0)", ""]
    for k, texts in rep["samples"].items():
        lines.append(f"**{k}**")
        lines += [f"> {t.strip().replace(chr(10), ' ')}" for t in texts]
        lines.append("")
    return "\n".join(lines)


def main():
    from harvest import Qwen
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--harvest", default="runs/harvest_ops.npz")
    p.add_argument("--out", default="runs/loop")
    p.add_argument("--layer", default="L14", choices=["L7", "L14", "L21"])
    p.add_argument("--new-tokens", type=int, default=200)
    p.add_argument("--k", type=float, default=0.5, help="thermostat gain: push per SD of distance")
    args = p.parse_args()
    with np.load(args.harvest, allow_pickle=False) as npz:
        h = {k: npz[k] for k in npz.files}
    run(Qwen(), h, layer=args.layer, n_new=args.new_tokens, out=Path(args.out), k=args.k)


if __name__ == "__main__":
    main()
