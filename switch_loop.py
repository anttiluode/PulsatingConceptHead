"""Sixth step: can the head change the frame on command? GPU, about 10 minutes.

python3.13 switch_loop.py         reads runs/harvest_ops.npz, writes runs/switch/summary.md and switch_report.json

frame_loop.py showed a thermostat on slow direction 0 holds "recall" with a third of the push of a
constant push, and that WHEN it pushes matters (same budget spread evenly drifts away). Two things
were left: the proportional thermostat stops short of its target, and holding is not control.

Here the goal changes halfway: calculate for the first 100 new tokens, then recall (and the reverse).
Pushes are two-sided now: the head can push either way along slow direction 0.

  none        no push
  constant    full push toward the current goal (0.5 x median norm), flips sign at the switch
  P           push = k * (target - reading) / SD, clipped to +-0.5
  PI          the same plus an integral that closes the leftover gap (reset when the goal changes)
  coupler     the archived ecg.json Homeostatic Coupler, unchanged, in its own REGULATE mode
              (set point, dead zone, sigmoid correction, integral). It reads the frame as a value
              around its set point (1 reading SD = 0.25); its output is the value it wants;
              the push moves the frame toward that value.

Re-read by unsteered Qwen in three windows: before the switch, the 50 tokens after it, the last 50.
Also the head's own reading as "position" (1 = the harvest's calculate level, 0 = its recall level),
switch latency, push spent, subject kept and surprise.
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np
from ops_exam import Ops
from steer import Readers, OPENINGS, batch_ids, reread
from frame_loop import slow_axis, generate, ALPHA_MAX

SCALE = 0.25  # coupler units per reading SD (its dead zone 0.1 = 0.4 SD)
GAIN = 4.0    # coupler: full push when it wants the frame about 2 SD away


class RegulateCoupler:
    """The archived HomeostaticCouplerNode as configured in ecg.json, switched to its regulate mode."""

    def __init__(self):
        import gnloop
        sim = gnloop.loop({q: 0.0 for q in gnloop.Q_RANGE})
        self.c = sim.c
        self.c.mode = "regulate"
        # ecg.json saved integral_state = 1.16, which edge-of-chaos mode uses as a drifting mean.
        # In regulate mode it is the accumulated error, so it starts from zero, as a fresh node would.
        self.c.integral_state = 0.0
        self.sp = float(self.c.setpoint)  # no setpoint_mod input: the node uses its own set point
        self.regimes = []

    def want(self, value):
        c = self.c
        c.pre_step()
        c.input_data["signal_in"].append(float(value))
        c.step()
        self.regimes.append(float(c.regime_value))
        return float(c.output_value) / float(c.gain or 1.0)

    def pulses(self):
        g = np.abs(np.array(self.regimes))
        return int(np.sum((g[1:] > 0) & (g[:-1] == 0))) if len(g) > 1 else 0  # leaving the dead zone


class SwitchHead:
    """Hook on one block: read slow direction 0 at the newest token, push toward the current goal."""

    def __init__(self, qwen, axis, mode, goals, switch_at, batch, k=0.5, ki=0.02, alpha=ALPHA_MAX):
        t = qwen.t
        self.t, self.dt = t, next(qwen.model.parameters()).dtype
        self.mu = t.tensor(axis["mu"], device=qwen.dev)
        self.w = t.tensor(axis["w"], device=qwen.dev)
        self.push = t.tensor(axis["r"] * axis["v"], device=qwen.dev, dtype=self.dt)  # + raises the reading
        self.sd, self.mode, self.k, self.ki, self.alpha = axis["sd"], mode, k, ki, alpha
        self.goals, self.switch_at = goals, switch_at  # goals: (first target, second target) readings
        self.integral = np.zeros(batch)
        self.couplers = [RegulateCoupler() for _ in range(batch)] if mode == "coupler" else None
        self.calls, self.reads, self.us = 0, [], []

    def __call__(self, _mod, _inp, out):
        h = out[0] if isinstance(out, tuple) else out
        self.calls += 1
        if self.calls == 1:  # prompt pass: never pushed
            return out
        step = self.calls - 2
        target = self.goals[0] if step < self.switch_at else self.goals[1]
        if step == self.switch_at:
            self.integral[:] = 0.0
        f = ((h[:, -1, :].float() - self.mu) @ self.w).cpu().numpy()
        err = (target - f) / self.sd  # in SDs; >0 means push up
        if self.mode == "constant":
            u = np.full(len(f), self.alpha * np.sign(self.goals[1] - self.goals[0]) * (1 if step >= self.switch_at else -1))
        elif self.mode in ("P", "PI"):
            if self.mode == "PI":
                self.integral = np.clip(self.integral + self.ki * err, -self.alpha, self.alpha)
            u = np.clip(self.k * err + (self.integral if self.mode == "PI" else 0), -self.alpha, self.alpha)
        elif self.mode == "coupler":
            u = []
            for c, e in zip(self.couplers, err):
                value = c.sp - e * SCALE              # reading expressed around the coupler's set point
                u.append(self.alpha * np.clip(GAIN * (c.want(value) - value), -1, 1))
            u = np.array(u)
        else:
            u = np.zeros(len(f))
        self.reads.append(f)
        self.us.append(u)
        h = h + self.t.tensor(u, device=h.device, dtype=self.dt)[:, None, None] * self.push
        return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


def run(qwen, h, layer="L14", n_new=200, switch_at=100, seeds=(0, 1), out=Path("runs/switch"), log=print):
    t0 = time.time()
    d = Ops(h)
    ops = list(d.operations)
    axis = slow_axis(d, layer)
    lo, hi = axis["by_op"]["recall"], axis["by_op"]["calculate"]
    readers = Readers(d)
    prompts = [(s, t) for s in d.subjects for t in OPENINGS[s]]
    texts = [t for _, t in prompts]
    x, m, _ = batch_ids(qwen, texts)
    prompt_ids = [qwen.ids(t) for t in texts]
    subj_truth = np.array([list(d.subjects).index(s) for s, _ in prompts])
    w2 = switch_at + (n_new - switch_at) // 2
    report = {"layer": layer, "reading_calculate": hi, "reading_recall": lo, "reading_sd": axis["sd"],
              "switch_at": switch_at, "n_new": n_new, "conditions": {}}
    samples = {}
    schedules = {"calculate → recall": ("calculate", "recall"), "recall → calculate": ("recall", "calculate")}

    def condition(key, sched, mode):
        a_name, b_name = sched
        goals = (axis["by_op"][a_name], axis["by_op"][b_name])
        win = {"before": [], "just_after": [], "late": []}
        subj, nll, spent, pos, pulses = [], [], [], [], []
        for sd in seeds:
            head = None if mode == "none" else SwitchHead(qwen, axis, mode, goals, switch_at, len(texts))
            gen = generate(qwen, int(layer[1:]), head, x, m, n_new, seed=3000 + sd)
            states, nl, toks = reread(qwen, prompt_ids, gen)
            for i, (st, n_, tk) in enumerate(zip(states, nl, toks)):
                if st is None or len(st) < w2 + 8:
                    continue
                for name, sl in (("before", slice(0, switch_at)), ("just_after", slice(switch_at, w2)), ("late", slice(w2, None))):
                    win[name].append(int(readers.op.scores(st[sl].mean(0, keepdims=True)).argmax()))
                subj.append(int(readers.subj.scores(st.mean(0, keepdims=True)).argmax()) == subj_truth[i])
                nll.append(n_)
                if sd == seeds[0] and i < 2:
                    samples.setdefault(key, []).append(texts[i] + qwen.tok.decode(tk[:switch_at]) + " ‖SWITCH‖ " +
                                                       qwen.tok.decode(tk[switch_at:]))
            if head is not None:
                spent.append(float(np.abs(np.stack(head.us)).mean()))
                pos.append(((np.stack(head.reads) - lo) / (hi - lo)).mean(1))
                if head.couplers:
                    pulses += [c.pulses() for c in head.couplers]
        share = lambda v, name: float(np.mean(np.array(v) == ops.index(name))) if v else None
        rec = {"schedule": key.split(" · ")[0], "mode": mode, "n": len(nll),
               "first_goal_before": share(win["before"], a_name),
               "second_goal_just_after": share(win["just_after"], b_name),
               "second_goal_late": share(win["late"], b_name),
               "first_goal_late": share(win["late"], a_name),
               "subject_kept": float(np.mean(subj)), "nll": float(np.mean(nll)),
               "mean_abs_push": float(np.mean(spent)) if spent else 0.0,
               "coupler_dead_zone_exits": float(np.mean(pulses)) if pulses else None}
        if pos:
            p = np.mean(np.stack([q[: min(map(len, pos))] for q in pos]), 0)
            mid = 0.5
            after = p[switch_at:]
            crossed = np.flatnonzero((after < mid) if hi == goals[0] else (after > mid))
            rec["position"] = {"before_90_100": float(p[switch_at - 10:switch_at].mean()),
                               "after_0_10": float(after[:10].mean()), "after_10_30": float(after[10:30].mean()),
                               "end_20": float(p[-20:].mean())}
            rec["switch_latency_tokens"] = int(crossed[0]) if len(crossed) else None
        report["conditions"][key] = rec
        log(f"  {key:32s} before={rec['first_goal_before']} after={rec['second_goal_just_after']}/"
            f"{rec['second_goal_late']} push={rec['mean_abs_push']:.3f} nll={rec['nll']:.2f} ({time.time() - t0:.0f}s)",
            flush=True)

    for sched_name, sched in schedules.items():
        for mode in ("none", "constant", "P", "PI", "coupler"):
            condition(f"{sched_name} · {mode}", sched, mode)
    report["samples"] = samples
    out.mkdir(parents=True, exist_ok=True)
    (out / "switch_report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (out / "summary.md").write_text(summary(report), encoding="utf-8")
    log(f"Saved {out / 'summary.md'} ({time.time() - t0:.0f}s)", flush=True)
    return report


def summary(rep):
    s = rep["switch_at"]
    lines = ["# Switch loop summary", "",
             f"Slow direction 0 at {rep['layer']}. Position 1 = the harvest's calculate level "
             f"({rep['reading_calculate']:+.2f}), 0 = its recall level ({rep['reading_recall']:+.2f}). "
             f"Goal switches after {s} new tokens. Operation shares from unsteered Qwen re-reading the text.", "",
             "| condition | 1st goal, before | 2nd goal, 50 after | 2nd goal, late | 1st goal, late | subject | NLL | "
             "mean push | position: before → +0–10 → +10–30 → end | latency | coupler exits |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    f = lambda v: "–" if v is None else f"{v:.2f}"
    for k, c in rep["conditions"].items():
        p = c.get("position")
        ps = "–" if not p else f"{p['before_90_100']:.2f} → {p['after_0_10']:.2f} → {p['after_10_30']:.2f} → {p['end_20']:.2f}"
        lat = c.get("switch_latency_tokens")
        lines.append(f"| {k} | {f(c['first_goal_before'])} | {f(c['second_goal_just_after'])} | {f(c['second_goal_late'])} | "
                     f"{f(c['first_goal_late'])} | {c['subject_kept']:.2f} | {c['nll']:.2f} | {c['mean_abs_push']:.3f} | {ps} | "
                     f"{'–' if lat is None else lat} | {f(c['coupler_dead_zone_exits'])} |")
    lines += ["", "## Samples (first two openings, seed 0; ‖SWITCH‖ marks the goal change)", ""]
    for k, texts in rep["samples"].items():
        lines.append(f"**{k}**")
        lines += [f"> {t.strip().replace(chr(10), ' ')}" for t in texts]
        lines.append("")
    return "\n".join(lines)


def main():
    from harvest import Qwen
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--harvest", default="runs/harvest_ops.npz")
    p.add_argument("--out", default="runs/switch")
    p.add_argument("--layer", default="L14", choices=["L7", "L14", "L21"])
    p.add_argument("--new-tokens", type=int, default=200)
    p.add_argument("--switch-at", type=int, default=100)
    args = p.parse_args()
    with np.load(args.harvest, allow_pickle=False) as npz:
        h = {k: npz[k] for k in npz.files}
    run(Qwen(), h, layer=args.layer, n_new=args.new_tokens, switch_at=args.switch_at, out=Path(args.out))


if __name__ == "__main__":
    main()
