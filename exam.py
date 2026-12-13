"""Exam: the pulsating, scanning concept head on Qwen's saved readings. CPU, a few minutes.

python exam.py      reads runs/harvest.npz, writes runs/exam-<time>/exam_report.json

Truth at a stream position and layer = the word reading furthest above its own baseline (the
largest z), found by reading every word in the bank: that is what the head is trying to find
with far fewer reads.

T1 find       static positions (100 riddles + 400 stream positions): does the lockpick lock on
              the true word? Reads used, pulses. Against: greedy descent (no pulses, no
              backtracking) and random reading with the same number of reads.
T2 certainty  does the head pulse more when Qwen is unsure? Spearman correlation of pulses with
              Qwen's next-token entropy on the streams, and how well pulses separate the riddles
              Qwen gets right from the ones it gets wrong (AUC).
T3 depth      everything per layer (blocks 7, 14, 21, final): where does the lock open?
T4 tracking   the head follows each held-out passage token by token, a few ticks per token,
              keeping its lock between tokens. How often is it on the true word? Does it pulse
              when the true word changes?
GN            the original ecg.json loop, its checkerboard replaced by the stream read along
              one focus concept: does it beat or settle? Focus = the true word, the riddle's
              answer, or a random word.

Riddle answers: does the head's lock name the riddle's answer, as often as Qwen does?
"""

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
import numpy as np
from tree import Tree
from head import Lockpick, Readings, random_reader, HEADLINE
import gnloop

NAMES = ("L7", "L14", "L21", "final")


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    if np.std(ra) == 0 or np.std(rb) == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def auc(pos, neg):
    """P(a random positive scores higher than a random negative), ties count half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def find(tree, Z, ZW, rng, max_ticks=60):
    rows = []
    for i in range(len(Z)):
        truth = int(np.argmax(ZW[i]))
        top5 = set(np.argsort(-ZW[i])[:5].tolist())
        h = Lockpick(tree).run(Z[i], max_ticks)
        g = Lockpick(tree, backtrack=False).run(Z[i], max_ticks)
        rows.append(dict(hit=h["word"] == truth, top5=h["word"] in top5, locked=h["word"] is not None,
                         reads=h["reads"], pulses=h["pulses"], ticks=h["ticks"], word=h["word"],
                         greedy=g["word"] == truth, greedy_reads=g["reads"],
                         random=random_reader(ZW[i], h["reads"], rng) == truth, truth=truth))
    return rows


def summarize(rows):
    a = {k: np.array([r[k] for r in rows], float) for k in ("hit", "top5", "locked", "reads", "pulses", "greedy", "greedy_reads", "random")}
    return dict(lockpick_top1=round(a["hit"].mean(), 3), lockpick_top5=round(a["top5"].mean(), 3),
                locked=round(a["locked"].mean(), 3), mean_reads=round(a["reads"].mean(), 1),
                mean_pulses=round(a["pulses"].mean(), 2), greedy_top1=round(a["greedy"].mean(), 3),
                greedy_reads=round(a["greedy_reads"].mean(), 1),
                random_same_reads_top1=round(a["random"].mean(), 3))


def track(tree, Z, ZW, streams, ticks_per_token):
    """Persistent head over each stream. Accuracy per token, pulse rate on changes vs no change."""
    on, reads, pulse_change, pulse_same = [], [], [], []
    for s in np.unique(streams):
        idx = np.where(streams == s)[0]
        h = Lockpick(tree)
        prev_truth = None
        for i in idx:
            p0, r0 = h.pulses, h.reads
            for _ in range(ticks_per_token):
                h.tick(Z[i])
            truth = int(np.argmax(ZW[i]))
            on.append(h.word == truth)
            reads.append(h.reads - r0)
            if prev_truth is not None:
                (pulse_change if truth != prev_truth else pulse_same).append(h.pulses > p0)
            prev_truth = truth
    return dict(on_true_word=round(float(np.mean(on)), 3), reads_per_token=round(float(np.mean(reads)), 1),
                pulse_rate_when_word_changes=round(float(np.mean(pulse_change)), 3) if pulse_change else None,
                pulse_rate_when_word_stays=round(float(np.mean(pulse_same)), 3) if pulse_same else None,
                share_of_tokens_where_word_changes=round(len(pulse_change) / max(1, len(pulse_change) + len(pulse_same)), 3))


def gn_listen(tree, Z, ZW, focus_words):
    rows = []
    for i, w in enumerate(focus_words):
        if w < 0:
            continue
        res = gnloop.listen(gnloop.curve(tree, Z[i], tree.leaf_of[w]))
        rows.append(res)
    if not rows:
        return dict(n=0)
    beats = np.array([r["beats"] for r in rows])
    period = np.array([r["period"] or 0 for r in rows])
    pulsing = beats > 0
    return dict(n=len(rows),
                share_pulsing=round(float(pulsing.mean()), 3),            # the controller switches regime: ECG-like beats
                share_settled=round(float(np.mean(period == 1)), 3),       # comes to rest
                share_cycling_without_beats=round(float(np.mean(~pulsing & (period > 1))), 3),
                median_period_when_pulsing=float(np.median(period[pulsing])) if pulsing.any() else None,
                mean_beats_per_600_ticks=round(float(beats.mean()), 2),
                share_flat_curve=round(float(np.mean([r["flat_curve"] for r in rows])), 3))


def main():
    p = argparse.ArgumentParser(description="Pulsating concept head exam")
    p.add_argument("--harvest", default="runs/harvest.npz")
    p.add_argument("--out", default=None)
    p.add_argument("--stream-positions", type=int, default=400)
    p.add_argument("--blur", default="box,soft")
    args = p.parse_args()
    t0 = time.time()
    H = dict(np.load(args.harvest, allow_pickle=False))
    words = [str(w) for w in H["words"]]
    tree = Tree(H["U"].astype(np.float32), words)
    print(f"bank {len(words)} words, tree {tree.size} nodes, depth {tree.max_depth} ({time.time() - t0:.0f}s)", flush=True)
    rng = np.random.default_rng(0)
    n_text = len(H["text_entropy"])
    pick = np.sort(rng.choice(n_text, min(args.stream_positions, n_text), replace=False))
    targets = H["riddle_target"]
    qwen_right = np.array([str(s).strip().lower() == str(a) for s, a in zip(H["riddle_top_str"], H["riddle_answer"])])

    report = dict(config=dict(created=datetime.now().isoformat(timespec="seconds"), bank=len(words), tree_nodes=tree.size,
                              tree_depth=tree.max_depth, branch=4, headline=dict(HEADLINE, blur="box"),
                              riddles=len(targets), stream_positions=len(pick), stream_tokens=n_text),
                  qwen=dict(riddles_right=int(qwen_right.sum()), riddles=len(qwen_right)),
                  layers={})
    # how well each tuned lens agrees with Qwen's own final reading (top word over the bank)
    fin = H["text_final"].astype(np.float32)
    for k in NAMES:
        report["layers"][k] = dict(lens_top1_agrees_with_final=round(float(np.mean(np.argmax(H[f"text_{k}"].astype(np.float32), 1) == np.argmax(fin, 1))), 3))

    for mode in args.blur.split(","):
        for k in NAMES:
            R = Readings(tree, H[f"cal_{k}"], mode)
            Zr = R.z(H[f"riddle_{k}"]); ZWr = R.word_z(Zr)
            Zt = R.z(H[f"text_{k}"]); ZWt = R.word_z(Zt)
            row = report["layers"][k].setdefault(mode, {})
            rr = find(tree, Zr, ZWr, rng)
            tr = find(tree, Zt[pick], ZWt[pick], rng)
            row["T1_find_riddles"] = summarize(rr)
            row["T1_find_stream"] = summarize(tr)
            ent = H["text_entropy"][pick]
            row["T2_spearman_pulses_vs_entropy"] = round(spearman([r["pulses"] for r in tr], ent), 3)
            row["T2_spearman_ticks_vs_entropy"] = round(spearman([r["ticks"] for r in tr], ent), 3)
            row["T2_auc_pulses_flag_qwen_wrong"] = round(auc([r["pulses"] for r, ok in zip(rr, qwen_right) if not ok],
                                                             [r["pulses"] for r, ok in zip(rr, qwen_right) if ok]), 3)
            locks = [r["word"] for r in rr]
            row["riddle_lock_is_answer"] = round(float(np.mean([w == t for w, t in zip(locks, targets) if t >= 0])), 3)
            row["riddle_truth_is_answer"] = round(float(np.mean([r["truth"] == t for r, t in zip(rr, targets) if t >= 0])), 3)
            row["T4_tracking"] = {f"{n}_ticks_per_token": track(tree, Zt, ZWt, H["text_stream"], n) for n in (1, 2, 4)}
            if mode == "box":
                truth = [int(np.argmax(z)) for z in ZWr]
                randw = rng.integers(0, len(words), len(truth))
                row["GN"] = dict(focus_true_word=gn_listen(tree, Zr, ZWr, truth),
                                 focus_riddle_answer=gn_listen(tree, Zr, ZWr, targets),
                                 focus_random_word=gn_listen(tree, Zr, ZWr, randw))
            f = row["T1_find_stream"]
            print(f"{mode:4s} {k:5s} riddles top1 {row['T1_find_riddles']['lockpick_top1']:.2f}  stream top1 {f['lockpick_top1']:.2f} "
                  f"(greedy {f['greedy_top1']:.2f}, random {f['random_same_reads_top1']:.2f}) reads {f['mean_reads']:.0f} of {len(words)}  "
                  f"pulses {f['mean_pulses']:.1f}  rho(pulses,entropy) {row['T2_spearman_pulses_vs_entropy']:+.2f}  "
                  f"lock=answer {row['riddle_lock_is_answer']:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    out = Path(args.out or f"runs/exam-{datetime.now():%Y%m%d-%H%M%S}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "exam_report.json").write_text(json.dumps(report, indent=1))
    print("wrote", out / "exam_report.json")


if __name__ == "__main__":
    main()
