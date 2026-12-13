"""Harvest: run Qwen3-1.7B once and save everything the head needs. GPU, about 10 minutes.

python harvest.py            writes runs/harvest.npz (about 120 MB, stays on your disk)

1. Concept bank: about 3000 common English words that are single Qwen tokens (from wordfreq,
   minus the 200 most common function words), plus every riddle answer.
2. Text: Qwen writes 64 short passages from 32 openings. 48 fit the lenses and set baselines;
   16 are held out as live streams for the head to follow.
3. Tuned lens per layer (blocks 7, 14, 21): a ridge regression from the block's residual state
   to Qwen's final normed state, so every word gets a reading at every layer:
       s_w(x) = u_w . (x A_L + b_L)
   At the final layer s_w is Qwen's own logit for the word.
4. Readings: word scores at each layer for calibration positions, held-out stream positions,
   and the 100 riddles; Qwen's next-token entropy and its answers.
"""

import argparse
import time
from pathlib import Path
import numpy as np
from riddles import riddle_list

MODEL = "Qwen/Qwen3-1.7B"
REV = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
LAYERS = (7, 14, 21)
NAMES = ("L7", "L14", "L21", "final")
OUT = Path(__file__).parent / "runs" / "harvest.npz"
N_BANK = 3000
FEWSHOT = (
    "Riddle: Find something that flies and has feathers.\nAnswer: the bird\n\n"
    "Riddle: Find what you sit on at a table.\nAnswer: the chair\n\n"
)
OPENINGS = [
    "The old fisherman pulled his boat onto the beach and", "In the kitchen, my grandmother was making",
    "The scientists opened the frozen box and found", "Every winter the village children would",
    "The best way to learn a new language is", "When the storm reached the harbour,",
    "The detective looked at the muddy footprints and", "My favourite animal at the zoo is",
    "To fix a flat bicycle tyre, first", "The castle on the hill had been empty since",
    "Deep in the forest, the little fox", "The teacher wrote a strange word on the board:",
    "At the market you can buy", "The spaceship slowly turned toward the red planet and",
    "Music has always helped me", "The farmer woke before sunrise because",
    "A good cup of coffee needs", "The museum's newest painting shows",
    "On the first day at the new job, she", "The river flooded the town, so the mayor",
    "Bees are important because", "The recipe calls for flour, sugar and",
    "The train was late again, and the passengers", "He opened the letter and his hands began to",
    "In the year 3000, cities will", "The dog ran across the field after",
    "Mountains are formed when", "The library was quiet except for",
    "Our football team finally", "The doctor listened to the patient's heart and",
    "Under the bed, I found", "Dear diary, today was the strangest day because",
]


class Qwen:
    def __init__(self, model=None, tok=None):
        import torch
        self.t = torch
        if model is None:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if dev == "cuda" else torch.float32
            print(MODEL, REV, dev, dtype, flush=True)
            tok = AutoTokenizer.from_pretrained(MODEL, revision=REV)
            model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REV, dtype=dtype, attn_implementation="sdpa").to(dev)
        self.model = model.eval().requires_grad_(False)
        self.tok = tok
        self.dev = next(model.parameters()).device
        self.pad = tok.eos_token_id if getattr(tok, "eos_token_id", None) is not None else 0

    def ids(self, text):
        return self.tok.encode(text, add_special_tokens=False)

    def forward(self, ids):
        """One sequence: residual after each block in LAYERS, final normed state, logits."""
        torch = self.t
        x = torch.tensor([ids], device=self.dev)
        with torch.no_grad():
            out = self.model(input_ids=x, output_hidden_states=True)
        hs = out.hidden_states  # embeddings, block 0 ... block n-2, final normed
        blocks = {L: hs[L + 1][0].float().cpu().numpy() for L in LAYERS}
        return blocks, hs[-1][0].float().cpu().numpy(), out.logits[0].float()

    def write(self, text, seed, n=120):
        torch = self.t
        torch.manual_seed(seed)
        x = torch.tensor([self.ids(text)], device=self.dev)
        out = self.model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, do_sample=True,
                                  temperature=0.8, top_p=0.95, pad_token_id=self.pad)
        return out[0].tolist()


def bank_words(qwen, extra, n=N_BANK):
    from wordfreq import top_n_list
    common = set(top_n_list("en", 200))
    words, seen = [], set()
    for w in list(extra) + top_n_list("en", 40000):
        if w in seen or not w.isalpha() or not w.islower() or not 3 <= len(w) <= 12:
            continue
        if w in common and w not in extra:
            continue
        ids = qwen.ids(" " + w)
        if len(ids) == 1:
            words.append(w)
            seen.add(w)
        if len(words) >= n + len(extra):
            break
    return words


def ridge(X, Y, lam=1e-2):
    """Y ~ X A + b, ridge on centred data, in float64."""
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = (X - mx).astype(np.float64), (Y - my).astype(np.float64)
    G = Xc.T @ Xc
    G[np.diag_indices_from(G)] += lam * np.trace(G) / len(G)
    A = np.linalg.solve(G, Xc.T @ Yc)
    return A.astype(np.float32), (my - mx @ A).astype(np.float32)


def entropy(logits):
    p = logits.float().softmax(-1)
    return (-(p * p.clamp_min(1e-12).log()).sum(-1)).cpu().numpy()


def harvest(qwen, n_new=120, out=OUT, log=print, n_bank=N_BANK):
    t0 = time.time()
    pairs = riddle_list()
    targets = sorted({t for t, _ in pairs})
    words = bank_words(qwen, targets, n_bank)
    tok_of = np.array([qwen.ids(" " + w)[0] for w in words])
    log(f"bank: {len(words)} words", flush=True)

    streams = []
    for i, text in enumerate(OPENINGS):
        for s in (0, 1):
            streams.append(qwen.write(text, seed=1000 * s + i, n=n_new))
    log(f"wrote {len(streams)} passages ({time.time() - t0:.0f}s)", flush=True)
    fit, held = streams[:48], streams[48:]

    U = qwen.model.lm_head.weight[tok_of].float().cpu().numpy()  # (N, d)
    Xs = {L: [] for L in LAYERS}
    Ys = []
    for ids in fit:
        blocks, final, _ = qwen.forward(ids)
        for L in LAYERS:
            Xs[L].append(blocks[L][2:])
        Ys.append(final[2:])
    Y = np.concatenate(Ys)
    lens = {L: ridge(np.concatenate(Xs[L]), Y) for L in LAYERS}
    log(f"lens fit on {len(Y)} positions ({time.time() - t0:.0f}s)", flush=True)

    def score_all(blocks, final):
        out = {f"L{L}": (blocks[L] @ lens[L][0] + lens[L][1]) @ U.T for L in LAYERS}
        out["final"] = final @ U.T
        return out

    rng = np.random.default_rng(0)
    data = {}
    # calibration: baselines, from the fit passages
    cal = {k: [] for k in NAMES}
    for ids in fit:
        blocks, final, _ = qwen.forward(ids)
        S = score_all(blocks, final)
        keep = rng.choice(np.arange(2, len(ids)), size=min(25, len(ids) - 2), replace=False)
        for k in NAMES:
            cal[k].append(S[k][keep])
    for k in NAMES:
        data[f"cal_{k}"] = np.concatenate(cal[k]).astype(np.float16)

    # held-out streams: every position, with what Qwen predicts next and how unsure it is
    st = {k: [] for k in NAMES}
    st_ent, st_top, st_id, st_stream = [], [], [], []
    for j, ids in enumerate(held):
        blocks, final, logits = qwen.forward(ids)
        S = score_all(blocks, final)
        for k in NAMES:
            st[k].append(S[k][2:])
        st_ent.append(entropy(logits[2:]))
        st_top.append(logits[2:].argmax(-1).cpu().numpy())
        st_id.append(np.array(ids[2:]))
        st_stream.append(np.full(len(ids) - 2, j))
    for k in NAMES:
        data[f"text_{k}"] = np.concatenate(st[k]).astype(np.float16)
    data["text_entropy"] = np.concatenate(st_ent).astype(np.float32)
    data["text_next_top"] = np.concatenate(st_top)
    data["text_token"] = np.concatenate(st_id)
    data["text_stream"] = np.concatenate(st_stream)
    data["text_token_str"] = np.array([qwen.tok.decode([int(i)]) for i in data["text_token"]])

    # riddles: the slot where Qwen names the answer
    rid = {k: [] for k in NAMES}
    r_ent, r_top, r_target = [], [], []
    for target, riddle in pairs:
        ids = qwen.ids(FEWSHOT + f"Riddle: {riddle}\nAnswer: the")
        blocks, final, logits = qwen.forward(ids)
        S = score_all({L: blocks[L][-1:] for L in LAYERS}, final[-1:])
        for k in NAMES:
            rid[k].append(S[k][0])
        r_ent.append(float(entropy(logits[-1:])[0]))
        r_top.append(int(logits[-1].argmax()))
        r_target.append(words.index(target) if target in words else -1)
    for k in NAMES:
        data[f"riddle_{k}"] = np.stack(rid[k]).astype(np.float16)
    data["riddle_entropy"] = np.array(r_ent, dtype=np.float32)
    data["riddle_top_token"] = np.array(r_top)
    data["riddle_top_str"] = np.array([qwen.tok.decode([t]) for t in r_top])
    data["riddle_target"] = np.array(r_target)
    data["riddle_text"] = np.array([r for _, r in pairs])
    data["riddle_answer"] = np.array([t for t, _ in pairs])

    data["words"] = np.array(words)
    data["word_token"] = tok_of
    data["U"] = U.astype(np.float16)
    for L in LAYERS:
        data[f"lensA_L{L}"] = lens[L][0].astype(np.float16)
        data[f"lensb_L{L}"] = lens[L][1]
    data["layers"] = np.array(LAYERS)
    out.parent.mkdir(exist_ok=True)
    np.savez(out, **data)
    log(f"wrote {out} ({out.stat().st_size / 1e6:.0f} MB, {time.time() - t0:.0f}s)", flush=True)
    return data


def main():
    p = argparse.ArgumentParser(description="Harvest Qwen readings for the head")
    p.add_argument("--new-tokens", type=int, default=120)
    args = p.parse_args()
    harvest(Qwen(), n_new=args.new_tokens)


if __name__ == "__main__":
    main()
