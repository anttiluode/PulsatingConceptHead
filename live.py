"""Live: watch the pulsating concept head pick at Qwen's stream while Qwen writes.

python live.py                         needs runs/harvest.npz (python harvest.py) and the GPU
python live.py --layer L21 --prompt "The old fisherman pulled his boat onto the beach and"
python live.py --shot frame.png        save one frame and exit (no window needed)

What you see
  left     Qwen writing, one token at a time. The current token is highlighted.
  the pick the head's path down the concept tree (coarse to fine), the four taps it is reading
           now (z-scores: how far above usual), and what it just did: DESCEND, SLIP (a pulse),
           LOCK, HOLD. The big word is its lock.
  scope    the original ecg.json loop, listening to the stream along the head's focus: its
           input r (cyan), its output u (green), red where it damps, green where it excites.
           White marks are the head's pulses.
  check    what reading every word in the bank would say (top 3), to judge the head honestly.

Keys: SPACE pause   L next layer   + / - head ticks per token   ENTER type a new prompt   ESC quit
"""

import argparse
import os
import numpy as np
from tree import Tree
from head import Lockpick, Readings
import gnloop
from harvest import Qwen, OUT

W, H = 1280, 800
INK, DIM = (230, 234, 226), (130, 140, 134)
EVENT_COLORS = {"descend": (120, 200, 255), "slip": (255, 120, 110), "lock": (130, 240, 150),
                "hold": (110, 170, 120), "start": DIM}
LAYERS = ("L7", "L14", "L21", "final")


class Mind:
    """Qwen generating one token at a time, with word readings at every layer for each token."""

    def __init__(self, qwen, data):
        torch = qwen.t
        self.q, self.t = qwen, torch
        U = torch.tensor(data["U"].astype(np.float32), device=qwen.dev)
        self.read = {"final": (U.T, None)}
        for L in data["layers"]:
            A = torch.tensor(data[f"lensA_L{L}"].astype(np.float32), device=qwen.dev)
            b = torch.tensor(data[f"lensb_L{L}"], device=qwen.dev)
            self.read[f"L{L}"] = (A @ U.T, b @ U.T, int(L))
        self.past, self.ids = None, []

    def start(self, prompt):
        self.past, self.ids = None, self.q.ids(prompt)
        return self.step(self.ids)

    def step(self, new_ids):
        torch = self.t
        x = torch.tensor([new_ids], device=self.q.dev)
        with torch.no_grad():
            out = self.q.model(input_ids=x, past_key_values=self.past, use_cache=True, output_hidden_states=True)
        self.past = out.past_key_values
        hs = out.hidden_states
        scores = {}
        for name, r in self.read.items():
            if name == "final":
                scores[name] = (hs[-1][0, -1].float() @ r[0]).cpu().numpy()
            else:
                scores[name] = (hs[r[2] + 1][0, -1].float() @ r[0] + r[1]).cpu().numpy()
        logits = out.logits[0, -1].float() / 0.8
        p = logits.softmax(-1)
        sp, si = p.sort(descending=True)
        keep = sp.cumsum(0) - sp < 0.95
        nxt = int(si[keep][torch.multinomial(sp[keep] / sp[keep].sum(), 1)])
        return scores, nxt


class Scope:
    def __init__(self, args):
        import pygame as pg
        self.pg, self.args = pg, args
        pg.init()
        self.screen = pg.Surface((W, H)) if args.shot else pg.display.set_mode((W, H))
        pg.display.set_caption("Pulsating Concept Head")
        F = lambda n, b=False: pg.font.SysFont("dejavusans,arial", n, bold=b)
        self.f_title, self.f_big, self.f, self.f_small, self.f_tiny = F(28, True), F(40, True), F(17), F(14), F(12)
        data = dict(np.load(args.harvest, allow_pickle=False))
        self.words = [str(w) for w in data["words"]]
        self.tree = Tree(data["U"].astype(np.float32), self.words)
        self.readings = {k: Readings(self.tree, data[f"cal_{k}"]) for k in LAYERS}
        self.mind = Mind(args.qwen or Qwen(), data)
        self.layer = args.layer
        self.ticks_per_token = args.ticks
        self.typing, self.typed, self.paused = False, "", False
        self.new_prompt(args.prompt)

    # ------------------------------------------------------------- running
    def new_prompt(self, prompt):
        self.prompt = prompt
        self.text = []  # (token string, z dict)
        self.head = Lockpick(self.tree)
        self.gn = gnloop.LiveLoop()
        self.pulse_marks = []
        self.scores, self.next_id = self.mind.start(prompt)
        self.pending, self.ticks_left, self.clock = None, self.ticks_per_token, 0.0
        self.z = self.readings[self.layer].z(self.scores[self.layer])
        self.n_tokens = 0

    def focus(self):
        return self.head.locked if self.head.locked is not None else self.head.node

    def head_tick(self):
        before = self.head.pulses
        self.head.tick(self.z)
        if self.head.pulses > before:
            self.pulse_marks.append(len(self.gn.history))
        table = gnloop.curve(self.tree, self.z, self.focus())
        for _ in range(4):  # the original pipeline is four ticks long
            self.gn.step(table)

    def next_token(self):
        if self.n_tokens >= self.args.max_tokens or self.next_id == self.mind.q.pad:
            return
        tok = self.mind.q.tok.decode([self.next_id])
        self.text.append(tok)
        self.n_tokens += 1
        self.scores, self.next_id = self.mind.step([self.next_id])
        self.z = self.readings[self.layer].z(self.scores[self.layer])
        self.ticks_left = self.ticks_per_token

    def update(self, dt):
        if self.paused or self.typing:
            return
        self.clock += dt
        if self.clock < self.args.tick_seconds:
            return
        self.clock = 0.0
        if self.ticks_left > 0:
            self.head_tick()
            self.ticks_left -= 1
        else:
            self.next_token()

    # ------------------------------------------------------------- drawing
    def text_at(self, s, x, y, font=None, color=INK):
        img = (font or self.f).render(s, True, color)
        self.screen.blit(img, (x, y))
        return img.get_width()

    def draw_stream(self):
        x0, y0, width = 20, 120, 560
        self.text_at("QWEN WRITES", x0, 88, self.f_small, DIM)
        x, y = x0, y0
        pieces = [(self.prompt, False)] + [(t, i == len(self.text) - 1) for i, t in enumerate(self.text)]
        for i, (piece, current) in enumerate(pieces):
            for k, part in enumerate(piece.split("\n")):
                if k:
                    x, y = x0, y + 22
                for word in part.replace(" ", " \0").split("\0"):
                    if not word:
                        continue
                    w = self.f.size(word)[0]
                    if x + w > x0 + width:
                        x, y = x0, y + 22
                    col = (255, 225, 120) if current else (INK if i else DIM)
                    if current:
                        self.pg.draw.rect(self.screen, (70, 60, 30), (x - 2, y, w + 4, 21), border_radius=4)
                    self.text_at(word, x, y, self.f, col)
                    x += w
            if y > H - 60:
                break

    def draw_pick(self):
        pg, t, h = self.pg, self.tree, self.head
        x0, y0 = 620, 88
        self.text_at(f"THE PICK  ·  layer {self.layer}  ·  {self.ticks_per_token} ticks per token", x0, y0, self.f_small, DIM)
        path = t.path(self.focus())
        crumbs = " › ".join(t.label[n].rstrip("…") for n in path[1:]) or "everything"
        y = y0 + 24
        for line in self._wrap(crumbs, self.f, 640)[-2:]:
            self.text_at(line, x0, y, self.f, INK)
            y += 22
        ev = h.event.upper()
        self.text_at(ev, x0, y + 6, self.f_big, EVENT_COLORS.get(h.event, INK))
        word = self.words[h.word] if h.word is not None else "…"
        self.text_at(word, x0 + 260, y + 6, self.f_big, (255, 230, 130) if h.word is not None else DIM)
        y += 66
        bw = 150
        for i, (node, z) in enumerate(h.last_taps[:4]):
            bx = x0 + i * (bw + 10)
            pg.draw.rect(self.screen, (40, 46, 44), (bx, y, bw, 110), border_radius=6)
            hgt = int(min(1.0, max(0.0, z / 6.0)) * 96)
            col = (110, 230, 140) if z > h.theta else (200, 110, 110)
            pg.draw.rect(self.screen, col, (bx + 10, y + 104 - hgt, bw - 20, hgt), border_radius=4)
            self.text_at(f"{z:+.1f}", bx + 8, y + 4, self.f_small, INK)
            self.text_at(t.label[node][:16], bx + 8, y + 112, self.f_small, INK)
        self.text_at(f"reads so far {h.reads}   pulses {h.pulses}   bank {len(self.words)} words", x0, y + 136, self.f_tiny, DIM)

    def draw_scope(self):
        pg = self.pg
        x0, y0, w, hgt = 620, 400, 640, 260
        pg.draw.rect(self.screen, (20, 26, 24), (x0, y0, w, hgt))
        self.text_at("THE ORIGINAL LOOP, LISTENING ALONG THE FOCUS", x0, y0 - 22, self.f_small, DIM)
        hist = self.gn.history[-w // 2:]
        if len(hist) > 1:
            start = len(self.gn.history) - len(hist)
            for i, (r, u, regime, q) in enumerate(hist):
                col = (60, 30, 30) if regime < 0 else (30, 70, 40)
                pg.draw.line(self.screen, col, (x0 + 2 * i, y0), (x0 + 2 * i, y0 + hgt), 2)
            def yv(v, lo, hi):
                return y0 + hgt - 8 - (v - lo) / (hi - lo) * (hgt - 16)
            pts_u = [(x0 + 2 * i, yv(u, -0.5, 1.7)) for i, (r, u, g, q) in enumerate(hist)]
            pts_r = [(x0 + 2 * i, yv(r, 0, 4.2)) for i, (r, u, g, q) in enumerate(hist)]
            pg.draw.lines(self.screen, (90, 200, 220), False, pts_r, 1)
            pg.draw.lines(self.screen, (130, 250, 150), False, pts_u, 2)
            for m in self.pulse_marks:
                if m >= start:
                    xm = x0 + 2 * (m - start)
                    pg.draw.line(self.screen, (255, 255, 255), (xm, y0), (xm, y0 + 14), 3)
            r, u, regime, q = hist[-1]
            d = gnloop.depth_of_q(q, len(self.tree.path(self.focus())) - 1)
            state = "EXCITING" if regime > 0 else "DAMPING"
            self.text_at(f"{state}   u {u:+.2f}   square size q {q}   grain depth {d}", x0 + 6, y0 + hgt + 6, self.f_small,
                         (130, 240, 150) if regime > 0 else (240, 130, 130))

    def draw_check(self):
        zw = self.readings[self.layer].word_z(self.z)
        top = np.argsort(-zw)[:3]
        txt = "  ".join(f"{self.words[i]} {zw[i]:+.1f}" for i in top)
        self.text_at(f"full read (all {len(self.words)} words): {txt}", 620, H - 70, self.f_small, DIM)

    def _wrap(self, s, font, width):
        out, line = [], ""
        for w in s.split(" "):
            test = (line + " " + w).strip()
            if font.size(test)[0] > width and line:
                out.append(line)
                line = w
            else:
                line = test
        return out + [line]

    def draw(self):
        self.screen.fill((12, 16, 18))
        self.text_at("PULSATING CONCEPT HEAD", 20, 20, self.f_title, (255, 222, 120))
        if self.typing:
            self.text_at(f"new prompt: {self.typed}_", 20, 56, self.f, (255, 230, 130))
        else:
            self.text_at("a lockpick over Qwen's residual stream, with the ecg.json loop listening", 20, 58, self.f_small, DIM)
        self.draw_stream()
        self.draw_pick()
        self.draw_scope()
        self.draw_check()
        self.text_at("SPACE pause   L layer   +/- ticks per token   ENTER new prompt   ESC quit", 620, H - 34, self.f_tiny, DIM)

    def handle(self, ev):
        pg = self.pg
        if ev.type == pg.QUIT:
            return False
        if ev.type != pg.KEYDOWN:
            return True
        if self.typing:
            if ev.key == pg.K_RETURN and self.typed.strip():
                self.typing = False
                self.new_prompt(self.typed.strip())
            elif ev.key == pg.K_ESCAPE:
                self.typing = False
            elif ev.key == pg.K_BACKSPACE:
                self.typed = self.typed[:-1]
            elif ev.unicode and ev.unicode.isprintable():
                self.typed += ev.unicode
            return True
        if ev.key == pg.K_ESCAPE:
            return False
        if ev.key == pg.K_SPACE:
            self.paused = not self.paused
        elif ev.key == pg.K_RETURN:
            self.typing, self.typed = True, ""
        elif ev.key == pg.K_l:
            self.layer = LAYERS[(LAYERS.index(self.layer) + 1) % len(LAYERS)]
            self.z = self.readings[self.layer].z(self.scores[self.layer])
            self.head = Lockpick(self.tree)
        elif ev.key in (pg.K_PLUS, pg.K_EQUALS, pg.K_KP_PLUS):
            self.ticks_per_token = min(12, self.ticks_per_token + 1)
        elif ev.key in (pg.K_MINUS, pg.K_KP_MINUS):
            self.ticks_per_token = max(1, self.ticks_per_token - 1)
        return True

    def run(self):
        pg = self.pg
        if self.args.shot:
            for _ in range(self.args.frames):
                self.update(self.args.tick_seconds + 1e-6)
            self.draw()
            pg.image.save(self.screen, self.args.shot)
            print("saved", self.args.shot)
            return
        clock = pg.time.Clock()
        running = True
        while running:
            dt = clock.tick(60) / 1000
            for ev in pg.event.get():
                running = self.handle(ev) and running
            self.update(dt)
            self.draw()
            pg.display.flip()


def main():
    p = argparse.ArgumentParser(description="Pulsating concept head, live")
    p.add_argument("--harvest", default=str(OUT))
    p.add_argument("--layer", default="L21", choices=LAYERS)
    p.add_argument("--prompt", default="The old fisherman pulled his boat onto the beach and")
    p.add_argument("--ticks", type=int, default=4, help="head ticks per token")
    p.add_argument("--tick-seconds", type=float, default=0.12)
    p.add_argument("--max-tokens", type=int, default=200)
    p.add_argument("--shot", default=None)
    p.add_argument("--frames", type=int, default=120)
    args = p.parse_args()
    args.qwen = None
    if args.shot:
        os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    Scope(args).run()


if __name__ == "__main__":
    main()
