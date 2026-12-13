# PulsatingConceptHead

**[Read the paper · Can temporal persistence identify steering directions in Qwen3-1.7B?](PAPER.md)**  
Exploratory research note · 13 December 2026

We ranked residual features by how well they persisted across 16 tokens, without giving the estimator operation labels. Adding opposite signs of the leading block-14 pattern shifted short continuations toward calculation (29% → 75%) or recollection (17% → 88%), as classified by an unsteered reader. The paper covers the controls, the cost of steering and a proposed test of whether token order matters.


**A lockpick over Qwen's residual stream, with the original ecg.json loop listening.**

![pic](pic.png)

## Third exam · what Qwen is doing versus what it is about

`python3.13 harvest_ops.py` (GPU, ~15 min) writes 96 non-looping passages crossing 6 subjects × 4 operations × 2 wordings, and saves the raw residual stream. `python3.13 ops_exam.py` (CPU) asks whether Qwen carries the operation (calculate, recall, explain, plan) on a subject and wording it never saw, where its recognition errors go, and which directions in the stream stay slow without being told any labels. [Protocol, results and decision rules](OPS.md). The three leading block-21 features were strongly associated with the four writing conditions. `python3.13 steer.py` (GPU, ~10 min) tests patterns fitted separately at block 14 on plain openings.

## Second exam · can four readings follow a story?

Run `python3.13 frame_exam.py` with the existing `runs/harvest.npz`. Open `runs/frames/L21.html` to replay the scanner alongside fast and slow readings. [Protocol, controls and interpretation](FRAME.md) cover the story switch, co-activation tree and stricter test of the original loop.

## Where this comes from

In ecg.json two nodes probed one picture: **Image → Vector** saw the whole checkerboard, and the
**Vector Splitter** fed four of its samples back to the **Homeostatic Coupler**, whose output
set the checkerboard's square size. The causal reduction
([GeometricNeuronOriginReview](https://github.com/anttiluode/GeometricNeuronOriginReview))
showed the picture was only ever one curve r = F(q), and the loop beats every 59 ticks because
it forgets its last beat.

The checkerboard was an accident, a stand-in for a richer surface. Here the surface is Qwen's
residual stream, and two things listen to it.

1. **The lockpick** (`head.py`). It holds a place in a concept tree and reads four probes at a
   time, like the splitter's four taps. Each probe is a group of concept directions, coarse to
   fine ("tool…", then "cutting tool…", then "knife"): the Rakeisuus result that the average of
   siblings behaves like their category, used as a search path. When one child reads clearly
   above its usual level, it moves the pick in. When nothing does, it **slips: a pulse**, and
   backs up. When a single word stands clear, the lock opens and it **goes quiet**. While
   locked, it expects the word to keep reading about as strongly as when it opened. When the
   stream moves on and that expectation fails, it pulses again.
2. **The original loop** (`gnloop.py`). The archived coupler, its 50-sample window, its
   edge-of-chaos switch and the four-tick pipeline are imported unchanged from `origin/` (still
   59 ticks on the checkerboard; a test checks it). Only the curve is replaced. The square size
   q now sets **grain**: big squares read coarse groups, small squares read single words, and
   q ≥ 64 is blind, as the original sensor was. At each grain, the four taps are the four
   sibling groups on the path to the lockpick's focus. So the loop listens to the stream
   along whatever the pick is holding, and beats or settles depending on what it hears.

**Probes and blur.** A word's reading at layer L is s_w(x) = u_w · (x A_L + b_L), a tuned lens
fit per layer. A group's reading is a weighted average of its words' readings, which is also a
single direction in the residual stream. Two weightings:

- **box:** the group's own members, equally.
- **soft (ephaptic):** every word in the bank, weighted by exp(cos/τ) around the group's
  centre, with τ set so the blur spreads over about as many words as the group holds.
  Neighbouring groups bleed into each other.

Every reading is a z-score against its own usual level, measured on calibration text.

## Run it

```powershell
cd D:\anttiluode
git clone https://github.com/anttiluode/PulsatingConceptHead
cd PulsatingConceptHead
python3.13 -m pip install -r requirements.txt
python3.13 harvest.py      # GPU, ~10 min: concept bank, tuned lenses, Qwen's readings -> runs\harvest.npz
python3.13 exam.py         # CPU, a few min: -> runs\exam-<time>\exam_report.json
python3.13 live.py         # watch it while Qwen writes (L: layer, +/-: ticks per token, ENTER: new prompt)
```

`harvest.npz` is about 120 MB and stays on your disk; `exam_report.json` is the small file to upload.

## What the exam measures

**Truth** at a position and layer is the word reading furthest above its usual level, found
by reading all ~3000 words. That is what the head tries to find with a few dozen reads.

| test | question |
|---|---|
| T1 find | 100 riddles and 400 positions in held-out text: does the lock land on the true word? Reads and pulses used, against greedy descent (no backtracking, no pulses) and random reading with the same read budget |
| T2 certainty | Does it pulse more when Qwen is unsure? Spearman correlation of pulses with Qwen's next-token entropy; AUC of pulses for flagging riddles Qwen gets wrong |
| T3 depth | All of the above at blocks 7, 14, 21 and the final layer: where does the lock open? |
| T4 tracking | The head follows each passage token by token (1, 2 or 4 ticks per token), keeping its lock. How often is it on the true word? Does it pulse more when the true word changes than when it stays? |
| GN | Does the original loop beat or settle, listening along the true word, the riddle's answer, or a random word? |
| riddle answers | Does the lock name the riddle's answer? |

The head's settings (θ = 1, margin 0.25, keep 0.5, box blur) were fixed before any real-Qwen run.

## Early tests on synthetic data and a random model

- **Synthetic bank, 2048 words in themes and topics, a planted word plus noise:** the lockpick
  finds the strongest word 76% of the time in about 25 reads. Greedy descent gets 69%;
  random reading with the same 25 reads gets 1%. At twice the signal it's 94% in 24 reads.
- **It pulses where the thought changes:** on a synthetic stream that switches words, it slips
  right at each switch and stays quiet while the word holds (a test).
- **The loop needs something under the pick:** a flat stream stops the beat, as clamping the
  feedback did in the original (a test).
- **The tiny random Qwen:** the whole pipeline runs, and its numbers are near chance. One
  warning for reading the real report: even this random model shows pulses correlating with
  entropy at about +0.2 to +0.3. Only a clearly larger value on Qwen means the pulse is
  reading Qwen's certainty and not something generic, such as the state's size.

For subsequent experiments on Qwen3-1.7B, see the [operation and steering results](OPS.md).

## Honest notes

- Offline, all probe readings are computed at once for speed. Only the ones the head asks for
  count as reads. Live, a probe is one dot product with the residual stream.
- "Truth" means "most above usual", not "what Qwen will say". At the final layer the report
  also checks the lock against Qwen's riddle answers and the riddles' true answers.
- The ecg.json loop's 59-tick clock has no natural relation to token time or to depth. Here it
  runs four loop ticks per head tick, matching its own pipeline. Whether its beats carry
  information beyond the lockpick's own pulses is exactly what the GN row tests.

## Files

| file | what |
|---|---|
| `origin/` | ecg.json, the archived nodes and the causal-reduction harness, byte for byte from GeometricNeuronOriginReview |
| `tree.py` | the concept tree (4 children per node), box and ephaptic (soft) probes |
| `head.py` | the lockpick |
| `gnloop.py` | the original loop with the stream as its surface |
| `harvest.py` | GPU: bank, lenses, readings |
| `exam.py` | CPU: T1–T4, GN, riddle answers |
| `live.py` | the scope |
| `synthetic.py`, `tiny.py` | a synthetic bank and a tiny random Qwen for tests |
