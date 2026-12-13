# Third exam · what Qwen is doing versus what it is about

The second exam could not tell a story frame from repeated words: Qwen's continuations looped, so plain word matching did as well as the scanner. It also left one odd result. The football and cities passages, which had both turned into arithmetic word problems, were classified as each other for nearly every token. Was that shared numbers, or Qwen holding *what kind of thinking it is doing* apart from *what it is about*?

This harvest is built to answer that, and it saves the raw residual stream this time.

```powershell
cd D:\anttiluode\PulsatingConceptHead
git pull
python3.13 harvest_ops.py      # GPU, ~15 min -> runs\harvest_ops.npz (~250 MB, stays on your disk)
python3.13 ops_exam.py         # CPU, a few min -> runs\ops\summary.md and ops_report.json
```

Upload `runs\ops\summary.md` (and `ops_report.json` if you like).

## The harvest

| factor | levels |
|---|---|
| subject | bicycle, doctor, forest, music, kitchen, football |
| operation | calculate, recall, explain, plan |
| wording | two different templates per operation (a: "Let's work it out step by step", "I still remember", "Here is how", "so my plan is"; b: "Problem: … Solution:", "Years ago, when", "Why …? The reason is that", "Checklist for …") |
| seed | two independent continuations of each opening |

96 passages of 120 new tokens. Sampling at temperature 0.8, top-p 0.95, repetition penalty 1.15 and no repeated 4-grams, so looping can't hand over the answer. The 4-gram repeat rate is reported. Residuals at blocks 7, 14, 21 and the final normed state are stored in float16 at every position, plus the bank's unembedding rows for reading directions as words.

## What the exam measures

All scores use generated positions only, after 8 warm-up tokens. Hidden states can still attend to the prompt; the controls below are built around that.

**1. Operation, on a subject never seen.** Train a reader on template a of five subjects; test on the sixth subject, **template b**. Chance 25%. The cross-template score is primary: the reader has never seen the test wording, and the test subject is new. Same-template is reported beside it to show how much the instruction wording alone carries.

**2. Subject, on an operation never seen.** The mirror image. Chance 1/6.

Readers for both: `slow` (residual averaged with an 8-token half-life), `fast` (single position), `mean` (whole passage), `words` (tf-idf of the generated tokens so far) and `prompt_words` (the prompt's tokens only).

**3. Which opening wrote this?** Seed 0 of each of the 48 openings is the reference; seed 1 is the query. Chance about 2%. Since Qwen sees its own prompt, high accuracy is expected and says little. The interesting part is **where the errors go**:

- same operation, *other* wording: shares what it's doing, not the instruction text
- same operation, same wording: may just be the shared template words
- same subject
- neither

Random errors would land on each in proportion to how many wrong openings fall in it (10.6%, 10.6%, 12.8%, 63.8%; same subject and operation 2.1%).

**4. Slow directions.** Time-lagged component analysis, with **no labels**: whiten the stream (128 PCA dims, seed-0 passages), then find the directions whose reading at token t best predicts its reading at t+τ (τ = 1, 4, 16). Score their autocorrelation on the seed-1 passages, against 200 random directions and against the top-variance PCA directions. Only afterwards, labels ask what each slow direction carries (η²: share of its variance explained by operation, subject, template, passage). Each direction is read as words through a ridge lens to the final layer and the bank's unembedding, and shown with the six contexts where it reads highest.

## What would count

- **An operation code exists** if `slow` or `fast` beats chance on the cross-template, held-out-subject test *and* beats `words` and `prompt_words` there. Beating chance alone is not enough: calculate passages contain digits.
- **The football/cities confusion was about operation** if recognition errors land on *same operation, other wording* well above 10.6%, and more than on *same subject*.
- **A slow direction is a candidate for writing back** if its test autocorrelation at τ = 16 clearly exceeds the random p95 *and* the top-variance PCs, and its η² for operation or subject is high while its η² for template is low.

These are 96 passages from 48 openings written by me, one model and one checkpoint. Treat any positive result as a reason to steer, not as a finding.

## What the tiny random model shows

On `tiny.py` the exam runs end to end and gives the expected null: cross-template operation at or below chance, same-template high, all recognition errors on *same operation, same wording*, and slow directions no slower than the top PCs. The random model's states mostly remember the prompt, which is exactly the confound the cross-template split is there to catch.

## Result (13 December, `runs/ops/summary.md`)

- **The three slowest unlabeled directions are the operations.** At block 21, lag 16: test autocorrelation 0.91 / 0.87 / 0.80 against a random p95 of 0.24. Operation explains 75 / 53 / 46% of their variance, template wording 0–4%. Read as words: *feeling, suddenly* ↔ *units, total*; *angry, threw* ↔ *planning, ensure*; *motion, force* ↔ *tickets, nights*. Subject directions come next.
- **Operation on an unseen subject and wording:** slow state 93%, passage mean 96%, generated words 77%, prompt words 58% (chance 25%).
- **Subject on an unseen operation:** 35% at block 14, 71% at block 21, 81% final; words 35%. Operation settles earlier in depth than subject.
- **Recognition errors** land on same operation / other wording about 20% (random 10.6%), but word matching does too (24%); the largest error share is same wording (40%).
- The slow directions are nearly constant within a passage (passage η² ≈ 0.9). Held or inherited from the opening? Only an intervention tells.

## Fourth step · steering (`steer.py`)

```powershell
python3.13 steer.py            # GPU, ~10 min -> runs\steer\summary.md
```

Qwen writes from 12 plain openings ("My bicycle", "In the kitchen", two per subject, two seeds) while a unit direction × alpha × the median residual norm is added after block 14 at every position. Directions come from the harvest only: the three slow directions (both signs), the four operation means minus the grand mean, three random directions, and no push. Alpha 0.5 and 1.0.

The text is re-read by **unsteered** Qwen. Readers trained on the harvest give the operation and subject it looks like; also the share of digit tokens, a word-only operation reader, and unsteered NLL (what the push costs).

**What would count:** a slow direction moves the state reader *and* the word reader toward the operation its side favoured in the harvest, clearly beyond the random directions at the same alpha, while the subject is kept and NLL rises less than under random pushes. If `op:` means steer and slow directions don't, the slow directions were echoes, not handles. Function and task vectors already steer tasks in other work; what's new here is finding the handle by persistence alone.

Tests: `python3.13 -m pytest -q test_ops.py` (synthetic planted-operation fixture plus a tiny-model run; says nothing about real Qwen).

## Steering result (13 December, `runs/steer/summary.md`)

At block 14, strength 0.5, re-read by unsteered Qwen (24 texts per condition, baseline mixed: calculate 29%, recall 17%, explain 29%, plan 25%):

- slow0 toward its calculate side → 75% calculate (words alone 83%); toward its recall side → 88% recall.
- slow1 toward its plan side → 96% plan; slow2 toward its explain side → 100% explain.
- Random directions of the same size: no consistent shift (at most 46% to any one operation).
- Operation means (supervised) steer slightly more cleanly (96–100%) at a similar cost.
- Cost: unsteered surprise rises from 1.31 to 2.0–2.4 nats (random 1.5–1.8). At strength 1.0, subjects start breaking (62–79% kept). slow1's recall side and slow2's calculate side are weaker and mixed.

Directions found only by persistence are handles, nearly as good as directions found with labels.

## Fifth step · the frame loop (`frame_loop.py`)

```powershell
python3.13 frame_loop.py       # GPU, ~10 min -> runs\loop\summary.md
```

A head reads slow direction 0 after block 14 at every new token and writes back only what is needed. 200 new tokens from the same 12 plain openings, two seeds, aiming at calculate (+ side) and at recall (− side). The prompt is never pushed.

| controller | push |
|---|---|
| none | 0 |
| constant | 0.5 × median norm, every token |
| thermostat | 0.5 × gap to target in reading SDs, clipped to 0..0.5; nothing at or past target |
| same budget | constant push at the thermostat's own average strength |
| coupler | the archived ecg.json Homeostatic Coupler, unchanged; input = progress toward target × 4 (like four pixels), push = 0.5 × clip(output, 0, 1); pulses = its regime flips |

Read by unsteered Qwen: goal share in the first and second half, subject kept, NLL, mean push spent, and the head's own gap to target over time.

**What would count:** the thermostat keeps the goal share in the *second* half about as high as constant push, at lower NLL and lower spend, *and* beats same budget. Beating same budget is the point: it shows **when** the head pushes matters, not just how much. The coupler is exploratory; it was built to maximize variance, not to hold a target, so pulsing while holding the frame would be a bonus, not the expectation.

## Frame loop result (13 December, `runs/loop/summary.md`)

Aiming at recall, second half of 200 tokens: no push 17%, constant 100% (push 0.50, +0.95 nats), **thermostat 88% (push 0.15, +0.45 nats)**, same budget spread evenly 46% (push 0.15), and its gap to target *grows* (+0.61 → +0.94). When the head pushes matters, not only how much. Aiming at calculate the effect is weaker: thermostat 67%/75%, same budget 54%/71%, constant 88%; the thermostat reaches the frame faster (gap +0.26 at mid-passage vs +0.63), but late shares are close. Qwen already drifts toward word problems (42% with no push). The proportional thermostat settles about 0.2 SD short of target. The archived coupler in its ecg.json edge-of-chaos mode pulsed 1–2 times per passage but pushed near full strength, so it behaved like constant push.

## Sixth step · switching the frame on command (`switch_loop.py`)

```powershell
python3.13 switch_loop.py      # GPU, ~10 min -> runs\switch\summary.md
```

200 new tokens; the goal changes after 100: calculate → recall, and recall → calculate. Pushes are two-sided along slow direction 0.

| controller | push |
|---|---|
| none | 0 |
| constant | full push toward the current goal, sign flips at the switch |
| P | 0.5 × gap in reading SDs, clipped to ±0.5 |
| PI | P plus an integral (0.02 per SD per token, reset at the switch) to close the leftover gap |
| coupler | the archived Homeostatic Coupler in its own **regulate** mode: set point, dead zone 0.1, sigmoid correction, integral 0.01. The frame reading is expressed around its set point (1 SD = 0.25); push = 0.5 × clip(4 × (its wanted value − current value), ±1). Its saved `integral_state` (1.16, the drifting mean edge-of-chaos mode keeps) is reset to 0; nothing else changes. Its integral is not reset at the switch: the node doesn't know about goals. |

Re-read by unsteered Qwen in three windows: tokens 1–100 (first goal), 101–150 (just after the switch), 151–200 (late). The head's reading is shown as position: 1 = the harvest's calculate level, 0 = its recall level. Latency = tokens after the switch until the averaged position crosses 0.5.

**What would count:** PI or the coupler (a) holds the first goal before the switch about as well as constant push, (b) gets the second goal in the last 50 tokens about as well as constant push, (c) at clearly less push and lower surprise, and (d) closes the gap P leaves. Leftover first-goal share late is the cost of switching: inertia in Qwen's own frame.
