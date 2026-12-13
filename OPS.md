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

## Next, if something survives

Take the best operation direction (or slow direction) and add it to the residual during generation from a neutral, subject-only opening, at matched norm against a random direction and the other operations. Does a bicycle passage start calculating? That is the first test of something worth wiring into a head that writes back.

Tests: `python3.13 -m pytest -q test_ops.py` (synthetic planted-operation fixture plus a tiny-model run; says nothing about real Qwen).
