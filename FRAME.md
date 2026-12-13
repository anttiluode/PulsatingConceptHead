# Can four readings follow a story?

The word after “was not” might change with every step while the story remains about fishing. We can test a narrower claim with the existing harvest. Can one continuation identify a different continuation of the same opening? The held set has eight openings, each sampled twice. Fishing is an illustration from the live scope, outside those eight.

Run from the repository root with the original harvest and environment.

```powershell
python3.13 frame_exam.py
start runs\frames\L21.html
```

Open final.html for the second replay. Share runs/frames/frame_report.json for analysis. HTML includes generated text. No model or network is needed for replay. Use --layers L21 for just the primary layer. Original exam.py, live.py and the archive are unchanged.

## Decide what would count

Primary test is **scan4 on L21, first continuation as reference**, scored against all 40,320 assignments of the eight query passages to reference labels. Under exchangeable matches the expected accuracy is 12.5%. Use the one-sided permutation p ≤ .05 as evidence of association on this sample. Earlier analyses already used these streams, so repeat on fresh prompts before generalizing. Reversing the folds is a robustness check using the same stories. Other comparisons are descriptive.

- If fast8 and slow8 both fail, suspect the representation or the task before redesigning the scanner.
- If slow8 beats fast8, check whether four measurements recover that advantage. If fixed slow4 matches scan4, adaptivity has yet to earn its keep.
- Compare tokens to see how far ordinary lexical repetition gets. Above chance alone cannot establish semantic abstraction. Prompt style, repetition and residual memory of the opening all count here.
- Compare switch and stay curves. A high score on stable passages can hide a delay in letting go.

## Measurement

Drop the first 16 saved positions of each stream, then exclude eight warm-up positions from accuracy. The hidden states still have causal access to their prompt. Standardize bank scores with calibration statistics. Average each reference continuation, subtract the mean of the eight prototypes and normalize each key. Score individual query rows relative to the same centre. Average accuracy within each passage first, then across passages. Both folds use distinct reference and query generations.

| Method | Measurements per token |
|---|---|
| fast8 / slow8 | All eight similarities, immediately or exponentially averaged with new weight 1/8 |
| fast4 / slow4 | Four signed differences of opposite keys (0 versus 4, etc.). A single linear reading per pair. Sign picks a side and magnitude picks a pair. |
| scan4 | Scan all eight over two ticks. Then recheck the leader and the three least recently visited rivals. Hold stale scores, updating each with retention (7/8) raised to elapsed ticks. |
| random4 | Project into four fixed random dimensions and compare with projected normalized prototypes, then smooth. |
| tokens | Smooth observed token matches to each reference token-frequency vector normalized to unit length. |

The four measurements are combinations of all 3,050 scores. The offline implementation starts with saved dense readings. These linear contrasts could be folded into lens weights. No speedup is measured. The scanner is independent of the ECG loop and does not change Qwen.

Switch test joins 16 already recorded states to the last 16 from another held passage. The stay control uses the actual preceding 16 from the same passage. Skip source passages too short for the control. Report accuracy at each of 16 subsequent ticks without resetting. These are synthetic cuts, not natural transitions or independent repetitions.

## Two checks on the old experiment

1. Rebuild the four-way tree from word correlations across calibration positions only. Compare the original tree on the same riddles, same box readings and 60-tick limit. Report greedy descent and the expected random hit rate for uniform sampling without replacement at the observed budget. Reads count simulated inspections. Target is the largest standardized reading, not the human answer.
2. Compare the riddle answer with the highest-scoring *other* word. Score a paired win as 1, a tie as 0.5. Compare raw z, z above 1, clipped sibling sum and a pulse on the recurring cycle only. An unresolved cycle after 4,000 ticks is counted separately. The original gnloop.listen may include startup transitions because find_cycle stops at first recurrence. On the cycle we include the wraparound transition.

The archived listener sees the same sequence of sibling groups for any two leaves with the same parent. With the same input and initialization their entire response tables coincide. This is a structural limit on word identification even with a perfect oscillator. The search slip markers, cycle beats and four-probe scanner are three separate measurements.

Run tests with python -m pytest -q test_frame.py. The fixture has deliberately separable synthetic streams. Its scores say nothing about real Qwen.
