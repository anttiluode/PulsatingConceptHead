# Can temporal persistence identify steering directions in Qwen3-1.7B?

**Antti Luode · PulsatingConceptHead · 13 December 2026**  
Exploratory research note · Version 0.1 · [Code and protocol](OPS.md)

## Abstract

Can we find useful steering vectors by looking for features that change slowly as a language model writes? We generated 96 passages from a controlled grid of subjects, writing instructions and wordings. We ranked linear features of Qwen3-1.7B by lagged covariance without using class labels. At block 21, the three leading features had correlations of 0.91, 0.87 and 0.80 across 16 tokens on new samples from the same openings. At block 14, we independently fitted the features and added their associated activation patterns during generation from short subject cues. Opposite signs of the leading pattern shifted the share of passages classified as calculation from 29% to 75% and as recollection from 17% to 88%, respectively. Supervised class means generally steered more strongly. The results show that ranking features by persistence can yield useful interventions in this setting. Whether temporal order adds information beyond stable differences between passages remains open.

## 1. From a classification error to an experiment

An earlier [story scanner](FRAME.md) repeatedly confused football with cities. Both continuations had turned into arithmetic problems. That error suggested a question about the representation of a passage. Could the model carry information about the kind of writing separately from its subject?

The original errors were ambiguous. In a subsequent recognition test, 20% of errors joined passages with the same operation but different wording, against 24% for word matching. The motivating observation therefore supplies no independent evidence for an internal operation code.

We instead ask whether a feature selected for persistence can change the kind of continuation produced from a cue such as *My bicycle*. We call the four prompt conditions **operations** for convenience. A passage classified as recall may be invented autobiography. A passage classified as calculation may contain incorrect arithmetic. Our outcome measures resemblance to a writing mode.

## 2. Experiment

### 2.1 Data and splits

We crossed six subjects (bicycle, doctor, forest, music, kitchen and football) with four operations (calculate, recall, explain and plan), two wordings and two samples per opening. The [48 openings](harvest_ops.py) elicit distinct genres. Generation used up to 120 new tokens, temperature 0.8, top-p 0.95, repetition penalty 1.15 and a ban on repeated four-token sequences. We recorded residuals at zero-indexed blocks 7, 14 and 21 and the final normalized representation. Analysis uses generated positions, which still attend to the opening.

Three evaluations use different splits.

- **Feature discovery.** Fit on the first sample of every opening and measure persistence on the second. This tests resampling of familiar prompts.
- **Supervised recognition.** Train on wording A for five subjects and test on wording B for the sixth, rotating the held-out subject. This tests transfer of a trained reader.
- **Intervention.** Generate from 12 new short cues covering the same six subjects, with two sampling seeds per cue. Fit evaluation readers on the original 96 passages. The intervention samples are new, while discovery and evaluation share a definition of each genre.

### 2.2 Reading a feature and writing its associated pattern

At each block we center training residuals $h_t$ by their pooled mean $\mu$ and whiten their first 128 principal components to obtain $z_t$. For lag $\tau$, let $P$ contain all valid pairs of positions within a passage. We diagonalize

$$
C_\tau = \frac{1}{2|P|}\sum_{(i,j)\in P}
(z_i z_j^\top + z_j z_i^\top).
$$

For a leading unit eigenvector $u$, the feature is $f_t=u^\top z_t$. The [analysis](ops_exam.py) examines lags 1, 4 and 16. We report lag 16, also used for steering. Operation and subject labels enter only after fitting, to interpret the features and select targets. The design of the corpus itself uses labels.

The reading vector and the intervention differ. We estimate the residual pattern associated with a feature as $v=\operatorname{Cov}_{\mathrm{train}}(h,f)$. The [steering experiment](steer.py) applies

$$
h'_t=h_t+s\,\alpha\,r\,\frac{v}{\lVert v\rVert_2},
\qquad s\in\{-1,+1\},
$$

where $r$ is the median residual norm at that block. We interpret signs using the operation means of the feature. Both signs are tested. The constant intervention includes the prompt pass and generation of up to 80 tokens. Comparators include no intervention, three random vectors of equal norm and each operation's mean passage representation minus the grand mean.

We remove the intervention and run Qwen again on each cue and completion. A ridge classifier reads the mean final normalized state over generated tokens. This prevents the classifier from reading the injected vector directly. It still shares the generator's model family and the discovery corpus. We also evaluate a word-based classifier and mean unsteered negative log likelihood (NLL) in nats per generated token.

## 3. Results

### 3.1 Persistent features track prompt conditions

**Table 1.** Block 21, second sample from each opening. The last column gives the fraction of feature variance associated with grouping by operation. These are marginal associations.

| Feature in fitted order | Correlation at lag 16 | Operation η² |
|---|---:|---:|
| 0 | 0.91 | 0.75 |
| 1 | 0.87 | 0.53 |
| 2 | 0.80 | 0.46 |
| Random direction, 95th percentile of 200 | 0.24 | — |

The wording indicator accounted for 0–4% of feature variance. This comparison leaves open properties shared by both wordings of a genre, including tense, numerals and list structure. The random reference is descriptive. It does not account for selecting leading eigenvectors.

In the separate cross-subject, cross-wording test, supervised operation recognition reached 93% with exponentially smoothed full states (eight-token half-life), 96% with full passage means, 77% with cumulative generated words and 58% with prompt words. Chance is 25%. Online scores skip eight generated tokens and average accuracy within each passage before averaging passages. The passage mean has access to the entire completion. **The 93% score measures a full-state reader. Accuracy from the three slow features alone remains unmeasured here.**

### 3.2 Intervening on the patterns changes the text

**Table 2.** Selected signs of independently fitted block-14 patterns at $\alpha=0.5$. Each percentage is the share assigned to the named class among 24 continuations per condition. Feature indices describe the ranking within a block. Correspondence between blocks has yet to be tested.

| Pattern and target | No push | With push | Change in percentage points |
|---|---:|---:|---:|
| 0 toward calculate | 29% | 75% | +46 |
| 0 toward recall | 17% | 88% | +71 |
| 1 toward plan | 25% | 96% | +71 |
| 2 toward explain | 29% | 100% | +71 |

The two other signs, feature 1 toward recall and feature 2 toward calculate, produced weaker, mixed effects. The word reader classified 83% of the feature-0 calculation condition as calculation. The largest share for any class among the three random controls was 46% at this strength. Supervised operation means reached 96–100% target share.

The intervention has a cost. Mean NLL rose from 1.31 to approximately 2.0–2.4 for slow patterns, compared with 1.5–1.8 for random pushes. The slow patterns therefore missed the protocol's lower-surprise criterion against random directions. At strength 1.0, subject retention fell to 62–79%. NLL measures how surprising the generated text is to unsteered Qwen. It cannot establish fluency or correctness.

### 3.3 Feedback and switching

The [feedback experiment](frame_loop.py) measures feature 0 after block 14 before adding a correction, leaving the prompt untouched. For each target it applies half the positive shortfall in feature standard deviations, capped at 0.5 and oriented toward the target. A constant comparator uses the controller's mean coefficient across the condition.

**Table 3.** Share classified as recall in the second half of 200-token generations. Additional NLL is relative to unsteered generation.

| Intervention | Recall share | Mean coefficient magnitude | Additional NLL |
|---|---:|---:|---:|
| None | 17% | 0 | 0 |
| Constant | 100% | 0.50 | +0.95 |
| Feedback | 88% | 0.15 | +0.45 |
| Constant at matched mean | 46% | 0.15 | +0.25 |

For calculation, feedback and matched constant steering reached 75% and 71%, respectively. Matching the mean leaves peak amplitude, squared magnitude and timing uncontrolled. A useful follow-up would randomly reorder the exact coefficient sequence or replay it on a different continuation. The archived homeostatic coupler in its original configuration operated close to full strength.

In a [switching run](switch_loop.py), the target reversed halfway through generation. With proportional control, the new target was recognized in 8% of passages in the first 50-token window after the reversal, rising to 62% for calculate → recall and 50% for recall → calculate in the last window. These are window classifications. They cannot locate a transition within an individual passage. Prior text, cached activations and the reader's averaging window can all contribute to the delay.

## 4. Does token order matter?

The most consequential alternative explanation is that the estimator recovers differences among passages. Passage identity accounts for roughly 90% of variance in the reported slow features. To see the issue, consider a scalar feature in passage $p$,

$$
f_{p,t}=m_p+\epsilon_{p,t}.
$$

With equal passage lengths, independent zero-mean noise of common variance and a random passage offset independent of the noise, the pooled population correlation at any nonzero lag is

$$
\rho_\tau=\frac{\operatorname{Var}(m_p)}
{\operatorname{Var}(m_p)+\operatorname{Var}(\epsilon_{p,t})}.
$$

A 9:1 variance ratio gives 0.90 even when successive fluctuations are independent. This example illustrates an identifiability problem. It is not a fitted model of these data.

**The decisive first control is to shuffle the order of stored residuals independently within each training passage.** Preserve passage membership, refit the complete estimator, then compare its leading subspace and steering effects with the original on unchanged evaluation data. Repeat across permutations. Compare also with principal components of passage means and with features fitted after within-passage centering.

If shuffling preserves steering, passage-level structure may suffice for discovery. If ordered data reliably improve steering under matched selection and intervention budgets, that would support an additional role for temporal structure. Either outcome clarifies what the estimator exploits.

## 5. Scope and related work

[Slow feature analysis](https://pubmed.ncbi.nlm.nih.gov/11936959/) established slowness as an unsupervised learning objective. [Activation addition](https://arxiv.org/abs/2308.10248) established that residual interventions can change text generation. [Mechanistically Eliciting Latent Behaviors in Language Models](https://www.alignmentforum.org/posts/ioPnHKFyy4Cw2Gr2x) describes unsupervised steering optimized for changes at later layers. [Nguyen et al.](https://proceedings.iclr.cc/paper_files/paper/2026/hash/fa5617c176e76fee83f3f9947fdf9f3f-Abstract-Conference.html) develop feedback steering with proportional, integral and derivative terms. Here the selection criterion is lagged covariance across generated tokens. We make no priority claim.

This estimator operates directly on residuals. It requires neither a Jacobian lens nor a rotation across models. Repeated steering also leaves open whether a single intervention has a delayed causal effect. Persistence of a reading and delay of an effect are distinct measurements.

The results cover one checkpoint and a deliberately structured corpus. Two samples per cue give little information about variation across prompts. We report rounded descriptive results without treating tokens or paired completions as independent replications. A stronger test would fit on unrelated mixed text, freeze the feature selection rule, replicate in a second model, compare against variance-ranked steering and score task success independently of writing style.

## 6. Conclusion

In this controlled setting, a label-free ranking of residual features by persistence identified patterns that shifted how Qwen continued new subject cues. The strongest evidence is bidirectional steering with the leading block-14 pattern. The unresolved question is how much of that discovery depends on the order in which the model wrote the passage.

---

### Reproduction and provenance

Use the repository's [setup instructions](README.md) with Qwen/Qwen3-1.7B. Run the scripts in order from the repository root.

~~~powershell
python3.13 harvest_ops.py
python3.13 ops_exam.py
python3.13 steer.py
python3.13 frame_loop.py
python3.13 switch_loop.py
~~~

The harvest is local. The analysis scripts write summaries under `runs/ops`, `runs/steer`, `runs/loop` and `runs/switch`. Tables 1–3 summarize the project's [reported runs](OPS.md). The switching paragraph uses the investigator-supplied run summary. The underlying per-passage outputs were unavailable for independent reanalysis during drafting. No additional GPU run was performed for this note. AI assistants contributed to experiment development and manuscript preparation.
