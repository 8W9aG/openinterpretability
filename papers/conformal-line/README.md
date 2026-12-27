# What error rate does the review's firing line imply? A conformal line for 784 explained neuron poles

The review counts a test prompt as firing a pole when its peak reaches a quarter of the pole's maximum, the same share in every model. On held-out corpus text, that fixed line fires a median 23.1% of the time in Pythia-70m and 0.7% in Qwen2.5-1.5B. A split-conformal line set for a 5% error rate fires about 5% of the time in all four models, and 451 of 784 explanations still pass both pass thresholds. On the second model's test prompts, however, quiet prompts fire 26.2% of the time in Qwen2.5-1.5B and 3.1% in Pythia-70m, because adversarial prompts are not drawn from the corpus. Splitting by document keeps median coverage at 0.950, but 95 of 784 poles fall below the exchangeable band, against 21 by window. To bound false passes directly, conformal risk control cannot choose both pass thresholds freely because it needs one scalar parameter. Learn then Test can choose both on a finite grid, but it requires independent, identically distributed explanations known to be wrong. At $\alpha = 0.05$ and $\delta = 0.10$, that requires at least 45 to 135 with zero false passes, and 285 to 387 on a two-dimensional grid at a 2% false-pass rate.

**Status:** Published 2026-12-21. Changes since are in the addenda at the end.

## Introduction

Following Cammarata (2026), a *pole* is one sign of a neuron's activation. Our adversarial review decides whether an explanation of a pole holds by testing it on test prompts. A second model writes hard negatives, which the explanation predicts leave the pole quiet, and positive test prompts, which it predicts fire the pole. A test prompt fires the pole when its peak strength reaches a quarter of the pole's recorded maximum, which we call the *firing line*. The explanation passes when at least 80% of hard negatives stay quiet and at least 60% of positive test prompts fire. We call such an explanation, and its pole, *passing*.

That line is one share of the maximum for every pole and every model. It states no error rate. A pole whose maximum is far above its usual activity gets a line that ordinary text almost never reaches. A pole whose maximum is close to its bulk gets a line that ordinary text reaches often. So the same 0.80 specificity threshold may be easy for one pole and hard for another.

Conformal prediction sets a threshold from held-out data, with a guarantee on its error rate that needs no model of the data (Angelopoulos & Bates, 2021). This paper gives each passing pole a conformal line. Its contributions are the answers to three questions:

1. **What error rate does the fixed line imply?** On held-out corpus text, the median pole fires on 23.1% of windows in Pythia-70m, 11.1% in GPT-2, 1.6% in Qwen2.5-0.5B and 0.7% in Qwen2.5-1.5B (Table 1). *Limit:* one corpus, and windows rather than test prompts.
2. **Does the conformal line keep its promise, and what verdicts would it change?** At $\alpha = 0.05$ the median held-out coverage is 0.950, and the lowest of the 784 poles is at 0.913 (Figure 1). With that line, 451 of 784 explanations still pass both pass thresholds. 174 fail on specificity and 159 on sensitivity, and none fail on both (Table 2). *Limit:* only the two pass thresholds are read again, because the other tests don't depend on the line.
3. **Does the guarantee hold on the second model's test prompts?** At $\alpha = 0.05$, the test prompts predicted quiet fire at 3.1% in Pythia-70m and 6.2% in GPT-2, near the bound. In Qwen2.5-0.5B the rate is 16.7%, and in Qwen2.5-1.5B 26.2% (Figure 2, Table 3). *Limit:* this compares test prompts with 20-token windows, and test prompts vary in length.

These results do not show that any explanation is wrong. They show that the firing line is a choice, and that its error rate depends on the model and on the text.

The paper bears on research question 2, *How reliable is one verdict?* ([research questions](../../docs/research-questions.md)).

## Related work

Split conformal prediction holds out a calibration set, scores each of its points, and takes the $\lceil (n+1)(1-\alpha) \rceil$-th smallest score as a threshold. If the calibration points and a new point are independent and identically distributed, the new point's score is at most that threshold with probability at least $1 - \alpha$ (Angelopoulos & Bates, 2021, Section 1.1, Theorem 1). The guarantee holds for any score and any distribution, but only for new points from the calibration distribution. The same text names distribution shift as the case where a test point comes from another distribution, and points to weighted conformal methods for it (Angelopoulos & Bates, 2021, Section 7).

In our earlier work, the reliability of a verdict has been studied by repeating reviews, swapping hypotheses and reproducing records (`docs/research-questions.md`, question 2). None of those studies sets the firing line itself. This paper keeps every record's test prompts and changes only the line.

## Method

**Poles.** We took each MLP neuron pole whose newest record has a passing explanation, on 2026-11-24. There are 784: 154 in Pythia-70m, 206 in GPT-2, 350 in Qwen2.5-0.5B and 74 in Qwen2.5-1.5B.

**The record's line.** The review measures each test prompt's peak strength over its tokens. A test prompt fires when its peak is at least `activation_threshold` times `max_activation` (`agents/review_measurements.py`). The record stores every test prompt's peak.

**Windows.** For each model we cut `corpus.jsonl`, the pinned corpus, into windows of 20 tokens. That is about a test prompt's length: the test prompts' median is 14 words. A seeded shuffle (seed 0) splits them into 1,000 calibration windows and 1,000 held-out windows. One forward pass per window reads each pole's peak strength, skipping the first token where the record has a first-token floor. On 25 Pythia-70m poles, 14 of them with a floor, these peaks equal the review's own `harness.units.peak_strength` exactly.

**The conformal line.** The score is a window's peak, and $n = 1000$. The quantile is the $\lceil (n+1)(1-\alpha) \rceil$-th smallest calibration peak, for $\alpha = 0.05$ and $\alpha = 0.01$. The theorem bounds the chance that a new peak is *above* the quantile, but a test prompt fires when its peak *reaches* the line. So we put the line one floating-point step above the quantile, which keeps the bound for the review's rule when peaks tie. Layer-0 poles often tie, because their activation depends on the token alone. The source notes that ties need a tie-breaking step for the upper bound on coverage (Angelopoulos & Bates, 2021, Section 1). This step is our own, for the lower bound under the review's rule.

**Re-reading the verdicts.** With a new line, each stored test prompt passes or fails again, as the review decides: it passes when "reaches the line" matches its prediction. The rates weight near-duplicate test prompts as the review does (`core.stats.effective_counts`), and group test prompts by kind. With the record's own line, this reproduces the stored specificity and sensitivity of all 784 records exactly. A pole *passes its pass thresholds* when both rates reach the record's own thresholds, 0.80 and 0.60.

**Test prompts predicted quiet.** For the guarantee, the relevant test prompts are those predicted quiet: hard negatives, and the positive test prompts of an inverse claim. We count how many of them reach the line, pooled over each model's poles.

**Static figures.** All figures in this paper are static because they compare cross-sectional distributions across models and splits, with no training trajectory, token sequence, or intervention to animate.

## The fixed line on corpus text

![The fixed line fires on 0.7% to 23% of corpus windows, and the conformal line on about 5%](media/fire.svg)

**Figure 1.** The fixed line fires on 0.7% to 23% of corpus windows, and the conformal line on about 5%. The share of 1,000 held-out corpus windows on which each pole fires. Left: the record's own line. Right: the conformal line at $\alpha = 0.05$. Dots above 50% sit on the top edge and are counted above it.

| Model | Poles | Fires at the record's line | Fires at the 5% line | Coverage at the 5% line: median, 5th percentile | Coverage at the 1% line: median, 5th percentile |
| --- | ---: | ---: | ---: | --- | --- |
| Pythia-70m | 154 | 23.1% | 4.7% | 0.953, 0.936 | 0.991, 0.982 |
| GPT-2 | 206 | 11.1% | 5.0% | 0.950, 0.933 | 0.991, 0.982 |
| Qwen2.5-0.5B | 350 | 1.6% | 5.0% | 0.950, 0.934 | 0.991, 0.984 |
| Qwen2.5-1.5B | 74 | 0.7% | 4.9% | 0.951, 0.933 | 0.991, 0.983 |

**Table 1.** The median share of held-out windows on which a pole fires, and the conformal line's coverage. The 5% line is at $\alpha = 0.05$ and the 1% line at $\alpha = 0.01$. Coverage is the share of held-out windows under the line.

The record's line is a share of the pole's maximum, and that maximum comes from the pole's own scan. In Qwen2.5 the maxima sit far above the bulk of activity, so the line is high and fires rarely. In Pythia-70m and GPT-2 the maxima are closer to the bulk, so the same share fires often. Under the record's line, 33 Pythia-70m poles fire on more than half of all windows. The conformal line instead fixes the rate, and its coverage stays within sampling noise of $1 - \alpha$ in every model. With 1,000 held-out windows, the standard error of a coverage near 0.95 is about 0.007.

## Verdicts under a conformal line

| Model | Poles | Median ratio of the 5% line to the record's | Pass at the 5% line | Fail specificity | Fail sensitivity | Pass at the 1% line |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia-70m | 154 | 1.90 | 92 | 7 | 55 | 37 |
| GPT-2 | 206 | 1.51 | 131 | 10 | 65 | 67 |
| Qwen2.5-0.5B | 350 | 0.64 | 203 | 112 | 35 | 208 |
| Qwen2.5-1.5B | 74 | 0.32 | 25 | 45 | 4 | 42 |
| All | 784 | 1.02 | 451 | 174 | 159 | 354 |

**Table 2.** The pass thresholds under the conformal line. Every one of the 784 passes both thresholds with the record's own line. No pole fails both thresholds at the 5% line.

The two kinds of failure follow the line's direction. Where the conformal line is higher than the record's, as in Pythia-70m and GPT-2, weak positive test prompts stop firing and sensitivity fails. Where it is lower, as in Qwen2.5, hard negatives start to fire and specificity fails. At $\alpha = 0.01$ every line rises. So more Pythia-70m and GPT-2 explanations fail on sensitivity, and fewer Qwen2.5 ones fail on specificity.

## Test prompts predicted quiet

![Quiet test prompts fire far above the bound in Qwen2.5, and near it in Pythia-70m and GPT-2](media/hard.svg)

**Figure 2.** Quiet test prompts fire far above the bound in Qwen2.5, and near it in Pythia-70m and GPT-2. The share of each model's test prompts predicted quiet that reach the conformal line. The dashed line is $\alpha$, the rate that the guarantee bounds on corpus text.

| Model | Test prompts predicted quiet | Fire at the record's line | Fire at the 5% line | Fire at the 1% line |
| --- | ---: | ---: | ---: | ---: |
| Pythia-70m | 3,030 | 9.4% | 3.1% | 0.9% |
| GPT-2 | 2,887 | 9.4% | 6.2% | 1.6% |
| Qwen2.5-0.5B | 4,469 | 7.4% | 16.7% | 6.7% |
| Qwen2.5-1.5B | 1,244 | 8.9% | 26.2% | 11.7% |
| All | 11,630 | 8.6% | 11.5% | 4.4% |

**Table 3.** Test prompts predicted quiet that fire, pooled over each model's poles.

The guarantee needs new text from the calibration distribution. The second model writes hard negatives to break an explanation, so they are not drawn from the corpus. In Pythia-70m the test prompts predicted quiet fire less often than corpus windows. In Qwen2.5 they fire three to five times as often as $\alpha$.

## A line from the uncovered windows only

The guarantee is about windows that the explanation does not cover. A window that it covers is one where the pole should fire, so it can raise the line. We tested how much this matters on a sample. We drew 5 poles from each model with seed 0, 20 in all. For each pole, a judge labelled the first 200 of its calibration windows: does the explanation say that the pole fires on the window? The judge was the explanation-judge subagent, which reported the model `claude-haiku-5-5`. It saw the explanation and 100 windows in each prompt, and never an activation. We then set the line twice from those 200 windows: once from all of them, and once from only the windows that the judge did not mark.

![Leaving out covered windows moves the line little in 11 of 20 poles, and a lot where the explanation covers much of the corpus](media/uncovered.svg)

**Figure 3.** Leaving out covered windows moves the line little in 11 of 20 poles, and a lot where the explanation covers much of the corpus. The ratio of the two lines at $\alpha = 0.05$ for each pole. The number beside a dot is how many of its 200 windows the judge marked.

| Pole | Covered | Line, all | Line, uncovered | Held-out coverage, all → uncovered | Passes, all → uncovered |
| --- | ---: | ---: | ---: | --- | --- |
| Pythia-70m L0 N1625 − | 200 | 0.17 | none | 95.4% → — | yes → no |
| Pythia-70m L3 N866 − | 200 | 0.17 | none | 98.3% → — | no → no |
| Pythia-70m L4 N941 + | 161 | 2.94 | 2.48 | 95.7% → 33.5% | no → no |
| Pythia-70m L2 N1624 + | 51 | 1.07 | 0.99 | 96.8% → 95.2% | no → no |
| GPT-2 L9 N847 + | 11 | 1.17 | 1.02 | 94.6% → 91.3% | no → no |
| GPT-2 L8 N689 + | 7 | 2.76 | 2.42 | 94.9% → 93.0% | yes → yes |
| Qwen2.5-1.5B L22 N5737 − | 95 | 7.91 | 3.20 | 94.9% → 62.7% | no → yes |
| Qwen2.5-1.5B L15 N3053 − | 13 | 0.57 | 0.47 | 97.0% → 96.1% | yes → yes |
| Qwen2.5-1.5B L2 N2573 − | 6 | 0.27 | 0.21 | 94.7% → 92.8% | no → no |

**Table 4.** The 9 sampled poles whose line at $\alpha = 0.05$ moves by more than 5%. The other 11 are within 5%, and none of their verdicts changes. "Covered" counts the 200 labelled windows that the judge marked. "None" means that every window is covered, so no line is defined: with $n = 0$ the rank $\lceil (n + 1)(1 - \alpha) \rceil = 1$ is more than $n$. Held-out coverage is over all 1,000 held-out windows, covered or not. "Passes" is both pass thresholds with that line.

In most poles the explanation covers few corpus windows: 15 of 20 cover 22 or fewer of 200. Then the line hardly moves, and the median ratio is 1.00 (Figure 3). Table 4 lists the 9 poles whose line moves by more than 5%. Where the explanation covers much of the corpus, the line falls a lot or is not defined. Two Pythia-70m layer-0 and layer-3 negative poles are covered on every window. The Qwen2.5-1.5B newline pole L22 N5737 is covered on 95, and its line falls to 40% of the line from all windows.

Two of 20 verdicts change at $\alpha = 0.05$, in opposite directions. L22 N5737 passes with the lower line: its sensitivity rises from 0.11 to 0.78, and its specificity falls from 1.00 to 0.82, still above 0.80. Pythia-70m L0 N1625 fails, because with no line nothing fires, so its sensitivity is 0. At $\alpha = 0.01$ no verdict changes. Some lines at $\alpha = 0.01$ rise, by up to 32%, because fewer windows move the rank $\lceil (n + 1)(1 - \alpha) \rceil$ to a higher peak.

The held-out coverage of the lower line is far below $1 - \alpha$ where the explanation covers much of the corpus. That is expected: we did not label the held-out windows, so the coverage counts the covered windows that the line is meant to let through. The guarantee is for uncovered windows, and these 20 poles do not test it there.

So the paper's choice to calibrate on every window matters little for most poles. It matters for an explanation that covers much of the corpus, and there the uncovered windows are too few for a line at all. The 200 labelled windows also give lines that differ from the 1,000-window lines by up to 23%, so this sample is a check of direction, not a new set of lines.

## Windows split by document

The split above is by window, so windows of one document fall on both sides. The guarantee assumes exchangeable scores, and neighbouring windows of a document are not independent. We ran the measurement again with each document's windows on one side only. The window pool is the same: the first 8,000 windows of `corpus.jsonl`, from 332 to 373 documents in each model. A seeded shuffle (seed 0) puts half of the documents on the calibration side and the other half on the held-out side. Then 1,000 windows are drawn from each side. The poles are the same 784, each read from the record that the paper read.

With the calibration set fixed, a pole's coverage follows $\mathrm{Beta}(n + 1 - l, l)$, with $l = \lfloor (n + 1)\alpha \rfloor$ (Angelopoulos & Bates, 2021, Section 3.2). With 1,000 held-out windows, the SD of a pole's coverage under exchangeable windows is about 0.0097 at $\alpha = 0.05$, and 0.0044 at $\alpha = 0.01$ (our calculation). We call $1 - \alpha - 1.96\,\mathrm{SD}$ the *exchangeable band's lower edge*: 0.931 at $\alpha = 0.05$ and 0.981 at $\alpha = 0.01$. If the law holds, about 2.5% of poles, 20 of 784, fall below it by chance.

![With each document on one side, the median coverage stays at 0.95, and the spread between poles grows](media/split.svg)

**Figure 4.** With each document on one side, the median coverage stays at 0.95, and the spread between poles grows. Each passing pole's coverage at $\alpha = 0.05$ on 1,000 held-out windows. Left: the split by window. Right: the split by document. The dashed lines are $0.95 \pm 1.96\,\mathrm{SD}$ of the law for exchangeable windows.

| Model | Poles | Coverage at the 5% line, by window: median, 5th percentile, SD | By document | Below the band, by window | By document | Coverage at the 1% line, by window: SD | By document | Below the band at the 1% line, by window | By document |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia-70m | 154 | 0.953, 0.936, 0.012 | 0.950, 0.922, 0.017 | 4 | 18 | 0.004 | 0.008 | 4 | 24 |
| GPT-2 | 206 | 0.950, 0.933, 0.011 | 0.950, 0.920, 0.016 | 7 | 30 | 0.005 | 0.006 | 8 | 22 |
| Qwen2.5-0.5B | 350 | 0.950, 0.934, 0.010 | 0.950, 0.925, 0.013 | 8 | 34 | 0.004 | 0.006 | 8 | 29 |
| Qwen2.5-1.5B | 74 | 0.951, 0.936, 0.010 | 0.947, 0.918, 0.015 | 2 | 13 | 0.004 | 0.007 | 1 | 15 |
| All | 784 | 0.950, 0.934, 0.011 | 0.949, 0.922, 0.015 | 21 | 95 | 0.004 | 0.007 | 21 | 90 |

**Table 5.** Held-out coverage with the two splits. SD is the spread of coverage over a model's poles. *Below the band* counts the poles under the exchangeable band's lower edge.

The median coverage does not move: 0.950 with the split by window, 0.949 with the split by document (Table 5). The spread between poles grows (Figure 4). At $\alpha = 0.05$ the SD rises from 0.011, near the law's 0.0097, to 0.015. At $\alpha = 0.01$ it rises from 0.004, the law's value, to 0.007. With the split by window, 21 poles fall below the band at each $\alpha$, as the law expects. With the split by document, 95 poles fall below it at $\alpha = 0.05$ and 90 at $\alpha = 0.01$.

**The change per pole.** For each pole we take its coverage with the split by document minus its coverage with the split by window. Under the law, each coverage has SD 0.0097 at $\alpha = 0.05$, so the change has a 95% interval of $\pm 0.027$ about zero ($\pm 0.012$ at $\alpha = 0.01$). The median change is −0.001 at both $\alpha$. At $\alpha = 0.05$, 63 poles fall by more than 0.027 and 38 rise by more. At $\alpha = 0.01$, 54 fall by more than 0.012 and 25 rise by more. `results-by-document.jsonl` holds each pole's coverage, so the change for every pole can be read from it and `results.jsonl`.

**The poles below the nominal level.** The lowest coverage at $\alpha = 0.05$ is 0.892, 5.8 points under 0.95, for GPT-2 L10 N2400 positive. Table 6 lists the ten lowest. At $\alpha = 0.01$ the lowest is 0.954, for Qwen2.5-0.5B L16 N1371 negative, 3.6 points under 0.99. The poles below the band are in every model: 10% to 18% of each model's poles.

| Pole | Coverage, by window | By document | Passes, by window → by document |
| --- | ---: | ---: | --- |
| GPT-2 L10 N2400 positive | 0.946 | 0.892 | yes → yes |
| Pythia-70m L2 N1016 positive | 0.935 | 0.894 | yes → yes |
| Qwen2.5-0.5B L16 N1371 negative | 0.958 | 0.899 | yes → no |
| Qwen2.5-0.5B L19 N219 positive | 0.945 | 0.903 | yes → yes |
| Pythia-70m L2 N363 positive | 0.940 | 0.905 | yes → yes |
| Qwen2.5-0.5B L18 N4590 negative | 0.947 | 0.905 | yes → yes |
| Pythia-70m L5 N674 positive | 0.949 | 0.906 | no → no |
| Pythia-70m L0 N1877 positive | 0.939 | 0.912 | yes → yes |
| GPT-2 L6 N1983 positive | 0.950 | 0.912 | yes → yes |
| Pythia-70m L5 N1153 positive | 0.944 | 0.913 | no → no |

**Table 6.** The ten poles with the lowest held-out coverage at $\alpha = 0.05$ with the split by document. *Passes* is both pass thresholds with that split's 5% line.

**The verdicts.** The median 5% line moves by less than 1%: its ratio to the line from the split by window is 0.995. At the 5% line, 461 of 784 explanations pass both pass thresholds, against 451 with the split by window. Twenty pass with the split by window and fail with the split by document, and thirty fail with the first and pass with the second. At the 1% line, 348 pass, against 354. The test prompts predicted quiet fire at 11.8% at the 5% line, against 11.5%, so Table 3 does not change.

So the split by window did not bias the line. It made the coverage of each pole look steadier than it is. A document is a unit of topic, so the effective sample is nearer the 166 to 187 documents on each side than the 1,000 windows. The guarantee is over a random draw of the calibration set. On average over the poles it still holds with the split by document. For one pole and one draw, coverage falls under $1 - \alpha$ by more than sampling noise about 4.5 times as often as the law for exchangeable windows allows.

For choosing pass thresholds, this has two consequences. First, a rule that bounds false passes must calibrate on documents that it does not test on, or its bound will be too tight. Second, about 50 of 784 verdicts at the 5% line change with the split alone. Any calibrated threshold must leave a margin of this size, or the choice of split will decide some verdicts.

## Choosing the pass thresholds to bound false passes

The sections above calibrate the firing line on corpus windows, leaving the specificity threshold ($0.80$) and sensitivity threshold ($0.60$) fixed. Neither threshold states a bound on how often a wrong explanation passes. We now ask whether conformal risk control (Angelopoulos et al., 2025) or Learn then Test (Angelopoulos et al., 2022) can choose both pass thresholds to bound the rate of false passes, and what labelled calibration data that requires.

Let $\lambda = (\tau_{\mathrm{spec}}, \tau_{\mathrm{sens}})$ denote a candidate pair of specificity and sensitivity pass thresholds. For a wrong explanation $i$ scored by the review pipeline, define the binary false-pass loss

$$
L_i(\lambda) = \mathbb{1}\{\text{explanation } i \text{ passes under } \lambda\} \in \{0, 1\},
$$

with population false-pass rate $R(\lambda) = \mathbb{E}[L_i(\lambda)]$.

**Conformal risk control cannot choose both pass thresholds freely.** Conformal risk control bounds the expected test loss $\mathbb{E}[L_{n+1}(\hat{\lambda})] \le \alpha$ for any bounded ($L_i \le B$), right-continuous loss on exchangeable data (Angelopoulos et al., 2025, Theorem 1). The loss must be non-increasing in a single scalar parameter $\lambda \in \Lambda$ and satisfy $L_i(\lambda_{\max}) \le \alpha$ almost surely. It chooses

$$
\hat{\lambda} = \inf\left\{\lambda \in \Lambda : \frac{n}{n+1}\hat{R}_n(\lambda) + \frac{B}{n+1} \le \alpha\right\},
$$

with fallback $\hat{\lambda} = \lambda_{\max}$ when the set is empty, where $\hat{R}_n(\lambda) = \frac{1}{n}\sum_{i=1}^n L_i(\lambda)$ is the empirical calibration risk. For binary false-pass loss, the boundary condition $L_i(\lambda_{\max}) \le \alpha$ holds almost surely only if $\lambda_{\max}$ passes no explanation. Along a one-dimensional firing line, the false-fire rate on hard negatives is non-increasing as the line rises, and the miss rate on positive test prompts is non-increasing as the line falls. Holding one pass threshold fixed, $L_i(\lambda)$ is likewise non-increasing in the other threshold. However, both Theorem 1 and the non-monotone extension (Appendix A) require a one-dimensional $\lambda$, and even multiple-risk control takes a supremum over one scalar (Proposition 5). Conformal risk control therefore cannot search over independent pairs $(\tau_{\mathrm{spec}}, \tau_{\mathrm{sens}})$ unless the two thresholds are tied to a single one-dimensional path, such as a fixed ratio or one balanced-accuracy cutoff. Moreover, Theorem 1 bounds the marginal expectation averaged over both the calibration draw and the test point, rather than certifying one fixed pair of thresholds with high probability.

**Learn then Test can choose both pass thresholds together.** Learn then Test makes no monotonicity or one-dimensional assumption (Angelopoulos et al., 2022, Section 2.1). Given any finite grid $\Lambda = \{\lambda_1, \dots, \lambda_N\}$ of threshold pairs (or triples that also vary the firing line), it tests the null hypothesis $H_j : R(\lambda_j) > \alpha$ for each $\lambda_j \in \Lambda$ using a finite-sample valid p-value $p_j$. Because $L_i(\lambda_j)$ is binary, Section 3.2 gives the exact binomial tail p-value

$$
p_j = \mathbb{P}\!\left(\mathrm{Bin}(n, \alpha) \le k_j\right), \qquad k_j = \sum_{i=1}^n L_i(\lambda_j),
$$

where $k_j$ is the count of calibration wrong explanations that pass at $\lambda_j$. Applying a family-wise error rate procedure at level $\delta$ (Bonferroni, fixed sequence testing, or two-dimensional sequential graphical testing) returns a certified set $\hat{\Lambda} \subseteq \Lambda$ satisfying $\mathbb{P}(\sup_{\lambda \in \hat{\Lambda}} R(\lambda) \le \alpha) \ge 1 - \delta$ (Theorem 1). Any pair $\hat{\lambda} \in \hat{\Lambda}$, such as the pair that keeps the most valid explanations, can then be chosen on the same data without breaking the guarantee. If no threshold pair passes the test, the procedure abstains ($\hat{\Lambda} = \emptyset$).

**Weighted and online conformal variants do not avoid labelled explanations.** Weighted conformal prediction (Angelopoulos & Bates, 2021, Section 4.5) and weighted conformal risk control (Angelopoulos et al., 2025, Proposition 2) handle covariate shift only when the density ratio $w(x) = dP_{\mathrm{test}}(x) / dP_{\mathrm{cal}}(x)$ is known. The density ratio between corpus windows and adversarial test prompts is unknown, and the second model constructs test prompts from the explanation rather than sampling from a shifted marginal over text. In a study of 66 time-series forecasting configurations (58 conformal and 8 non-conformal baselines) across 50,143 series, Manokhin et al. (2026) find that 39 perform worse than split conformal prediction and 65 under-cover at the 90% level. Its online controllers require outcome feedback on past predictions (updated in batches of ten), which a single review lacks, and its weighted variant uses time-decay weights rather than a corpus-to-prompt density ratio.

**What labelled calibration set the bound requires.** Both methods shift the calibration unit from a corpus window to a reviewed explanation. Conformal risk control requires exchangeable calibration and test explanations, while Learn then Test requires independent and identically distributed draws from the target review distribution (Angelopoulos et al., 2022, Section 1.1). Bounding $R(\lambda) = \mathbb{P}(\text{pass} \mid \text{wrong})$ therefore requires a held-out set of $n$ explanations **known to be wrong**, each scored by the exact review pipeline (same test-prompt model, prompt count, and scan setup) on unseen neurons and unseen documents. Choosing a useful pair inside $\hat{\Lambda}$ also requires a separate set of explanations **known to be right**, so that selection does not simply pick the strictest thresholds $\tau_{\mathrm{spec}} = \tau_{\mathrm{sens}} = 1$.

Existing synthetic nulls do not supply that calibration distribution. In our earlier null study (`docs/analyses/null-calibration.md`), explanations swapped onto random same-layer neurons passed 0 of 40 times with fresh test prompts and 5 of 255 times (2.0%) on reused test prompts without the first model's own checks. Swapped explanations are blatantly mismatched to the target neuron, whereas real false passes arise from plausible, partly right, or over-broad explanations. Calibrating on swapped nulls alone violates the i.i.d. requirement and certifies thresholds that are too loose for real submissions. Building a valid calibration set requires either blind human adjudication of real submissions or a ground-truth benchmark of realistic near-miss explanations. Because the false-pass distribution depends on the model family, the explanation-writing model, the test-prompt model, and the scan corpus, changing any of those components breaks the guarantee and requires a new calibration draw.

**How many labelled wrong explanations are needed.** Table 7 lists the smallest calibration size $n$ of labelled wrong explanations required to certify a threshold setting under exact binomial tail p-values for Learn then Test, alongside the one-dimensional conformal risk control minimum ($B = 1$). Writing $N$ for the grid size $|\Lambda|$, we report three Learn then Test testing budgets. They are a single-start fixed sequence test (effective budget $\delta$, $N = 1$), a $5 \times 5$ Bonferroni grid ($N = 25$), and a $10 \times 10$ Bonferroni grid ($N = 100$).

| Target $\alpha$ | Error $\delta$ | Observed false passes | LTT fixed sequence ($N = 1$) | LTT Bonferroni ($5 \times 5$) | LTT Bonferroni ($10 \times 10$) | CRC 1D path ($B = 1$) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 0.10 | 0.10 | $k = 0$ (0%) | 22 | 53 | 66 | 9 |
| 0.10 | 0.10 | $k = 1$ | 38 | 74 | 89 | — |
| 0.10 | 0.10 | 2% empirical rate | 22 | 74 | 89 | 12 |
| 0.05 | 0.10 | $k = 0$ (0%) | 45 | 108 | 135 | 19 |
| 0.05 | 0.10 | $k = 1$ | 77 | 151 | 181 | — |
| 0.05 | 0.10 | $k = 2$ | 105 | 188 | 220 | — |
| 0.05 | 0.10 | 2% empirical rate | 45 | 285 | 387 | 32 |
| 0.05 | 0.05 | $k = 0$ (0%) | 59 | 122 | 149 | 19 |
| 0.05 | 0.05 | 2% empirical rate | 93 | 336 | 438 | 32 |
| 0.01 | 0.10 | $k = 0$ (0%) | 230 | 550 | 688 | 99 |
| 0.01 | 0.10 | $k = 1$ | 388 | 765 | 920 | — |
| 0.01 | 0.05 | $k = 0$ (0%) | 299 | 619 | 757 | 99 |

**Table 7.** Minimum calibration sample size $n$ of independent labelled wrong explanations needed to certify a false-pass bound $\alpha$. LTT rows solve $\mathbb{P}(\mathrm{Bin}(n, \alpha) \le k) \le \delta / N$ (our calculation from Angelopoulos et al., 2022, Section 3.2), with $k = \lfloor 0.02 n \rfloor$ for the 2% empirical rate rows (so $n < 50$ gives $k = 0$). CRC rows solve $\frac{n}{n+1}\hat{R}_n + \frac{1}{n+1} \le \alpha$ for a single scalar path (Angelopoulos et al., 2025, Equation 4), plugging continuous $\hat{R}_n = 0.02$ in the 2% rows, which bounds only the marginal expectation rather than a $1 - \delta$ high-probability guarantee.

At $\alpha = 0.05$ and $\delta = 0.10$, certifying even a single pre-ordered threshold pair with zero false passes requires at least 45 labelled wrong explanations. Searching a $10 \times 10$ Bonferroni grid requires at least 135 with zero false passes, 181 with one false pass, and 387 if 2% of wrong explanations pass. Two-dimensional sequential graphical testing (Angelopoulos et al., 2022, Section 3.4) sits between the fixed-sequence and Bonferroni columns when the ordering aligns with the true risk surface. Tightening the bound to $\alpha = 0.01$ raises the zero-error requirement to 230 for fixed sequence testing and 688 for a $10 \times 10$ grid. One-dimensional conformal risk control needs fewer samples (19 at $\alpha = 0.05$ with zero errors, 32 at 2%), but gives up independent control of the two thresholds and gives only an expected-risk bound. Finally, our document-split experiment shows that shared documents inflate the apparent sample size. Each calibration explanation must therefore be evaluated on distinct neurons and documents, and the total labelled budget scales with the number of model families or review pipelines calibrated separately.

## Discussion

The fixed line was chosen as a share of the maximum so that one rule fits every pole. These results show that it does not fit every model in the same way. The same rule lets 23.1% of Pythia-70m's corpus windows fire the median pole, and 0.7% of Qwen2.5-1.5B's. A specificity threshold of 0.80 therefore asks less of a Qwen2.5 explanation's hard negatives than the corpus would suggest, and more of a Pythia-70m one.

A conformal line fixes the rate on corpus text, and keeps that promise in every model. It does not fix the rate on the second model's test prompts, which are adversarial by design. We did not test why Qwen2.5's test prompts cross the line so often. One possibility is that the conformal line in Qwen2.5 sits low, in the bulk of the activations, where near-miss text reaches it easily. Either way, no single $\alpha$ gives the same false-fire rate on test prompts in every model.

So a conformal line alone would not make the verdicts comparable across models. It would change which explanations pass, in opposite directions by model, without a guarantee on the test prompts that decide the verdict. Bounding false passes directly is possible in principle with Learn then Test over a grid of specificity and sensitivity thresholds, whereas conformal risk control requires collapsing the two thresholds to one dimension. Both require an i.i.d. or exchangeable set of realistic labelled wrong explanations, which existing swapped-unit nulls cannot provide. At $\alpha = 0.05$ and $\delta = 0.10$, Learn then Test requires at least 45 to 387 such explanations depending on the grid size and observed error rate.

## Limitations

- **One corpus for every pole.** Each record pins its own scan corpus, but all lines here come from `corpus.jsonl`. A pole's line would differ on its own corpus.
- **Every window calibrates, not only the uncovered ones.** The issue asked for the windows that the explanation does not cover. Labelling those needs a judge per window, so the main results use all windows. On a sample of 20 poles, the line from uncovered windows only is within 5% in 11 poles. It is much lower, or not defined, where the explanation covers much of the corpus (*A line from the uncovered windows only*). One judge model labelled 200 windows per pole, and no held-out window.
- **Windows of one length.** A test prompt's peak is over its own tokens, and test prompts vary in length. A longer text has more chances to cross the line. So the comparison in Table 3 is approximate.
- **Windows are not independent.** Neighbouring windows come from the same document. With the split by document the median coverage stays at 0.95, but the spread between poles grows, and 95 of 784 poles fall below the exchangeable band at $\alpha = 0.05$ (*Windows split by document*). The main results use the split by window. One seed of the document split was run, so the spread over draws of the documents is not measured.
- **Only the pass thresholds.** A passing verdict also needs counterfactuals, a lookahead check, an independent review and a confound control. The line doesn't enter those, so a pole that passes its pass thresholds here still passes the rest.

## Conclusion

The review's fixed firing line implies a false-fire rate on corpus text that differs about thirtyfold between models. A split-conformal line removes that difference on corpus text. But it changes 333 of 784 test prompt verdicts at $\alpha = 0.05$, and it gives no guarantee on the second model's adversarial test prompts. Conformal risk control cannot choose the specificity and sensitivity pass thresholds freely without collapsing them to one dimension. Learn then Test can choose both on a finite grid, if given tens to hundreds of i.i.d. labelled wrong explanations from the target review distribution. Two steps would take this further:

- Label the held-out windows too, so that the coverage of the line from uncovered windows can be checked where the guarantee applies.
- Decide whether the review should adopt a conformal firing line or Learn then Test pass thresholds after collecting a realistic labelled calibration set. That is a change to the decision rule, so it needs its own issue and a `PROTOCOL_VERSION` bump (`docs/PROTOCOL.md` §6).

## References

- Angelopoulos, A. N., & Bates, S. (2021). *A gentle introduction to conformal prediction and distribution-free uncertainty quantification*. Preprint, version 6 of 7 December 2022. [arXiv:2107.07511](https://arxiv.org/abs/2107.07511).
- Angelopoulos, A. N., Bates, S., Candès, E. J., Jordan, M. I., & Lei, L. (2022). *Learn then test: Calibrating predictive algorithms to achieve risk control*. Preprint, version 5 of 29 September 2022. [arXiv:2110.01052](https://arxiv.org/abs/2110.01052).
- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., & Schuster, T. (2025). *Conformal risk control*. Preprint, version 4 of 13 June 2025. [arXiv:2208.02814](https://arxiv.org/abs/2208.02814).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Manokhin, V., Nurmatov, B.-M., Sreenivas, P., & Liang, L. (2026). *Conformal prediction for time-series forecasting: A large-scale empirical study*. Preprint, version 1 of 1 December 2026. [doi:10.5281/zenodo.24715782](https://doi.org/10.5281/zenodo.24715782).

## Appendices

### Reproduce

```bash
uv run python scripts/conformal_line.py --out papers/conformal-line/results.jsonl
uv run python scripts/conformal_line.py --split document \
    --poles papers/conformal-line/results.jsonl \
    --out papers/conformal-line/results-by-document.jsonl
uv run python scripts/conformal_uncovered.py emit --out exchange/conformal-uncovered
# answer each exchange/conformal-uncovered/*.prompt.md with the explanation-judge subagent
uv run python scripts/conformal_uncovered.py read --out exchange/conformal-uncovered \
    --judge-model claude-haiku-5-5 --rows papers/conformal-line/uncovered.jsonl
uv run python scripts/paper_figures.py
```

`conformal_uncovered.py emit` reads the record of each sampled pole that the paper read, the newest before 25 November 2026. It ran in about 18 minutes on the CPU of an M1 Max. Its 1,000-window lines match `results.jsonl` to about 1 part in 100,000.

The script reads the newest record of each pole from `wiki/` on the day it runs. With `--poles` it reads instead the record of each pole in that file from before 25 November 2026, the records that the paper read. With `--poles` and the split by window it gives Pythia-70m's lines to within 0.03% of `results.jsonl`, and the same verdicts. The split by document ran on an M1 Max CPU in about 45 minutes, on a busy machine. It ran on an M1 Max in about 15 minutes, with the models already downloaded. The window shuffle uses seed 0.
