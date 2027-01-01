# RelP against gradient × activation, on Qwen poles

Issue #3582. Run on 2026-12-17 on an RTX 4070 Ti, in float32, with torch 2.15 and transformers 5.27, at commit 341a1bd0cd. The script is `scripts/relp_check.py`. The raw results are in `relp-attribution.jsonl`. Its first line is the summary. Each other line is one pole, with its texts, its units, each method's estimates and the exact changes.

RelP (Arora, Wu, Steinhardt and Schwettmann, arXiv 2601.22594, `docs/literature/neuron-basis-circuits.md`) attributes with one backward pass in which each nonlinearity acts as a fixed linear map. `attribution_patching(..., method="relp")` now gives it (`openinterpretability/harness/patching/relp.py`). The question was whether it ranks a pole's upstream neurons better than the plain gradient × activation that `attribution_patching` uses by default.

## Method

- **Poles.** 20 VERIFIED Qwen/Qwen2.5-0.5B MLP poles from layers 4 to 23. The script sorts the registry's 385 such poles by layer, cuts them into 20 equal blocks and draws one from each block (seed 0).
- **Texts.** The first 64 tokens of each of the first 200 texts of `corpus.jsonl`. The clean text is the text where the pole is strongest, cut after its peak token (at least 8 tokens). The corrupted text is the start of another text, with the same length, where the pole's signed activation at the last token is lowest.
- **Metric.** The pole's signed activation at the last token: the activation for a positive pole, minus it for a negative pole. It has no clamp, so its gradient is not zero where the pole is off.
- **Estimates.** `attribution_patching` over every MLP neuron of the layers before the pole's, at all positions, with `method="gradient"` and with `method="relp"`.
- **Exact changes.** The union of the two methods' top 10 neurons by |estimate|, 13 to 20 neurons a pole. For each, the neuron's clean activation goes into the corrupted run at every position, and the script measures the change in the metric.
- **Scores.** For each pole and method, the Spearman rank correlation and the sign agreement of the estimates with the exact changes. The interval is a 95% bootstrap over poles (10,000 resamples) of the mean difference, RelP minus gradient.

## Results

| | Gradient × activation | RelP | RelP − gradient (95% interval) |
| --- | --- | --- | --- |
| Spearman with exact patching | 0.83 | 0.49 | −0.34 (−0.47 to −0.22) |
| Sign agreement with exact patching | 0.89 | 0.78 | −0.11 (−0.16 to −0.06) |

- **RelP agrees less with exact patching.** Its Spearman is lower on 18 of the 20 poles, and higher only on L4-N2436 and L5-N2106. Both intervals are below zero.
- **The gap grows with depth.** On the six poles from layer 4 to 9, RelP's Spearman is 0.71 against gradient's 0.78. On the 14 poles from layer 11 on, it is 0.39 against 0.85. Deeper poles have more nonlinearities between them and their upstream neurons, and RelP changes each one.
- **So the default stays `"gradient"`.** Issue #3582 switches the default only when RelP agrees better. Activation wiring keeps its gradient too.

## Why

This is not evidence against the paper. The two methods answer different questions:

- **Gradient × activation is the first-order estimate of this exact change.** The test patches one neuron at a time, from the corrupted run's point. The gradient at that point is the right local slope, so it is the right estimator, apart from the error of the first-order approximation.
- **RelP changes the slope on purpose.** The half rule halves each later MLP's gradient against its true value. Fixed attention weights remove every path through queries and keys. Fixed norm denominators remove the norm's own slope. These changes make relevance add up across a circuit, which is what the paper's faithfulness and completeness need. They do not make each neuron's estimate closer to its single-neuron patch.

The paper's own comparisons are of circuits found on a task, with faithfulness and completeness, not of single-neuron patches. This test does not repeat them.

## Limits

- One model (Qwen2.5-0.5B) and 20 poles, each with one pair of texts.
- The corrupted text is the one where the pole is weakest, so the pairs are far apart. Attribution patching is less exact for large changes, for both methods.
- The units are each method's top 10, so the test scores each method on neurons that it chose. The exact changes are the same for both.
