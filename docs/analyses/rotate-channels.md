# ROTATE's vocabulary channels against VERIFIED explanations

Issue #5871. ROTATE (Avrahamy, Gur-Arieh and Geva, 2026, [arXiv 2604.06005](https://arxiv.org/abs/2604.06005), [review](../literature/rotate.md)) splits a neuron's weight vector into "vocabulary channels", with no forward pass. A channel is a reflection of the weights whose projection onto the vocabulary has a high kurtosis. [`weight-kurtosis.md`](weight-kurtosis.md) tested only ROTATE's cheap statistic. This page tests the decomposition. Run on 2026-12-11 with `scripts/rotate_channels.py`, on the registry of that day. The rows are in `rotate-channels.jsonl`, the summary in `rotate-channels.summary.json` and the blind judge's items, key and answers in `rotate-channels-judge/`. Reported, not gated.

**Answer: yes, but the rotation adds nothing.** On the input side, a VERIFIED pole's top channel names a token of its explanation more often than a random neuron's channel. For token-set explanations the rate is 34%, against 3% for random neurons. But the plain vocabulary projection of the same weights names a token at least as often as the channel does. It does so in every group, with no rotation, and it does better in all but two. On the output side the channels are near chance. So ROTATE's channels are no better than the logit lens as a weights-only explanation in these two small models.

## Method

- **The poles.** Every standing VERIFIED neuron pole of GPT-2 small (291) and Pythia-70m (656). Of these, 221 and 167 have a #5144 label ([`token-set-ceiling`](../../papers/token-set-ceiling/README.md)): token-set, context or mixed. "Mixed" counts as context, as in #5144. The other 559 poles became VERIFIED after #5144, so they have no label. They are in the overall rates, not in the label split or the judge.
- **The controls.** Each pole has one control: a neuron in the same layer with no VERIFIED pole, drawn with seed 5871. The control is scored against the pole's explanation and read with the pole's sign. So each comparison is paired, and the layer's own kurtosis profile cancels.
- **ROTATE.** `scripts/rotate_pursuit.py` is a port of `rotate/pursuit.py` from the authors' code ([github.com/AsafAvr/rotating-neurons](https://github.com/AsafAvr/rotating-neurons) at commit 052ff6a, MIT licence). It keeps the objective, the Householder reflection, the candidate pick, the token mask and the paper's defaults. The defaults include AdamW at 8e-4, `mask_std_threshold` 4, a weight of 1e-4 for high-norm tokens and at least 2,000 steps before convergence. It finds 3 channels a neuron, not 50, because the question is about the top channel.
- **The two sides.**
  - Input side: the MLP's read vector (`wiring.mlp_reads`, `in`, as neither model has a gate) with the pre-MLP norm folded in. It is projected through the input embedding.
  - Output side: `w_out` through the final norm's gain, projected through the unembedding, as in [`weight-kurtosis.md`](weight-kurtosis.md).
  - GPT-2 ties the two matrices. Pythia-70m doesn't, so its two sides read different vocabularies.
- **The channel's tokens.** The top 20 tokens of a channel's dominant tail: the side of its skew, as ROTATE's mask reads it. Two more readings are shown:
  - *pole-signed:* the tail that the pole's sign pushes.
  - *raw:* the top 20 tokens of the unrotated weights' projection, pole-signed. This is the logit lens, the baseline that the rotation must beat.
- **Overlap.** A hit when one of the 20 tokens, in lower case with the edge spaces removed, is one of the record's `activating_tokens`. Those are the tokens that the explanation names. "Top" reads channel 1. "Any" reads channels 1 to 3.
- **Blind judge.** A two-way forced choice on the 388 labelled poles, both sides (776 items). Each item shows the explanation and two lists of 20 tokens, the pole's channel 1 and its control's channel 1, in a seeded random order. Eight Claude Sonnet subagents judged 100 items each, without the key. Chance is 50%. The instruction is in [`rotate-channels-judge/README.md`](rotate-channels-judge/README.md).
- **Intervals.** Wilson 95% intervals for each rate. For each pole-minus-control difference, a 95% bootstrap interval over the poles (2,000 resamples), which keeps the pairs.

## Results

### Overlap: the top channel against a random neuron's

| Group | Poles | Pole's top channel | Control's top channel | Difference, 95% CI |
| --- | --- | --- | --- | --- |
| Input side, all | 947 | 10.8% (8.9–12.9) | 1.1% (0.6–1.9) | 9.7 (7.6–11.8) |
| Input side, token-set | 98 | 33.7% (25.1–43.5) | 3.1% (1.1–8.6) | 30.6 (21.4–40.8) |
| Input side, context | 290 | 3.5% (1.9–6.2) | 1.4% (0.5–3.5) | 2.1 (−0.3 to 4.5) |
| Output side, all | 947 | 3.5% (2.5–4.9) | 1.2% (0.6–2.1) | 2.3 (1.1–3.7) |
| Output side, token-set | 98 | 3.1% (1.1–8.6) | 0.0% (0.0–3.8) | 3.1 (0.0–7.1) |
| Output side, context | 290 | 4.5% (2.6–7.5) | 1.4% (0.5–3.5) | 3.1 (0.3–5.9) |
| GPT-2, input | 291 | 14.4% (10.9–18.9) | 1.7% (0.7–4.0) | 12.7 (8.6–17.2) |
| GPT-2, output | 291 | 4.8% (2.9–7.9) | 1.7% (0.7–4.0) | 3.1 (0.3–5.8) |
| Pythia-70m, input | 656 | 9.1% (7.2–11.6) | 0.8% (0.3–1.8) | 8.4 (6.1–10.8) |
| Pythia-70m, output | 656 | 2.9% (1.9–4.5) | 0.9% (0.4–2.0) | 2.0 (0.6–3.5) |

The signal is on the input side, and nearly all of it is in token-set explanations, as #5144 predicts for a weights-only method. Context explanations score near the controls. Channels 1 to 3 together raise the input side's rate from 10.8% to 18.8%. They raise the controls' rate from 1.1% to 3.5%.

### The rotation against the plain projection

| Group | Poles | Top channel | Raw projection | Only the channel hits | Only the raw projection hits | Channel minus raw, 95% CI |
| --- | --- | --- | --- | --- | --- | --- |
| Input side, all | 947 | 10.8% | 23.1% | 13 | 130 | −12.4 (−14.8 to −10.0) |
| Input side, token-set | 98 | 33.7% | 48.0% | 1 | 15 | −14.3 (−21.4 to −7.1) |
| Output side, all | 947 | 3.5% | 8.3% | 19 | 65 | −4.9 (−6.8 to −3.0) |

The raw projection of the unrotated weights hits more often than the top channel, and it hits most of the poles that the channel hits. Only on GPT-2's input side (14.4% against 18.2%) and for output-side context poles (4.5% against 7.2%) does the interval of the difference reach 0. The pole-signed reading of channel 1 (17.9% on the input side) is also nearer the raw projection than the skew reading is. So the rotation moves the top tokens away from the explanation's tokens more often than toward them. The channels sit at a cosine of 0.71 (median) to the input weights and 0.95 to the output weights. The paper reports that 97% of a channel's top tokens rank 200th or lower in the raw projection. That is a different reading from the raw projection's, and here it is the less faithful reading.

### Blind judge

| Group | Items | Pole's channel chosen, 95% CI |
| --- | --- | --- |
| All | 776 | 57.0% (53.4–60.4) |
| Input side | 388 | 60.8% (55.9–65.6) |
| Input side, token-set | 98 | 69.4% (59.7–77.6) |
| Input side, context | 290 | 57.9% (52.2–63.5) |
| Output side | 388 | 53.1% (48.1–58.0) |
| GPT-2, input / output | 221 / 221 | 62.4% (55.9–68.6) / 61.5% (55.0–67.7) |
| Pythia-70m, input / output | 167 / 167 | 58.7% (51.1–65.9) / 41.9% (34.7–49.5) |

The judge agrees with the overlap: it prefers the pole's channel on the input side, most of all for token-set explanations. GPT-2's output side also passes chance in the judge, although its overlap difference is small. A channel that the judge picks can fit the kind of tokens that the explanation describes, with none of the tokens that it lists.

**The judge has a position bias.** It chose list `a` in 74% of items. The order is random, so the bias doesn't favour the pole or the control, but it adds noise. Pythia-70m's output side is below chance because of it. In 103 of its 167 items, both lists are runs of whitespace (below), and the judge chose `a` in all 103. The pole's list was `a` in 38 of those. On the other 64 items the judge chose the pole's list in 32.

### Pythia-70m's output side has one channel for most neurons

In Pythia-70m, the top output-side channel is a list of whitespace tokens for 488 of the 656 poles and 523 of their controls. At least 15 of its 20 tokens are runs of spaces, tabs and line breaks. These tokens form a tight, high-kurtosis cluster in Pythia's unembedding, and the kurtosis objective finds it from nearly any start. The median kurtosis of an output-side channel is 84, against 14 on the input side. In GPT-2 this happens for no pole and no control. So on Pythia's output side, ROTATE describes the unembedding, not the neuron. ROTATE masks high-norm tokens, but these whitespace tokens are not high-norm.

## What this means for the registry

- **A weights-only explanation reaches token-set poles on the input side, and only there.** That agrees with #5144's ceiling: 17.8% of VERIFIED explanations are token sets, mostly in early layers.
- **Use the plain projection, not ROTATE's channels.** The vocabulary lens already in each record (`vocabulary_lens`) is the stronger weights-only reading here. A channel input to the proposer, the A/B that the issue named for a positive result, isn't worth running on these models.
- **The output side is weak in both readings.** An explanation describes what makes a pole fire. The output side describes what the pole writes. The two need not share tokens.

## Limits

- **Two small models.** ROTATE was built and tuned on two layers each of Gemma-2-2B and Llama-3.1-8B, with 50 channels. GPT-2 small and Pythia-70m have smaller vocabularies and widths, and the paper's hyperparameters may not carry over. The whitespace attractor suggests that Pythia's output side needs a mask for these tokens.
- **Overlap is strict.** A hit needs an exact token, after lower case and spaces. A channel of "seven, five, six" doesn't hit an explanation that lists "several, multiple". The judge is the looser test, and it agrees in direction.
- **One judge model, one judgement an item.** No second judge relabelled the items, so there is no agreement figure. The position bias adds noise to every judge rate.
- **Labels cover 41% of the poles.** The label split and the judge use the 388 poles that #5144 labelled. They are older, and GPT-2-heavy.
- **One seed.** The authors report channel cosine 0.9 ± 0.04 between seeds. This page doesn't check seeds.
