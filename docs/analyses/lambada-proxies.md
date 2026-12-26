# Which corpus passages are proxies for LAMBADA's missed copies?

Built on 2026-12-26 for issue #15498 with `open-interpretability fix proxies --diagnosis docs/analyses/lambada-failure-families.jsonl`, at its default settings. The rows are in `lambada-proxies.jsonl`. They hold the text of the proxy passages and no text of LAMBADA.

## Setup

The model is `EleutherAI/pythia-70m` in `float32`. The failures are the 64 wrong items of `lambada-failure-families.md` that missed a copy: the right word is in the passage and the model puts it low. The 20 *common units* are the units that most of their routes hold. A unit's *effect* on a passage is the change of the right token's log-probability when the unit is set to its corpus mean. A passage's *effect vector* has one effect for each common unit.

A site is a passage of 12 to 64 tokens from the explain corpus. Its next token is in the passage already. Each text gives one site. The corpus gave 499 sites, and the leakage guard dropped none. A *missed-copy proxy* is a site where the model ranks the right token from 2 to 30. The set holds 148 of them. A proxy *matches* when its effect vector has a cosine with the failures' mean effect vector above a null. The null is the 95% quantile of random permutations. It permutes the units of the mean vector 1,000 times, and the threshold is 0.475.

## Results

| Set | Passages | Median rank of the right token | Match the failures' effect |
| --- | --- | --- | --- |
| Missed-copy proxies | 148 | 4 | 20 |
| Surface sites, drawn with no model | 148 | 1 | not computed |

**Table 1.** A copy site that is drawn by surface alone is nearly always a copy that the model gets right. The behaviour test removes those.

The cosines of the proxies span −0.48 to 0.84, with a median of 0.12. 48 of the 148 are below zero: ablating the common units moves the right token the other way.

## What it means for part 4

- The mechanism check is selective. 20 of 148 proxies match, so a fit on the 20 and a fit on the 148 are different arms, and part 4 compares them. The surface sites are the baseline for a proxy chosen with no mechanism.
- The match is on the effect of 20 units. It does not show that the fit's target is the same unit.

## Limits

- The common units come from the first-order attribution of part 2.
- The ablation sets one unit at a time. A pair of units that act together shows no effect of its own.
- One model, one sample of the failures, and one corpus.
- The reference vector averages 64 failures. Their own spread is not in the null.
