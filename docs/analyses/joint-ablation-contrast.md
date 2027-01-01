# The redundancy ratio reads overlap in direction, not an interaction

Run on 2026-12-11 for #9978, with `scripts/joint_ablation_contrast.py`. The sample is in `joint-ablation-contrast-sample.jsonl`, the rows in `joint-ablation-contrast.jsonl` and the summary in `joint-ablation-contrast.json`. The review of Kadu et al. (2026) in [`activation-patching-reach.md`](../literature/activation-patching-reach.md) proposed it.

**Result.** The stored redundancy ratio, (KL both − KL partners) / KL pole, is far from 1 on 60 of 90 sampled records. On 32 of those 60, the four-point contrast in logits is less than 10% of the pole's own effect, so the two ablations nearly add. A ratio far from 1 mostly comes from the direction of the two logit changes, not from an interaction. So the ratio can't say that the partners mask the pole. `docs/PROTOCOL.md` §4 and `core/partners.py` now say this.

## Why the ratio can't separate the two

Let a be the change in centred logits when the pole is ablated, and b the change when the partners are. If the two changes only add, then to second order KL(clean ‖ ablated) = ½·xᵀF x, with F the Fisher matrix of the clean softmax. Then

    ratio = (KL both − KL partners) / KL pole ≈ 1 + 2·aᵀF b / aᵀF a.

The ratio moves away from 1 whenever a and b are not orthogonal under F. It moves more when the partners' effect is larger than the pole's. Here it is larger, by a median of 1.7 to 2.2 times in L2 norm. Two changes that point the same way give a ratio above 1. Two that point opposite ways give a ratio below 1. Neither needs an interaction.

The four-point contrast of Kadu et al. separates the two:

    T = Y(both) − Y(pole) − Y(partners) + Y(clean).

T is zero when the two effects add, whatever their directions.

## Method

- **Sample.** Fixed before the run, seed 9978. For each of Pythia-70m, GPT-2 and Qwen2.5-0.5B, 10 records with a stored ratio above 1.5, 10 below 0.5, and 10 within 0.1 of 1. Qwen2.5-1.5B is left out: the GPU was in use and the model is slow on this CPU.
- **Corners.** The script rebuilds the prompts of the review (the counterfactuals' base prompts and the probes expected to fire) and takes the partners from the record. It uses the hooks of `joint_ablation` (`harness/readouts/covariance.py`): the pole zero-ablated, the partners mean-ablated over the prompts. CPU, float32. The KLs from these runs match the stored ones within 6.4% for every KL above 10⁻⁵, and most within 1%. So the rebuilt prompts and partners are the ones that the review used.
- **Statistics,** pooled over every token of every prompt of a record. Logits are centred over the vocabulary, because a constant shift has no effect on the output.
  - *interaction* = Σ‖T‖ / Σ‖a‖, L2 over the vocabulary per token.
  - *floor* = Σ‖T₄ − T₁‖ / Σ‖a‖. T₄ comes from the four corners in one 4-row batch, T₁ from four 1-row batches. Only the batch composition changes, as in the paper. A contrast at or below 3 floors is *unresolved*.
  - *additive ratio* = 1 + 2·aᵀF b / aᵀF a, the ratio that the additive model predicts.
  - *cosine* of a and b, pooled over tokens.
- **Thresholds,** fixed before the run. A ratio is *far from 1* when |ratio − 1| > 0.5. T is *near zero* when the interaction is below 0.1.

## Results

| Model | Records | Ratio far from 1 | … with T near zero | Resolved | Median interaction | Median floor | Additive ratio within 0.1 of stored |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | 30 | 20 | 10 | 22 | 0.070 | 0.016 | 16 |
| GPT-2 | 30 | 20 | 10 | 30 | 0.048 | 0.0006 | 18 |
| Qwen2.5-0.5B | 30 | 20 | 12 | 30 | 0.051 | 0.0006 | 19 |
| All | 90 | 60 | 32 | 82 | 0.056 | 0.001 | 53 |

By stratum, over all three models (medians):

| Stratum | Stored ratio | Additive ratio | Interaction | Cosine |
| --- | --- | --- | --- | --- |
| above 1.5 | 1.85 | 1.67 | 0.065 | 0.11 |
| below 0.5 | 0.14 | 0.26 | 0.112 | −0.04 |
| near 1 | 1.02 | 1.00 | 0.034 | −0.00 |

- **Most ratios far from 1 come with almost no interaction.** Of the 60, 32 have T under 10% of the pole's effect, 23 between 10% and 50%, and 5 above 50%. 29 of the 32 are resolved above the floor, so the small contrast is measured, not noise.
- **The additive model predicts the stored ratio.** Its prediction is within 0.1 of the stored ratio on 53 of 90 records (Pearson r = 0.77). In each stratum, the median additive ratio is on the same side of 1 as the stored ratio. A ratio above 1.5 comes with changes that point the same way under F. A ratio below 0.5 comes with changes that point opposite ways.
- **Small cosines, large moves.** The plain cosine of a and b is small (a median of 0.11 above 1.5). The ratio still moves far, because the partners' effect is about twice the pole's, and F weights the likely tokens.
- **Some interactions are real.** 5 records have T above half of the pole's effect. One Qwen2.5-0.5B record has a stored ratio of 0.13, an additive ratio of 3.06 and an interaction of 0.99. There the effects interact, so the ratio and the additive model disagree. The ratio alone doesn't show which records these are.
- **Pythia-70m's floor is higher.** Its median floor is 0.016 of the pole's effect, against 0.0006 for the other two. All 8 unresolved records are Pythia-70m's, and 4 are in the stratum near 1. This agrees with its large float32 rounding in [`pythia-float32-sensitivity.md`](pythia-float32-sensitivity.md).

## What changes

- **The reading of the ratio.** A ratio above 1 doesn't show that the partners mask the pole, and a ratio near 0 doesn't show that the pole's effect overlaps theirs. Either can come from two effects that only add. `docs/PROTOCOL.md` §4 and the `JointAblation` docstring in `core/partners.py` say this now. The decision rule doesn't change: the ratio was reported, not gated.
- **#3535** uses the ratio as its causal target, so it inherits this problem.
- **A recorded field.** Since #12330, each review records the interaction and the additive ratio (`JointAblation.interaction`, `additive_ratio`) from the corners that it runs already, with no extra forward pass. The wiki page and the Parquet table (`joint_interaction`, `joint_additive_ratio`) show them next to the ratio.

## Limits

- Three models and 90 records, sampled by ratio. The stratified sample over-weights ratios far from 1, so the counts are not the registry's rates.
- The floor changes only the batch composition on one CPU. A GPU or another dtype can move the numbers more.
- The additive model is second order. Large logit changes can bring higher-order terms that also move the ratio with no interaction.
