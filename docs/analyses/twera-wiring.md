# Does TWERA rank a unit's wiring closer to the activations reading than raw weights do?

Run on 2026-12-09 for issue #8852, with `scripts/twera_wiring.py`. The per-unit rows are in `twera-wiring.jsonl`, and the summary with every interval is in `twera-wiring.json`. The weights reading of a unit's wiring ranks its connections by raw virtual weights (`docs/PROTOCOL.md` §4, *Wiring*). Ameisen et al. (2025), *Circuit Tracing*, weight each virtual weight by co-activation on the data, and call the result target-weighted expected residual attribution (TWERA). The May 2026 Circuits Update ([literature page](../literature/circuits-may-2026-update.md)) ranks a feature's downstream features by TWERA. This page asks whether that ranking also agrees better with this repo's activations reading.

**Answer.** Upstream, yes, in all three models. TWERA's top 10 shares 31% of the activations reading's top 10, and the raw weights' top 10 shares 13%. The paired difference is +0.18, 95% interval [0.13, 0.24]. Downstream, the gain is small, +0.05 [0.00, 0.10], and pythia-70m goes the other way. Over every neuron, not only the top 10, TWERA changes the agreement very little. So TWERA chooses better top connections upstream, but it doesn't rank all neurons better. #10438 holds the decision about a new `WiringMethod` value.

## Method

- **Sample.** VERIFIED neuron-pole records that have an activations reading, either their own or backfilled (`wiring.jsonl`). The sample takes the newest record of each pole, and 30 poles of each model with seed 8852. The models are pythia-70m, GPT-2 and Qwen2.5-0.5B, each at its record's revision and dtype. That gives 90 poles. A pole in layer 0 has no upstream neurons, and a pole in the last layer has no downstream neurons. So the upstream comparison has 75 poles and the downstream comparison has 80.
- **Three rankings for each pole.** They cover every upstream and downstream MLP neuron. Heads are left out, because TWERA has no defined form for a head's Q, K and V reads.
  - **Raw:** the weights reading, `weight_wiring`, with every edge kept. `V_ij` is the edge's weight, which is the channel of largest magnitude for a gated MLP.
  - **Activations:** the activations reading, `activation_wiring`, with every edge kept. It is attribution patching at the pole's peaks on the review's should-fire prompts, taken as `wiring-backfill` takes it. Its top 10 matched the stored reading's top 10 in 99.9% of cases (155 comparisons).
  - **TWERA:** `TWERA_ij = E[a_j · a_i] / E[a_j] · V_ij`, where `i` is the source and `j` is the target. The expectations come from one pass over the first 100,000 tokens of `corpus.jsonl`, cut into windows of 128 tokens. Position 0 of each window is skipped (protocol 0.8).
    - Upstream, the target is the pole's strength (≥ 0), and the source is the earlier neuron's signed activation.
    - Downstream, the source is the pole's strength. A later neuron's activation is signed, and `E[a_j]` of a signed activation can be near 0. So each of the later neuron's poles is a target (`a_j^±` ≥ 0, with weight `±V_ij`), and the pole of larger |TWERA| is kept.
- **Measures.** For each pole and direction, the top 10 by |raw| and by |TWERA| are compared with the top 10 by |activations|:
  - **Overlap:** the share of the activations top 10 that the method's top 10 also has.
  - **Spearman over all neurons:** the rank correlation of |score| with |activations| over every neuron that the method scores.
  - **Spearman over the union** of the two top-10 lists, as the plan said. This measure is negative by construction when the two lists share few neurons, because each list's neurons are low in the other. So it is only in the JSON summary, and the text doesn't use it.
- **Null.** The raw ranking with the co-activation factors (`TWERA / V`) shuffled across the pole's neurons. The null averages 20 seeded shuffles. It tests whether TWERA's gain comes from the factors' pairing with the neurons, or only from the spread that the factors add.
- **Intervals.** 95% percentile bootstrap over poles (2,000 resamples). Differences are paired by pole.

## Results

**Table 1.** Overlap of each method's top 10 with the activations reading's top 10. The means are over poles, with 95% intervals.

| Model | Direction | Poles | Raw | TWERA | Null | TWERA − raw |
| --- | --- | --- | --- | --- | --- | --- |
| pythia-70m | upstream | 23 | 0.24 [0.16, 0.32] | 0.39 [0.29, 0.50] | 0.06 | +0.16 [0.05, 0.27] |
| GPT-2 | upstream | 25 | 0.08 [0.04, 0.13] | 0.37 [0.29, 0.45] | 0.02 | +0.28 [0.19, 0.38] |
| Qwen2.5-0.5B | upstream | 27 | 0.08 [0.05, 0.12] | 0.19 [0.13, 0.26] | 0.00 | +0.11 [0.05, 0.17] |
| All | upstream | 75 | 0.13 [0.10, 0.17] | 0.31 [0.27, 0.36] | 0.03 | +0.18 [0.13, 0.24] |
| pythia-70m | downstream | 25 | 0.32 [0.26, 0.38] | 0.20 [0.13, 0.28] | 0.20 | −0.12 [−0.19, −0.06] |
| GPT-2 | downstream | 28 | 0.10 [0.04, 0.16] | 0.29 [0.21, 0.38] | 0.04 | +0.20 [0.11, 0.28] |
| Qwen2.5-0.5B | downstream | 27 | 0.06 [0.03, 0.10] | 0.12 [0.06, 0.18] | 0.05 | +0.06 [0.01, 0.12] |
| All | downstream | 80 | 0.15 [0.12, 0.20] | 0.20 [0.16, 0.25] | 0.10 | +0.05 [0.00, 0.10] |

**Table 2.** Spearman correlation with the activations reading over all neurons, pooled over the three models.

| Direction | Raw | TWERA | Null | TWERA − raw |
| --- | --- | --- | --- | --- |
| upstream | 0.60 [0.56, 0.63] | 0.56 [0.52, 0.60] | 0.43 | −0.04 [−0.05, −0.02] |
| downstream | 0.50 [0.48, 0.51] | 0.52 [0.50, 0.54] | 0.48 | +0.02 [0.02, 0.03] |

- **The gain is in the top of the list.** Upstream, TWERA more than doubles the overlap, and the shuffled null falls below raw weights. So the gain comes from the factors' pairing with the neurons, not from their spread. Over all neurons, TWERA's correlation is a little lower upstream (Table 2). TWERA changes which neurons are at the top. It doesn't order the long tail better.
- **Downstream, pythia-70m goes the other way.** Its raw weights already share 32% of the activations top 10, the most of any cell, and TWERA lowers that to 20%. pythia-70m has parallel attention and MLP blocks. This analysis doesn't test whether that is the cause.

## Limits

- **The two readings are not independent.** Upstream, the activations reading is a source's write times the gradient at the pole's peaks. TWERA is the source's mean activation where the pole fires, times the weight. Both weight a source by its activation where the pole is active, so some agreement comes from their construction. The activations reading is the reference, as the issue asks. It isn't ground truth about the circuit.
- **Downstream TWERA weights by the target, and the activations reading is taken at the source's peaks.** This difference can explain why the downstream gain is smaller.
- **The co-activation pass is short.** 100,000 tokens from one corpus. A rare pole's co-activations are noisy.
- **One sample of 30 poles of each model,** from VERIFIED records only.

## Decision

The issue adds a `WiringMethod` value only if TWERA agrees better. It does upstream, in every model. Downstream, the result is mixed. Adding the value changes the record schema, so the change and its scope are left for #10438. Whether the proposer may see any wiring is a separate question, recorded on the [literature page](../literature/circuits-may-2026-update.md).
