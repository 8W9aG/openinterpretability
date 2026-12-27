# Which false hypotheses only one reviewer's probes catch

This analysis answers the second part of [issue #3200](https://github.com/8W9aG/openinterpretability/issues/3200), in [issue #8698](https://github.com/8W9aG/openinterpretability/issues/8698). `reviewer-false-positives.md` gave each reviewer's false-positive rate on random swaps and shuffled labels, with one reviewer's probes per hypothesis. It could not say what the registry loses when one reviewer is left out. Here three reviewers write probes for the same false hypotheses. Reported, not gated.

The rows are in `reviewer-leave-one-out.jsonl`, one per unit. `scripts/reviewer_leave_one_out.py` writes them. The reviews are by `neuron-reviewer` subagents, so the script itself runs no model.

## Method

**The false hypotheses.** The maintainer chose harder false hypotheses (issue #8698, option 1). Each of 40 units takes a VERIFIED hypothesis of neuron A and pairs it with neuron B. B is the partner of A with A's pole that has the highest co-activation lift in A's stored scan (`correlated_neurons`). A's hypothesis is partly right about B, because the two neurons fire together. A random swap is easier to reject. The units are 28 of Qwen2.5-0.5B and 12 of GPT-2, one record each.

**The reviews.** Sonnet 5.5, Opus 5.6 and Haiku 5.5 each review all 40 units: 120 reviews. Each reviewer gets A's hypothesis with B's scan evidence, and writes 10–30 probes. The probes are measured on B.

**Caught.** A unit is *caught* by a reviewer when at least one of the three gates that the probes decide fails: specificity, sensitivity and beats-the-confound-baseline. The proposer's gates and the independence gate are left out, as in `reviewer-false-positives.md`. *Only* a reviewer catches a unit when no other reviewer does.

**Reused probes.** A fourth arm measures A's own probes on B. It is the baseline of the earlier swap analysis.

## Results

### Catch rate

Each rate is of 40 units, with the 95% Wilson interval.

| Reviewer | Any probe gate | Specificity | Sensitivity | Beats confound baseline |
| --- | --- | --- | --- | --- |
| Sonnet 5.5 | 37 (93%, 80–97%) | 12 (30%, 18–45%) | 32 (80%, 65–90%) | 34 (85%, 71–93%) |
| Opus 5.6 | 38 (95%, 83–99%) | 15 (38%, 24–53%) | 37 (93%, 80–97%) | 38 (95%, 83–99%) |
| Haiku 5.5 | 38 (95%, 83–99%) | 6 (15%, 7–29%) | 35 (88%, 74–95%) | 36 (90%, 77–96%) |
| A's own probes | 37 (93%, 80–97%) | 7 (18%, 9–32%) | 34 (85%, 71–93%) | 36 (90%, 77–96%) |

Outcomes, as REJECTED and NEEDS_REVISION of 40: Sonnet 20 and 20, Opus 32 and 8, Haiku 22 and 18, A's own probes 18 and 22. No arm gave VERIFIED.

**Any probe gate catches 93–95% of the swaps, so the choice of reviewer barely matters for them.** The partner swap fails sensitivity or the confound baseline almost always: the probes that were written for A fire little on B. The intervals overlap, and the three reviewers do not differ at this resolution.

**The specificity gate is where the reviewers differ.** It is the gate that catches a hypothesis that is too broad: the hard negatives fire on B. Opus catches 15 units, Sonnet 12 and Haiku 6. The Opus and Haiku intervals (24–53% and 7–29%) overlap only a little. Haiku is the most lenient reviewer: its hard negatives are the least likely to fire on B. A's own probes catch 7, near Haiku.

### Leave-one-out

| Gate | Caught by all three | Caught by none | Only Sonnet | Only Opus | Only Haiku |
| --- | --- | --- | --- | --- | --- |
| Any probe gate | 34 | 0 | 1 | 0 | 0 |
| Specificity | 5 | 22 | 2 | 6 | 0 |
| Sensitivity | 30 | 2 | 0 | 2 | 0 |
| Beats confound baseline | 32 | 0 | 1 | 3 | 0 |

- **Leave out one reviewer, and the any-gate catch loses at most one unit.** Only s03 is caught by Sonnet alone. No unit escapes all three.
- **On specificity, leaving out Opus loses six units.** They are s05, s06, s19, s26, s31 and s38. Sonnet alone catches s00 and s39. No unit is caught by Haiku alone. Leaving out Haiku loses nothing.
- **22 of 40 units are caught on specificity by no reviewer.** B's own negatives are plausible for A's hypothesis, so the hypothesis may be partly true of B.
- **Pairwise agreement on the any-gate catch** is the count of units where two reviewers agree. Opus and Haiku agree on 38, Sonnet and Opus on 35, and Sonnet and Haiku on 35. On specificity: Sonnet and Haiku 34, Sonnet and Opus 31, Opus and Haiku 29.

### Does the overlap of top examples matter?

A's top examples and B's overlap by a mean of 3.3 (0 on 17 units, up to 13). On the 23 units with overlap, specificity catches are Sonnet 8, Opus 8, Haiku 6. On the 17 with no overlap they are 4, 7 and 0. The neurons that fire on the same text are not easier for the reviewers to separate on specificity. Haiku catches none of the 17 with no overlap.

By model, specificity catches are, for Qwen2.5-0.5B (28 units), Sonnet 7, Opus 10, Haiku 4, and for GPT-2 (12), 5, 5 and 2.

## What this means

- **The registry loses almost nothing to the choice of reviewer on hypotheses of this kind.** Any one of the three catches 93–95% of partner swaps, and the union catches all 40.
- **The choice shows on the specificity gate.** Opus has the most catches, and six that no other reviewer makes. A registry that used Haiku alone would accept more hypotheses that fire on a neighbour neuron.
- **This agrees with `reviewer-false-positives.md` and `reviewer-crossover.md`.** The reviewer matters little for plainly false hypotheses, and a little more where a hypothesis is partly right.

## Caveats

- **B may share A's feature.** A "false" hypothesis here is partly true of B, because the neurons are correlated. A reviewer that fails to catch the unit on specificity may be right. Nothing here shows that B does not encode the hypothesis.
- **Forty units, one record each.** The intervals are wide. A difference of a few units between reviewers is not shown to be real. The six Opus-only specificity catches are the one clear pattern.
- **The models are self-reported by the subagents.** Each reviewer's model comes from the agent that the script names, not from a check.
- **Unit and hypothesis mismatches.** The reviewers flagged some units whose hypothesis text names other neurons (s25, s27, s38) or whose top examples differ from the claim (s28). The probes were labelled by the hypothesis as written, and the data keeps these units.
- **The token check is not part of this flow.** It is a gate of the full review. This page does not claim a verdict.
- **Two reviewers of the registry are missing.** DeepSeek Flash and Muse Spark 1.3 wrote most stored probes. They are not in this study.
- **The partner is the most-correlated neuron of the scan, not of the model.** It depends on each scan's corpus.

## Reproduce

```bash
uv run python scripts/reviewer_leave_one_out.py prepare --device cpu
# a neuron-reviewer subagent of each model writes review.probes.json for each prompt
uv run python scripts/reviewer_leave_one_out.py measure
uv run python scripts/reviewer_leave_one_out.py report --out docs/analyses/reviewer-leave-one-out.jsonl
```

The probe sets need new reviewers, and `exchange/leave-one-out/` is not kept.
