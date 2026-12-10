# The untrained-model null

Run on 2026-11-14 for issue #3202, with `scripts/untrained_null.py`. The rows are in `untrained-null.jsonl`, one per unit, and the summary is in `untrained-null.json`. Reported, not gated.

The question: does the protocol verify units of a model that learned nothing? The null calibrations (`null-calibration.md`) vary the hypotheses and the basis, but not the weights. A random network still has structure, because token and position embeddings give its neurons something to respond to. So some random units may verify, and zero isn't the expected rate. A rate near the trained model's would mean the protocol rewards something other than what the model learned.

## Method

- **Units.** 20 GPT-2 small positive poles, with the layer drawn uniformly and then the neuron (seed 3202). Each pole is audited twice: on the trained weights, and on a copy of the same architecture with fresh weights (`from_config`, seed 0). Negative poles are left out, because in GPT-2 most of them are default-on (`position-zero.md`).
- **Blinding.** The 40 units are shuffled under opaque names, and every prompt names GPT-2. Proposers measured their texts only through `scripts/measure_unit.py`, which runs the unit's own weights. Reviewers saw only the submission. Two deviations, both on the issue:
  - The first 9 proposers could tell what the study tested, so their answers were discarded and all 40 were proposed again under neutral names.
  - Two units each got a second proposer run by mistake. The first, submitted proposal was kept for both.
- **Pipeline.** The scan used the registry corpus, the 200,000-token sample, 128-token windows and float32. Each unit then got:
  - one `neuron-proposer` (Claude Opus 5.5).
  - one `neuron-reviewer` (Claude Sonnet 5.5), writing 30 probes: 20 hard negatives and 10 holdouts.
  - today's decision rule, applied to the measured probes and counterfactuals, as `null_calibration.review_probes` does. Causal metrics and wiring are left out, because they aren't gated.

## Result

| Arm | Units | VERIFIED | Passes without the proposer's gates | Mean balanced accuracy | REJECTED |
| --- | --- | --- | --- | --- | --- |
| Trained GPT-2 | 20 | 9 (45%, 95% CI 26–66%) | 11 | 0.87 | 0 |
| Random-init GPT-2 | 20 | 2 (10%, 95% CI 3–30%) | 2 | 0.62 | 8 |

- **The protocol rewards what the model learned.** Trained units verify 4.5 times as often (one-sided Fisher exact p = 0.015). No scan stopped in either arm.
- **Random units fail on specificity.** The gate failed on 17 of the 20 untrained units, and `beats_confound_baseline` on 11. Their hypotheses are broad, because their top examples share no theme, and the reviewers' hard negatives fire too.
- **Pairs agree with the totals.** In 9 of the 20 pairs the trained unit verified and its untrained twin did not. In 2 the reverse held, and in 9 neither verified.

## What the two random units that verified claim

Both claims are about context length, not about a token or a meaning:

- **u01 (L11/N2129+).** "A diffuse, context-wide dial". It is silent at the start of a text, then 0.1–0.5 of max on many tokens after about 20. It peaks on paragraph breaks and word pieces.
- **u09 (L10/N2881+).** "Silent on short texts (roughly the first 20–30 tokens)" and sporadic later, on determiners after prepositions and on technical word pieces.

A random GPT-2 still adds a position embedding to every token, random but fixed. So its neurons can respond to how far into a text a token sits, and these two do. The reviewers tested the claims as stated: short hard negatives and long holdouts. In u01 the holdouts averaged 35 words against 14 for the negatives, and in u09 90 against 37. A rule that reads only probe length would have scored about as well as the hypothesis. The confound baseline can't catch this, because it tries token-identity, position-profile and never-active rules, but no rule of probe length.

## Second run: a new draw and a new random seed

Run on 2026-12-04 for issue #3794. The rows are in `untrained-null-3794.jsonl` and the summary is in `untrained-null-3794.json`. `untrained-null.json` stays the first run's, because `scripts/verified_ppv.py` reads it.

The method is the first run's, with two changes:

- **A new draw of 20 positive poles** (seed 3794). No pole is in both runs.
- **New random weights** (`from_config`, init seed 1), so the untrained arm is a different random network.

The blinding, the agents and the decision rule did not change. The plan is in the cache directory, outside the repo, and the units are under `exchange/p3794/`. Three deviations are on the issue. Three reviews had 31 probes, so new reviewers wrote them again. Two proposers ran a schema command that loads no model. The scan ran in smaller batches.

| Arm | Units | VERIFIED | Passes without the proposer's gates | Mean balanced accuracy | REJECTED |
| --- | --- | --- | --- | --- | --- |
| Trained GPT-2 | 20 | 14 (70%, 95% CI 48–86%) | 14 | 0.87 | 0 |
| Random-init GPT-2 (seed 1) | 20 | 3 (15%, 95% CI 5–36%) | 3 | 0.70 | 4 |

- **The gap holds.** Trained units verified 4.7 times as often (one-sided Fisher exact p = 0.0005). No scan stopped in either arm.
- **Random units fail on specificity again.** The specificity gate failed on 16 of the 20 untrained units, and `beats_confound_baseline` on 15. In the trained arm these gates failed on 5 and 4 units.
- **Pairs.** In 13 pairs the trained unit verified and its untrained twin did not. In 2 the reverse held, in 1 both verified, and in 4 neither did.
- **The trained rate moved more than the untrained rate.** It went from 45% to 70%. The two trained intervals overlap, so 20 poles are too few to say whether the draws differ or this is chance.

### Both runs together

| Arm | Units | VERIFIED | Rate (95% CI) |
| --- | --- | --- | --- |
| Trained GPT-2 | 40 | 23 | 57.5% (42–72%) |
| Random-init GPT-2 (seeds 0 and 1) | 40 | 5 | 12.5% (5.5–26%) |

One-sided Fisher exact p = 0.00002. The two untrained runs agree: 2 of 20 and 3 of 20.

### What the three random units that verified claim

All three are context-length claims again, like the first run's two:

- **u11 (L11/N2324+).** "Broad, diffuse pole with no single trigger". It is active-weak in most passages of about 20 tokens or more, and short everyday sentences stay below the line.
- **u32 (L2/N2908+).** "Context-length-driven unit with no lexical trigger". It is near zero for the first 10–15 tokens, then weakly active after 20 or more tokens of context.
- **u37 (L0/N630+).** "Position-gated token detector". Texts of 8 tokens or fewer stay below the line, and texts of about 15 tokens or more cross it weakly. Its trained twin (u06) also verified, with a claim about separator punctuation after numbers, dates and code.

The reviewers again tested these claims with short hard negatives and long holdouts. The negatives averaged 4.5, 15 and 4 words, and the holdouts 22, 36 and 18. On u11 and u37, a rule that reads only probe length matches every one of the reviewers' labels. Its cut is at 13 and 12 words. On u32 its balanced accuracy is 0.85. So a length control would test all five random passes of both runs. None of them is a claim about a token or a meaning.

### Does the 10% hold?

Yes, as an estimate for GPT-2 small under this protocol. The second run's untrained rate is 15% (5–36%), and both runs together give 12.5% (5.5–26%). The pooled interval is narrower than the first run's 3–30%, and its top is now 26%. The rate is not a false-positive rate for every claim. All five random passes are length claims. So the rate for token or meaning claims is likely much lower, and the rate for length claims is higher.

## Limits

- **40 pairs over two seeds, one model.** The pooled interval is still wide, and its top is 26%. A second model may give another rate.
- **One proposer and one reviewer model.** Both are Claude models.
- **No causal metrics or wiring.** These aren't gated, but a random unit might differ on them.
- **Blinding was partial.** Proposers and reviewers could see that the untrained units' top examples share no theme, and that may have shaped how much effort a hypothesis got.

## What this means

- **The protocol passes the sanity test, twice.** It does not verify random units at the trained rate, with two draws and two random seeds.
- **Length-based claims need a length control.** All five random passes over both runs were "fires once the text is long enough" hypotheses, tested with short negatives and long holdouts. Issue #3525 holds adding probe length to the confound baseline. That would change the decision rule, so it needs a protocol bump.
- **The explanation scores separate the arms less well than the verdict.** [`untrained-scores.md`](untrained-scores.md) (#5758) scored the first run's 40 units. Detection and embedding scores don't separate trained from random units, and fuzzing separates them weakly (AUROC 0.77).
- **Quote the untrained rate for GPT-2 small as 12.5% (95% CI 5.5–26%),** over 40 units and two seeds. A second model (Qwen2.5-0.5B) is the next test of whether the rate depends on the model.
