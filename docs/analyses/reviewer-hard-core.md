# Do reviewer models' false verdicts share a hard core?

This analysis answers [issue #8978](https://github.com/8W9aG/openinterpretability/issues/8978). Each reviewer model writes probes for the same units with known truth. The page gives each reviewer's false positives and false negatives, how much they overlap, and the error of three threshold votes. Reported, not gated.

The idea comes from Roth's lecture on boosting and hard cores ([`cis-7000-ai-alignment.md`](../literature/cis-7000-ai-alignment.md)). Suppose that no vote of the reviewers beats the best reviewer alone. Then their errors fall on a common set of units, a *hard core*, and more reviewers of the same kind do not help. Suppose instead that a majority vote beats each reviewer alone. Then the errors are spread out, and a second reviewer per claim pays.

The rows are in `reviewer-hard-core.jsonl`, one per review. The summaries are in `reviewer-hard-core.json`. `scripts/reviewer_core.py` writes both.

## Method

**Units with known truth.** There are 90 units:

- **10 true claims.** These are the planted neurons of [`ground-truth-calibration.md`](ground-truth-calibration.md): 7 token plants (#3201) and 3 context plants (#3593). A plant does what its claim says, by construction. If a reviewer fails a plant, that is a *false negative*.
- **40 random swaps.** These are the fresh-probe swaps of [`null-calibration.md`](null-calibration.md) (`swap-fresh`, s00–s39). Each swap pairs a VERIFIED claim with the evidence of a different, random neuron. If a reviewer passes a swap, that is a *false positive*.
- **40 partner swaps.** These are the units of [`reviewer-leave-one-out.md`](reviewer-leave-one-out.md) (#8698). Each pairs a VERIFIED claim with the evidence of the neuron that fires most often with it. They are harder false claims than random swaps, and they may be partly true (see *Caveats*).

**Reviewers.** Each reviewer is a `neuron-reviewer` session of one model. It reads the claim and the evidence, and writes 10–30 probes. It cannot run the model.

- **Sonnet 5.5** (`claude-sonnet-5-5`) is the recorded reviewer of all three studies. Its probes are the stored ones.
- **Sonnet 5.6, Opus 5.6 and Haiku 5.5** wrote fresh probes for the 50 plants and random swaps in this study: 150 reviews. Each session ran headless (`claude -p --agent neuron-reviewer --model <alias>`). Each reply names its model.
- **On the partner swaps**, the reviewers are those of #8698: Sonnet 5.5, Opus 5.6 and Haiku 5.5.

**The token check.** Each fresh plant review went through the probe-token check of the full review (`review --check-probes`), at most three rounds. The swaps did not need it: a check can only make a probe set agree better with the claim. #3201's recorded result for plants u05 and u06 is from before the check. This study uses its corrected result (`result-corrected.json`), so that every reviewer counts after the check. Before the check, Sonnet 5.5 failed u05 and u06: two false negatives.

**A pass.** A reviewer *passes* a unit when every gate that the probes decide passes: specificity, sensitivity and beats-the-confound-baseline. The proposer's gates (`counterfactual_reproduction`, `lookahead_consistent`) and the independence gate are left out, as in `reviewer-false-positives.md`. So a pass here is not a VERIFIED verdict. For example, all three fresh reviewers pass plants p3201-u02, p3201-u03 and p3593-u01, but each verdict is NEEDS_REVISION, because `lookahead_consistent` fails.

**Votes.** For each unit, a threshold vote passes it when *any* reviewer passes it, when *more than half* do (majority), or when *all* do. Each vote's errors are compared with each reviewer's errors alone.

**Two summaries.** The first has all four reviewers on the 50 units that each of them reviewed. The second has the three reviewers of #8698 (Sonnet 5.5, Opus 5.6 and Haiku 5.5) on all 90 units.

## Results

### Errors of each reviewer

Each interval is a 95% Wilson interval.

| Reviewer | False negatives (of 10 plants) | False positives, random swaps (of 40) | False positives, partner swaps (of 40) |
| --- | --- | --- | --- |
| Sonnet 5.5 | 0 (0–28%) | 0 (0–9%) | 3: s20, s32, s37 |
| Sonnet 5.6 | 0 (0–28%) | 0 (0–9%) | not reviewed |
| Opus 5.6 | 0 (0–28%) | 1 (0–13%): s10 | 2: s00, s03 |
| Haiku 5.5 | 0 (0–28%) | 1 (0–13%): s27 | 2: s03, s28 |

**No reviewer failed a plant after the token check.** Every error is a false positive.

**The two random swaps that pass are passed by one reviewer each.** Opus passes s10 (specificity 0.87, sensitivity 0.71), and the three other reviewers fail it on sensitivity. Haiku passes s27 (specificity 0.85, sensitivity 0.86), and the three others fail it on sensitivity. Both verdicts are NEEDS_REVISION, because the swap fails the proposer's counterfactual gate.

### Overlap

On the 50 units, no unit is an error of two reviewers. Each pair of reviewers has a Jaccard overlap of 0. Sonnet 5.5 and Sonnet 5.6 make no errors, so their overlap is not defined.

On the 90 units, one unit is an error of two reviewers: partner swap s03, passed by both Opus and Haiku. The Jaccard overlap of Opus and Haiku is 0.2 (1 shared unit of 5). The other two pairs have no shared unit.

**No unit is an error of every reviewer.** The hard core is empty in both summaries.

### Threshold votes

| Summary | Best reviewer alone | Any | Majority | All |
| --- | --- | --- | --- | --- |
| 4 reviewers, 50 units | 0 errors | 2 (s10, s27) | 0 | 0 |
| 3 reviewers, 90 units | 3 errors | 8 | 1 (partner s03) | 0 |

On the 90 units, the majority vote makes 1 error, and each reviewer alone makes 3. The all vote makes none. The any vote collects every reviewer's false positives, and it is the worst rule here.

## What this means

- **The reviewers' errors do not share a hard core on these units.** Their false positives fall on different units. A majority of three reviewers beats each reviewer alone (1 error against 3).
- **A second and third reviewer per claim would cut false positives.** With no false negatives, the strictest rule (all must pass) costs nothing here. That would not hold where the reviewers do fail true claims. Ten plants cannot show the false-negative cost of an all vote (see *Caveats*).
- **The token check matters more than the choice of model for false negatives.** Before the check, Sonnet 5.5 failed two of seven token plants. After it, no reviewer failed any plant.
- **This agrees with `reviewer-leave-one-out.md`.** There, the union of three reviewers caught every partner swap. Here the same data says that no partner swap is a false positive of all three.

## Caveats

- **Few true claims.** There are only 10 plants, and no reviewer failed one. A false-negative rate up to 28% per reviewer is consistent with this. The votes' false-negative cost is not measured.
- **Few errors.** The whole study has 8 distinct error units. A hard core of one or two units would be hard to tell from chance overlap.
- **Partner swaps may be partly true.** A partner neuron fires with the claim's neuron, so a "false positive" on a partner swap may be a fair pass. The random swaps do not have this problem.
- **The token check ran headless.** Each round asked the same model to correct its flagged probes. Haiku's p3201-u00 probes changed in all three rounds, so its last rewrite is not checked. Its result passes, and it is not an error.
- **The recorded Sonnet 5.5 reviews used the check of their own studies.** #3201's check was applied afterwards (`result-corrected.json`). #3593's check was part of its review.
- **Four Claude models only.** DeepSeek Flash and Muse Spark 1.3 wrote most stored probes. They are not in this study.
- **One probe set per reviewer and unit.** A second session of the same model could write different probes. Agreement within one model is not measured.

## Reproduce

```bash
uv run python scripts/reviewer_core.py prepare --reviewer claude-opus-5-6
# a neuron-reviewer session of that model writes review.probes.json for each prompt in
# exchange/reviewer-core/claude-opus-5-6/, and the plant reviews go through review --check-probes
uv run python scripts/reviewer_core.py measure --reviewer claude-opus-5-6
uv run python scripts/reviewer_core.py report > docs/analyses/reviewer-hard-core.jsonl
uv run python scripts/reviewer_core.py summary docs/analyses/reviewer-hard-core.jsonl \
  --reviewer claude-sonnet-5-5 --reviewer claude-opus-5-6 --reviewer claude-haiku-5-5
```

The plants need #3201's and #3593's planted models (`ground_truth.py plant`), in the cache folder. The fresh probe sets need new reviewers, and `exchange/reviewer-core/` is not kept.
