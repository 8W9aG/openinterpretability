# Can embeddings estimate a claim's specificity before review?

Issue #9209. A failed review costs a reviewer, the probe measurement and the judges. This page asks if a cheap estimate can find a draft that is too broad or too narrow before it is submitted. The estimate embeds the explanation and the corpus windows. The windows nearest to the explanation are those where the claim says that the unit fires. The share of them that do fire is the claim's estimated precision.

**Answer: no.** The estimate measures how often the unit fires, not how good the explanation is. Between two explanations of one unit, it picks the more specific one no better than chance. So `open-interpretability measure` and the proposer don't get it.

## Method

`scripts/claim_specificity_calibration.py` reads each stored detector record that has a specificity and a weekly corpus on the maintainer's machine (2026-W49 and 2026-W50). That gives 927 records. Three have a corpus where the unit fires on no window or on every window, and are left out. The other 924 records are of 430 units in all four configured models: 194 `VERIFIED`, 507 `NEEDS_REVISION` and 223 `REJECTED`. Records from 2026-11-20 up to 2026-W49, which the issue also names, have no weekly corpus on that machine.

1. Cut the unit's whole weekly corpus into 32-token windows, and measure the unit on each window alone. A window fires when its peak is at least the review's activation line.
2. Embed the windows and the explanation with `sentence-transformers/all-MiniLM-L6-v2`, the embedder of the near misses (#9208). Rank the windows by their cosine with the explanation.
3. Take the claimed band: the top of the ranking, with as many windows as fire, and at least 20.

The scores of a record are:

- **Estimated precision (the primary score):** the share of the claimed band that fires.
- **Estimated recall:** the share of the firing windows that are in the band. It is the same number as precision, except when fewer than 20 windows fire. So the two can't tell a broad claim from a narrow one.
- **Precision minus the base rate.** The base rate is the share of all windows that fire.
- **Cosine AUROC:** how well the cosine separates the firing windows from the others, over the whole corpus.

Jev is the second method that the issue asks for. #9220 already asked Jev about 668 of these records, with 100 balanced windows each ([`draft-simulator.md`](draft-simulator.md)). Those stored answers are used here, so this page made no LLM call.

The intervals are 95% bootstrap intervals from 2,000 resamples of units, because attempts on one unit aren't independent. Within a unit, two explanations are compared when their specificities differ by at least 0.05 and they share a corpus. The accuracy is the mean over units, and a tie counts as half.

The decision rule was posted on #9209 before any score was computed. The primary score had to pass three checks:

- a positive correlation with specificity across records, with its interval above 0.
- an accuracy within a unit with its interval above 0.5.
- a correlation at least as high as Jev's on the shared records.

The numbers are in [`claim-specificity.json`](claim-specificity.json).

```bash
uv run python scripts/claim_specificity_calibration.py \
    --jev-cache logs/draft-simulator.jsonl --out docs/analyses/claim-specificity.json
```

## Results

The primary score fails all three checks. On all 924 records (1,190 pairs in 174 units):

| Score | Spearman ρ with specificity | AUROC, `VERIFIED` | Accuracy within a unit |
| --- | ---: | ---: | ---: |
| **Estimated precision** | **−0.608** (−0.665 to −0.539) | 0.311 | **0.455** (0.395 to 0.514) |
| Estimated recall | −0.608 (−0.665 to −0.538) | 0.311 | 0.455 (0.395 to 0.514) |
| Precision minus the base rate | +0.207 (0.117 to 0.288) | 0.621 | 0.455 (0.395 to 0.514) |
| Cosine AUROC | +0.254 (0.174 to 0.327) | 0.635 | 0.461 (0.399 to 0.522) |

On the 668 records that Jev also answered (1,089 pairs in 122 units):

| Score | Spearman ρ with specificity | AUROC, `VERIFIED` | Accuracy within a unit |
| --- | ---: | ---: | ---: |
| Estimated precision | −0.572 (−0.634 to −0.486) | 0.283 | 0.451 (0.379 to 0.524) |
| Precision minus the base rate | +0.261 (0.170 to 0.341) | 0.654 | 0.451 (0.379 to 0.524) |
| Cosine AUROC, whole corpus | +0.240 (0.148 to 0.330) | 0.638 | 0.438 (0.368 to 0.514) |
| Cosine AUROC, Jev's 100 windows | +0.055 (−0.039 to 0.158) | 0.538 | 0.399 (0.327 to 0.468) |
| Jev AUROC, the same 100 windows | +0.138 (0.015 to 0.254) | 0.626 | 0.513 (0.441 to 0.584) |

- **The estimate is the unit's base rate.** The median precision is 0.382 and the median base rate is 0.368. Their rank correlation is 0.985. The base rate alone has ρ = −0.609 with specificity. At a fixed base rate, the estimate's partial rank correlation with specificity is only −0.061. This control is post hoc: it was added to explain the negative sign, and it isn't in the decision rule. A unit that fires on much of the corpus also fires on the reviewer's hard negatives. [`proposer-routing.md`](proposer-routing.md) shows the same fall of `VERIFIED` with the unit's active share.
- **A threshold on it would do harm.** The issue's step would send back a draft with a low estimated precision. But the quarter of the records with the lowest estimate (below 0.20) has the highest `VERIFIED` rate, 39.4%. The quarter with the highest estimate has 9.5%.
- **Two secondary scores predict specificity across units, but not within one.** Precision minus the base rate and the cosine AUROC have positive correlations, and on the shared records they are higher than Jev's. But a draft goes back to be rewritten for the same unit. There, both intervals include 0.5, and both means are below it. These scores tell which units are easy to describe, not which draft is better. They weren't the primary score, and they would fail the second check too.
- **Jev is not clearly better at specificity within a unit.** Its unit mean of 0.513 includes chance. #9220 chose it for another result, its ranking of `VERIFIED` above other drafts, which this page doesn't test again.

## Decision

1. No `measure --claim`, no broad or narrow flag, and no proposer step that uses the estimate.
2. `measure --simulate` (#9220) stays as it is.
3. Nothing in a review, a gate or a record changes.

## Limits

- **One embedder.** MiniLM embeds a whole text. An explanation is often about one token's role, such as "the last piece of a split word", and a window's topic says little about that. A larger embedder could do better, and wasn't tested.
- **An explanation isn't a window.** The cosine compares a description with a text of another kind. The near misses (#9208) compare windows with windows, so this result doesn't speak against them.
- **The activation line is low.** It is a quarter of the unit's max, and a window counts as firing when one of its 32 tokens reaches it. That makes the base rates high. A stricter line could give another result. The review uses this line, so the calibration does too.
- **Attempts are revisions.** Two explanations of one unit come from different rounds, with different reviewers' probes. So their specificities have noise that no score can predict.
- **Most records are from one model.** 643 of the 924 are of `EleutherAI/pythia-70m`. The primary score's correlation is negative in each of the four models (−0.46 to −0.51).
