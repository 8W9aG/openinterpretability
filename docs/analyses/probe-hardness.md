# Probe hardness: do VERIFIED records hold under a different reviewer?

Run on 2026-12-03 for issue #3208, with `scripts/probe_hardness.py`. The rows are in `probe-hardness.jsonl`. A VERIFIED record passed one reviewer's probes. The question: if a different reviewer model writes new probes for the same submission, does the record stay VERIFIED? Easy probes from one reviewer, or from one contributor, would show as a low hold rate.

## Method

- **Sample.** Every VERIFIED MLP neuron pole under protocol 0.7, 0.8, 0.9 or 0.10, grouped by the model that reviewed it. Each group with 20 or more records gives 20 at random, seed 0, with each unit taken once. Four groups qualify: `claude-sonnet-5-5`, `deepseek-flash` (with its `[1m]` variant), `muse-spark-1.3` and `muse-spark-1.3-contributor`. That is 80 records: 35 on Qwen2.5-0.5B, 24 on gpt2, 15 on pythia-70m and 6 on Qwen2.5-1.5B.
- **Contributor.** No record has a contributor field. The `-contributor` suffix on the reviewer model marks the external contributor's records. The other three groups are the maintainer's.
- **Re-reviewer.** The maintainer chose Claude Sonnet 5.5 (`claude-sonnet-5-5`). Claude Opus 5.5 (`claude-opus-5-5`) re-reviews the records that Sonnet reviewed, so no record gets its own reviewer model again. Sonnet re-reviewed 60 records, and Opus 20.
- **Review.** Each re-reviewer is a `neuron-reviewer` subagent on today's prompt (`open-interpretability review`), with 30 probes split 20 hard negatives and 10 holdouts. Each then answered the token check (`neuron-reviewer` Method step 4) and fixed the labels that the tokens showed to be wrong. The reviewers never saw an activation.
- **Measurement.** Both probe sets are measured on the record's unit under today's code and policy (`null_calibration.review_probes`). *Own probes* are the record's stored probes. *New probes* are the re-review. A record **holds** when the new probes give VERIFIED. Measuring the own probes again keeps a code change since the record from counting against the new probes.
- **Isolation.** The sample names its records, whose verdicts hold the original probes. The reviewer isolation hook blocks `data/probe-hardness/`.

Commands:

    uv run python scripts/probe_hardness.py sample
    uv run python scripts/probe_hardness.py prepare
    uv run python scripts/probe_hardness.py check
    uv run python scripts/probe_hardness.py measure
    uv run python scripts/probe_hardness.py report --out docs/analyses/probe-hardness.jsonl

## Results

Each rate has its 95% Wilson interval.

### By contributor

| Contributor | Records | Own probes still VERIFIED | New probes VERIFIED (holds) | Mean balanced accuracy, own → new |
| --- | --- | --- | --- | --- |
| external contributor | 20 | 75.0% [53.1, 88.8] | 70.0% [48.1, 85.5] | 0.801 → 0.800 |
| maintainer | 60 | 96.7% [88.6, 99.1] | 65.0% [52.4, 75.8] | 0.894 → 0.865 |
| **All** | 80 | 91.2% [83.0, 95.7] | 66.2% [55.4, 75.7] | 0.871 → 0.849 |

### By original reviewer model

| Original reviewer | Records | Own probes still VERIFIED | New probes VERIFIED (holds) | Mean balanced accuracy, own → new |
| --- | --- | --- | --- | --- |
| `claude-sonnet-5-5` | 20 | 100.0% [83.9, 100.0] | 70.0% [48.1, 85.5] | 0.915 → 0.869 |
| `deepseek-flash` | 20 | 100.0% [83.9, 100.0] | 70.0% [48.1, 85.5] | 0.894 → 0.880 |
| `muse-spark-1.3` | 20 | 90.0% [69.9, 97.2] | 55.0% [34.2, 74.2] | 0.873 → 0.846 |
| `muse-spark-1.3-contributor` | 20 | 75.0% [53.1, 88.8] | 70.0% [48.1, 85.5] | 0.801 → 0.800 |
| **All** | 80 | 91.2% [83.0, 95.7] | 66.2% [55.4, 75.7] | 0.871 → 0.849 |

### Gates that fail

| Gate failed | Own probes | New probes |
| --- | --- | --- |
| `beats_confound_baseline` | 7 | 16 |
| `specificity` | 0 | 16 |
| `sensitivity` | 0 | 10 |
| `enough_holdouts` | 0 | 1 |

No other gate fails on either arm. Of the 27 records that do not hold, 25 end NEEDS_REVISION and 2 end REJECTED.

### By model

| Model | Records | Own probes still VERIFIED | Holds |
| --- | --- | --- | --- |
| Qwen2.5-0.5B | 35 | 30 | 28 |
| gpt2 | 24 | 22 | 14 |
| pythia-70m | 15 | 15 | 7 |
| Qwen2.5-1.5B | 6 | 6 | 4 |

## What it shows

- **About two in three VERIFIED records hold.** 53 of 80 hold, 66% [55%, 76%]. Of the 73 records whose own probes still pass today, 48 hold, 66% [54%, 76%].
- **That is below the noise of one reviewer.** With 30 probes, the same reviewer on the same prompt flips VERIFIED-or-not in about 10% of pairs, and in 18% with 20 probes (`verdict-stability.md`). A different reviewer flips about 34% of records. So most of the gap comes from which reviewer writes the probes, not from chance alone. The new probes fail the `specificity` gate on 16 records and `sensitivity` on 10. The own probes fail neither.
- **No contributor or reviewer stands out.** The external contributor's records hold at 70% and the maintainer's at 65%. Each reviewer group holds at 55–70%, and the intervals overlap widely. With 20 records a group, a gap smaller than about 30 points can't be seen. `muse-spark-1.3` is lowest, at 55%.
- **Seven records fail on their own probes today.** All seven fail `beats_confound_baseline` under today's code, all were reviewed by muse-spark-1.3, and five are the external contributor's. Their stored verdicts said VERIFIED, so today's confound baseline is stricter than the one that verified them, or it reads a different scan. That is a separate question from probe hardness: see the follow-up issue.
- **pythia-70m holds least.** 7 of its 15 records hold, against 28 of 35 on Qwen2.5-0.5B. The sample is small, and models and reviewer groups overlap, so this is a lead, not a finding.

## Limits

- **20 records a group.** Each group's interval is about ±20 points.
- **One re-review a record.** Part of each flip is the reviewer's own noise. Two re-reviews a record would separate it from the reviewer effect.
- **Labels were not checked by hand.** Each reviewer did the token check, and the token check rewrote probes whose tokens contradicted their labels. The rewritten probes had no second token check.
- **Contributor comes from a name suffix.** A record with no `-contributor` suffix counts as the maintainer's.
- **Only MLP neuron poles.** Heads and dictionary features are not in the sample.
- **Opus re-reviewed only Sonnet's records.** So the `claude-sonnet-5-5` row compares Sonnet's probes with Opus's, and the other rows compare with Sonnet's.
