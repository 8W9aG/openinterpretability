# Rival readings and rerun disagreement

**Registry read:** commit `96e216ff4` (2026-12-03), 5,325 records.

Run on 2026-12-03 for issue #4771, with `scripts/rival_readings.py`. The rows are in `rival-readings.jsonl`.

    uv run python scripts/rival_readings.py --out docs/analyses/rival-readings.jsonl

Since #3197 the proposer may write up to three rival readings beside its hypothesis. The reviewer labels each probe with what each rival predicts. Each reading gets a balanced accuracy on the measured probes, and the verdict records the best reading, the *survivor* (`core/analysis/rivals.py`, `docs/PROTOCOL.md`). The verdict does not use them.

Reruns of one hypothesis agree on status only about half the time (`registry-stats.md`, `verdict-stability.md`). The question: do rival readings explain that?

## Method

- **Records.** Every record in `wiki/experiments/` with a verdict: 5,318. Of these, 1,941 have rivals. The first is from 2026-11-18.
- **A rival wins** when the survivor is not the hypothesis. Ties go to the hypothesis. The *margin* is the hypothesis's balanced accuracy less the best rival's.
- **Readings.** A *reading* of a hypothesis is an experiment on the unit with the same explanation and a probe set of its own, as in `registry-stats.md`. A sister study is not a reading. Nor is an experiment that reuses an earlier probe set (the rule of `builder/tree.py`). For each hypothesis with two or more readings, and rivals on the first, the later readings are compared with the first. Each hypothesis counts once: it *disagrees* if any later reading has another status (or another VERIFIED-or-not).
- **Separating probes.** A probe separates the readings when a rival's label differs from the hypothesis's label. It *fails* when the measured activity is not what the hypothesis predicts (`passed` is false). Only hard negatives and positive holdouts count.
- **Tests.** Fisher's exact test on the rerun tables. A permutation test (10,000 shuffles) on the margin. A two-proportion z test on the pooled probes, and a sign test on the per-record difference.

## The rival data (step 1)

| Measure | Records |
| --- | --- |
| With rivals | 1,941 |
| Two rivals / three rivals | 1,242 / 699 |
| Every probe has rival labels | 1,941 |
| A rival scored on no probe (label count did not match) | 3 |
| At least max(3, n/5) separating probes, as the reviewer prompt asks | 1,932 |

The pipeline works as designed. The reviewer labels every probe, and almost every review writes enough probes that separate the readings.

## How often a rival beats the hypothesis

**A rival wins on 504 of 1,941 records: 26.0% (95% CI 24.1% to 28.0%).** The median margin is +0.07, so the hypothesis usually leads, but not by much.

| Record's verdict | Records | A rival wins |
| --- | --- | --- |
| VERIFIED | 511 | 19 (3.7%) |
| NEEDS_REVISION | 1,030 | 191 (18.5%) |
| REJECTED | 400 | 294 (73.5%) |

- **A win mostly restates the verdict.** Both are computed on the same probes. A hypothesis that fails its probes usually loses to a rival that predicted the failures.
- **By proposer:** Claude Opus 5.5 18.9% (720 records), deepseek-flash 29.1% (650), muse-spark-1.3 31.4% (571).
- **By reviewer:** Claude Sonnet 5.5 19.6% (739), deepseek-flash 28.4% (626), muse-spark-1.3 31.5% (575).
- **By model:** GPT-2 small 37.1% (167), the others 25% (Pythia-70m 1,370, Qwen2.5-0.5B 224, Qwen2.5-1.5B 180).
- **By unit kind:** neuron poles 26.5% (1,738), attention heads 20.3% (177), superpositions 31% (26).

## Do rivals predict rerun disagreement?

46 hypotheses have rivals on their first reading and at least one later reading (47 later readings). 30 of them are random neuron poles.

| First reading | Hypotheses | Later status differs | Later VERIFIED-or-not differs |
| --- | --- | --- | --- |
| A rival won | 19 | 6 (32%) | 1 (5%) |
| The hypothesis won | 27 | 10 (37%) | 6 (22%) |
| Fisher's p | | 0.76 | 0.21 |

- **No.** Hypotheses that a rival beat do not disagree more on a rerun. If anything they flip VERIFIED-or-not less, because almost all of them start as not VERIFIED and stay there.
- **The margin does not help either.** Status disagreement: median margin 0.02 against 0.06 for agreement (p = 0.30). VERIFIED-or-not: 0.11 against 0.03 (p = 0.049), the wrong way for the idea. VERIFIED first readings have large margins, and they are the ones that can lose VERIFIED.
- **Within one first status, no signal.** First NEEDS_REVISION: later readings VERIFIED 20% after a rival won (5 hypotheses), 31% after the hypothesis won (13). First REJECTED: none of 18 later readings VERIFIED. First VERIFIED: no rival won, and 80% of later readings stayed VERIFIED (10).
- **Random neuron poles alone** give the same picture. Status differs in 3 of 10 against 8 of 20 (p = 0.70). VERIFIED-or-not differs in 1 of 10 against 6 of 20 (p = 0.37).

The sample is small. With 19 and 27 hypotheses, only a difference of about 40 points would be clear (80% power at p = 0.05). So this rules out a strong effect, not a weak one.

## Do separating probes fail more often?

| Probes | Separating: failed | Other: failed |
| --- | --- | --- |
| All | 12,420 of 38,066 (32.6%) | 4,531 of 20,011 (22.6%) |
| Hard negatives | 9,495 of 24,464 (38.8%) | 3,869 of 14,111 (27.4%) |
| Positive holdouts | 2,925 of 13,602 (21.5%) | 662 of 5,900 (11.2%) |

- **Yes, by 10 points on each kind.** Within one record, separating probes fail more often in 1,193 records and less often in 599 (sign test p < 0.0001). So it is not only that hard records have more separating probes.
- **Two in three probes separate the readings.** The reviewer prompt asks for at least one in five. Reviewers write many more, so most of a review's hard negatives are probes where the explanation's scope is in doubt.

## What this means

- **Rivals do not explain the rerun noise.** Which reading wins on one probe set does not predict whether a second probe set gives the same verdict. A win is mostly a restatement of the first verdict.
- **The noise is in the contested probes.** A separating probe is a point where two readings that fit the top examples predict differently. The explanation's text does not settle those points, and they fail half again as often as the rest. A rerun writes a new set of them, so its specificity and sensitivity move. This agrees with `verdict-stability.md`, where the `specificity` gate caused most flips.
- **No protocol change is proposed.** Step 3 of the issue asked for one only if a winning rival predicts a later verdict, and it does not. `PROTOCOL_VERSION` stays as it is.

## Limits

- **46 hypotheses with reruns.** Most reruns predate rivals (from 2026-11-18). The rerun comparison should be repeated when more hypotheses with rivals have a second reading (#8613).
- **Later readings are not random.** The planner asks for `replicate` after VERIFIED and `independent_review` after a self-review (`registry-stats.md`). So the rerun rates are given a first verdict.
- **Probe failures are not independent.** Probes in one review share the reviewer and the unit. The sign test, one vote per record, is the one to read.
- **A rival's labels come from the reviewer.** The reviewer writes what each rival predicts. A reviewer that misreads a rival makes separating probes that separate nothing.
