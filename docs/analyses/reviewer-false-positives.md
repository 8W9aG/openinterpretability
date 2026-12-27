# Which reviewers catch false hypotheses

This analysis answers the first part of [issue #3200](https://github.com/8W9aG/openinterpretability/issues/3200). It gives each reviewer model's false-positive rate on hypotheses known to be false. The reviewer crossover (`reviewer-crossover.md`) shows that the reviewer explains 6–8% of the variance in verdicts. This page asks whether one reviewer's probes let more false hypotheses through than another's.

The rows are in `reviewer-false-positives.jsonl`, written by `scripts/reviewer_false_positives.py`. The script runs no model and makes no LLM call. It reads the null calibration's rows. Reported, not gated.

## Method

**The false hypotheses.** Two nulls of the null calibration (`null-calibration.md`) have hypotheses known to be false:

- *Shuffled labels* (1,151 records): each record's probe labels are permuted 200 times. The rate is the mean share of permutations VERIFIED.
- *Swapped unit* (255 swaps): each VERIFIED hypothesis is scored with its own probes on a random other neuron of its layer and pole. The rate is the share of swaps VERIFIED.

**The reviewer.** In both nulls, each row keeps the probes of one record, which one reviewer model wrote. The script joins each row to its record. It takes the reviewer from `verdict.reviewer_agent_model` and the proposer from `submission.submitting_agent_model`. Names are normalised as in `verified-vs-detection.md`: `external/`, context tags such as `[1m]` and `-contributor` are dropped. A reviewer, or a proposer and reviewer pair, with fewer than 20 rows goes into *other*.

**Without the proposer's gates.** As in the null calibration, each rate is also given with every gate but `counterfactual_reproduction` and `lookahead_consistent`. The proposer measures those two before it submits. The rate without them is the one that applies to an honest proposer with a wrong hypothesis.

**No leave-one-out.** The issue also asks what the registry loses when one reviewer is left out: the false hypotheses that only that reviewer's probes catch. That needs probes from several reviewers on the same false hypothesis. No stored data has them. The probe sets of the reviewer crossover and of the fresh-probe swaps were written to `exchange/`, which isn't kept. The maintainer chose to measure only what the stored data allows (issue #3200, option 1). New reviews give it in `reviewer-leave-one-out.md` (issue #8698).

## Results

### Shuffled labels

| Proposer | Reviewer | Records | Median probes | VERIFIED | Without proposer's gates | VERIFIED probe sets | VERIFIED, on those |
| --- | --- | --- | --- | --- | --- | --- | --- |
| all | all | 1151 | 16 | 1.97% | 2.24% | 342 | 4.26% |
| all | claude-sonnet-5-5 | 108 | 16 | 3.06% | 3.09% | 63 | 4.81% |
| all | deepseek-flash | 532 | 16 | 2.10% | 2.13% | 199 | 3.68% |
| all | gemini-3.8-flash | 22 | 16 | 3.07% | 3.07% | 9 | 6.61% |
| all | muse-spark-1.3 | 458 | 16 | 1.51% | 2.05% | 62 | 5.17% |
| all | other | 31 | 16 | 1.89% | 3.35% | 9 | 4.67% |
| claude-opus-5-5 | claude-sonnet-5-5 | 103 | 16 | 2.97% | 3.00% | 59 | 4.75% |
| deepseek-flash | deepseek-flash | 486 | 16 | 2.18% | 2.21% | 188 | 3.72% |
| deepseek-flash | muse-spark-1.3 | 46 | 16 | 3.48% | 3.54% | 19 | 5.71% |
| muse-spark-1.3 | deepseek-flash | 30 | 16 | 0.68% | 0.83% | 2 | 1.50% |
| muse-spark-1.3 | muse-spark-1.3 | 398 | 16 | 1.25% | 1.87% | 39 | 4.88% |
| other | other | 88 | 16 | 2.51% | 3.05% | 35 | 4.97% |

**Over all records, the reviewers range from 1.5% to 3.1%. Most of that range comes from how many of each reviewer's probe sets were VERIFIED.** The null calibration found that a VERIFIED probe set is several times as easy to fool as a REJECTED one (4.3% against 0.5–0.8%). Sonnet's records are 58% VERIFIED (63 of 108), and Sonnet has the highest rate, 3.1%. Muse Spark 1.3's are 14% VERIFIED (62 of 458), and Muse Spark has the lowest, 1.5%. On the VERIFIED probe sets alone, the four named reviewers range from 3.7% (DeepSeek Flash) to 6.6% (Gemini Flash, 9 sets). The three with more than 60 sets are within 1.5 points: 3.7%, 4.8% and 5.2%. Every reviewer's median probe set has 16 probes, so probe count doesn't explain the differences.

**The proposer and the reviewer are confounded.** 89% of records (1,026 of 1,151) were proposed and reviewed by the same model, or by Opus and Sonnet as a pair. Only two crossed cells have 20 or more records. Within them, the reviewer doesn't change the rate in one direction. DeepSeek Flash's hypotheses reviewed by Muse Spark 1.3 reach 3.5%, against 2.2% with DeepSeek Flash. Muse Spark 1.3's hypotheses reviewed by DeepSeek Flash reach 0.7%, against 1.3% with Muse Spark 1.3. In both crossed cells the rate follows the reviewer's share of VERIFIED probe sets. So no reviewer stands out once that share is counted.

### Swapped unit

| Proposer | Reviewer | Swaps | VERIFIED | Without proposer's gates | Failed sensitivity | Failed specificity | Failed confound baseline | Median balanced accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| all | all | 255 | 0/255 (0.0% [0.0, 1.5]) | 5/255 (2.0% [0.8, 4.5]) | 224/253 | 47/253 | 223/253 | 0.50 |
| all | claude-sonnet-5-5 | 57 | 0/57 (0.0% [0.0, 6.3]) | 1/57 (1.8% [0.3, 9.3]) | 53/57 | 9/57 | 52/57 | 0.50 |
| all | deepseek-flash | 136 | 0/136 (0.0% [0.0, 2.7]) | 1/136 (0.7% [0.1, 4.0]) | 125/135 | 20/135 | 124/135 | 0.50 |
| all | muse-spark-1.3 | 46 | 0/46 (0.0% [0.0, 7.7]) | 1/46 (2.2% [0.4, 11.3]) | 37/45 | 13/45 | 37/45 | 0.50 |
| all | other | 16 | 0/16 (0.0% [0.0, 19.4]) | 2/16 (12.5% [3.5, 36.0]) | 9/16 | 5/16 | 10/16 | 0.58 |
| claude-opus-5-5 | claude-sonnet-5-5 | 53 | 0/53 (0.0% [0.0, 6.8]) | 0/53 (0.0% [0.0, 6.8]) | 50/53 | 9/53 | 49/53 | 0.50 |
| deepseek-flash | deepseek-flash | 127 | 0/127 (0.0% [0.0, 2.9]) | 1/127 (0.8% [0.1, 4.3]) | 117/126 | 18/126 | 116/126 | 0.50 |
| muse-spark-1.3 | muse-spark-1.3 | 28 | 0/28 (0.0% [0.0, 12.1]) | 1/28 (3.6% [0.6, 17.7]) | 19/27 | 13/27 | 19/27 | 0.51 |
| other | other | 47 | 0/47 (0.0% [0.0, 7.6]) | 3/47 (6.4% [2.2, 17.2]) | 38/47 | 7/47 | 39/47 | 0.51 |

The intervals are 95% Wilson intervals. The "failed" columns count the swaps that reached the review: 2 swaps stopped at the scan as default-on.

**No reviewer's probes let a swapped hypothesis reach VERIFIED.** Without the proposer's gates, the three main reviewers pass 0.7% to 2.2% of swaps, and their intervals overlap. The five that pass are spread over the reviewers. Sonnet, DeepSeek Flash and Muse Spark 1.3 have one each. Gemini Flash and an older Muse Spark have the other two. Sonnet's one pass is on a DeepSeek Flash hypothesis. With at most 5 passes in 255, the data can't rank the reviewers.

**The reviewers' probes fail a false hypothesis in slightly different ways.** Sonnet's and DeepSeek Flash's probes fail on sensitivity in 93% of swaps, and on specificity in 15–16%. Muse Spark 1.3's fail on sensitivity in 82% (37 of 45), and on specificity in 29% (13 of 45). Muse Spark's hard negatives fire on the other neuron more often. That is a difference of style, not of catch rate: each reviewer's probes reject nearly every swap.

## What this means

- **On these nulls, the reviewer barely changes the false-positive rate.** The reviewers' rates differ by about a point on shuffled labels, and the difference follows their share of VERIFIED probe sets. On swapped units, every reviewer is at 0% with all gates and 1–2% without the proposer's.
- **So the reviewer's effect on verdicts (`reviewer-crossover.md`) is likely in the partly right hypotheses, not in the plainly false ones.** A random swap or a random relabelling is easy to reject. The reviewers may differ on a hypothesis that is partly right about its unit. That is the test the issue's option 3 proposes: a swap to the most-correlated neuron of the layer, with several reviewers writing probes on each.
- **The leave-one-out is in `reviewer-leave-one-out.md`.** Three reviewers wrote probes for 40 swaps to the most-correlated neuron. Any one of them catches 93–95%, and the union catches all 40.

## Caveats

- **Proposer and reviewer are confounded.** Most records have one model as both, so a reviewer's rate is also its proposer's. The two crossed cells are small (46 and 30 records).
- **The swap null's counts are small.** 5 passes in 255 can't separate reviewers. The fresh-probe swaps had one reviewer (Sonnet), so they can't either.
- **Permutations within a record are not independent.** As in the null calibration, the shuffled-label rates have no interval.
- **The names are normalised.** The *other* group pools reviewers with fewer than 20 rows: GLM, Haiku, older Muse Spark versions and others.

## Reproduce

```bash
uv run python scripts/reviewer_false_positives.py --out docs/analyses/reviewer-false-positives.jsonl
```
