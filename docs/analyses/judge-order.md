# Does the detection judge depend on the order of its windows?

Run on 2026-12-17 for issue #7084, with `scripts/judge_order.py`. The sample is in `judge-order-sample.jsonl`, the rows in `judge-order.jsonl` and the numbers in `judge-order.json`.

The detection judge reads about 50 held-out windows in one prompt. The score's seed sets their order (`openinterpretability/harness/scoring/explanation_scores.py`). LLM judges can change their verdict when two answers swap places (`docs/literature/llm-as-a-judge-mt-bench.md`). This matters for the even-split rule (`docs/PROTOCOL.md` §3, *Standing*, step 4). Under that rule, the newest reading of one side settles a split when its score is 0.05 or more above the other side's. If the order of the windows alone moved a score by 0.05, the rule could settle a split by chance.

## Method

- **Records.** 20 records from the sample of `rescore-pilot.md`, drawn with seed 7084: 10 VERIFIED and 10 others (9 NEEDS_REVISION and 1 REJECTED). The draw skipped records whose scores are not in the record (backfilled scores) and records whose stored windows lack one of the two labels. The sample has 8 units of Qwen2.5-0.5B, 10 of GPT-2, 1 of Qwen2.5-1.5B and 1 of Pythia-70m.
- **Windows.** Each record's stored detection windows and labels, from the evidence store. No model ran, so the windows and the labels are the same in every order. 19 records have 50 windows, 25 of each label. One (Qwen2.5-0.5B L5/N3663+) has 10.
- **Orders.** Five prompts per record:
  - *stored:* the order of the stored score.
  - *repeat:* the stored order again, in a new judge. It measures the judge's own noise when nothing changes.
  - *reversed*, *shuffle-1* and *shuffle-2:* the unit's slug seeds the two shuffles.
- **Judge.** Claude Haiku 5.5, the judge of `rescore-pilot.md`. One `explanation-judge` subagent answered each of the 100 prompts. No judge saw two prompts.
- **Measures.** The script maps each answer back to the stored windows. Per unit:
  - the balanced accuracy (BA) in each order.
  - the *range* and standard deviation of the BA over the four orders other than *repeat*.
  - the *order gap*, the mean absolute BA difference over the six pairs of those orders, and the *repeat gap*, |stored − repeat|.
  - the share of windows whose answer changes, over the same pairs and for the repeat.
  - the *position residual*: a window's answer minus its mean answer over all five prompts, averaged by the fifth of the prompt where the window stood. A positive first fifth means that the judge marks early windows active more often.

  The intervals are 95% bootstrap intervals over the 20 units, from 2,000 samples. The margin is `SCORE_MARGIN` in `openinterpretability/builder/standing.py`.

## Results

| Measure | Mean | 95% CI |
| --- | --- | --- |
| Order gap: mean BA difference between two orders | 0.019 | 0.011 to 0.028 |
| Repeat gap: BA difference, same order, two judges | 0.013 | 0.007 to 0.020 |
| Order gap minus repeat gap | 0.006 | −0.002 to 0.014 |
| Standard deviation of BA over four orders | 0.016 | 0.010 to 0.023 |
| Range of BA over four orders | 0.035 | 0.021 to 0.051 |
| Units whose range is 0.05 or more | 35% (7 of 20) | 15% to 55% |
| Pairs of orders whose BA differs by 0.05 or more | 13% | 5% to 23% |
| Repeats whose BA differs by 0.05 or more | 0% (0 of 20) | 0% to 0% |
| Windows whose answer changes between two orders | 5.3% | 3.1% to 7.8% |
| Windows whose answer changes on a repeat | 4.3% | 2.3% to 6.8% |
| Position residual, first fifth | +0.011 | +0.004 to +0.019 |
| Position residual, first minus last fifth | +0.016 | +0.002 to +0.033 |

The other fifths' residuals are between −0.005 and 0.000, and each interval includes 0. The mean BA does not depend on the order. It is 0.641 in the stored order and 0.648 on the repeat. It is 0.645 reversed, and 0.641 and 0.647 in the two shuffles.

The units with the widest range:

| Unit | Status | BA: stored, repeat, reversed, shuffle-1, shuffle-2 | Range |
| --- | --- | --- | --- |
| Qwen2.5-0.5B L17/N2416− | VERIFIED | 0.58, 0.60, 0.68, 0.64, 0.70 | 0.12 |
| GPT-2 L2/N2800− | NEEDS_REVISION | 0.88, 0.90, 0.90, 0.80, 0.90 | 0.10 |
| Qwen2.5-0.5B L15/N1365+ | NEEDS_REVISION | 0.54, 0.54, 0.48, 0.54, 0.52 | 0.06 |
| GPT-2 L11/N1796+ | NEEDS_REVISION | 0.56, 0.60, 0.56, 0.60, 0.54 | 0.06 |
| GPT-2 L5/N1438+ | VERIFIED | 0.50, 0.54, 0.52, 0.56, 0.50 | 0.06 |
| GPT-2 L5/N1921+ | VERIFIED | 0.52, 0.52, 0.58, 0.52, 0.54 | 0.06 |
| GPT-2 L9/N1223+ | NEEDS_REVISION | 0.78, 0.78, 0.80, 0.78, 0.84 | 0.06 |

Six units give the same BA in all five prompts.

## What this means

- **On average, the order effect is small, and most of it is the judge's own noise.** Two orders differ by 0.019 in BA. Two judges that read the same order differ by 0.013. The difference between the two, 0.006, has an interval that includes 0. With 25 windows of each label, one changed answer moves BA by 0.02, so a typical order change moves about one answer.
- **The judge marks early windows active slightly more often.** The judge marks a window in the first fifth of the prompt 1.1 points more often than its mean. That is a primacy effect, but it is small: about one more answer in 90 early windows.
- **The 0.05 margin is larger than the mean order effect, but not larger than the order effect on every unit.** The mean gap between two orders, 0.019, and its upper bound, 0.028, are below 0.05. But 13% of pairs of orders differ by 0.05 or more, and 7 of 20 units span 0.05 or more over four orders. No repeat in the same order differed by 0.05. So in about one pair of orders in eight, the order of the windows alone moves the score by the margin or more. On two units it moved by 0.10 and 0.12.
- **For the even-split rule.** The rule compares the scores of two readings, and each score has its own order. Each score has a standard deviation of 0.016 from order and judge noise. So the difference of two scores of equal explanations has a standard deviation of about 0.023. Under a normal approximation, that difference passes 0.05 about 3% of the time. On the units with a wide range, it passes 0.05 much more often. Other sources of noise also add to it: the window draw, and different judges for the two readings.

The order is a small part of a score's noise, but it is not negligible against a margin of 0.05. Whether to change the rule is the maintainer's decision. #14083 gives the options.

## Limits

- **20 units.** The intervals are wide. The share of units that reach the margin, 35%, could be anywhere from 15% to 55%.
- **Detection only.** The fuzzing judge reads fewer windows per prompt, and was not tested.
- **One judge.** Haiku 5.5 is the judge of `rescore-pilot.md`, but most stored scores came from other judges, such as DeepSeek and Muse. Another judge can be more or less sensitive to order.
- **One explanation per unit.** The windows of a weak explanation are harder to judge. The units with the widest range have BAs near 0.5 to 0.7, where the judge is unsure.
- **No backfilled scores.** The draw left them out, because their windows are not in the record.
- **One unit has 10 windows.** Its BA moves in steps of 0.2, but it gave the same answers in all five prompts.
