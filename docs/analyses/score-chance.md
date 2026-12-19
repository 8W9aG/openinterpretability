# Why explanation scores are at or below chance

**Registry read:** commit `5f82685bdb` (2026-12-18), 9,641 records.

Issue #3600. `score-sanity.md` (#3237) found that on about a quarter of the stored detection and fuzzing scores, the judge's recall is not above its false-positive rate. Such a score can't tell a wrong explanation from a right one. This analysis finds why. Run on 2026-12-18 with `scripts/score_chance.py`. The tables are in `score-chance.json`, and one row for each score is in `score-chance.jsonl.gz`. Reported, not gated.

## Method

- **Data.** Every stored detection and fuzzing score of a neuron pole: 8,070 detection scores and 7,989 fuzzing scores, from 8,227 records. A score is *at chance* when the judge's recall on the active windows is not above its false-positive rate on the inactive windows.
- **Causes.** Each score gets one cause, in this order:
  - **Uniform answer.** The judge gave the same answer to every window: all "yes" or all "no". Then recall equals the false-positive rate, whatever the explanation says.
  - **Few active windows.** The judge answered both ways, but fewer windows were active than in a full sample. A full sample has 25 for detection (5 bins × 5 windows) and 13 for fuzzing. The record's held-out text had too few active windows. This is step 2 of the issue.
  - **Mixed.** The judge answered both ways on a full sample, and still did not beat chance.
- **Splits.** The share at chance by judge, protocol version, model, relative depth, pole, verdict and month.
- **Sampling noise.** For each judge, the mean recall and false-positive rate over its *mixed* scores stand for an explanation of average quality. Each mixed score is drawn again 200 times from those two rates, with its own counts of windows. The share of draws at chance is what the sample size alone gives.
- **Repeat runs.** The rescore pilot (`rescore-pilot.md`, #4102) scored 200 records again with Claude Haiku, with two seeds and twice the windows. For those records, this analysis asks whether a stored score at chance is at chance again.

## Result

**More than half of the scores at chance are a uniform answer.**

| | Detection | Fuzzing |
| --- | --- | --- |
| Scores | 8,070 | 7,989 |
| At chance | 2,488 (31%) | 3,033 (38%) |
| Uniform answer | 1,341 (54% of those at chance) | 2,265 (75%) |
| Few active windows | 88 (4%) | 53 (2%) |
| Mixed | 1,059 (43%) | 715 (24%) |
| At chance, without the uniform answers | 1,147 of 6,729 (17%) | 768 of 5,724 (13%) |

The share at chance is higher now than in `score-sanity.md` (26% and 30%). Since then, the registry got many scores from a new judge. See *By judge, model and time*.

### Uniform answers come from two sources

| Judge | Detection scores | All yes | All no | Fuzzing scores | All yes | All no |
| --- | --- | --- | --- | --- | --- | --- |
| typesafe/jev-latest | 3,735 | 758 (20%) | 11 | 3,776 | 1,259 (33%) | 18 |
| deepseek-flash | 1,637 | 41 | 91 (6%) | 1,578 | 4 | 198 (13%) |
| muse-spark-1.3 | 1,335 | 34 | 136 (10%) | 1,309 | 0 | 410 (31%) |
| claude-haiku-5-5 | 927 | 26 | 123 (13%) | 920 | 0 | 265 (29%) |
| muse-spark-1.3-contributor | 335 | 61 (18%) | 39 (12%) | 307 | 1 | 83 (27%) |

- **Jev answers "yes" to every window.** Jev (`openinterpretability/agents/jev.py`) is the loops' judge since #8425. It gives a probability for each window. `judge_windows` calls a window "yes" when the probability is at or above a fixed cut: 0.35 for detection and 0.20 for fuzzing. The cuts come from 163 Haiku tasks, and they are low on purpose, to offset Jev's "conservative bias". On a fifth of the detection tasks and a third of the fuzzing tasks, every window is above the cut. Jev's ranking of the windows is lost, and the score is 0.50. This is 758 of 1,341 uniform detection scores, and 1,259 of 2,265 uniform fuzzing scores.
- **The LLM judges answer "no" to every fuzzing window.** In fuzzing, a window is "yes" only when its marks are *exactly* the tokens where the unit fires. On about 30% of their tasks, muse-spark-1.3 and Claude Haiku accept none of the marks. deepseek-flash does this on 13%. In detection, the LLM judges answer "no" to every window on 6% to 13% of their tasks. Then, as the judge reads the explanation, none of the windows holds what it names.

### By judge, model and time

| Judge | Detection at chance | Fuzzing at chance |
| --- | --- | --- |
| typesafe/jev-latest | 38% of 3,735 | 45% of 3,776 |
| deepseek-flash | 17% of 1,637 | 21% of 1,578 |
| muse-spark-1.3 | 25% of 1,335 | 39% of 1,309 |
| claude-haiku-5-5 | 26% of 927 | 34% of 920 |
| muse-spark-1.3-contributor | 55% of 335 | 48% of 307 |

- **The judge matters more than the unit.** The share at chance goes from 17% to 55% by judge. By the unit, it changes less. By depth, detection goes from 34% (early) to 27% (late). By pole, it is 30% (positive) and 34% (negative). By model, it goes from 12% (arwen-gpt2-medium, 52 scores) to 36%. Pythia-70m is at 36%, but most of its scores come from Jev.
- **The rise in December is Jev.** Detection scores at chance were 21% in November and 37% in December. Protocol 0.11, the loops' version when Jev came in, has the highest share: 40%.
- **The verdict follows the score, but only a little.** 22% of VERIFIED detection scores are at chance, against 32% of NEEDS_REVISION and 39% of REJECTED scores. So a score at chance is a weak sign of a worse explanation. But a fifth of VERIFIED explanations, which passed the adversarial review, also get one.

### Mixed scores at chance are mostly sampling noise

| | Detection | Fuzzing |
| --- | --- | --- |
| Mixed scores | 6,056 | 5,261 |
| At chance | 17.5% | 13.6% |
| At chance from the sample size alone | 10.3% | 10.1% |

If every explanation were as good as its judge's average, 25 + 25 windows would still put about 10% of scores at chance. That explains about 60% of the mixed detection scores at chance, and 74% of the mixed fuzzing scores. The rest, 7 and 3.5 points, is explanations that are worse than average for their judge.

### Repeat runs

Claude Haiku scored 200 records again, with two seeds and twice the windows (`rescore-pilot.md`).

| Stored score | Records | Both seeds at chance | One seed | Neither |
| --- | --- | --- | --- | --- |
| Detection, uniform answer | 15 | 5 | 7 | 3 |
| Detection, mixed or few active | 9 | 2 | 1 | 6 |
| Detection, above chance | 139 | 9 | 13 | 117 |
| Fuzzing, uniform answer | 20 | 6 | 5 | 9 |
| Fuzzing, mixed | 13 | 2 | 4 | 7 |
| Fuzzing, above chance | 121 | 5 | 14 | 102 |

- **A score at chance is often not at chance again.** Of 38 detection scores at chance on the first seed, 22 are at chance on the second. For fuzzing, it is 17 of 34. So about half of the scores at chance come from the windows and the run, not from the explanation.
- **A stored uniform answer is not a property of the explanation.** Only 5 of 15 and 6 of 20 records are at chance on both of Haiku's seeds. The samples are small, but most explanations that got a uniform answer could be scored.

## What this means

- **The main cause is the judge's answer, not the unit.** A uniform answer explains 54% of the detection scores at chance and 75% of the fuzzing ones. Few active windows explain only 2% to 4%. Sampling noise explains about a quarter of the detection scores at chance.
- **A margin above the threshold would not help much.** The issue proposed a margin for the active bins, because the weakest bin sits near the threshold. But too few active windows, and noise in the mixed scores, are the smaller causes. A margin does not change a uniform answer.
- **The fix is in how the score uses the judge's answer.** Two changes, each in its own issue:
  - **#14262: score Jev by its probabilities.** Keep each window's probability in the record, and report the AUROC of the probabilities with the balanced accuracy. A ranking can't be uniform when the windows get different probabilities. This changes how `open-interpretability score` computes a score, not the decision rule. The review reports scores and does not gate on them (`docs/PROTOCOL.md` §4). So it needs no `PROTOCOL_VERSION` bump.
  - **#14263: mark a uniform answer.** `open-interpretability score` would flag a score whose judge gave one answer to every window. The analyses that average scores, such as `verified-vs-detection.md`, would then leave these scores out, or show them apart. A uniform answer now counts as 0.50, as if it were evidence about the explanation.
- **Until then, read a score at chance as "no evidence".** This agrees with `score-sanity.md`. Before you average scores, leave out the uniform answers. `score-chance.jsonl.gz` gives the cause of each score.

## Limits

- **The cause of a uniform answer is not in the record.** An empty list of numbers from an LLM judge is a valid answer: "no window matches". The record does not show whether the judge read the windows and found no match, or failed in some other way. The repeat runs suggest that the judge, more than the explanation, gives the uniform answer. But they cover only 35 such records, all from one judge.
- **The noise check assumes one quality for each judge.** Real explanations differ in quality, so the true share from noise alone is a little different. The check gives a scale, not an exact split.
- **The repeat runs use Haiku only, and twice the windows.** They can't show whether Jev or muse-spark give a uniform answer again on the same record.

## Reproduce

```bash
uv run python scripts/score_chance.py   # writes score-chance.json and score-chance.jsonl.gz, about 80 s
```
