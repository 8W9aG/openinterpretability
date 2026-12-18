# Do Jev's probabilities rank the windows that its cut calls all "yes"?

**Registry read:** commit `9cc9838bc9` (2026-12-18), 9,672 records.

Issue #14262. `score-chance.md` (#3600) looked at the stored scores of Jev, the loops' judge. Jev answers "yes" to every window on 758 of its 3,735 detection scores (20%), and on 1,259 of its 3,776 fuzzing scores (33%). Each such score has a balanced accuracy of 0.50. Jev gives a probability for each window, and `open-interpretability score` calls a window "yes" at a fixed cut: 0.35 for detection and 0.20 for fuzzing. When every probability is above the cut, the order of the windows is lost. This analysis asks Jev again on a sample of those scores, and finds whether the probabilities still order the windows. Run on 2026-12-18 with `scripts/jev_probabilities.py`. The tables are in `jev-probabilities.json`, and one row for each score, with its probabilities and labels, is in `jev-probabilities.jsonl.gz`. Reported, not gated.

## Method

- **Sample.** From `score-chance.jsonl.gz`, 40 Jev scores for each kind (detection, fuzzing) and each group, with seed 14262:
  - **Uniform yes.** The stored answer is "yes" for every window.
  - **Control.** The stored answer has both "yes" and "no".
- **Ask again.** For each score, the script sends the stored explanation and the stored windows to `typesafe/jev-latest` again, with the payload of `open-interpretability score` (`window_probabilities` in `openinterpretability/agents/jev.py`). It keeps the probability of each window.
- **Measures.** The balanced accuracy of the new answers at the fixed cut, and the AUROC of the probabilities against the stored labels (ties count half). The AUROC is the chance that an active window gets a higher probability than an inactive one.
- **Null.** The script shuffles the labels of each score 200 times and computes the AUROC again. This gives the share of scores with an AUROC above 0.5 when the probabilities hold no information.

## Result

**On most scores at 0.50, the probabilities still put the active windows first. But the order is weak.**

| | Detection, uniform yes | Detection, control | Fuzzing, uniform yes | Fuzzing, control |
| --- | --- | --- | --- | --- |
| Scores asked again | 40 | 40 | 40 | 40 |
| Uniform "yes" again | 37 (92.5%) | 3 | 35 (87.5%) | 2 |
| Mean balanced accuracy at the cut | 0.50 | 0.60 | 0.50 | 0.59 |
| Mean AUROC | 0.58 | 0.65 | 0.61 | 0.68 |
| Median AUROC (quartiles) | 0.59 (0.51–0.65) | 0.63 (0.57–0.75) | 0.61 (0.55–0.67) | 0.69 (0.61–0.78) |
| AUROC above 0.5 | 32 (80%) | 34 (85%) | 35 (87.5%) | 35 (87.5%) |
| AUROC above 0.5, shuffled labels | 50% | 49% | 50% | 49% |
| AUROC 0.7 or more | 5 (12.5%) | 16 (40%) | 5 (12.5%) | 19 (47.5%) |

- **The uniform answer comes back.** Asked again, Jev answers "yes" to every window on 37 of 40 detection scores and 35 of 40 fuzzing scores. The answer is a property of the task and the cut, not of one run.
- **Where the balanced accuracy is 0.50, the AUROC is mostly above 0.5.** Of the 37 detection scores at 0.50 on the new run, 30 have an AUROC above 0.5. For fuzzing, it is 30 of 35. With shuffled labels, half of the scores have an AUROC above 0.5. So 80% and 87.5% are far above chance (one-sided binomial test, p < 10⁻⁴ for each).
- **The order is weak.** The mean AUROC of the uniform scores is 0.58 for detection and 0.61 for fuzzing. Only one in eight reaches 0.7. On these tasks, Jev gives every window a high probability. In the median detection score, the lowest probability is 0.46, and the range is 0.42.
- **The control scores also gain.** On the scores with both answers, the AUROC is above the balanced accuracy too (0.65 against 0.60, and 0.68 against 0.59). An AUROC uses each window's probability, not only its side of the cut.

## What this means

- **A balanced accuracy of 0.50 from Jev is not "no evidence".** The probabilities often hold a weak order that the cut drops. `open-interpretability score` now keeps each window's probability (`ScoredWindow.probability`) and reports `JudgeScore.auroc` next to the balanced accuracy.
- **The AUROC does not rescue these scores.** On the uniform tasks, the mean AUROC is 0.58 to 0.61, against 0.65 to 0.68 on the other tasks. Jev scores the explanations of these tasks lower in both measures.
- **The headline score stays the same.** The balanced accuracy at the fixed cut stays the reported score. A change to the AUROC as the headline, or to a cut for each task, is a decision for the maintainer. This sample is the evidence for it.

## Limits

- **The sample is small.** 40 scores for each group give a share to about ±7 points.
- **Jev ran again, not at the time of the record.** `jev-latest` can change between runs. The stored answers and the new ones agree on uniform "yes" in 72 of 80 uniform scores, so the change is small for this question.
- **The labels are the stored ones.** The script does not measure the windows again.
- **Stored records have no probabilities.** Only scores that `open-interpretability score` makes from now on have them. This analysis does not rescore the registry.

## Reproduce

```bash
uv run python scripts/jev_probabilities.py   # 160 Jev calls, about 2 min; needs TYPESAFE_API_KEY
```
