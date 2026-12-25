# Do LAMBADA failures split into families by route?

Built on 2026-12-25 for issue #15498 with `open-interpretability fix diagnose --out diagnosis/`, at its default settings. The rows are in `lambada-failure-families.jsonl`. They name items by index and hold no text of LAMBADA.

## Setup

The model is `EleutherAI/pythia-70m` in `float32`. The sample is 100 wrong and 100 right items from the diagnosis part, a seeded 20% of LAMBADA (1,031 of 5,153 items). Each item has a one-token answer. An item's route is the 20 units with the largest attribution to the model's own answer. Two routes are linked when their Jaccard overlap is above the 95% quantile of random unit sets (0.081).

## Results

**The routes do not split the failures.** All 100 wrong items form one family.

| Pairs of items | Mean route overlap |
| --- | --- |
| Wrong with wrong | 0.187 |
| Wrong with right | 0.194 |
| Right with right | 0.213 |

**Table 1.** A wrong item's route is as close to a right item's route as to another wrong item's.

**The behaviour does split them.**

| Behaviour | Items | Median rank of the right word | Right word in the top 10 |
| --- | --- | --- | --- |
| Missed copy, copied another word | 33 | 10 | 17 |
| Missed copy | 31 | 13 | 13 |
| New word, copied another word | 18 | 209 | 3 |
| New word | 18 | 149 | 2 |

**Table 2.** In a missed copy, the right word is in the passage already. A new word is not.

The right word is in the passage for 96 of the 100 right items, and for 64 of the 100 wrong ones.

## Limits

- The random sets draw from every unit seen in a route, with equal chance. Attention heads are 71% of the route units, and a few appear in most routes. So two unrelated routes can pass this threshold, and one family is the likely result of any such sample. The comparison with the right items does not depend on the threshold.
- The attribution is first order, and no unit was ablated. A family that shares a cause outside the top 20 units would not show.
- This is one model and one sample.
