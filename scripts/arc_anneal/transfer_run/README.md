# Does the ARC-Easy change transfer?

The three frozen JumpReLU changes from #16263 gained zero or lost one answer on ARC-Challenge. A separate answer scorer trained on ARC-Easy also failed the [planned comparison](https://github.com/8W9aG/openinterpretability/issues/16292#issuecomment-8235087423). A physics tool repaired a specific error on controlled questions. It abstained on every retained ARC-Challenge question.

## Held-out test

We excluded three of 1,172 ARC-Challenge test items whose question text matched any ARC-Easy split after case folding and removal of punctuation and spaces. This controls exact stem overlap. It cannot exclude paraphrases or exposure during pretraining. For each remaining question we kept its original options and order. The base score sums token log probabilities including a newline. The standard score omits the newline.

| Method | Right out of 1,169 | Gains vs base | Losses vs base |
| --- | ---: | ---: | ---: |
| Pythia-70m with newline | 206 | 0 | 0 |
| Frozen change 162630 | 205 | 0 | 1 |
| Frozen change 162631 | 206 | 1 | 1 |
| Frozen change 162632 | 205 | 0 | 1 |
| New scorer | 204 | 106 | 108 |

The standard base score was also 206. The three frozen changes affected only 3, 9 and 7 prefix states. [Predictions](results.json) follow the retained source order. Indices start at zero.

We fitted a linear choice scorer on all 2,251 ARC-Easy training items with the unmodified model. For each option we measured the total and mean log probabilities before the newline, the first token score, the newline score and the token count. We added the four log probability features for an empty question and the four differences. We divided by training standard deviations and minimised mean choice cross entropy with a squared coefficient penalty of 0.001. The [coefficients](weights.json) include the scaling. Commit `8f0a07d9b` froze them before evaluation.

We required a positive gain with a two-sided exact McNemar p below 0.05 against each comparator. The scorer failed against the base (p = 0.946). A scorer fitted using empty questions got 280 right (p = 0.000042). Giving the full scorer the preceding question cyclically while keeping each item's choices gave 288 (p = 0.0000018). Both controls beat the proposed scorer. A higher score from ignoring the question would give no evidence of science learning.

## A repair for inverse relationships

In [12 pairs](reversal.json) we varied one quantity in opposite directions. Pythia and the new scorer always echoed the direction in the question. They got both members of six direct relationships right and missed both members of all six inverse relationships.

The [physics tool](../physics.py) uses six supplied ideal equations with positive quantities. Each simulator produces 64 triples. Least squares estimates the two exponents in log coordinates. With one quantity held constant, the ratio of the other coefficients determines whether the response reverses. For example, increasing volume at constant mass decreases density. This is external knowledge. Pythia's weights never change.

After freezing the tool in `f5614032b`, we exchanged the changed and requested quantities, used a second supported sentence pattern and varied option order. The new questions reuse the same physical relations and expected signs. The parser already included both patterns. This checks the calculation within its stated scope. It gives no evidence of general language understanding.

| Set | Base correct /24 | Assisted correct /24 | Base complete pairs /12 | Assisted complete pairs /12 |
| --- | ---: | ---: | ---: | ---: |
| Original | 12 | 24 | 6 | 12 |
| Reversed | 12 | 24 | 3 | 12 |

The [paired predictions](physics.json) cover two templates with exactly two direction choices. Unsupported inputs fall back to the original answer. Applying the same routing rule to all 1,169 retained ARC-Challenge items selected the tool zero times. The assisted score stayed at 206.

## Try the tool

```python
from scripts.arc_anneal.physics import choose, learn

laws = learn()
question = "At constant mass, if volume increases, what happens to density?"
options = ["It increases.", "It decreases."]
index = choose(question, options, laws)
print(options[index] if index is not None else "Unsupported question")
```

## Reproduce

Run from the repository root with the project environment and MPS. The commands use a temporary folder. The loader checks the dataset hashes. To replay the saved scorer, copy `weights.json` to the folder in place of the train command. The test command writes `results.json`. The reversal command writes `reversal.json`.

```sh
d=$(mktemp -d)
url=https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453
curl -fLsS "$url/ARC-Challenge/test-00000-of-00001.parquet" -o "$d/test.parquet"
uv run python -m scripts.arc_anneal.transfer train "$d"
uv run python -m scripts.arc_anneal.transfer test "$d"
uv run python -m scripts.arc_anneal.reversal "$d"
uv run python -m scripts.arc_anneal.physics_testbed
```
