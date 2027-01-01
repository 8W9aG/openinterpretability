# Fitted directions for poles with no sister

Do VERIFIED poles with no sister in another model match a fitted direction there? (#7349) The sister search matches a pole with single neurons of another model, and across families it finds few sisters (`sister-neurons.md`). Two readings fit. The concept is missing from the other model, or it is there as a direction that no single neuron carries. [Plato's Key](../literature/platos-key.md) suggests the second. Rows: `fitted-directions.jsonl`, from `scripts/fitted_directions.py`. Numbers: `fitted-directions.json`, from `scripts/fitted_directions_stats.py`. Run 2026-12-19.

**Answer.** The sister search misses many shared concepts. We took the poles with no sister in any other family. Of their rows, 64% match a fitted direction, and 4% have a single neuron with an r of at least 0.5. Two limits apply. At layer 0 the source token alone explains the match. And for the Qwen poles most fits stay below the cut, so for them the question stays open.

## Method

- **Poles and pairs.** Every pole of `sister-neurons.jsonl` that stands VERIFIED, with each of the four other models: 1,730 poles, 20 ordered pairs, 6,920 rows. Both models read `corpus.jsonl` (500 documents) in float32. The script compares them at the sister search's shared token boundaries.
- **Fit.** For each layer of the other model, a ridge map from the layer's MLP activations to the pole's strength. The documents are split at random (seed 7349): 300 train, 100 validation, 100 test. Validation picks the penalty (five values, from 0.001 to 10 on the correlation matrix) and the layer. *Fit* is the Pearson r on the test documents.
- **Best neuron.** The r of the other model's best single pole on the same test documents, picked on train and validation.
- **Rotated.** The sister search's random-rotation reference, from its formula (`openinterpretability/harness/readouts/sister_reference.py`). Ridge gives the same fit after any rotation, so this is a reference for the single neuron only.
- **Random weights.** The same fit on a copy of the other model with random weights. A wide linear map reads much of the token and its context from random features. So a high r alone doesn't show that the model learned the concept.
- **Token.** The mean strength of each source token in train, read on test. This is what the token alone predicts.

**Matched** has two cuts, fixed on the issue before the run. The fit is at least 0.5 (`MIN_PROMPT_PEARSON`), and at least 0.1 above the random-weights fit. **Beyond token** is a third cut: a matched pole also beats its token baseline by 0.1. It is not in the plan. We added it when the first pair showed how much the token predicts.

## Results

Medians over the rows of each group, and shares of its rows. A row is one pole and one other model. The interval is a 95% bootstrap that resamples poles.

| Models | Poles | Rows | Fit | Best neuron | Rotated | Random weights | Token | Neuron ≥ 0.5 | Matched (95% interval) | Matched, beyond token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Across families, no sister in that model | 1,643 | 5,141 | 0.58 | 0.23 | 0.10 | 0.22 | 0.40 | 6% | **66%** (64%–69%) | 40% |
| Across families, sister in that model | 425 | 883 | 0.72 | 0.48 | 0.12 | 0.24 | 0.48 | 45% | **90%** (87%–92%) | 53% |
| Across families, no sister in any other family | 1,305 | 4,486 | 0.56 | 0.22 | 0.10 | 0.22 | 0.40 | 4% | **64%** (62%–67%) | 38% |
| *of these, poles of layer 0* | 180 | 678 | 0.67 | 0.25 | 0.14 | 0.33 | 0.85 | 6% | **95%** (92%–97%) | 0% |
| *of these, poles of later layers* | 1,125 | 3,808 | 0.54 | 0.21 | 0.10 | 0.21 | 0.36 | 4% | **59%** (56%–61%) | 44% |
| Within a family, no sister | 686 | 686 | 0.54 | 0.24 | 0.08 | 0.16 | 0.30 | 9% | **60%** (56%–63%) | 44% |
| Within a family, sister | 210 | 210 | 0.65 | 0.49 | 0.09 | 0.14 | 0.30 | 49% | **75%** (69%–81%) | 58% |

**A fitted direction does far better than the best neuron.** For the poles with no sister in any other family, the median r is 0.56 for the fit and 0.22 for the best neuron. The fit beats the neuron in nearly every row. Random weights give 0.22, so most of the fit comes from what the other model learned. Two thirds of these poles (66%) match a direction in at least one model of another family.

**At layer 0, the match is about the token.** There the fit matches 95% of rows, but the token baseline has a median r of 0.85, above the fit's 0.67. No row of layer 0 beats its token by 0.1. Every model can read its tokens, so these matches say little about a shared concept.

**In later layers, the match is more than the token.** The fit matches 59% of rows, and 44% also beat the token by 0.1. These are the concepts that the sister search misses.

**It depends on the source model.** The next table has the poles with no sister in the named model.

| Pair | Rows | Fit | Best neuron | Random weights | Token | Matched | Matched, beyond token |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m → Qwen2.5-0.5B | 680 | 0.62 | 0.25 | 0.23 | 0.47 | 87% | 48% |
| Pythia-70m → Qwen2.5-1.5B | 681 | 0.64 | 0.25 | 0.22 | 0.48 | 91% | 54% |
| Pythia-70m → GPT-2 small | 676 | 0.64 | 0.25 | 0.30 | 0.48 | 90% | 51% |
| Pythia-70m → GPT-2 medium (arwen) | 677 | 0.63 | 0.25 | 0.31 | 0.48 | 89% | 49% |
| Qwen2.5-0.5B → Pythia-70m | 458 | 0.39 | 0.16 | 0.19 | 0.26 | 20% | 14% |
| Qwen2.5-0.5B → Qwen2.5-1.5B | 360 | 0.50 | 0.21 | 0.13 | 0.27 | 51% | 38% |
| Qwen2.5-0.5B → GPT-2 small | 445 | 0.43 | 0.17 | 0.16 | 0.26 | 28% | 18% |
| Qwen2.5-0.5B → GPT-2 medium (arwen) | 438 | 0.45 | 0.17 | 0.17 | 0.26 | 32% | 23% |
| Qwen2.5-1.5B → Pythia-70m | 113 | 0.31 | 0.11 | 0.13 | 0.19 | 6% | 4% |
| Qwen2.5-1.5B → Qwen2.5-0.5B | 89 | 0.41 | 0.18 | 0.10 | 0.19 | 22% | 18% |
| Qwen2.5-1.5B → GPT-2 small | 108 | 0.33 | 0.13 | 0.11 | 0.19 | 12% | 7% |
| Qwen2.5-1.5B → GPT-2 medium (arwen) | 108 | 0.35 | 0.12 | 0.11 | 0.18 | 15% | 10% |
| GPT-2 small → Pythia-70m | 259 | 0.56 | 0.25 | 0.29 | 0.40 | 64% | 43% |
| GPT-2 small → Qwen2.5-0.5B | 243 | 0.59 | 0.27 | 0.18 | 0.40 | 84% | 56% |
| GPT-2 small → Qwen2.5-1.5B | 234 | 0.60 | 0.26 | 0.17 | 0.40 | 85% | 58% |
| GPT-2 small → GPT-2 medium (arwen) | 230 | 0.63 | 0.28 | 0.27 | 0.41 | 88% | 62% |
| GPT-2 medium (arwen) → Pythia-70m | 7 | 0.57 | 0.31 | 0.24 | 0.30 | 71% | 71% |
| GPT-2 medium (arwen) → Qwen2.5-0.5B | 7 | 0.57 | 0.26 | 0.15 | 0.24 | 86% | 86% |
| GPT-2 medium (arwen) → Qwen2.5-1.5B | 7 | 0.59 | 0.19 | 0.15 | 0.24 | 86% | 86% |
| GPT-2 medium (arwen) → GPT-2 small | 7 | 0.64 | 0.43 | 0.22 | 0.29 | 100% | 100% |

- **Pythia-70m and GPT-2 small:** most poles match, into every model.
- **Qwen2.5-0.5B and 1.5B:** few match across families, 6% to 32% of rows. The median fit is still well above random weights. So the other models carry part of what these poles track, and not enough to call it a match.
- **The sibling is no ceiling of 1.** Only 51% of these poles match from Qwen2.5-0.5B into its larger sibling, and 22% the other way. So part of the low Qwen shares is that these poles are hard to fit in any model, not that other families lack the concept.
- **GPT-2 medium (arwen)** has 7 VERIFIED poles, too few for a conclusion.

## Which reading holds

- **A direction that no single neuron carries:** supported for the later-layer poles that match beyond the token, 44% of rows. For these, "no sister" doesn't mean "no shared concept".
- **A missing concept:** not shown for any pole. A fit below the cut is weak evidence of absence, for the reasons below.

## Limits

- **Observational.** A fitted direction predicts the pole's strength. It doesn't show that the other model uses it. A fitted direction is not a sister, and no verdict or decision rule changes.
- **A linear map for a rectified value.** A pole's strength is cut at 0, and the fit has no such cut. So the test r is a lower bound for a direction with a threshold.
- **MLP activations of one layer.** A concept in the residual stream, in attention or spread over layers can be missed.
- **300 training documents.** The widest layer has 8,960 neurons. A rare pole has few active tokens to fit.
- **The cuts matter.** At a cut of 0.4 in place of 0.5, 80% of the rows with no sister in any other family match. At 0.6, 40% do.
- **The sister split reads all 500 documents,** the test documents too. This favours the single neuron in the sister rows, and not the fit.

## Reproduce

```bash
uv run python scripts/fitted_directions.py --device cuda   # resumes by pair
uv run python scripts/fitted_directions_stats.py           # --check fails if the summary is stale
```

On one RTX 4070 Ti (12 GB) the run took about two hours. The process crashed once on that machine's faulty memory, and continued from the last complete pair. As a check on the stored numbers, we measured the 896 rows into Pythia-70m a second time. Every value was equal.
