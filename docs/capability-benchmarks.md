# Capability benchmarks

A capability benchmark scores a model on a public task. It shows how well each registry model does the task, and whether a fix makes the model worse or better at it. The scores are in the site's Benchmarks section, and on each model's page and each fix's page (#15061).

This is not the [explainer benchmark](benchmark.md), which scores explanations of neurons.

| | Capability benchmark | Explainer benchmark |
| --- | --- | --- |
| It scores | a model, or a model with a fix | a tool that explains neurons |
| Command | `open-interpretability capability` | `open-interpretability benchmark` |
| Records | `wiki/capability/` | `benchmark/` |

## LAMBADA

The first benchmark is LAMBADA (Paperno et al., 2016), in the version that OpenAI prepared for GPT-2. Each item is a passage from a novel, and the model must predict its last word. People can guess the word when they read the whole passage, but not from the last sentence alone.

- **Data.** `data/lambada_test.jsonl` of `EleutherAI/lambada_openai`, at a pinned revision and SHA-256. It has 5,153 items. The dataset card gives the MIT licence, and the original LAMBADA is CC BY 4.0. Our records hold no text from it.
- **Rule.** The passage is split at its last space. An item is right when each token of the last word is the model's top prediction, given the true tokens before it. No special token is added.
- **Score.** The share of items that are right, with a 95% Wilson interval.

The definition is in [`openinterpretability/capability/definitions.py`](../openinterpretability/capability/definitions.py).

## Score a model or a fix

```bash
uv run open-interpretability capability run --model EleutherAI/pythia-70m
uv run open-interpretability capability run --model EleutherAI/pythia-70m --patch 2b3d2b4ce124
uv run open-interpretability capability missing
```

The last command prints the command for each score that the registry needs and doesn't have. `open-interpretability check` fails while there is one. The registry needs a score for each configured model. It also needs one for the chosen patch of each `fixed` fix.

Every score in the registry is in float32, because half precision changes the scores (see below). A model that doesn't fit on the GPU in float32 runs with `--device cpu`.

## The change that a fix makes

The site compares the fix's score with the model's score on the same items. Both scores must have the same data, rule, model revision, dtype and kind of device. An item is gained when only the fixed model gets it right, and lost when only the model itself does. The difference has a 95% interval for paired shares (Bonett and Price, 2012). The site says "gain" or "drop" only when the interval leaves out zero, and "no clear change" otherwise.

Both records keep each item's result, so the difference is computed when the site is built and is stored nowhere.

## Check against published scores

EleutherAI published LAMBADA scores for the Pythia models ([`evals/pythia-v1`](https://github.com/EleutherAI/pythia/tree/main/evals/pythia-v1)). They used the same data and the same rule, the task `lambada_openai` of the lm-evaluation-harness.

| Model | Published | Ours in float16 | Ours in float32 |
| --- | --- | --- | --- |
| Pythia-70m | 18.46% | 18.32% | 22.71% |
| Pythia-160m | 32.84% | 32.68% | 35.38% |
| Pythia-410m | 51.62% | 51.47% | 51.64% |

In float16 our scores agree with the published ones to within 0.2 points. The published runs used the harness's default, which loads a model in its checkpoint's dtype, and the Pythia checkpoints are in float16. So the gap in float32 is the cost of half precision, not a difference in the rule. It is 4.2 points for Pythia-70m and almost nothing for Pythia-410m. A second, independent scorer, which read one passage at a time, gave 1,171 right items for Pythia-70m in float32, against 1,170 here.

To run the float16 check again, write to a folder outside the registry:

```bash
uv run open-interpretability capability run --model EleutherAI/pythia-70m --dtype float16 --wiki-dir /tmp/float16
```

## Add a benchmark

A benchmark of the same type needs one entry in `BENCHMARKS`. In this type, the model reads a context and must continue it with a target. The entry gives the pinned data, the licence, the rule, and a function that splits a row into its context and target. Compare at least one model with a published score first, and write the result in `comparison`. Then `capability missing` lists the runs that the registry needs.

When a rule changes, change its `rule_id`. The old scores stay valid records, but they no longer count, so each model needs a new one.
