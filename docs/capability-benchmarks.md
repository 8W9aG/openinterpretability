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

## ARC-Easy

The second benchmark is the test split of ARC-Easy (Clark et al., 2018). Each item is a grade-school science question, mostly with four options. It tests what a model knows, and LAMBADA tests how a model uses a long context. Guessing gives 25.0%.

- **Data.** `ARC-Easy/test-00000-of-00001.parquet` of `allenai/ai2_arc`, at a pinned revision and SHA-256. It has 2,376 items.
- **Licence.** The dataset card gives CC BY-SA 4.0. The paper says that its largest source gave its questions for non-commercial research ([our review](literature/arc-challenge.md)). Our records hold no text from it.
- **Rule.** The model reads `Question: <question>`, then `Answer:` on a new line. Its answer is the option whose tokens have the highest total log-probability. No special token is added.
- **Score.** The share of items that are right, with a 95% Wilson interval.

A total favours a short option, because each token lowers it. The harness also reports `acc_norm`, which divides by the characters of the option. We use `acc`, the plain total. [The paper on sequential tuning](../papers/sequential-tuning/README.md) uses a third rule, the mean log-probability per token, so its ARC-Easy numbers don't compare with these.

### Whole option with a stop

The separate `arc-easy-stop` rule adds a newline to each option before scoring.
With the standard rule, ` CO` always beats ` CO2` when the tokenizer splits the latter after ` CO`.
With the stop, the model must also predict a newline after each choice. Either option can win.
The two rules have separate records. Report the standard score alongside the score with a stop.

For `fix evaluate` with `logprob`, supply `options` in the original order and include `answer` in that list.
The earliest option wins a tie. A legacy row with only `wrong` compares two options.
To fit the stop rule, include the newline in each option and in the answer, including proxy answers.
The ARC-Easy study script does this automatically. It supplies corpus windows for each round's KL.
Without windows the generic evaluation uses a short fixed prose sample, which cannot establish corpus-wide retention.

## Score a model or a fix

```bash
uv run open-interpretability capability run --model EleutherAI/pythia-70m
uv run open-interpretability capability run --model EleutherAI/pythia-70m --patch 2b3d2b4ce124
uv run open-interpretability capability run --benchmark arc-easy --model EleutherAI/pythia-70m
uv run open-interpretability capability run --benchmark arc-easy-stop --model EleutherAI/pythia-70m
uv run open-interpretability capability missing
```

Without `--benchmark`, the command runs LAMBADA. The last command prints the command for each score that the registry needs and doesn't have. `open-interpretability check` fails while there is one. On each benchmark, the registry needs a score for each configured model. It also needs one for the chosen patch of each `fixed` fix.

Every score in the registry is in float32, because half precision changes the scores (see below). A model that doesn't fit on the GPU in float32 runs with `--device cpu`.

## The change that a fix makes

The site compares the fix's score with the model's score on the same items. Both scores must have the same data, rule, model revision, dtype and kind of device. An item is gained when only the fixed model gets it right, and lost when only the model itself does. The difference has a 95% interval for paired shares (Bonett and Price, 2012). The site says "gain" or "drop" only when the interval leaves out zero, and "no clear change" otherwise.

Both records keep each item's result, so the difference is computed when the site is built and is stored nowhere.

## Check against published scores

### LAMBADA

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

### ARC-Easy

The same folder holds ARC-Easy scores, from the harness's task `arc_easy`. We compare with its measure `acc`.

| Model | Published | Ours in float16 | Ours in float32 |
| --- | --- | --- | --- |
| Pythia-70m | 37.37% | 37.21% | 37.54% |
| Pythia-160m | 43.52% | 43.10% | 43.64% |
| Pythia-410m | 52.10% | 52.44% | 51.89% |

The gaps are 4, 10 and 8 items in float16, and they come from rounding. In float16, two or more options can share the best score exactly. This happens on 182 to 190 of Pythia-70m's 2,376 items, and on 72 to 89 of Pythia-160m's. Rounding also depends on the batch. We wrote a second, independent scorer to check this. With batches of 16 and padding, as in the published runs, it gives the published 1,238 right items for Pythia-410m. It gives 1,232 when it reads one option at a time. For Pythia-70m and Pythia-160m, where many items tie, it gives 882 and 1,031, against the published 888 and 1,034.

In float32 no item has a tie. The second scorer then gives the same counts as ours for all three models: 892, 1,037 and 1,233.

## Add a benchmark

A benchmark needs one entry in `BENCHMARKS`. The entry gives the pinned data (JSON lines or parquet), the licence, the rule, and a function that makes a `Question` from a row. Its `test` is one of two types:

- **`greedy`:** the model reads a context and must continue it with the one target, as in LAMBADA.
- **`choice`:** the right option must have the highest total log-probability after the context, as in ARC-Easy.

Compare at least one model with a published score first, and write the result in `comparison`. Then `capability missing` lists the runs that the registry needs.

When a rule changes, change its `rule_id`. The old scores stay valid records, but they no longer count, so each model needs a new one.

## Explain a model's failures on a benchmark

A fix that targets a benchmark must not train on the benchmark's items (#15498). `fix diagnose` explains why the model fails, so that a fix can train on other prompts that fail in the same way:

```bash
uv run open-interpretability fix diagnose --benchmark lambada-openai --model EleutherAI/pythia-70m --out diagnosis/
```

- **Two parts.** A seeded split gives 20% of the items to the diagnosis. The command explains items of that part only. Score a fix on the other 80%, which no choice has read.
- **Routes.** It takes a sample of wrong items and of right items. For each one, it attributes the model's own answer to every neuron pole and attention head, and keeps the top 20 units.
- **Families.** It groups the wrong items whose routes overlap more than random routes do. For each family, it gives the overlap inside the family and the overlap with the right items. When the two are equal, the route is only the model's usual one.
- **Behaviour.** It says if the right word was in the passage already, and if the model's answer was. A wrong item is a `missed copy` or a `new word`.

The command reads which items are right from the model's capability score, so score the model first. It needs a benchmark with a `greedy` test, because an item with options has no single predicted token to explain. The output names items by their index, and holds no text of the benchmark.
