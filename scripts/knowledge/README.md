# Direct edits to the Velnora associations

## Frozen benchmark v1

The [pilot](https://github.com/8W9aG/openinterpretability/issues/16325) showed why we must count losses separately from gains. This benchmark expands the fictional world to 100 assignments. Each name is a fictional identifier. A quartet shares the same task and has one assignment of each colour. Names have no intrinsic connection to their assigned colours.

The [generator](benchmark.py) fixes 20 assignments each for badge facts, partner relationships, printing procedures, routing via a destination and revised seals. Procedures and routes here have a single specified outcome. Revised seals override prior predictions. Count only errors made before editing as correctable errors. These are synthetic associations, so a correct choice can reflect chance. They do not establish that the model previously believed an obsolete real fact.

Training exposes two strings per item. The edited entities necessarily occur again at test time. We reserve one quartet per category for development measurements and four for final measurements. The groups have disjoint subjects and prompt templates. No held-out question or label enters fitting. The generator checks punctuation-insensitive duplicates, the split of every task and exact agreement with the canonical role, subject, template and answer. This catches changes to the specified semantics. It cannot certify the absence of paraphrase overlap in arbitrary text.

The eight reserved roles per subject are direct recall, paraphrase, reverse selection, application, a second colour transformation, distraction, an unrelated ball and an explicit exception. Application requires the same stored colour in a new situation. The reverse and transformation tasks require a different output. An entity shortcut can succeed on application alone. Use the paired exceptions to check that shortcut. Every intervention on the subject within a quartet changes the correct colour on otherwise identical training prompts. The choices stay in the same order.

## Reproduce the unedited scores

Run from the repository root. The cache stays outside the repository. The four one-token options use the same leading space as the logprob scorer. Their logits determine the ordering because they share a normalizer.

```sh
d=$(mktemp -d)
uv run python -m scripts.knowledge.cache "$d/base.pt"
uv run python -m scripts.knowledge.baseline "$d/base.pt"
uv run python -m scripts.knowledge.benchmark > "$d/fit.jsonl"
```

The last command exports just the 200 training prompts to the existing CLI. To fit its default low-rank comparison, use `uv run open-interpretability fix evaluate "$d/fit.jsonl" --scorer logprob --out "$d/run"`. Do not feed it the reserved prompts. Its internal round selection can see its input. The research scripts use the same questions with cached model states for controlled comparisons.

[Baseline measurements](baseline.json) give counts and descriptive 95% Wilson intervals separately for each role. Each item contributes once to an interval. Shared templates and the balanced design constrain independence. Do not count two prompts for an item as two independent measurements. The manifest hash covers sorted-key JSON with a newline per row in generation order. The choices array follows that order.
