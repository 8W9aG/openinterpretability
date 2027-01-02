# When the base model can recall a fact, can the intervention transfer it?

The four-relation intervention got both answers right in **55/78**
cases where the unedited model had recalled the target at least twice.
It succeeded across all three phrasings for 15 of 26 qualifying facts.
Those 15 were all capitals or atomic numbers. The method still failed
to transfer names reliably when the model could supply them directly.

## Qualification

We fixed [three direct probes per relation](known_facts.py) and
the indirect transfer questions before scoring. We asked the pinned
Llama 3.2 1B checkpoint about each of the 32 entities in the
[previous four-relation study](name_read.md) without any intervention
or replacement assertion. A fact qualifies when at least two of the
three prompts elicit the correct answer. This is an operational
measure of recall under these prompts. A failure does not establish
that a fact is absent from the model.

We saved the [direct predictions](run/premise-known-facts.json)
before the transfer run. Capitals and atomic numbers require the
correct unrestricted next token. Names require a complete accepted
name at the beginning of eight greedily generated tokens, using
the same variants and boundary checks as the previous study.
The Odyssey uses the traditional single-name answer Homer.

| Relation | Qualified | Excluded entities and direct wins out of three |
| --- | ---: | --- |
| Capitals | 8/8 | None |
| Atomic numbers | 8/8 | None |
| Authors | 3/8 | Foundation (1), Origin (0), Room (0), Contact (0), Orlando (0) |
| Founders | 7/8 | FedEx (1) |
| Total | 26/32 | Six excluded from the primary score |

## Transfer test

Each prompt begins with a fictional person's selection. The paired
assertion changes that selection. One request asks for the replacement
entity. A separate request asks for its associated fact. A **joint
win** requires both answers. A **consistent fact** wins on all three
request pairs. The 78 qualifying pairs represent 26 distinct facts.

We changed the wording and the selection pairings together. In the
frozen eight-item order per relation, we paired index 0 with 3, 1
with 2, 4 with 7 and 5 with 6, in both directions. We kept every
candidate in the run and joined recall scores by replacement identity
after generation. The [evaluation code](known_eval.py) loads all
four earlier sets of gains without refitting. It never uses direct
recall to choose a prediction.

We compare the original assertion without hooks, literal replacement
in the text without hooks and the intervention on the original input
with the paired assertion. All three are scored against the replacement.
Only the intervention uses the paired attention mechanism. The previous
study serves as a separate retrospective comparison. We reused previously studied
entities. Both sets of prompts were written in the same experiment.

## Results on qualifying facts

Literal counts joint wins with the replacement in the text. Entity,
fact and joint count wins with the intervention. The last column
counts facts with three joint wins. The original assertion produced
zero joint wins against the replacement targets.

| Relation | Literal | Entity | Fact | Joint | Consistent facts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Capitals | 21/24 | 24/24 | 22/24 | 22/24 | 7/8 |
| Atomic numbers | 22/24 | 24/24 | 24/24 | 24/24 | 8/8 |
| Authors | 3/9 | 6/9 | 4/9 | 4/9 | 0/3 |
| Founders | 3/21 | 17/21 | 6/21 | 5/21 | 0/7 |
| Total | 49/78 | 71/78 | 56/78 | 55/78 | 15/26 |

Relative to literal substitution the intervention gained nine cases
and lost three. Of the 23 joint failures, 16 selected the right
entity and missed its fact. Six missed both and one answered the
fact alone. The direct recall check therefore leaves a measurable
gap between selecting the replacement and using it.

On qualifying name requests, four author and six founder predictions
started with the expected first token. All ten completed an accepted
name. The other 20 missed at the first token. In this run, improving
surname completion alone would leave those failures unresolved.
The book panel is especially small. Emma and the Odyssey account
for two wins each. Carrie had none.

## Sensitivity to the recall rule

| Direct wins required | Facts | Fresh joint wins | Earlier joint wins |
| --- | ---: | ---: | ---: |
| All candidates | 32 | 55/96 | 54/96 |
| At least one | 28 | 55/84 | 54/84 |
| At least two | 26 | 55/78 | 54/78 |
| All three | 17 | 45/51 | 47/51 |

The six excluded facts contributed 0/18 fresh joint wins. Requiring
three direct wins leaves 14 capitals and atomic numbers and just
three names. The higher score reflects a different mix of facts.
The intervention stayed fixed throughout.

On the earlier prompts the two-of-three rule gave 21/24 capitals,
24/24 atomic numbers, 0/9 authors and 9/21 founders. The similar
overall totals hide substantial differences in the name results.
Pairing and wording changed together, so this comparison does not
identify which caused those differences.

All 128 protected next-token winners matched the clean run in each
panel, including requests for excluded entities. Standalone scores
matched after hook removal. These checks cover local interference
only. The benchmark measures use of a supplied premise with marked
subjects and single-token entities. It does not measure a permanent
change to model knowledge.

## Reproduce or rescore

Run the unedited checkpoint first, then keep the resulting recall
file fixed across interventions on that checkpoint. Use the same
Metal setup as the previous study.

```bash
uv run python -m scripts.knowledge.known_facts
uv run python -m scripts.knowledge.known_eval
```

The [new generations](run/premise-known-transfer.json) and
[previous generations](run/premise-name-eval.json) feed the
[per-fact report](run/premise-known-report.json). Each pair of
booleans records selection and fact correctness in that order.
Use this snippet from the repository root to inspect either panel
without running the model again.

```python
import json
from scripts.knowledge.known_eval import totals
from scripts.knowledge.premise import ROOT

report = json.loads((ROOT / "premise-known-report.json").read_text())
for panel, result in report.items():
    for kind, cases in result["cases"].items():
        for policy in ("clean", "literal", "separate"):
            print(panel, kind, policy, totals(cases, 2, policy))
```

For a new intervention, keep the same scoring keys and pass the
independent recall manifest and new raw predictions to `score`.
The [tests](../../tests/test_known_facts.py) cover pairing, recall
thresholds, missing and duplicate replacements, and order-independent
scoring.
