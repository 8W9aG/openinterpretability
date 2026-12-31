# What does the CounterFact lexical baseline preserve?

This experiment measures the final next-token prediction on Pythia-70M. All
100 edits are available at once. An external string matcher chooses a direction
for the final residual. This is a control for internal routing experiments.
No native model weights change.

## Reproduce

Run from the repository root in the project Python environment.

```sh
curl -fL https://rome.baulab.info/data/dsets/counterfact.json -o /tmp/counterfact.json
python -m scripts.knowledge.counterfact /tmp/counterfact.json /tmp/replay.json
cmp scripts/knowledge/run/counterfact.json /tmp/replay.json
python -m pytest -q tests/test_counterfact_pilot.py
```

The runner checks the source SHA-256 and pins the checkpoint revision.
It takes the first 100 distinct subjects with different single-token old and
new targets after a leading space, ending at case 125. It learns suffixes from
the last 5,000 records with these subjects excluded. Paraphrases can share
templates with these records. Reserve fresh subjects and whole wording families
for claims about unseen templates.

For each prompt, take the longest whole subject match. Exact matching requires
the original prompt. Name matching requires just the subject. The gated method
accepts exact matches or a suffix associated with the requested relation. Add
the centered target unembedding row scaled elementwise by the final norm
weight before centering and normalized to length 80 before the final norm.
The unmodified residual must reproduce the base model output.

## Reading the output

Each record contains the source case, prompt kind, three zero-based route
indices (-1 means abstain), the new token ID, pairwise wins over the old
target and vocabulary argmax IDs. Scores use base, exact, name and gated order.
A changed prediction measures instability. It need not be an error.

The pilot includes two generic prompts per subject. Two additional prompts
per subject ask for another attribute, such as a surname or latitude, with
the subject followed by “is”. They are synthetic stress tests. Some entities
have no well-defined answer to the alternate question. We score preservation
against the original model, without assuming that answer was correct.

## Results

All 1,500 original decisions matched the pilot. Each cell gives the number
of new-target pairwise wins, then new-target top-1 predictions, then changes
in top-1 relative to the unedited model. For controls the final count matters.

| Prompts | Base | Exact | Name | Gated |
| --- | --- | --- | --- | --- |
| Direct (100) | 28 / 0 / 0 | 100 / 100 / 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| Paraphrases (200) | 55 / 0 / 0 | 55 / 0 / 0 | 200 / 200 / 200 | 200 / 200 / 200 |
| Neighbors (1,000) | 253 / 0 / 0 | 254 / 0 / 1 | 255 / 0 / 5 | 255 / 0 / 5 |
| Generic (200) | 46 / 0 / 0 | 46 / 0 / 0 | 200 / 200 / 200 | 72 / 38 / 38 |
| Alternate attributes (200) | 49 / 0 / 0 | 49 / 0 / 0 | 200 / 200 / 200 | 102 / 76 / 76 |

Manual overlap audit of zero-based record positions found another active
edit for exactly the requested subject and relation in each changed neighbor.
Positions 426 and 429 ask about Ferrari F40 (P176), 609 about Anaal Nathrakh
(P740), and 863 and 1104 about Saint Petersburg and Beirut (P190).
Removing those five yields 995/995 unchanged neighbors. The same adjustment
does not apply to the generic or alternate-attribute controls. The gated
method preserves 81% and 62% respectively. An ending such as “is” can
satisfy the suffix match even when the preceding relation has changed.
The design has only 100 subjects and cannot establish 99.9% preservation.
