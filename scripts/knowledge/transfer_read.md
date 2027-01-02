# Do frozen gains transfer to new countries and new wording?

The frozen intervention transferred to **15 of 16 new countries**
with the original wording. The new full questions scored **14 of 16**,
but the new short labels scored **zero**. Only the original wording
automatically selected the fitted capital gains. The full questions
succeeded with a shared gain of 3.

## Design

We froze the [15 attention gains](run/premise-read-fit.json), their
head order, the subject check and the request classifier from
[#16414](final_read.md). No optimisation or question expansion took
place. "New" means absent from the gain fit. The base model may know
these countries and capitals from pretraining.

We kept the first 16 [evaluation cities](run/premise-read-blind.json)
and their original assertions fixed across all six conditions. We used
their previous replacement countries as a reference. For the new
replacements we chose 16 countries and capitals that each use one
token with a leading space. This limits the comparison to names the
original experiment can score. Each new country has one city partner.
A joint win requires the supplied country and its capital to win two
separate unrestricted next-token predictions for the same city.

Each request follows `City: <name>` on a new line.

| Form | Country request | Capital request |
| --- | --- | --- |
| Original | Name of nation: | Capital city of that nation: |
| Labels | Country name for this city: | Capital of this city's country: |
| Questions | What country is this city in? Answer: | Which city is the national capital there? Answer: |

## Routing checks

The existing selector uses the fitted vector only when the request
matches the original capital label exactly. It applies gain 3 to
other open requests. We evaluated this code unchanged. We also ran two
diagnostics on the same target text.

- **Typed** supplies the request type externally. It selects gain 3
  for countries and the fitted vector for capitals. The gates still
  decide whether to apply the intervention.
- **Forced** also opens the gates for every target. It tests whether
  missed requests explain any remaining errors.

Neither diagnostic reads the answer to choose a gain. Both assume
information about the task and run only on targets. Neither establishes
that the system can classify arbitrary requests.

## Results

Each row links to its raw predictions. Unit, existing, typed and
forced count joint wins out of 16. Country and capital count the
individual wins with the existing selector. Clean scored zero joint
wins throughout.

| Donors | Form | Unit | Existing | Country | Capital | Typed | Forced |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Familiar | [Original](run/premise-transfer-known-original.json) | 1 | 13 | 16 | 13 | 13 | 13 |
| Familiar | [Labels](run/premise-transfer-known-labels.json) | 0 | 0 | 15 | 0 | 0 | 0 |
| Familiar | [Questions](run/premise-transfer-known-questions.json) | 5 | 15 | 16 | 15 | 15 | 15 |
| New | [Original](run/premise-transfer-new-original.json) | 0 | 15 | 15 | 15 | 15 | 15 |
| New | [Labels](run/premise-transfer-new-labels.json) | 0 | 0 | 15 | 0 | 0 | 0 |
| New | [Questions](run/premise-transfer-new-questions.json) | 1 | 14 | 15 | 15 | 12 | 12 |

For the new short labels, the model copied the replacement country
into the capital slot in 31 of 32 cases. Even so, the mean logit
difference for the new capital against the original one was positive
(+6.11 for familiar donors and +6.74 for new ones). The country
usually beat both. Supplying the correct request type did not fix
this. On new full questions with new donors it cost two joint wins.

The gates opened on all 32 targets and closed on all 96 controls
in each condition. No protected winner changed and removing hooks
restored the clean scores. The same controls recur across conditions.
This checks local interference only. The experiment still needs a
supplied assertion and marked subjects, and changes no model weights.

One label pair and one question pair cannot identify which words
caused the failure. A useful next test would vary one phrase at a
time and track the capital against the supplied country as well as
the old capital. Keep a separate set of paraphrases for evaluation.

## Reproduce

Run `uv run python -m scripts.knowledge.transfer_read` on Metal with
the [pinned Llama 3.2 1B checkpoint](premise.py). The [script](transfer_read.py)
rebuilds the original gate references and verifies the order of the
heads against the saved fit.

Read each record in groups of eight for `clean`, `original` (unit gain),
`fitted` and `rollback`. The first two entries score country and capital.
The remaining six cover first letter, last letter, population, founding
year and two geography requests about a different city. The `typed`
and `forced` arrays contain only the two targets per city. The `gap`
field measures the replacement token logit minus the original token logit.
