# Does a subject gate protect unrelated answers?

On Llama 3.2 1B, matching the complete city names prevented all 49
losses among 360 previously correct control answers in the four planned
conditions. It retained every country and capital transfer from the
[15-head intervention](heads.md). It still changed answers about the
same city on an unrelated task. Uppercase questions failed to transfer
both answers even with every selected head enabled. The planned
conditions for a permanent edit therefore failed (#16402).

## What the gate sees

The input gives the assertion city and the question city as marked spans.
This is a two-pass prompt experiment. First run the truthful assertion
and the question up to the city. Decide whether to switch on the frozen
15 heads for the whole prompt. Then run the paired country intervention
with one switch per example, shared by the country, capital and
first-letter questions. No answer choice or outcome enters the decision.
All runs use the same weights. A closed switch uses the original read.
We reuse a forward pass only when all switches in the batch agree across
methods.

The exact gate compares the full names after Unicode case folding. We
also tried the cosine between the two city-end hidden states at each
depth. On 24 development cities under both original wordings we required
zero false openings, maximised accepted targets and broke ties by the
widest separation between the highest negative and lowest accepted
positive. The cutoff lies midway between them. Both selected gates
accepted all 48 development targets and rejected all 144 controls.

- Including embeddings chose the last token's input embedding at a
  cutoff of 0.80690.
- Before replay, we added a comparison excluding embeddings. It chose
  the first block output at 0.78705.

## Transfers and interference

Each row uses 24 city assertions. We also ask about a city in the next
pair, another city in the asserted subject's original country and the
next pair's city after explicitly mentioning the asserted subject as
a distractor. This gives 72 control subjects per row, each with a country
and a capital question. Count losses among previously correct answers,
without offsetting them by gains. Counts across wordings reuse facts.

| Form | Panel and question | New country / capital | Both / 24 | Ungated losses / correct controls | Exact gate losses | First-letter changes / 24 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0 | Replay, label | 4 / 2 | 1 | 7/91 | 0 | 1 |
| 1 | Replay, sentence | 4 / 15 | 3 | 11/138 | 0 | 0 |
| 2 | Fresh, municipality | 5 / 9 | 3 | 26/121 | 0 | 3 |
| 3 | Fresh, place label, uppercase | 2 / 0 | 0 | 5/10 | 0 | 5 |
| 4 | Fresh, municipality, uppercase | 2 / 3 | 0 | 19/46 | 0 | 0 |
| 5 | Fresh, place label | 10 / 4 | 4 | 19/104 | 0 | 2 |

The new answers are counterfactual. Both must win separate unrestricted
next-token predictions. No clean run had a joint win. Exact matching
opened for every target and no control, so the target scores also give
the always-on result. The first-letter column counts winner changes
for the edited city. Across all six rows the exact gate lost five
correct first-letter answers and gained four. No other city's spelling
prediction changed under the gate.

The clean and always-on replays matched every stored winner, answer flag
and logit contrast on the original target and rotated panels. Exact
matching preserved all four earlier joint wins and removed the six
earlier rotated losses. The extra controls account for the other 12
replay losses without gating.

The fresh panel replaces all 24 cities and changes every reciprocal
country pair. Countries and capitals remain familiar. The same-country
control names recur from development. Forms 4 and 5 are exploratory
checks added after the first two fresh prompts gave different outcomes.
We kept the heads and thresholds fixed. Bordeaux, Giza and Frankfurt
transferred under both standard-case wordings. Waterford transferred
only with the place label. Neither uppercase wording gave a joint win.
Even the clean model got just one of 24 original capitals right on
form 3, so this does not isolate a failure of the intervention alone.

## Where the gate fails

On standard-case prompts, both cosine gates matched the exact gate.
On each uppercase form the embedding gate accepted 0/24 targets and
the first-block gate accepted 4/24. Neither opened on any of the
three routine control groups. We also checked six distinct place-name
pairs that share their final token, scoring the switch alone. The
embedding gate opened on all six. The first block still confused
Vancouver with West Vancouver and Quebec City with Mexico City.
Exact matching rejected all six.

The result relies on known spans and names. It does not establish
alias resolution, free-form subject extraction, model-wide retention,
persistent learning or a benchmark gain. A next experiment should
test whether restricting the edit to the requested relationship protects
other facts about the same city.

## Reproduce

Run `uv run python -m scripts.knowledge.subject` on Metal with the
[original pinned checkpoint](premise.py) and the [frozen head
list](run/premise-heads-search.json). See the [implementation](subject.py),
[development scores](run/premise-subject-dev.json) and
[shared endings](run/premise-subject-collisions.json).
Files `run/premise-subject-0.json` through `-5.json` follow the table.
In each trial, use the bit string in `methods` to select a record in
`runs`. Each city's three entries give country, capital and first letter.
The flags mark the original and replacement token, and the gap is the
replacement logit minus the original logit.
