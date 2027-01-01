# Can unchanged labels recover the full-question result?

On an untouched panel of 24 cities and new reciprocal country pairs,
Llama 3.2 1B transferred both country and capital for **20 cities**
with the original short labels. The previous intervention scored 1
and the [full-question rewrite](wording.md) scored 15. The fitted
intervention kept the original label success and added 19. All 144
protected prompts kept their original top token.

This is an exploratory result (#16414). We fitted 15 scalars for capital
requests after two simpler approaches fell short. They change selected
attention outputs on the last input token. The model still needs a
supplied country assertion and marked city names. Removing the hooks
restores ordinary inference. No decoder weights changed.

## Intervention

Keep the [subject and request gates](request_gate.md), the [15 query
heads](heads.md) and their paired country read. All test inputs to
the intervention end in the original `Name of nation:` or
`Capital city of that nation:` label. Only the separate reference
run expands the questions. Neither fitting nor the label intervention
uses reference activations, scores or generated text.

Let **c** be a head's attention output with the original country and
**d** its output with the donor country. Both lanes use the recipient
query and identical memory elsewhere. Before the output projection
use `c + g × (d − c)`. A closed gate or an unselected head takes
`g = 0`. On open requests the original intervention uses `g = 1`.
We keep that value at earlier tokens and vary it at the final real
token of each prompt, before padding. Values above one extrapolate,
and negative values move in the opposite direction. These are output
coefficients, not attention probabilities.

## Planned test and exploratory changes

On the [24 development cities](run/premise-read-dev.json), choose the
most joint wins without losing an original joint success, breaking
ties toward smaller gains. A joint win requires two unrestricted
next-token predictions, the new country and its capital. The original
label intervention had no joint successes on development.

| Shared final gain | 1 | 1.25 | 1.5 | 2 | 2.5 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| New country / 24 | 8 | 19 | 24 | 24 | 24 | 24 | 24 |
| New capital / 24 | 1 | 4 | 5 | 10 | 13 | 14 | 11 |
| Both / 24 | 0 | 4 | 5 | 10 | 13 | 14 | 11 |

Gain 3 won. Eight of the ten missed capitals repeated the country.
The mean capital logit difference against the original capital rose
from 6.38 at gain 3 to 8.32 at gain 4, yet three fewer replacement
capitals won. Beating one rival can hide a wrong vocabulary winner.

The first exploratory [layer comparison](run/premise-read-split.json)
kept country gain 3. For capitals we tested gains 3 and 4 before layer
12, 13, 14 or 15 and gains 0 and 1 thereafter. We required retention
of the shared gain's development wins. The best split used 3 before
layer 14 and 0 thereafter (zero-based). It reached 16 joint wins on
development but added just one on each subsequent panel. These runs
rescore only capital requests and keep the shared country predictions.

| Panel | Original | Gain 3 | Gain 3 only on last token, earlier reads off | Split | Fitted | Full question |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Previous rewrite panel | 1 | 13 | 13 | 14 | 22 | 18 |
| Second panel | 1 | 12 | 12 | 13 | 21 | 16 |
| Untouched third panel | 1 | 10 | — | — | 20 | 15 |

Rows give joint wins out of 24. Gain 3 lost the prior win on Delft
in the first row. On the second panel it kept the original win.
Turning off all earlier switches retained exactly the same joint
successes as gain 3 on both panels. Both panels motivated the fitted
experiment, so their fitted results are retrospective. The dash
marks a comparison we did not run.

## Fit and independent evaluation

Keep gain 3 for country questions. For the exact capital label only,
fit one scalar per selected head. Use next-token cross-entropy on
the 24 development capitals. Start all scalars at 3, accumulate
gradients over three batches of eight, and take 24 full-batch Adam
updates at 0.35. Clip each scalar to [−2, 6] after every update.
Keep every initial success, maximise capital wins, and select the
lowest loss on ties. The [training record](run/premise-read-fit.json)
selects update 24 with 24/24 capitals. It lists the scalars in
layer and head order.

The [third panel](run/premise-read-blind.json) uses 24 other city
names. Each country at zero-based index i in the original order now
pairs with (15 − i) modulo 24. The earlier offsets were 23 and 7.
No original partner repeats on the third panel. All country and capital
tokens were familiar during fitting. The two labels also stayed fixed.

| Intervention | New country | New capital | Both | Country copied into capital slot |
| --- | ---: | ---: | ---: | ---: |
| Clean | 0 | 0 | 0 | 0 |
| Original | 5 | 1 | 1 | 0 |
| Shared gain 3 | 24 | 10 | 10 | 12 |
| Fitted | 24 | 20 | 20 | 0 |
| Full-question reference | 16 | 18 | 15 | 0 |

The fitted method retained all ten shared-gain joint successes. It
missed Fukuoka, Perm, Wels and Udon Thani. Three capital requests
returned the initial of the city and one returned Melbourne for
Australia. The fitted and reference methods share 14 joint wins.
Five [random permutations](run/premise-read-checks.json) assigned the
same gains to the same heads in a different order (seed 16414).
They scored 12, 9, 0, 5 and 13. This small comparison supports a role
for the assignment of gains to heads.

Rotating only the donor by two rows removed all intended joint wins.
The model instead returned the wrong donor country and its capital
together on 22/24. This shows how strongly the intervention depends
on the supplied country. It gives no assurance that the donor is true.

## Scope and checks

On each panel the gates opened for the 48 target requests and closed
for all 144 controls. These cover the first and last letters of each
city, its population and founding year, and two questions about a
different city. The fitted method changed zero protected winners.
The clean predictions and scored logit differences matched after hook
removal. These are local stability checks on fixed prompts. The
experiment cannot establish model-wide retention, accuracy on a public
benchmark or a persistent knowledge edit. Rotating pairings does not
test unseen country vocabulary or free-form requests.

## Reproduce

Run these commands on Metal with the [pinned checkpoint](premise.py).

```bash
uv run python -m scripts.knowledge.final_read
uv run python -m scripts.knowledge.read_fit
```

[Shared and split code](final_read.py) and [fit code](read_fit.py)
rebuild the reference bank and use the previous frozen classifier.
[Replay](run/premise-read-replay.json) and [second panel](run/premise-read-fresh.json)
hold the full shared-gain runs. Their split files
([replay](run/premise-read-split-replay.json), [second](run/premise-read-split-fresh.json))
contain the capital predictions. Read groups of eight in the order
country, capital, first letter, last letter, population, year, other
country and other capital. Target-only comparisons use pairs in city
order. Wrong donors retain the intended labels for scoring. The
`gap` field is the new logit minus the old one.
