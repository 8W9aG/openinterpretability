# Can the single-pass intervention handle more ways of asking for a capital?

The revised request classifier with the earlier attention gains
raised joint wins from **136/192 to 153/192**. It retained all
136 earlier successes and changed no protected winners. Refining
the gains as well scored 147/192 and lost 11 earlier successes.
We recommend the classifier change alone for this experiment.

## Design

The [previous experiment](single_read.md) missed eight capital requests
on one phrasing because the classifier left them closed. Even when it
opened, the model sometimes copied the country or answered with the
wrong city. We tested changes to both decisions in Llama 3.2 1B.

We wrote six requests in each of four families. A fixed shuffle
(seed 16450) assigned three per family to development and three to
evaluation. We [locked the split and training code](https://github.com/8W9aG/openinterpretability/commit/5ddfc709e)
before fitting. These requests share an author and vocabulary.
The evaluation tests new phrasing within these families. It does
not test independent authors or requests that omit the word “capital”.

The 12 held-out forms each use the same 16 city and country pairs
as the previous experiment. The 16 replacement countries are absent
from both fits. We asked for the country once per city with
`Country name for this city:` and paired that result with each
capital prediction. A joint win requires both answers to rank first
over the entire vocabulary. There are 192 pairs of predictions and
only 16 distinct country predictions. We report the six previously
seen forms separately.

## Changes

- **Prior** uses the previous rotating-country gains and classifier.
- **Classifier** keeps those gains. It recognises “capital” at word
  boundaries, including before punctuation. It opens the intervention
  for matching subjects with that word and a finite classifier score.
  A list of exclusions vetoes requests about letters, population,
  investment and related topics. Other requests retain the neural
  decision. This also routes punctuated capital requests to the
  capital gains.
- **Gains** keeps the prior classifier and refines 320 multipliers
  at the final token in layers 6 through 15. Training starts from the
  prior gains. It uses the earlier six development forms plus the
  12 new development forms, with 24 cities and two country pairings.
  Adam takes 108 updates of eight requests at learning rate 0.08.
  We use the last update. Online capital wins increased from 405/432
  to 418/432 between training cycles.
- **Both** combines the new classifier and refined gains.

Each policy uses one decoder call per batch with four sequences
per input. The decoder weights, country gains and subject matching
stay fixed. We still need marked subjects and a supplied country.
All scored answers consist of one token.

## Held-out results

The four policies all returned the supplied country on 15 of 16
cities, limiting joint wins to 180. The classifier change opened
26 more capital requests and removed 19 capital errors in total.
It changes both the open decision and the routing of punctuation.
The comparison does not isolate these two effects.

| Policy | Capital requests opened | Correct capitals | Joint wins | Added | Lost |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior | 166 | 146 | 136 | 0 | 0 |
| Classifier | 192 | 165 | 153 | 17 | 0 |
| Gains | 166 | 137 | 127 | 2 | 11 |
| Both | 192 | 159 | 147 | 22 | 11 |

Each family contributes 48 cases. Commands account for 13 of the
17 new joint wins with the classifier alone. Even after opening
every request, “Name the national capital of this country” scored
only 4/16 with the classifier change and 7/16 with both changes.

| Family | Prior | Classifier | Gains | Both |
| --- | ---: | ---: | ---: | ---: |
| Labels | 38 | 38 | 36 | 36 |
| Commands | 16 | 29 | 14 | 30 |
| Questions | 39 | 43 | 38 | 42 |
| Sentence completions | 43 | 43 | 39 | 39 |

The new gains helped on some commands but reduced accuracy elsewhere.
More training accuracy alone did not predict better transfer.
The new classifier uses explicit English words, so it can misread
negation or other uses of “capital” outside these examples. The best
policy was selected after comparing the four results. A new evaluation
would be needed to confirm that choice.

## Replay and protected prompts

All four policies scored 57/64 on the first four earlier requests.
Each policy with refined gains lost one previous success and gained
one. On the two later requests, joint wins rose from 19/32 to 23/32
with the classifier, 20/32 with gains and 25/32 with both. The
classifier alone retained every replay win.

No policy opened or changed any of the 432 protected requests.
Per city these include four original controls on spelling, population
and founding year, four additional requests involving letters,
investment or population, and all 19 geography requests for another
city. The standalone predictions and scores before and after matched
exactly. These controls measure local interference only.

## Reproduce

Use the pinned Llama 3.2 1B setup on Metal and the
[previous gains](run/premise-varied-fit.json).

```bash
uv run python -m scripts.knowledge.joint_read
uv run python -m scripts.knowledge.joint_eval
```

The [training code](joint_read.py) writes the [split and gains](run/premise-joint-fit.json).
The [evaluation code](joint_eval.py) writes the [raw records](run/premise-joint-eval.json).
Its `summary` function accepts the loaded records and one of
`prior`, `gate`, `gains` or `both`. The first 12 lists in `wins`
record successful city indices in held-out form order. The last six
cover replay. The [tests](../../tests/test_joint_read.py) recalculate
the totals and losses from the saved winners.
