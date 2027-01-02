# Which attention paths carry a changed country?

Run `python -m scripts.knowledge.routing` with the [previous panel](premise.md),
tokenizers and pinned models. All counts are out of 24 cities per wording.
The two wordings repeat the same cities. Treat the 12 reciprocal country
pairs as the sampling units. The replacement premise mentions the country
but never supplies the capital. A joint hit means the unconstrained next
token wins for both the new country and its capital on separate questions.

## Two different interventions

1. **Attention access.** In every block preserve causal attention within
   the premise and within the query. Manipulate only edges from query
   positions to premise keys. Stem permits reads through the last city
   token. Question permits reads after it. Information can propagate
   indirectly through earlier query tokens. Also permit reads only in
   one depth quarter or everywhere except that quarter. Compare the
   same masks on truthful statements and on statements that put Zurich
   in the replacement country. A Zurich hit is an unwanted response.
2. **Key and value transfer.** Run the truthful, replacement and recipient
   prompts in parallel. The recipient has truthful tokens. Clamp its
   premise keys and values before rotary encoding to those of either
   donor at each layer. No recipient query position is overwritten.
   Truthful projections at unselected sites prevent propagation through
   the premise. Full transfer is a positive control. It gives the query
   access to the same external memory as the replacement prompt.
   It cannot establish a persistent edit.

## Selection on Llama

[Development data](run/premise-routing-dev.json) use label wording.
Full access gave 11 joint hits. Neither stem access alone nor any single
depth quarter gave one. Question access alone yielded two, compared
with 13 for Zurich. Removing any quarter erased all joint hits.
Removing the second left 24 country hits but zero capital hits.

Rank quarters by joint count, then mean change in replacement minus
original capital logit against the matched truthful condition. Gains
were 0.23, 0.10, 1.57 and 2.45 in depth order. Freeze the last quarter
(blocks 13–16 of Llama, 28–36 of Qwen, counting from one). The country
versus remaining positions split is exploratory. We added it after
seeing the development results and required exactly one differing
token per prompt pair.

## Held-out cities

The next tables use the same 24 unseen cities per row. Each access cell
counts joint hits for the relevant statement / the Zurich statement.
None of the no-access or stem-only conditions produced a joint hit.

| Model and wording | Full | Question only | Final quarter only | Omit final quarter |
|---|---|---|---|---|
| Llama label | 10 / 0 | 2 / 18 | 0 / 0 | 0 / 0 |
| Llama sentence | 7 / 0 | 0 / 2 | 0 / 0 | 0 / 0 |
| Qwen label | 10 / 0 | 16 / 20 | 0 / 0 | 0 / 0 |
| Qwen sentence | 5 / 0 | 2 / 10 | 0 / 3 | 0 / 0 |

The high Zurich counts invalidate a simple reading of question-only
hits as evidence of binding the right city. A mask can induce a
preference for a recently mentioned country irrespective of subject.
The full mask preserved every unmodified geography winner, with one
spelling difference on Llama sentences. No access matched all bare
winners. After hook removal all recorded fields matched exactly.

### Projection transfers

Each triple gives country, capital and joint hits. The band condition
keeps **truthful** premise information available in the first three
quarters. This differs from masking those reads. Full transfer exactly
recovered all three original swapped prompt winners on every row, and
the all-truthful clamp recovered the truthful winners.

| Model and wording | Full | Band | Country token | Other tokens |
|---|---|---|---|---|
| Llama label | 14, 11, 10 | 0, 2, 0 | 12, 10, 8 | 0, 0, 0 |
| Llama sentence | 8, 18, 7 | 0, 4, 0 | 7, 20, 6 | 0, 0, 0 |
| Qwen label | 24, 10, 10 | 20, 13, 12 | 22, 11, 11 | 0, 0, 0 |
| Qwen sentence | 6, 19, 5 | 7, 24, 7 | 5, 22, 5 | 0, 0, 0 |

Only one label case per model passed all natural checks in the
[previous study](premise.md). Country transfer got both right in that
one case on each model. On sentences it got 5/20 strict Llama cases
and 3/17 strict Qwen cases. Among all joint prompt hits, it recovered
8/10, 6/7, 9/10 and 4/5 in table order. Compared with truthful
context it changed 3, 3, 3 and 7 spelling winners.

Mean capital margin gains for country transfer over the truthful
clamp were 5.27 [4.54, 6.04], 7.09 [5.90, 8.39], 9.44 [8.09, 10.84]
and 11.64 [10.05, 13.36] logits in the same order. Brackets give
descriptive 95% intervals from 10,000 reciprocal pair bootstrap
samples using `premise.paired`. A margin change alone does not show
that both answers follow the edit.

## Unrelated questions

After seeing the band results we held each assertion fixed and rotated
the queries forward one country pair, with wraparound. Each cell counts
previously correct **country / capital** answers lost against the same
unrelated question under a truthful clamp. Gains cannot cancel losses.
The first column gives denominators.

| Model and wording | Correct before | Full losses | Band losses | Country token losses | Other token losses |
|---|---|---|---|---|---|
| Llama label | 24 / 7 | 2 / 2 | 0 / 1 | 2 / 2 | 0 / 0 |
| Llama sentence | 23 / 22 | 0 / 14 | 0 / 2 | 0 / 11 | 0 / 1 |
| Qwen label | 24 / 19 | 3 / 4 | 0 / 3 | 0 / 2 | 0 / 0 |
| Qwen sentence | 23 / 19 | 1 / 7 | 0 / 0 | 0 / 0 | 0 / 5 |

Qwen sentence band transfer preserved all correct geography answers
in this small control but changed two capital winners. The same band
lost three correct capitals on labels. Llama country transfer lost
half the correct unrelated sentence capitals.

## Decision

The changed country position carries useful information across layers.
The single city state tested earlier did not recover these answers.
There is no reliable subject-specific editor here. Keep weight edits
disabled. The next test should isolate which heads bind the country
to the right subject, with separate development controls and fresh
validation facts. All results concern temporary context, familiar
countries and one-token labels. They cannot establish durable learning
or protection against broad interference.

## Evidence

Use [routing.py](routing.py) with the original panel order.
[Run directory](run/) files with prefix `premise-routing-` contain the
development sweep (`dev`), validation by checkpoint, exploratory
country split (`split-`) and rotated controls (`away-`). In the rotated
files, old and new flags refer to the queried city's own pair.
Use old flags for regressions. In all files triples are country,
capital and first letter. The two validation entries use label and
sentence wording respectively.
