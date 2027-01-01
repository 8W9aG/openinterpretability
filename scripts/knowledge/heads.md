# Which query heads carry a changed country?

Follow-up to the [country-token experiment](routing.md), #16400.

## Test

Use Llama 3.2 1B at the revision in [premise.py](premise.py).
The 12 reciprocal country pairs give 24 assertions. Each changes one
country token. We ask separately for the city’s country and the capital
of that country. A joint win requires both new answers to rank first
over the whole vocabulary. A rotated control keeps the assertion but asks
about the next pair of cities. Count each previously correct answer
lost, even if another answer improves. Also count changes to the top
prediction for the first letter of the city, across 48 questions per form.

The decoder shares key and value projections between query heads.
To test individual query heads, run four lanes. The first two read the
true and swapped assertions. The last two use identical recipient queries
and identical keys and values from the recipient question. Both read
the true prefix, except that the fourth lane takes the country key and
value from the swapped assertion. Before the attention output projection,
take the fourth lane’s output for selected heads and the third lane’s
output elsewhere. Only the third lane supplies the next recipient state.
The intervention operates at every query position in a selected head.
It needs an aligned donor assertion and leaves all weights unchanged.

## Selection

Use sentence prompts on the original development cities. Rank 512 heads
by the derivative of the summed new-minus-old answer logits on the
target questions minus that sum on the rotated questions. Evaluate
the derivative halfway between the two reads. The spelling answers
are identical in this contrast and cancel. Then measure hard switches
in full forward passes. A gradient only proposes a ranking.

| Top heads | Joint wins / 24 | Rotated country losses | Rotated capital losses | Spelling changes |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 0 | 1 |
| 2 | 0 | 0 | 0 | 2 |
| 4 | 0 | 0 | 0 | 1 |
| 8 | 0 | 0 | 0 | 3 |
| 16 | 13 | 0 | 3 | 5 |
| 32 | 23 | 0 | 6 | 6 |
| 64 | 23 | 2 | 7 | 9 |
| 128 | 21 | 2 | 8 | 6 |

The [planned sweep](run/premise-heads-dev.json) selected zero heads.
We required zero rotated losses, then maximised joint wins and preferred
smaller sets on ties. The 32-head result shows why an accuracy-only
search would give a different conclusion.

Before testing fresh cities we added an exploratory search. We tried
sizes 9 to 15 and removed one head at a time from the top 16. At each
round we tried every single removal. We preferred fewer losses, then
more joint wins, then fewer spelling changes. We stopped after the first
round with positive joint wins and no losses, or at eight heads.
Across all candidates meeting those two conditions we chose the most
joint wins, then fewer heads, then fewer spelling changes.

The [23 extra trials](run/premise-heads-search.json) selected the top
16 except layer 15 head 7, the highest ranked head (zero-based).
Removing it cost six development wins but removed all three capital
losses. That left seven joint wins and four spelling changes.

## Fresh cities

We froze those 15 heads before testing 24 different cities in the same
12 country pairs. We required more joint wins than each of five random
sets with the same number of heads in every layer, and no rotated losses,
under **both** wordings. The first condition passed. The second failed.

| Wording | Heads | New country / capital | Both / 24 | Lost country | Lost capital | Spelling changes / 48 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Label | Selected 15 | 4 / 2 | 1 | 0/24 | 2/6 | 5 |
| Label | Other 497 | 0 / 0 | 0 | 0/24 | 2/6 | 12 |
| Label | All 512 | 11 / 7 | 5 | 0/24 | 3/6 | 13 |
| Sentence | Selected 15 | 4 / 15 | 3 | 1/24 | 3/22 | 2 |
| Sentence | Other 497 | 0 / 0 | 0 | 0/24 | 7/22 | 5 |
| Sentence | All 512 | 5 / 17 | 4 | 1/24 | 7/22 | 7 |

The empty set and every random set gave zero joint wins for both
wordings. Two random sets each lost one rotated sentence country answer.
The selected set changed both answers for Naples with labels and for
Limerick, Aswan and Pecs with sentences. No city succeeded both ways.
For Limerick the sentence intervention also spoiled the capital answer
when the premise concerned another city. The effect depends on wording
and does not reliably bind the assertion to the intended subject.

The clean run after removing hooks exactly matched the one before.
On target questions, the empty and full switches matched the true run
and the earlier country-only intervention respectively on every
old/new flag and every new-minus-old logit difference.

Keep permanent edits disabled. The set carries part of the effect
in context. Five random sets give a descriptive comparison only.
Shared country pairs, one-token answers and one model limit transfer
claims. This experiment cannot measure benchmark gains. A next test
could restrict the intervention to questions that refer to the subject
and test that restriction on new subject pairs and paraphrases.

## Reproduce

Run `uv run python -m scripts.knowledge.heads` on Metal with the pinned
model. [Rank scores](run/premise-heads-rank.json) use layer then head.
[Fresh results](run/premise-heads-fresh.json) include the mask indices,
cities, both wordings in table order and control runs. In each trial,
`own` and `away` contain triples in country, capital and spelling order.
`top` is a token ID and `gap` is the new logit minus the old one.
Use `counts` in [heads.py](heads.py) with the empty trial as baseline.
