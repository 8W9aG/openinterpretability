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
