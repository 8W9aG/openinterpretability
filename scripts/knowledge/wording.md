# Why do questions transfer more country edits than labels?

On Llama 3.2 1B the same 15 heads gave **0/24** joint transfers with
short labels and **16/24** with full questions. Both formats opened the
[subject and request gates](request_gate.md) on all 48 target prompts.
Two things changed. Full questions with an explicit answer cue made the
base model much more likely to predict a capital, and the intervention
moved the capital logits further toward the replacement. The final
query position carried most of the effect.

A fixed rewrite then raised joint transfer from **1/24 to 18/24** on
24 other cities. All 144 protected prompts retained their top token.
This is a prompt repair for two known labels with marked subjects and
a supplied counterfactual assertion. No weight changed (#16411).

## What makes the difference?

Keep the city line, assertion, donor, heads and gate parameters fixed.
Use the [same 24 cities](request_gate.py) as the earlier comparison.
Vary the request stem and ending. The label stems are `Name of nation`
and `Capital city of that nation`. The question stems are
`Which country contains this city` and
`What is the capital of the country containing this city`.
Append the ending shown, with a space before `Answer`.
The gate reads the resulting prompt. The control uses no switched heads.

A win requires the replacement token to rank first across the vocabulary.
A joint win requires both the country and its capital on separate prompts.
Each row has 24 cities. Open counts are out of 48 requests. The original
label and question conditions reproduce every earlier winner and
replacement-minus-original logit difference, with and without the edit.

| Stem | Ending | Open | Original capital correct before edit | New country | New capital | Both |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Label | `:` | 48 | 15 | 8 | 1 | 0 |
| Label | `?` | 42 | 1 | 8 | 0 | 0 |
| Label | ` Answer:` | 48 | 8 | 19 | 2 | 2 |
| Label | `? Answer:` | 48 | 15 | 13 | 2 | 2 |
| Question | `:` | 48 | 0 | 17 | 0 | 0 |
| Question | `?` | 24 | 0 | 0 | 0 | 0 |
| Question | ` Answer:` | 48 | 24 | 19 | 17 | 14 |
| Question | `? Answer:` | 48 | 24 | 19 | 18 | 16 |

Adding the cue to labels recovered at most two joint answers.
Using the question stem with a colon recovered none. Combining the
question stem and the cue recovered 14 even without a question mark.
The bare question mark is a poor next-token test. On the full question
stem the gate rejected every capital request and the top tokens after
intervention were end-of-text (29) or an opening parenthesis (19).

In a follow-up we exchanged *country* and *nation* within the original
formats. Labels with *country* still scored 0/24. Questions with *nation*
scored 15/24. All 48 gates opened in each condition. Noun choice alone
cannot explain the gap. These contrasts do not separate prompt length,
syntax and every other word in the question.

## When do the selected heads matter?

We switched the same country key and value reads either throughout the
prompt, only on the final real token, or everywhere earlier. For the
original label and question formats the last token is the colon.
The gap is the mean logit of the replacement minus that of the original
answer over 24 cases. Positive values favour the replacement over that
one alternative. Another vocabulary token can still win.

| Format | Positions switched | Country gap | Capital gap | Both / 24 |
| --- | --- | ---: | ---: | ---: |
| Label | None | −9.38 | −7.61 | 0 |
| Label | Earlier | −8.90 | −7.22 | 0 |
| Label | Last | −1.14 | −3.27 | 0 |
| Label | All | −0.69 | −2.80 | 0 |
| Question | None | −7.19 | −6.00 | 0 |
| Question | Earlier | −6.26 | −5.36 | 0 |
| Question | Last | 0.22 | 0.63 | 12 |
| Question | All | 0.91 | 1.13 | 16 |

The label intervention moved the country gap by 8.69 logits, slightly
more than the question intervention's 8.10. It started further behind.
For capitals, the label intervention moved the gap by 4.81 logits
against 7.13 for questions. The last-position intervention alone
recovered 12 of the 16 successes. Earlier positions contributed to the
full result but were insufficient on their own. This localises the
effect of the switched reads within this intervention. It does not
establish where the model stores a fact.

## Frozen repair on different cities

Before measuring outcomes, we fixed the rewrite from each original
label to its full question with `? Answer:`. We changed every city and
retained the country pairs. Run the classifier on the original input
and reuse that decision throughout. Only rewrite a recognised label
when both subject and relationship gates open. The mapping never uses
the country, capital, answer key or predicted score.

| Prompt | Intervention | Original country / capital | New country / capital | Both new |
| --- | --- | ---: | ---: | ---: |
| Label | Off | 24 / 13 | 0 / 0 | 0 |
| Label | On | 18 / 15 | 6 / 1 | 1 |
| Expanded | Off | 24 / 24 | 0 / 0 | 0 |
| Expanded | On | 3 / 6 | 21 / 18 | 18 |

All 48 intended requests opened and changed. Expansion retained the
original success and added 17 joint wins. It lost no previous country
or capital win. The remaining six cities failed at least one request.
The 96 same-city controls asked for first and last letters, population
and founding year. Another 48 asked about the country or capital of a
different city. All stayed closed. Their input tokens and winners
matched the original controls. This measures local stability only.

The repair depends on two recognised strings and an aligned donor.
It leaves arbitrary paraphrases, unseen country pairs and persistent
edits untested. The joint results measure agreement with the supplied
premise. They do not show an accuracy improvement on a public benchmark.

## Reproduce

Run `uv run python -m scripts.knowledge.wording` with the pinned Llama
weights on Metal. [Code](wording.py) rebuilds the reference bank and
loads the [fixed threshold](run/premise-relation-dev.json) and
[head set](run/premise-heads-search.json).

Files `run/premise-wording-S-E.json` use labels (S=0) or questions (S=1)
and the four endings in table order (E=0 through 3). Pairs are country
then capital. The [label](run/premise-wording-noun-0.json) and
[question](run/premise-wording-noun-1.json) noun swaps use the same order.
The [repair file](run/premise-wording-fresh.json) uses eight prompts
per city in the order described above, starting with the two targets.
`shortfall` gives the winning logit minus the replacement logit.
