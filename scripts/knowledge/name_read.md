# Can a shared selection support complete author and founder names?

The founder fit raised joint wins from **1/24 to 9/24**. The author
fit lost the one shared-gain success and scored **0/24**. All earlier
country and element predictions stayed fixed. These results support
separate routing for founders on a small panel. They give no evidence
of improved author retrieval.

## Design

The [two-relation experiment](atomic_read.md) used one-token facts.
A correct given name in the [earlier comparison](relations.md) could
still lead to the wrong person. Here we score the full name generated
by Llama 3.2 1B. Each batch includes a country, an element, a book and
a company selected by the same fictional person. The intervention
receives the replacement entity in a paired assertion. It has to
produce the related answer itself.

We kept the 15 shared entity heads, decoder weights, capital gains
and atomic-number gains fixed. We fitted two more sets of 320
attention gains in layers 6 through 15. Each used eight development
entities, three forms and 48 Adam updates of four requests at 0.18.
Each name contributes its mean next-token loss across all tokens.
The [training script](name_read.py) supplies the correct earlier
tokens during training. We kept the last update. No evaluation
book, company or target name occurred in either fit.

The [author](run/premise-name-book.json) and
[founder](run/premise-name-company.json) records include the chosen
development names. We used one named founder per development company,
including companies with multiple founders. On the final cycle,
before each update, every token won for 4/24 author and 16/24 founder
requests. The author fit struggled even on its own examples.

## Generation and scoring

The [evaluation script](name_eval.py) retains the eight earlier
entities for each relation. It uses three request pairs per entity.
Each pair asks for the selected entity and its associated fact in
separate prompts. A joint win requires both to be correct. Each
subject also has four controls per relation. These ask about age,
spelling or a different person. We repeat the same eight entities
in three forms, so 24 cases do not represent 24 independent facts.

The first decoder call handles all 40 requests together. The new
rule recognises “book”, “author”, “company” and “founder” as words,
subject to the existing subject and exclusion checks. The selected
entity uses the same gain of 3 as before. The six name requests
continue for seven more greedy tokens. Each step reuses only the
model's own generated prefix. The fact gains apply from the final
prompt position through that prefix. No answer choices or correct
prefixes enter the evaluation. This takes multiple decoder calls.

A hit requires the eight-token output to begin with a complete
accepted name after leading whitespace, with a word boundary at
the end. We allow following text. Case and spelling matter. Examples
include Jane Austen for [Emma](https://www.penguinrandomhouse.com/books/306547/emma-by-jane-austen/),
Carl Sagan for [Contact](https://www.simonandschuster.com/books/Contact/Carl-Sagan/9781501197987)
and Pierre Omidyar for [eBay](https://www.ebayinc.com/company/our-history/).
The [FedEx](https://investor.fedex.com/news-and-events/investor-news/investor-news-details/2025/FedEx-Message-Regarding-Passing-of-Founder-and-Executive-Chairman-Frederick-W--Smith/default.aspx)
and [Boeing](https://www.boeing.com/content/dam/boeing/v2/company/history/pdf/Boeing-Chronology.pdf)
keys allow specified name variants. Homer is the conventional
single-name attribution for the Odyssey. We report first-token
matches separately. A first token can be only part of a name.

## Results

The [raw records](run/premise-name-eval.json) contain the generated
text and token IDs. Each row below counts joint wins out of 24.
Shared gain uses the same request rules as the fitted version but
applies gain 3 on the shared heads to author and founder requests.
Both versions retain the earlier capital and atomic-number gains.

| Relation | Shared gain | Separate gains | Entity correct with separate gains |
| --- | ---: | ---: | ---: |
| Country and capital | 21 | 21 | 24 |
| Element and atomic number | 24 | 24 | 24 |
| Book and author | 1 | 0 | 9 |
| Company and founder | 1 | 9 | 20 |

The next table counts first-token and full-name wins on the fact
request alone. The direct probe names the replacement entity in
the question context. Literal replacement changes the assertion
in the text. Original keeps the first assertion and scores the
replacement target. All three use the decoder without hooks.

| Method | Author first | Author full | Founder first | Founder full |
| --- | ---: | ---: | ---: | ---: |
| Direct probe | 3 | 3 | 18 | 18 |
| Original | 0 | 0 | 0 | 0 |
| Literal replacement | 4 | 4 | 5 | 5 |
| Shared gain | 1 | 1 | 1 | 1 |
| Separate gains | 0 | 0 | 10 | 9 |

The founder fit kept the shared win and added eight. The nine full
answers cover five founders. A match on the first token alone
overstated performance by one. Direct probes recovered each of the
eight founders at least once.

All three direct author wins came from Homer, the only single-name
target. Short titles may refer to several works. An introductory
phrase can also cause a miss. For example, two fitted completions
mentioned Homer after other text. We kept the leading-name rule.
This panel cannot distinguish an unknown author from an ambiguous
title or an answer that the prompt fails to elicit.

## Interference and scope

The four-relation run preserved all 21 country wins and all 24
element wins on these panels. The recorded country and element
predictions and target deficits matched the two-relation policy
in the same batches. None of the 128 protected next-token winners
changed. Clean first-token scores matched after removing hooks.

The controls measure local effects only. These experiments use
explicit English request cues, marked subjects, a supplied replacement
and single-token entity names. They change no decoder weights. The
model still needs the supplied premise at inference time.

## Reproduce

Use the pinned Metal setup from [the atomic study](atomic_read.md).

```bash
uv run python -m scripts.knowledge.name_read
uv run python -m scripts.knowledge.name_eval
```

Read each subject's 40 rows in groups of ten for country, element,
book and company. Each group begins with three selection and fact
pairs and ends with four controls. For books and companies, pair
the selection with the corresponding entry in `names` in book then
company order. The [tests](../../tests/test_name_read.py) check
boundaries, padding, training separation and the archived results.
