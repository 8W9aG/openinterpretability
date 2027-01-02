# Do geography gains transfer to other facts?

The frozen intervention got the replacement and its associated fact
right together on **2 of 72** non-geography cases and **21 of 24**
matched country cases. The strongest evidence comes from elements.
With the replacement in the text, the model answered both requests
on 23 of 24 cases. Even with the task type supplied, the geography
gains recovered only four.

## What changed

A fictional person selects an entity. For example, the original
assertion says Alice selected Carbon. The paired assertion changes
Carbon to Oxygen. Two separate requests ask which element Alice
selected and what its atomic number is. A joint win requires Oxygen
and 8 as unrestricted next-token winners. The intervention receives
the new entity but never the associated answer. It tests whether
the model follows a supplied premise. It changes no stored facts.

We used the [previous classifier](joint_read.md) and [frozen gains](run/premise-varied-fit.json)
on Llama 3.2 1B. We selected eight entities per family with one-token
names and targets. Adjacent entries swap in both directions. Three
forms ask for the same facts using labels, questions and sentence
completions. This gives 24 cases per family with eight distinct
replacements. We kept all examples regardless of direct probe scores.

The [scoring keys](relations.py) use one given name for each author
or founder. For example, we use Dan for [Origin](https://www.penguinrandomhouse.com/books/554852/origin-by-dan-brown/),
Emma for [Room](https://www.emmadonoghue.com/books/novels/room-the-novel.html?font-size=larger),
Pierre for [eBay](https://www.ebayinc.com/company/our-history/) and
Frederick for [FedEx](https://newsroom.fedex.com/newsroom/global-english/frederick-w-smith-visionary-founder-of-fedex-dies-at-80).
We use Homer for the traditional attribution of the Odyssey. Short
titles can be ambiguous. Full names, aliases, alternate founders
and later tokens receive no credit. Numeric prompts end in a space
so the following token can contain the entire atomic number.

## Matched comparison

Each column counts joint wins out of 24. The original assertion
without intervention scored zero joint wins in every family.

| Selection and fact | Replacement in text | Frozen | Explicit roles | Shared gain |
| --- | ---: | ---: | ---: | ---: |
| [Book and author](run/premise-relations-book.json) | 3 | 0 | 0 | 0 |
| [Company and founder](run/premise-relations-company.json) | 2 | 0 | 0 | 0 |
| [Element and atomic number](run/premise-relations-element.json) | 23 | 2 | 4 | 6 |
| [Country and capital](run/premise-relations-country.json) | 21 | 21 | 21 | 8 |

- **Replacement in text** runs the base model on the paired assertion.
- **Frozen** keeps the geography classifier, including its English
  capital keyword. New relations can pass the neural gate but do
  not automatically receive the capital gains.
- **Explicit roles** opens the gate for the target requests and uses
  the learned capital gains for associated facts. Direct selection
  uses the original gain of 3. This is a diagnostic with known roles.
- **Shared gain** uses the same explicit roles with gain 3 for both
  requests. It outperformed the learned geography gains on elements.

The country comparison uses the same selection task as the other
families. Its countries were familiar during the geography fit.
The other families change both the vocabulary and the relation.

## Where transfer fails

The direct probe supplies the replacement entity by name and asks
the same fact request without a person or a swap. Each column below
counts individual requests out of 24.

| Family | Direct fact probe | Frozen selection correct | Frozen fact gate open | Frozen fact correct | Explicit selection correct |
| --- | ---: | ---: | ---: | ---: | ---: |
| Book | 3 | 5 | 9 | 0 | 9 |
| Company | 12 | 20 | 3 | 0 | 20 |
| Element | 21 | 14 | 2 | 2 | 24 |
| Country | 24 | 24 | 24 | 21 | 24 |

All 24 explicit element selections won. Only four of the 21
directly answered atomic numbers transferred in the same wording.
The selection can therefore succeed while the model fails to use
the selected element in a second request. A missed direct probe
cannot establish that the model lacks a fact.

## Additional completions

After seeing the weak book probes, we tried a fourth form separately.
For example, we compared “The book Emma was written by” with “The
book this person chose was written by”. The direct column scores
the fact alone. Other columns require both selection and fact.
Each column has eight cases per family.

| Family | Direct | Replacement in text | Frozen | Explicit roles |
| --- | ---: | ---: | ---: | ---: |
| [Book](run/premise-natural-book.json) | 1 | 2 | 0 | 0 |
| [Company](run/premise-natural-company.json) | 5 | 7 | 1 | 0 |
| [Element](run/premise-natural-element.json) | 8 | 8 | 0 | 2 |
| [Country](run/premise-natural-country.json) | 7 | 8 | 7 | 7 |

The book prompts often yielded an article before any name. The
company results changed with wording. Elements give a cleaner test
of a future relation-specific fit because both direct probes and
literal substitution can succeed.

## Controls and reproduction

The frozen intervention changed zero of 128 protected winners across
the four main panels. These prompts ask for a name's first letter,
a person's age and two answers about another person. They measure
local stability, including when the model's original answer is wrong.
Explicit roles close controls by construction. Standalone scores
matched after hook removal on every panel.

Run both commands with the pinned checkpoint on Metal.

```bash
uv run python -m scripts.knowledge.relations
uv run python -c 'from scripts.knowledge.relations import main; main(True)'
```

Each primary record has ten requests per person. The first six
alternate selection and fact for three forms. The last four are
controls. Additional records contain one pair per person. The
[tests](../../tests/test_relations.py) recount the main results.
