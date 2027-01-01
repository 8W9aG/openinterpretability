# When a capital request returns the country

## What changed the prediction?

In [the previous experiment](transfer_read.md), the model copied the
supplied country into the capital slot on 31 of 32 requests with one
short label. To isolate wording, we changed three phrases independently.
We kept the 16 familiar replacements, the city names, the gates, the
15 heads and final gain 3 fixed. This includes gain 3 on the original
label, which ordinarily selects the fitted vector.

All 128 [requests](run/premise-copy-cross.json) opened the gates.
The margin below is the mean logit of the supplied country's capital
minus the logit of the supplied country. A negative margin favours
copying in that comparison. Other tokens can still win.

| Request | Copies / 16 | Capital wins / 16 | Margin |
| --- | ---: | ---: | ---: |
| Capital of that country: | 9 | 5 | −0.43 |
| Capital of that nation: | 12 | 3 | −0.86 |
| Capital of this city's country: | 16 | 0 | −5.61 |
| Capital of this city's nation: | 16 | 0 | −5.73 |
| Capital city of that country: | 8 | 6 | −0.17 |
| Capital city of that nation: | 11 | 3 | −0.33 |
| Capital city of this city's country: | 16 | 0 | −2.95 |
| Capital city of this city's nation: | 16 | 0 | −3.51 |

Replacing “that” with “this city's” increased copying from 40/64 to
64/64. The margin fell in each matched comparison. Changing “country”
to “nation” did not rescue any of those 64 cases. This isolates a
phrase effect in these templates. It leaves open which tokens and
internal computations cause it.

## Conditional second pass

Keep the first prediction unless the subject and request gates open,
the request includes the separate word “capital” and the predicted
token equals the supplied country. In that case run the same Llama
3.2 1B checkpoint without intervention hooks on
`The capital of <supplied country> is`. Use its unrestricted next
token. The second pass receives no city or gold capital. We also
tested taking the runner-up from the first pass at the same trigger.

The [plan](https://github.com/8W9aG/openinterpretability/issues/16445)
fixed the correction and four additional requests before evaluation.
All forms use the same country request, `Country name for this city:`.
The first two rows repeat the failure with familiar and new donors.
The last four reuse the same 16 new donors with held-out wording.
The questions end in `? Answer:`. A joint win requires both the
country and capital to win separate next-token predictions.

| Capital request | First pass | Runner-up rule | Second pass | Calls triggered |
| --- | ---: | ---: | ---: | ---: |
| [Capital of this city's country: (familiar)](run/premise-copy-0.json) | 0 | 0 | 14 | 16 |
| [Capital of this city's country: (new)](run/premise-copy-1.json) | 0 | 2 | 15 | 15 |
| [Capital of its country:](run/premise-copy-2.json) | 0 | 4 | 14 | 14 |
| [Capital city of the nation containing this city:](run/premise-copy-3.json) | 0 | 9 | 15 | 15 |
| [Which city is the capital of its country?](run/premise-copy-4.json) | 13 | 14 | 15 | 2 |
| [What is the seat of government and national capital of that nation?](run/premise-copy-5.json) | 9 | 14 | 14 | 5 |
| **Held-out wording only / 64** | **22** | **41** | **58** | **36** |

The second pass kept all 22 joint successes and recovered all 36
triggered cases on held-out wording. Four of the six remaining misses
involved the same incorrect country prediction for Lebanon. The other
two missed the capitals of Syria and Switzerland. The correction has
no effect on errors that do not copy the country.

Across each panel all 32 targets opened and all 96 controls closed.
No protected winner changed. Clean scores matched after hook removal.
The checks repeat first and last letters, population, founding year
and two geography requests about another city. These repeated prompts
cannot establish broader retention.

The second pass relies on the supplied country and the model's prior
knowledge. It can still miss, as it did for Australia on the familiar
panel. It adds inference work and assumes single-token answers. A
country with a capital of the same name could trigger an unnecessary
read. The word check covers the tested forms only. This experiment
does not change model weights or establish a permanent knowledge edit.

## Reproduce

Run `uv run python -m scripts.knowledge.copy_read` on Metal with the
[pinned checkpoint](premise.py). The [script](copy_read.py) writes
the wording cross and six panels. In each group of eight predictions
the first two entries are the country and capital. Compare those
entries in `rows` (field `top`), `second` and `final` with the matching
pair of IDs in `gold`. The other six entries are controls. The
[tests](../../tests/test_copy_read.py) check the trigger, retained wins,
protected predictions and rollback.
