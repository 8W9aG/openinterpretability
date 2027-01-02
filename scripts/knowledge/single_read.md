# Can attention alone replace a second capital query?

One decoder call recovered **57/64** joint country and capital answers
on the four replay forms. The second query method scored **58/64**.
The single pass retained 55 of those 58 wins. It fell short of the
preservation goal, and its accuracy depended on the wording.

## One decoder call

The [previous intervention](copy_read.md) sometimes answered a capital
request with the supplied country. It then queried the same model with
a new prompt that named the country. Here the original question stays
unchanged. The decoder never sees a separate capital query.

The [inference code](single_eval.py) runs the existing four sequences
together. The first two carry the original and replacement assertions.
The other two share a query and differ in the key and value at the
country position. At each attention head we combine the original
output and a multiple of the difference between the two outputs.
Before the final token we retain the original 15 switches. At the
final token a country request uses gain 3 on those heads. Requests
containing the separate word “capital” use learned gains instead.

The unchanged first sequence also supplies the request classifier
with its layer 11 state. After the pass we select the edited output
only when the original subject and request checks agree. All other
requests return the first sequence's prediction. The classifier uses
a reference bank built once on development examples.

A [test](../../tests/test_single_read.py) counts one decoder call per
prediction batch and compares the embedded classifier with the
standalone one. Four sequences per input still cost computation.
We did not measure a speedup. Separate calls to check rollback
do not contribute to the predictions.

## Training

We kept the Llama 3.2 1B weights fixed and adjusted 32 gains per
layer in layers 6 through 15. We initialised the final gains at 3
on the original heads and zero elsewhere. Each of 24 development
cities appeared with six capital requests, including the original
failure wording. We used next-token cross-entropy and Adam with
learning rate 0.18, batches of eight and gains bounded to [−6, 6].
The [training code](single_read.py) uses the last of 54 updates.
The [trace](run/premise-single-fit.json) records 119, 139 and 139
correct predictions in successive cycles of 144 training examples.
Each batch was scored before its update.

## Evaluation

We reused the [16 replacement countries](transfer_read.py) absent
from training. A joint success requires the supplied country and
its capital to win separate unrestricted next-token predictions.
The first four phrasings replay the previous comparison. Two further
requests use new wording on the same city and country pairs.

| Capital request | Previous two-pass | Single | Varied |
| --- | ---: | ---: | ---: |
| Capital of its country: | 14 | [13](run/premise-single-0.json) | [13](run/premise-varied-0.json) |
| Capital city of the nation containing this city: | 15 | [14](run/premise-single-1.json) | [14](run/premise-varied-1.json) |
| Which city is the capital of its country? | 15 | [15](run/premise-single-2.json) | [15](run/premise-varied-2.json) |
| What is the seat of government and national capital of that nation? | 14 | [15](run/premise-single-3.json) | [15](run/premise-varied-3.json) |
| **Replay / 64** | **58** | **57** | **57** |
| Name the capital city of its nation: | — | [3](run/premise-single-4.json) | [4](run/premise-varied-4.json) |
| Which city serves as the capital of the country this city belongs to? | — | [15](run/premise-single-5.json) | [15](run/premise-varied-5.json) |

Each row has 16 cases. Questions end in `? Answer:`. Dashes indicate
that we did not run the earlier method on the fresh requests.

Both fits lost the Taiwan and Jamaica cases on the first form and
Switzerland on the second. They gained Syria on the first and
Switzerland on the fourth. Only one replay capital prediction copied
the country, Jamaica. Both fits answered 15 of 16 country requests
correctly in each panel, missing Lebanon.

After inspecting the first results we repeated training with the
replacement list rotated by eight more rows each cycle. The
[varied fit](run/premise-varied-fit.json) scored 119, 140 and 143
during training. It repeated the same replay successes. Its result on
the two additional forms is exploratory because we had seen their
first scores. We did not train on their wording or replacement tokens.

On “Name the capital city of its nation” the classifier opened for
only eight of 16 capital requests. Even among the eight open requests
the first fit recovered only three capitals. Both the classifier
and the attention read limit transfer here.

## Interference and rollback

All 96 protected winners per panel matched the standalone clean
predictions for both fits. They cover spelling, population, founding
year and two requests about a different city. The controls recur
across panels. They do not measure general model retention.

The clean sequence in the four-way batch matched every standalone
winner. Half-precision logit differences between the replacement and
original tokens differed by up to 0.0234375 across batch shapes.
In the varied run the standalone checks before and after each panel
matched exactly. They also matched the corresponding standalone
checks after the first fit.

## Reproduce

Use the pinned Metal setup from [the previous study](copy_read.md).
Run the two fits and evaluations in order.

```bash
uv run python -m scripts.knowledge.single_read
uv run python -m scripts.knowledge.single_eval
uv run python -c 'from scripts.knowledge.single_read import main; main(True)'
uv run python -c 'from scripts.knowledge.single_eval import main; main(True)'
```

Read `single` in groups of eight. Joint wins require `new` on both
first entries. Compare with `final` against `gold` in the corresponding
previous records numbered 2 through 5. The other six winners should
match `rollback`. All experiments require a supplied country, marked
subjects and single-token answers.
