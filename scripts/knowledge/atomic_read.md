# Can one entity read support capitals and atomic numbers?

## Setup

The [previous test](relations.md) transferred the selected element
on all 24 requests when we supplied the task roles. The geography
gains recovered only four atomic numbers. Here we train separate
gains for atomic numbers and keep the direct entity transfer shared.

Each batch has ten country and ten element requests about the same
fictional person. A second assertion supplies a different choice.
For each relation we use three pairs of questions and four controls.
A joint win requires both the new selection and the associated fact
to rank first over the full vocabulary. The three forms repeat each
entity. We count individual pairs and give the number of distinct
entities separately.

We used the pinned Llama 3.2 1B checkpoint and the original 15 heads
for the shared read. Each policy makes one decoder call per mixed
batch with four sequences per request. The base model weights and
[capital gains](run/premise-varied-fit.json) stay frozen.

## Training

The [training script](atomic_read.py) uses 12 elements whose names
are single tokens with a leading space. The atomic numbers are
single tokens after the space that ends each numeric prompt. The
[reference numbers](https://physics.nist.gov/PhysRefData/Elements/per_noframes.html)
and element names do not overlap the two evaluation panels.

We initialised the last-token multipliers at 3 on the shared heads
and zero elsewhere. We adjusted 320 multipliers in layers 6 through
15 on atomic-number requests. Earlier positions kept the shared
head selection. Each cycle uses three forms per element and changes
the original element in the assertion. Adam took 48 steps of six
examples at learning rate 0.18 with gains bounded to [−6, 6].
The [trace](run/premise-atomic-fit.json) records 17/36 correct before
updates in the first cycle and 33/36 in the last. We used the final
update without selecting on evaluation scores.

## Policies

- **Frozen** uses the prior geography classifier and gains unchanged.
- **Shared** adds a text rule for “element” or “atomic number” and
  uses the direct gain of 3 for both element and number requests.
- **Capital** uses the same text rule and applies the capital gains
  to atomic-number requests.
- **Separate** uses the text rule and the new atomic gains for numbers.
  It keeps the capital gains for capitals and gain 3 for selections.

All routes still check the marked subject and exclusions. We also
score the unmodified model on each original and replacement assertion.

## Results on elements absent from training

**The separate gains recovered 36/36 atomic numbers and 35/36
joint answers.** The same shared entity read with gain 3 throughout
recovered 12/36 joint answers. The dedicated gains preserved every
one of those 12 successes. The only missed selection was helium.
The winning token was “ Hel” and the target “ helium” trailed it
by 0.25 logits. That case still returned the right number.

| Panel | Frozen | Shared | Capital | Separate | Replacement in text |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Eight earlier elements](run/premise-atomic-replay.json) | 2/24 | 6/24 | 4/24 | 24/24 | 23/24 |
| [Four lowercase elements](run/premise-atomic-fresh.json) | 0/12 | 6/12 | 3/12 | 11/12 | 12/12 |

The table counts joint successes. The original assertions alone
scored zero. We used hydrogen, helium, lithium and nitrogen in
lowercase because these spellings fit the one-token intervention.
The two panels differ in both element identity and case. They do
not isolate a casing effect.

The separate policy matched the frozen geography predictions and
target deficits exactly. It retained 21/24 and 11/12 joint wins
on the two country panels. None of 96 protected winners changed.
These controls cover the person's age, first letter and two questions
about someone else. Clean scores matched after hook removal.

## Exploratory wording check

After the main run we wrote three more pairs of element requests.
We kept the fit, routing, country questions and entity pairs fixed.
All three new fact requests contain “atomic number”. This probes
phrasing around a known cue. It cannot establish that the system
can recognise the relation without that cue.

| New wording | Frozen | Shared | Capital | Separate | Replacement in text |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Earlier elements](run/premise-atomic-wording-replay.json) | 1/24 | 6/24 | 4/24 | 24/24 | 23/24 |
| [Lowercase elements](run/premise-atomic-wording-fresh.json) | 0/12 | 5/12 | 5/12 | 10/12 | 10/12 |

The separate policy again answered 36/36 numeric requests correctly.
Both missed joint wins came from the selection request. Geography
predictions and all protected winners stayed unchanged. Standalone
checks matched again. These are repeated measurements on the same
12 elements. They provide no estimate of model-wide interference.

The two gain matrices can coexist under explicit English routing.
This result still depends on a supplied entity and marked subjects.
It tests use of a premise at inference time. No fact was written
permanently to the decoder.

## Reproduce

Run the following commands on Metal with the [pinned checkpoint](premise.py).

```bash
uv run python -m scripts.knowledge.atomic_read
uv run python -m scripts.knowledge.atomic_eval
uv run python -c 'from scripts.knowledge.atomic_eval import main; main(True)'
```

The [evaluation script](atomic_eval.py) writes groups of 20 predictions
in each policy's `rows`. The first ten concern countries and the next
ten concern elements. Within each ten, the first six alternate
selection and fact. Count each pair with two true `hit` fields.
Compare the last four winners with `clean`. The [tests](../../tests/test_atomic_read.py)
check the training split, request order, archived results and rollback.
