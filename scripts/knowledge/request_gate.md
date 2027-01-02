# Can the edit leave other facts about the same city alone?

Yes on the six [subject-gate prompts](subject.md). Asking for a first
letter no longer activates the country edit. Both request gates prevented
all five losses among 96 previously correct first-letter answers and
retained all 11 joint transfers. On new cities, the gate still opened
for the intended questions, but the edit often failed to change both
answers. This is a reversible intervention on Llama 3.2 1B (#16409).

## What changed

The [15 heads](heads.md), weights, donor assertions and case-insensitive
subject comparison are unchanged. The old switch applied to all questions
about a matching city. We now switch each question separately before
computing its answer. Two alternative rules follow the subject check.

- **Text** matches a short grammar against the entire request following
  the marked city. It recognises country and national capital requests.
  A word like “capital” alone inside a longer spelling question cannot
  trigger the edit.
- **State** reads the last prompt token from a clean forward pass.
  At each depth we compare its cosine similarity to the nearest allowed
  example and the nearest protected example. The score is the former
  minus the latter. No answer or task index enters the decision.

The reference bank uses the first 12 development cities, six requests
per class per city. The other 12 cities provide three new positive
and five new negative templates each for calibration. We maximise
accepted positives with zero false openings, then prefer the widest
gap. The cutoff is the midpoint between the largest negative score
and the smallest accepted positive score. The [calibration run](run/premise-relation-dev.json)
chose block 12 (one-based) and a cutoff of −0.02098.
It accepted 36 of 36 positives and rejected 60 of 60 negatives.
The requests share templates across cities. The counts are descriptive.

## Replay

The clean and subject-only controls exactly reproduced the earlier
winners, flags and logit contrasts. Both gates enabled all 288 target
requests and blocked all 144 spelling requests. They also stayed closed
on all 1,296 prompts about other cities, including distractors that
named the edited city. That last protection comes from subject matching.

| Prior form | Both answers transferred / 24 | First-letter losses with subject only | With either request gate |
| --- | ---: | ---: | ---: |
| 0. Label | 1 | 0/19 | 0/19 |
| 1. Sentence | 3 | 0/15 | 0/15 |
| 2. Municipality | 3 | 1/13 | 0/13 |
| 3. Place, uppercase | 0 | 2/14 | 0/14 |
| 4. Municipality, uppercase | 0 | 0/20 | 0/20 |
| 5. Place | 4 | 2/15 | 0/15 |

Joint transfer requires the new country and its capital to win two
separate next-token predictions over the full vocabulary. Count a loss
only when a previously correct answer becomes wrong. Blocking the edit
also removed the four incidental spelling gains. All 11 spelling winner
changes disappeared. The 11 joint transfers count city and wording
pairs, so a single city can contribute more than once.

## New cities and relationships

We changed all 24 cities and paired countries in reverse panel order.
The country and capital vocabulary is familiar. For each wording we
also asked about the first and last letters, population and founding
year. Letter prompts contain distracting words such as “country” or
“capital”. Population and year have no reference labels here. We check
whether their top token changes and make no accuracy claim about them.

| Wording | New country / 24 | New capital / 24 | Both / 24 | Protected winner changes, subject only | With either gate |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sentence | 8 | 17 | 7 | 3/96 | 0/96 |
| Label | 8 | 1 | 0 | 1/96 | 0/96 |

Both gates accepted all 96 target requests and rejected all 192
protected requests. All four changes under subject-only switching
affected spelling. None of the 29 correct letter answers was lost even
without the new gate, so this panel demonstrates reduced drift.
The subject-only intervention also scored zero joint wins under the
label wording. Opening the gate more often cannot fix that failure.

## Full questions outside the text grammar

We added an exploratory stress test with the same 24 cities and a
common “Answer:” suffix after every question. The model, thresholds,
heads and text rule stayed fixed. The rule rejected all 144 prompts.
The state gate opened for all 48 country and capital questions and
none of the 96 controls. Its results matched subject-only switching
on targets, with 19 country wins, 18 capital wins and **16 joint wins**.
It prevented five protected winner changes, four spelling predictions
and one population prediction. No clean prompt pair in any panel
already gave both replacement answers.

All seven sentence successes also succeeded on full questions.
No city succeeded across all three wordings. The state gate separated
these requests, but the 15 heads still depend on how the question is
asked. Keep weight edits disabled. The next test should hold the
subject and state gates fixed and compare the label and full-question
country reads on a fresh panel.

The single model, known subject spans, donor assertions, limited
templates and one-token answers constrain the result. The same prompt
format recurs across cities. These counts do not establish general
relation understanding, lasting knowledge changes or a benchmark gain.

## Reproduction

Run `uv run python -m scripts.knowledge.request_gate` on Metal with the
[pinned model](premise.py) and the [frozen head list](run/premise-heads-search.json).
[Code](request_gate.py) gives the templates, order and calibration.
The [subject study](subject.md) specifies the four replay arms.
Files `run/premise-relation-replay-0.json` through `-5.json` contain those
arms in table order. The new panels use [sentences](run/premise-relation-new-0.json),
[labels](run/premise-relation-new-1.json) and [questions](run/premise-relation-new-2.json).

Use each entry in `methods` as a key into `runs`. Each bit switches one
question inside attention. We share runs for identical masks.
The method `neural` is the state gate. Read consecutive groups of
three or six in city order, starting with country, capital and first
letter. The fresh groups continue with last letter, population and
year. The score is the signed cosine margin. The gap is the replacement
logit minus the original one.
