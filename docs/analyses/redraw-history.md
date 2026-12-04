# What the repeat check and the exhaustion rule would have done on N594

Run on 2026-12-04 for issue #8912, with `scripts/redraw_history.py`. On 2026-12-03, `EleutherAI--pythia-70m/L3/N594-positive` got 23 experiments between 12:44 and 00:00 UTC. No review gave VERIFIED. The hypotheses went round two ideas. Idea A: the modal or evaluative stance word of an impersonal clause. Idea B: a broad "default-on" dial on fluent text. This page replays the 23 records through the two checks that #8912 and #8947 added since:

- **The repeat check** (`openinterpretability/repeat_check.py`, #8981). `open-interpretability audit` refuses a hypothesis whose explanation has a cosine of `REPEAT_THRESHOLD` (0.90) or more to a REJECTED explanation on the same unit.
- **The exhaustion rule** (`planner_states.EXHAUST_AFTER`, #8959). When the last 3 counted experiments on a unit are all not VERIFIED, the planner offers no `revise` and no `new_hypothesis` on it.

**Answer.** The repeat check would have refused none of the 23 attempts. The exhaustion rule would have stopped the cycle after attempt 3, at 13:26. From then on, the planner offered only the unstudied negative pole and, twice, an independent review. So the 20 attempts from 14:02 on would not have been drawn. The issue first proposed K = 5. With that value, the rule stops the cycle after attempt 5, at 15:03. Then the 18 attempts from 15:18 on would not have been drawn.

## Method

`scripts/redraw_history.py --wiki-dir wiki` reads the unit's reviewed records, oldest first. For each attempt it gives:

- **The repeat check's result.** It applies the rule of `find_repeat`:
  - `review`: the explanation is word for word an earlier one. That is a second review of one submission (`open-interpretability review`), which the check never sees.
  - `exempt`: the attempt revises a NEEDS_REVISION record, or it is a sister study.
  - `-`: no review REJECTED an earlier attempt.
  - Otherwise, the highest cosine to an earlier REJECTED explanation, with all-MiniLM-L6-v2, the encoder of the check. At 0.90 or more, the attempt is `REFUSED`.
- **What the planner offers after the attempt.** It builds the unit's state from the records up to that attempt (`planner_states.states_of`), and lists the kinds that `planner.candidates_for` gives, with the exhaustion reason.

The replay is a counterfactual on the planner only. It does not say which unit the draw would have chosen in place of N594.

## Results

**Table 1.** The 23 attempts. "Repeat check" is the result above. "Offers after" is what the planner offers on the unit after the attempt. From attempt 3 on, the unit is in the exhausted state.

| # | Experiment | Verdict | Repeat check | Offers after |
| --- | --- | --- | --- | --- |
| 1 | 20261203T124445Z | REJECTED | - | new_hypothesis, opposite_pole |
| 2 | 20261203T125912Z | REJECTED | 0.669 | independent_review, new_hypothesis, opposite_pole |
| 3 | 20261203T132622Z | REJECTED | review | opposite_pole |
| 4 | 20261203T140203Z | NEEDS_REVISION | 0.520 | independent_review, opposite_pole |
| 5 | 20261203T150322Z | NEEDS_REVISION | review | opposite_pole |
| 6 | 20261203T151854Z | REJECTED | exempt | opposite_pole |
| 7 | 20261203T153744Z | NEEDS_REVISION | 0.727 | opposite_pole |
| 8 | 20261203T155105Z | NEEDS_REVISION | exempt | opposite_pole |
| 9 | 20261203T160750Z | NEEDS_REVISION | exempt | opposite_pole |
| 10 | 20261203T163636Z | REJECTED | exempt | opposite_pole |
| 11 | 20261203T171358Z | REJECTED | 0.651 | opposite_pole |
| 12 | 20261203T175510Z | NEEDS_REVISION | 0.503 | opposite_pole |
| 13 | 20261203T180434Z | REJECTED | exempt | independent_review, opposite_pole |
| 14 | 20261203T183440Z | REJECTED | review | opposite_pole |
| 15 | 20261203T210939Z | REJECTED | 0.708 | opposite_pole |
| 16 | 20261203T213035Z | NEEDS_REVISION | 0.843 | opposite_pole |
| 17 | 20261203T214227Z | NEEDS_REVISION | exempt | opposite_pole |
| 18 | 20261203T215314Z | NEEDS_REVISION | exempt | opposite_pole |
| 19 | 20261203T222619Z | REJECTED | exempt | opposite_pole |
| 20 | 20261203T225011Z | REJECTED | 0.722 | opposite_pole |
| 21 | 20261203T233813Z | NEEDS_REVISION | 0.767 | opposite_pole |
| 22 | 20261203T235303Z | REJECTED | exempt | opposite_pole |
| 23 | 20261204T000027Z | NEEDS_REVISION | 0.768 | opposite_pole |

- **The repeat check refuses nothing here.** 3 attempts are second reviews, 9 revise a NEEDS_REVISION record, and the first has no REJECTED attempt before it. The other 10 have a highest cosine between 0.503 and 0.843, all below 0.90. The highest, 0.843, is attempt 16: idea A came back at 21:30, and it got NEEDS_REVISION, better than its REJECTED ancestors. The near-copies that the issue names, 12:59/13:26 and 18:04/18:34, are second reviews (rows 2–3 and 13–14), not new hypotheses. The calibration found the same for the whole registry (issue #8912, the deviation of PR 2). There, no new hypothesis came within 0.90 of a rejected one.
- **The exhaustion rule stops the cycle early.** After attempt 3, the unit is in the exhausted state, and no row after it offers `revise` or `new_hypothesis`. Attempt 3 is a second review, and it counts as an experiment. So the rule stopped the unit after two hypotheses and one more review of the second.
- **What the planner offers in place of a hypothesis.** `opposite_pole` is a new audit of N594's negative pole, which no experiment studied. `independent_review` follows attempts 4 and 13 because their proposer also reviewed them.

## What this means for #8912

The three changes of #8912 act at different points. The history in the prompt (#8966) shows the proposer the failed ideas. The repeat check (#8981) catches a copy of a rejected explanation. But on N594 no attempt was a copy: the ideas came back in new words. The exhaustion rule (#8959) is the change that ends a cycle such as N594's, and it would have ended this one after attempt 3.

Reproduce:

```bash
uv run python scripts/redraw_history.py --wiki-dir wiki
```
