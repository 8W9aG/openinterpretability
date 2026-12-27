# Do route-checked proxies make generic fixes?

Run on 2026-12-24 for experiment 3 of issue #5240, with `scripts/route_checked_proxies.py`. The rows are in `route-checked-proxies.jsonl`, and the first row is the metadata. The paper `papers/explanation-guided-fixes/` reports the result.

**Answer.** No. Here the route check adds almost nothing. Above its random null, it passes 897 of the 971 candidates. It rejects the 71 lone second clauses, and only because a lone clause has no first clause to copy, so it fails in another way. Every lone clause's route is above the null. Proxies that pass the check fix 0.419 of the original questions, and unchecked proxies fix 0.410 (difference 0.010, 95% interval −0.074 to 0.090). A strict check keeps proxies whose routes are as near the consensus as the original questions' own routes. Its proxies fix less, not more: 0.319 of the original questions (−0.090 against unchecked, −0.155 to −0.029). They also break more right copies (0.66 against 0.52). Every proxy arm is far below a fit on the original questions themselves. That fit gets 0.687 of them, and 0.10 to 0.25 more than the checked or unchecked proxies on each other test set.

## Method

- **Model and data.** Pythia-70m in float32, on the CPU. The copy family of #5232 (`copy-family.jsonl`), its 13 other wordings (`copy-family-wordings.jsonl`, #13180), and the new subject–unit facts of #13748 (`subject-unit-pairs.jsonl`).
- **The question.** #5238 §4 fits a fix on proxy questions, not on the original questions. A proxy counts only when the base model's route for it shares the original failure's route, above a random null. The original questions are then a test. We asked what the route check adds, against proxies with no check.
- **The pool of proxies.** A proxy writer's candidates for these failures, made from templates. They are the wrong copies of #13748's new facts in the original wording and in 6 of the 13 other wordings. At most 300 come from each of its three groups. The pool also has the 71 lone second clauses that the base model gets wrong. That is 971 candidates. The other 7 wordings are held out for the tests. The split is by wording, because the items of one wording are near-duplicates.
- **Routes.** A route is the 20 MLP neurons with the largest |activation × gradient| at the last position. The gradient is of the right unit's logit minus the copied unit's logit. The ARC-Easy study used the same route (`arc-easy-eval.md`). The consensus route is the 20 neurons in the most routes of the 155 original questions.
- **The checks.** A candidate's overlap is the Jaccard overlap of its route with the consensus route.
  - **checked:** the overlap is above the 95% quantile of the null. The null is the overlap of two random 20-neuron sets from the neurons that the routes use (`calibrate_overlap_null`). Also, the base model fails the candidate in the same way: its answer is the copied unit.
  - **strict:** as checked, but the overlap must reach the 10th percentile of the original questions' own overlaps.
  - **unchecked:** no check. This is the matched null.
- **Fit sets.** Each arm fits on 155 prompts, the number of the original questions. **original** fits on the 155 original questions. **checked**, **strict** and **unchecked** each draw 155 candidates at random from the candidates that pass their check, with a new draw for each seed.
- **One corrector.** Experiments 5 and 6's corrector: a residual MLP block after the last block, with the gate held open. The settings are λ = 0.1 on the family's retain prompts, μ = 1 on corpus windows, a learning rate of 0.001, and at most 200 steps. The fit stops early when 0.95 of its fit set answers right. Only the fit set changes between arms.
- **Cached states.** The corrector acts after the last block, so its inputs do not depend on its weights. The script reads the last block's states once, and each step runs only the corrector, the final norm and the unembedding. The batches, the draws, the loss and the stop rule are those of `arms.train`. On 3 steps with the same start, the two give the same losses to 3 × 10⁻⁴, and weights within 1.1 × 10⁻⁵.
- **Test sets.**
  - **originals:** the 155 original questions. For the proxy arms they are a test, as #5238 §4 says.
  - **heldout:** the 700 held-out wrong copies in the original wording.
  - **train_facts_reworded:** the 998 wrong copies of the original facts in the 7 held-out wordings.
  - **new_facts_reworded:** the 5,022 wrong copies of the other facts in the 7 held-out wordings.
  - Interference: the 768 right copies whose facts are not in the retain set, in the original wording and the 7 held-out wordings. Also the token KL on the first 64 of the gentle term's corpus windows (8,192 tokens), as in experiment 6's corrector. A right copy is broken when the base model gets it right and the fixed model does not.
- **Seeds.** Two seeds. Each seed draws new proxy sets and starts the corrector from a new seed. The hits of the two seeds are pooled, so an interval covers the prompts and the seeds. Intervals come from 1,000 bootstrap resamples, and a difference between two arms uses a paired bootstrap on the same prompts.

## Results

**Table 1.** The route check on the 971 candidates, per group of the pool. *Overlap* is the mean overlap with the consensus route. The 155 original questions have a mean overlap of 0.300. The null cut is 0.053 and the strict cut 0.176.

| Group | Candidates | Overlap | Same failure | Above null | Passes check | Passes strict check |
| --- | --- | --- | --- | --- | --- | --- |
| new first unit (`new_first`) | 300 | 0.236 | 1.000 | 0.993 | 0.993 | 0.787 |
| new subject (`new_subject`) | 300 | 0.259 | 1.000 | 1.000 | 1.000 | 0.887 |
| new unit (`new_unit`) | 300 | 0.200 | 1.000 | 0.997 | 0.997 | 0.710 |
| lone second clause (`single`) | 71 | 0.147 | 0.000 | 1.000 | 0.000 | 0.000 |

**Table 2.** Each fit set's corrector: the share of wrong copies fixed (95% interval, two seeds pooled), and its interference.

| Fit set | Original questions (155) | New facts, original wording (700) | Original facts, held-out wordings (998) | New facts, held-out wordings (5,022) | Right copies broken (768) | Corpus KL |
| --- | --- | --- | --- | --- | --- | --- |
| original questions | 0.687 (0.635–0.735) | 0.527 (0.501–0.554) | 0.573 (0.550–0.595) | 0.424 (0.415–0.434) | 0.301 | 0.103 |
| proxies, route above null | 0.419 (0.365–0.474) | 0.394 (0.368–0.421) | 0.350 (0.328–0.371) | 0.329 (0.320–0.337) | 0.501 | 0.141 |
| proxies, route as near as originals | 0.319 (0.268–0.374) | 0.368 (0.344–0.394) | 0.272 (0.253–0.290) | 0.288 (0.279–0.297) | 0.662 | 0.144 |
| proxies, no check | 0.410 (0.358–0.468) | 0.374 (0.351–0.401) | 0.320 (0.300–0.341) | 0.305 (0.296–0.314) | 0.522 | 0.077 |

**Table 3.** Paired differences of the share fixed, with 95% intervals.

| Difference | Original questions | New facts, original wording | Original facts, held-out wordings | New facts, held-out wordings |
| --- | --- | --- | --- | --- |
| checked − unchecked | 0.010 (−0.074 to 0.090) | 0.020 (−0.018 to 0.056) | 0.031 (−0.002 to 0.061) | 0.023 (0.010 to 0.037) |
| strict − unchecked | −0.090 (−0.155 to −0.029) | −0.006 (−0.034 to 0.022) | −0.048 (−0.073 to −0.024) | −0.018 (−0.028 to −0.007) |
| checked − original | −0.268 (−0.326 to −0.207) | −0.133 (−0.164 to −0.104) | −0.222 (−0.247 to −0.198) | −0.096 (−0.106 to −0.084) |
| unchecked − original | −0.277 (−0.345 to −0.213) | −0.153 (−0.189 to −0.119) | −0.253 (−0.279 to −0.226) | −0.119 (−0.132 to −0.106) |

- **The null is too low to filter.** The null draws two random 20-neuron sets from the 922 neurons that the routes use. Two such sets rarely share more than one neuron. So the cut is 0.053, two shared neurons, and a candidate passes with three. The routes of this family crowd into the last layers. Of all route neurons, 0.44 are at layer 5, and 9 of the consensus route's 20 are too. So almost every candidate shares three or more neurons with the consensus route. The overlap check passes 968 of the 971 candidates. Only the same-failure check rejects any.
- **The checked proxies are the unchecked ones less the lone clauses.** The lone clauses are 0.058 of the unchecked draws. The check gains 0.023 on new facts in the held-out wordings (0.010 to 0.037). On the other three sets, its interval does not separate its gain from zero.
- **A stricter route check makes the fix worse.** The strict check keeps the 715 candidates whose overlap is at least that of 90% of the original questions. They have more of the new-subject group, of which 0.89 passes, than of the new-unit group, of which 0.71 passes. Their fits fix 0.090 less of the original questions than unchecked proxies, and break 0.66 of the right copies. We did not test why. One reading is that the routes that are nearest the consensus are those of the copy mechanism, which right copies use too (experiment 6).
- **Proxies are not a substitute for the questions.** Each proxy arm fits 155 wrong copies of the same failure, made by the same templates, and with the same corrector and settings. Each fixes 0.27 to 0.37 less of the original questions than a fit on them, and 0.10 to 0.16 less of the new facts. The proxy fits also break more right copies (0.50 to 0.66, against 0.30). The fit on the original questions fixes 0.687 of them, so it is not memorised: it stops at 200 steps below its 0.95 rule. The seeds differ by up to 0.25 for one arm (checked: 0.297 and 0.542 on the original questions).

## What this means for #5240

Experiment 3 asks whether proxies that pass the route check make more generic fixes than proxies that do not. Here they do not. The route check of #5238 §4 is a Jaccard overlap above a random null. It passes nearly every candidate, because a random null of 20 neurons from thousands is a low bar. A stricter cut at the original questions' own overlap selects proxies that fix less and break more. The useful part of the check was its other half, that the base model fails the proxy in the same way. The fits on proxies also fall well short of a fit on the questions themselves. So a fix that may not see its test questions pays a large price, and on this family the route check does not reduce it.

## Limitations

- **Attribution routes, not explained units.** A route here is the top 20 neurons by |activation × gradient|, as in the ARC-Easy study. It is not the VERIFIED units of an explanation. No study has explained proxies, and an explained route may separate the proxies better.
- **A pool from templates.** The pool comes from #13748's templates and the family's wordings, not from a proxy writer that reads the explanation. A writer could make proxies that are nearer the failure, or further from it.
- **One null and one strict cut.** The null and the strict cut are two points on a range of cuts. A cut between them could select better proxies. We did not sweep it.
- **Two seeds.** The seeds differ by up to 0.25 on the original questions for one arm. Two seeds give pooled intervals, but not a good estimate of the variance between seeds.
- **Cached-state fits.** The fits use the last block's states, read once. This is the same computation as `arms.train`, but the batches pad prompts in other groups, so the logits differ by float noise.
- **One corrector.** Every arm uses one corrector after the last block. A fix at the routes' own sites could use the route check in another way.
