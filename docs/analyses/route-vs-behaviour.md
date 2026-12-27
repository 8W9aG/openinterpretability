# Does explaining every prompt pay off?

Run on 2026-12-23 for experiment 11 of issue #5240 (#5220 §9.6), with `scripts/route_vs_behaviour.py`. The rows are in `route-vs-behaviour.jsonl`, and the first row is the metadata. The paper `papers/explanation-guided-fixes/` reports the result.

**Answer.** Not as an interference check, for this fix. The route level and a behaviour check see different things. The route level sees no harm that the behaviour check misses. On the wrong copies, the route level agrees with the change of answer on 173 of 206 prompts and misses 33. On the right copies, it counts 41 of 97 routes as broken. On all 41 the fix keeps the answer and makes it more likely. Outside the family the fix changes one answer, on the Eiffel Tower prompt. The report keeps that prompt's route. The KL at the answer position ranks the broken routes of the right copies with an AUC of 0.73. Across the arms, a rule that picks the fewest broken routes of right copies picks the fix at every MLP. Least token KL picks the chosen stack. On 13 routes, the two counts are within each other's intervals.

## Method

- **Model and fix.** Pythia-70m in float32, on CPU. The fix is the chosen fix of #5220, hooked in. It is the stored patch `2b3d2b4ce124`: MEMIT, then rank 1 at random early heads.
- **Prompts.** The latest record of each of the 306 explanations of Pythia-70m in `wiki/explanations/`. They are 155 train and 51 held-out wrong copies, 97 right copies of the retain split, and 3 other prompts. Each explanation's answer is the base model's top token on its prompt, on all 306.
- **Route level.** Broken or kept, from the full interference report in the fixed record `wiki/fixes/EleutherAI--pythia-70m/1ca26bf312ef/20261219T050717Z.json`. A route breaks when its explanation's causal coverage drops by more than the drops of both noise floors (#5230). The report names 215 of 308 routes as broken. One of them is an answer route, not an explanation, so it is not in this study.
- **Behaviour level.** We read the answer position on the base and the fixed model. The readings are the top token, the base answer's probability and its margin. The margin is its logit minus the highest other logit. The last reading is the KL divergence from the base to the fixed distribution.
- **Statistics.** Differences of means between broken and kept routes have a 95% interval from 2,000 bootstrap resamples, each group resampled on its own. The AUC gives the chance that a broken route's reading is above a kept route's.
- **Arms.** The 15 arms of `papers/explanation-guided-fixes/results-arms.jsonl` that have a report. Each report reads the same 50 sampled routes, 13 of them on right copies.

## Results

**Table 1.** The route level against the answer, for each split of the 306 explained prompts.

| Split | Prompts | Route broken, answer changed | Route broken, answer kept | Route kept, answer changed | Route kept, answer kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train wrong copies | 155 | 139 | 0 | 16 | 0 |
| Held-out wrong copies | 51 | 34 | 0 | 17 | 0 |
| Right copies (retain) | 97 | 0 | 41 | 0 | 56 |
| Outside the family | 3 | 0 | 0 | 1 | 2 |
| All | 306 | 173 | 41 | 34 | 58 |

**On the wrong copies, the route level repeats the behaviour check.** The fix changes all 206 answers away from the copied unit. The report counts 173 of these routes as broken (0.84, 95% Wilson interval 0.78 to 0.88), so it misses 33 changed answers. On a missed prompt the KL at the answer is lower. Its median is 7.5 nats (train) and 6.5 nats (held out), against 11.4 and 10.5 for broken routes. It is still far above the KL of any right copy.

**On the right copies, a broken route marks a stronger answer, not a weaker one.** No right copy changes its answer. The report counts 41 of 97 routes as broken (0.42, 0.33 to 0.52). On those 41, the answer's probability rises from 0.43 to 0.97 on average. On the 56 kept routes it rises from 0.58 to 0.97. So the drop in probability is 0.148 lower on a broken route (95% interval −0.200 to −0.097). The drop in margin does not differ (−0.11, −0.77 to 0.60). A broken route here means that the fix changed how the model makes a right answer, and made it more sure. The KL at the answer ranks the broken routes above the kept ones with an AUC of 0.73. A prompt that moves more is more likely to have a broken route.

**Outside the family, the one changed answer is on a kept route.** The fix changes the answer to "The Eiffel Tower is in the city of" from " the" to " New", with a KL of 0.024. The route of that prompt's explanation keeps its coverage. A top-token check finds this change, and the route level does not. The other two prompts keep their answers and their routes.

**Across the arms, broken routes of right copies follow token KL.** Over the 15 arms, take the share of broken routes on the 13 sampled right copies. Its Spearman correlation is 0.62 with token KL on corpus text, and 0.21 with counted pole flips. Among the arms at generality 0.8 or more, least token KL picks the chosen stack (6 of 13 broken, KL 0.0094). Fewest broken routes picks the fix at every MLP (3 of 13, KL 0.0245). The Wilson intervals of 3 of 13 (0.08 to 0.50) and 6 of 13 (0.23 to 0.71) overlap. So 13 routes cannot tell the two arms apart.

## Limits

- **One fix at prompt level.** Only the chosen fix has a full report that names each broken route. The other arms have counts on 50 sampled routes.
- **Behaviour at the answer only.** The behaviour level reads the answer position of each explained prompt, not free-decoded text. The corpus token KL of the reports is the behaviour check on ordinary text.
- **No proxies.** #5220 §9.6 also asks for explained proxies, which let a fix use a proxy only when its route matches. No study explained proxies. The ARC-Easy study of #5238 used attribution routes. That half of the question stays with experiment 3.
- **What a broken route predicts later is not tested.** A broken route on a right copy could make the answer fail under another attack or wording. This study does not test that.
