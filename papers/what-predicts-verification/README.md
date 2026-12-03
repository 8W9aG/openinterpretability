# Can cheap statistics tell which neuron explanations will pass?

Testing a neuron explanation costs a corpus scan and two language-model agents, one that writes the explanation and one that writes test prompts to break it. In our set of tested explanations, about 72% of attempts on neuron poles fail that adversarial review. This paper asks whether values known before the review can tell which attempts will pass. We built one row for each of 4,498 attempts on 3,079 neuron poles of four language models, from the scan's evidence, a lookahead measure taken before the review, the neuron's weights and the pole's earlier attempts. A random forest predicts a pass with an AUC of 0.742 on units it never trained on, against 0.654 for the layer and the activation scale alone, a lead of 0.088 with a 95% interval of 0.071 to 0.106. With one model held out, the forest keeps an AUC of 0.700 against 0.589. Its lead passes the criterion that we fixed before the run, and it survives without the lookahead measure or the pole's history. A threshold that keeps 90% of the passing attempts would skip 26% of attempts before any agent runs. A second test finds a held-out pole's explanation category from its five nearest poles by a forest's distance 36.5% of the time, against 27.9% for its layer's majority.

**Status:** Published 2026-12-02. Changes since are in the addenda at the end.

## Introduction

An explanation of a neuron is cheap to state and expensive to test. In our set of tested explanations, each attempt on a neuron pole runs a scan of a corpus and two models. One writes an explanation, and the other writes test prompts meant to break it. Then a fixed rule decides whether the explanation passes. Most attempts fail: of 4,498 attempts on neuron poles, 1,252 passed. If values that exist before the agents run could tell which attempts will pass, we could spend the agents where they pay back, and the values that predict failure would say where the review or the agents are weak.

Earlier work on neuron explanations measures how good an explanation is once written. Huang et al. (2023) test GPT-4's explanations of GPT-2 XL's neurons against new text and by intervention, and find them far from faithful even for the neurons that GPT-4's own score rates highest. That is a judgement of finished explanations. It leaves open whether the outcome can be told in advance, from the unit and its scan alone.

The paper's contributions are these:

- A feature table of 4,498 attempts on neuron poles of four models, with values known before review: the unit, its earlier attempts, the scan's evidence, a lookahead measure and the neuron's weight norms.
- A pre-registered test of whether a random forest predicts a pass better than the layer and the activation scale. It passes on units that the forest never saw, and on models that it never saw.
- Ablations that show how much of the lead the lookahead measure and the pole's history carry. The scan's evidence alone keeps most of it.
- An estimate of the agent spend that the score could save, at a fixed share of the passing attempts kept.
- A pre-registered test of whether a forest's distance finds poles whose explanations share a category, against the pole's layer and chance. It passes on held-out poles and on a held-out model.

The paper bears on research question 1, *Are native MLP neurons clean?* ([research questions](../../docs/research-questions.md)). That question asks what share of poles get a passing explanation, and where. A predictor of the outcome says which of a pole's measurable properties go with a clean explanation.

## Related work

Huang et al. (2023) separate two tests of a neuron explanation: an observational one, whether the neuron is active on exactly the inputs that the explanation covers, and an interventional one, whether the neuron mediates the concept. GPT-4's explanations of GPT-2 XL's neurons reached a precision of 0.64 and a recall of 0.50, and under interventions they did no better than random neurons, except on numbers. Their result concerns explanations already written, whereas this paper predicts the outcome of a test before the explanation exists. Our review tests both of their error types, with hard negatives for specificity and prompts that the explanation predicts will fire the neuron for sensitivity. So its outcomes are the labels that a predictor of their kind of failure would need.

Our forests come from Yggdrasil Decision Forests, a library for training, serving and interpreting decision forest models, with a random forest among its learners (Guillame-Bert et al., 2023). We use its random forest with default settings. Its Python package also reports out-of-bag importances: how much the forest's AUC on the rows that each tree did not train on falls when one feature's values are shuffled.

Oikarinen et al. (2025) show that several metrics for neuron explanations fail simple sanity tests. Balanced accuracy, which our review's pass rule uses, barely falls when false positive labels are added to a rare concept. We infer that some explanations of rarely active poles may pass that rule too easily. That is a reason to read our labels as the outcome of one review, not as ground truth.

Within our own work, `docs/analyses/expected-gain-replay.md` replayed one explanation run with a simpler predictor, the smoothed rate of three strata of a pole's history (`verify_odds`). Ranking by that predictor needed more experiments than the plan's own order. That predictor uses only the pole's history. This paper adds the scan's evidence and the weights, and compares the two on the same attempts.

## Method

**Rows and labels.** Following Cammarata (2026), a *pole* is one sign of a neuron's activation, positive or negative. An attempt's explanation *passes* when it passed our adversarial review. A second model wrote test prompts meant to break it, and the pole's activations on them passed a specificity threshold of 0.80, a sensitivity threshold of 0.60 and the review's other tests. A row is one attempt on a neuron pole, not a unit. Our set of tested explanations held 4,800 experiment records on 2026-11-29, in the `wiki/experiments/` folder of the repository. We left out 212 attempts on attention heads, 60 on dictionary features and 29 on superpositions, whose evidence differs, and one record that an erratum sets aside. An erratum's edits are applied, as on the site. That leaves 4,498 attempts on 3,079 poles: 1,683 on Qwen2.5-0.5B, 1,214 on GPT-2 small, 1,137 on pythia-70m and 464 on Qwen2.5-1.5B. The label is whether the attempt passed, which 1,252 did.

**Features.** Every feature is known before the model that writes the test prompts sees the explanation. None comes from the outcome, the test prompts, the review or the explanation's text.

- *The unit:* the model, the relative depth (the layer over the deepest layer), the pole's sign and the MLP width.
- *The earlier attempts on the same pole:* the attempt's number, the best and the last earlier balanced accuracy, and whether an earlier attempt passed.
- *The scan's activations:* the share of tokens above a threshold at a quarter of the neuron's maximum activation, and the kurtosis of the activation histogram.
- *The scan's top examples:* the max activation as a rank within its model, and the share of distinct peak tokens among the top examples.
- *The scan's other evidence:* the confound fits for token and position, the frequency correlation, the number of co-activating partners and the top partner's lift, and the vocabulary lens's kurtoses, overlap and direction cosine.
- *The lookahead measure:* the KL divergence that the model that writes the explanation measures, before the review, to decide whether a pole predicts upcoming tokens, and its flag.
- *The weights:* the norm of the neuron's input weights, over every projection that writes its pre-activation, and of its output weights, from each model's checkpoint.

A feature that a record lacks is left missing, not dropped with its row.

**Models.** The forest is a YDF random forest with 300 trees, seed 0 and the library's other defaults, all fixed before the run. Three baselines take the same attempts:

- *layer:* the same forest on the model and the relative depth.
- *layer and scale:* those and the max activation's rank within its model.
- *verify_odds:* the rate of the attempt's stratum (a first attempt, a retry after a last balanced accuracy of at least 0.8, or another retry), smoothed toward the training rows' rate with a prior of weight 5, as `verify_odds` counts it. All rows are neuron poles, so that rate is the family's rate. We leave out its floor of 0.1, which only ties the lowest scores.

Every score is out of fold. The first evaluation uses five folds grouped by pole, so that a pole's attempts never cross from training to test. The second evaluation holds out one model at a time, and the model itself is then not a feature.

**Criteria.** We fixed them on the issue before the run. Analysis 1 passes if the forest's AUC exceeds the layer-and-scale baseline's by at least 0.03 in both evaluations, and if a bootstrap over poles gives the grouped lead a 95% interval above 0. The bootstrap draws 1,000 resamples of poles, with seed 0.

**Ablations.** Three more forests are reported but are not in the criteria. One drops the lookahead measure, which the review's lookahead test also reads. One drops the earlier attempts. One drops both, so it uses the scan, the unit and the weights alone.

**Spend.** For each method, a threshold on its out-of-fold score keeps 90% or 95% of the passing attempts. The share of all attempts below that threshold is the share that the score would skip before any agent runs.

**Kinds of pole.** Analysis 2 has one row per pole: the features of its latest attempt, without the earlier attempts and without the lookahead flag, which comes from the explanation's own claim. A pole's *kind* is the coarse category of its latest explanation in a frozen codebook of 14 categories, 13 of which occur here ([`docs/codebook/`](../../docs/codebook/README.md), version 0.1). The categories were made from the explanations themselves. Two language models coded a sample blind to the outcomes, and agreed at a Krippendorff's $\alpha$ of 0.838. A YDF random forest with 300 trees learns the kind on each training fold. Then a held-out pole's five nearest training poles, by the forest's distance, vote, and a tie goes to the nearer voters. The distance is about the share of trees in which two poles fall in different leaves. Two baselines were fixed before the run. One is a guess drawn from the training shares, whose expected accuracy is the sum of the squared shares. The other is the majority kind among the training poles of the same model and layer. Analysis 2 passes if the vote beats both, with each difference's 95% bootstrap interval over 2,000 resamples of poles above 0, on five folds.

No figure moves in this paper: its results are comparisons of fixed scores, with no change over time or order to show.

## Does the forest predict a pass better than layer and scale?

The forest beats every baseline in both evaluations (Figure 1). With folds grouped by pole, its AUC is 0.742, against 0.654 for the layer and scale and 0.541 for the layer alone. Its lead over the layer and scale is 0.088, with a 95% interval of 0.071 to 0.106 over resampled poles. With one model held out, the forest's AUC is 0.700, against 0.589 for the layer and scale, a lead of 0.111. Both leads exceed the pre-registered margin of 0.03, so analysis 1 passes.

![Each method's AUC in both evaluations. The forest is highest in both](media/auc.svg)

**Figure 1.** The forest predicts a pass better than layer and scale, and keeps most of its lead when one model is held out. Each dot is a method's AUC on attempts that it never trained on. The left panel groups the folds by pole, and the right panel holds out one model at a time. The blue dot is the forest, the orange dots are the forest without some of its features, and the green dots are the baselines.

The lead holds on every model taken alone (Table 1). Held out, each model's attempts are scored by a forest trained on the other three. The forest's AUC is 0.683 to 0.761, against 0.564 to 0.647 for the layer and scale. The largest gap is on Qwen2.5-0.5B, and the smallest on GPT-2 small, whose activation scale alone already separates its attempts best.

**Table 1.** Each model's AUC when the model is held out: the forest, trained on the other three models, and the layer-and-scale baseline.

| Held-out model | Attempts | Passed | Layer and scale | Forest |
| --- | --- | --- | --- | --- |
| pythia-70m | 1,137 | 287 | 0.564 | 0.686 |
| GPT-2 small | 1,214 | 272 | 0.647 | 0.698 |
| Qwen2.5-0.5B | 1,683 | 581 | 0.592 | 0.761 |
| Qwen2.5-1.5B | 464 | 112 | 0.576 | 0.683 |

The stratified rates of `verify_odds` do worst after the layer alone, with an AUC of 0.578 grouped and 0.543 held out. They see only the history of each pole, and most attempts, 3,079 of 4,498, are first attempts with no history. So `verify_odds` gives most attempts the same chance.

## How much of the lead does each part of the table carry?

The scan carries most of it (Figure 1). Without the lookahead measure the forest's grouped AUC falls from 0.742 to 0.734, and without the earlier attempts it falls to 0.708. With neither, on the scan, the unit and the weights alone, it is 0.698. That is still 0.044 above the layer and scale, so the lead does not rest on a measure that the review also reads, nor on the pole's own past. Held out by model, the same three forests reach 0.688, 0.665 and 0.672.

The forest's importances agree (Figure 2). Shuffling the lookahead KL lowers its out-of-bag AUC by 0.016, more than any other feature. Position's confound fit, the max activation's rank and the input weight norm follow, at 0.005 to 0.006.

![The forest's twelve most important features](media/importance.svg)

**Figure 2.** The lookahead measure carries the most, then the scan's evidence and the pole's scale. Each bar is the fall in the forest's out-of-bag AUC when one feature's values are shuffled, on a forest trained on every attempt.

The two strongest single features move the share that passes in the same direction (Table 2). The share rises from 13% in the lowest quartile of the lookahead KL to 42% in the highest. It rises from 13% in the lowest quartile of the max activation's rank to 38% in the highest. A pole that barely changes the next token's distribution, or that is weak for its model, rarely gets an explanation that passes. Of the 51 attempts measured as lookahead, none passed.

**Table 2.** The share that passed in each quartile of the two strongest features, over all 4,498 attempts.

| Quartile | Lookahead KL | Share passed | Max activation rank | Share passed |
| --- | --- | --- | --- | --- |
| 1 | 0.0000–0.0001 | 0.131 | 0.00–0.25 | 0.126 |
| 2 | 0.0001–0.0005 | 0.251 | 0.25–0.50 | 0.266 |
| 3 | 0.0005–0.0018 | 0.308 | 0.50–0.75 | 0.341 |
| 4 | 0.0018–3.0285 | 0.424 | 0.75–1.00 | 0.380 |

## How much agent spend could the score save?

Used as a filter after the scan and before the agents, the forest would skip more attempts than either baseline at the same share of passing attempts kept (Table 3). At 90% of the passing attempts kept, it skips 26.0% of all attempts, against 18.9% for the layer and scale and 8.2% for `verify_odds`. At 95% it skips 17.6%, 12.6% and 4.5%.

**Table 3.** The share of attempts that a threshold on each score skips, while it keeps 90% or 95% of the passing attempts. Scores are out of fold, with folds grouped by pole.

| Score | Skipped, 90% kept | Skipped, 95% kept |
| --- | --- | --- |
| Forest | 0.260 | 0.176 |
| Layer and scale | 0.189 | 0.126 |
| `verify_odds` | 0.082 | 0.045 |

The forest cannot rank units before they are scanned, because its strongest features come from the scan. A unit's scan exists only once its first experiment starts, so the forest has nothing to read for a unit that no attempt has reached. So it cannot replace the draw, and we did not score it in the replay of `docs/analyses/expected-gain-replay.md`. Its place would be between the scan and the agents.

## Do the cheap statistics find poles of the same kind?

The first analyses ask whether a pole's statistics predict a pass. Analysis 2 asks whether they predict what kind of explanation the pole gets, which would let a planner find poles like a given one before any agent reads them. The question is whether the statistics carry the kind beyond what the layer alone does, since the kinds are not spread evenly over depth.

**Table 4.** Accuracy of each method at naming a held-out pole's kind, over 3,079 poles and 13 kinds. The vote uses the five nearest training poles by the forest's distance. The differences are the vote's lead, with 95% bootstrap intervals.

| Method | Five folds by pole | One model held out |
| --- | ---: | ---: |
| Vote of the 5 nearest poles | 0.365 | 0.298 |
| Vote of the 10 nearest poles | 0.385 | 0.323 |
| Vote of the nearest pole | 0.322 | 0.238 |
| The forest's own prediction | 0.400 | 0.353 |
| Majority kind of the same model and layer | 0.279 | 0.159 |
| Majority kind overall | 0.191 | 0.159 |
| Guess at the training shares (expected) | 0.124 | 0.124 |
| Lead over the layer's majority | 0.087 (0.067 to 0.107) | 0.139 (0.119 to 0.160) |
| Lead over the guess | 0.241 (0.224 to 0.258) | 0.174 (0.158 to 0.190) |

The vote beats both baselines on both evaluations, so analysis 2 passes its criterion (Table 4). The lead over the layer is larger with a model held out, which suggests that a layer's majority kind transfers poorly between models, whereas the statistics that place a pole near others transfer better. The vote is weaker than the forest's own prediction, which uses the same trees directly. So the distance adds no information beyond the forest, but it yields neighbours that a planner can inspect.

The vote recalls some kinds far better than others. It recalls 75% of the poles whose explanation calls them non-selective, 56% of the token detectors and 50% of the chunk completions. Those kinds leave a mark in the scan's statistics, such as a broad activation share or a high token fit. It recalls 4% of the lookahead poles and none of the poles in the rare category *other*. It recalls 9% of the poles that respond to a kind of text, whose mark is in the text rather than the token. The vote therefore finds a pole's family, in the sense of the neuron-family triage, better than its topic.

## Do label-free scores find unusual poles?

Analyses 1 and 2 learn from a label, the verdict or the kind. Analysis 3 asks whether the same statistics hold structure that no label shapes: whether the poles that the statistics mark as unusual pass at a different rate, or fall in different kinds. A score with that property could flag poles worth a closer look before any agent reads them.

Two scores were computed for each of the 3,079 poles, out of fold, on the five folds of analysis 2, from the same unit features. The first is an isolation forest (Liu et al., 2008) with 300 trees, whose anomaly score is higher for a pole that few random splits are needed to isolate. The second follows Breiman's unsupervised random forest, as Shi and Horvath (2006) describe it. A forest with 300 trees learns the real poles against a synthetic copy whose columns are permuted apart. A held-out pole's outlyingness is its mean forest distance to its five nearest training poles. The criterion was posted on #3536 before the run. It has four tests at $\alpha = 0.05/4$. Each score's AUC for "the pole has an attempt that passed" passes when its 98.75% bootstrap interval excludes 0.5. Each score's top tenth against the rest, by kind, passes when Cramér's V has a permutation p below 0.0125.

**Table 5.** The two label-free scores against the pass and the kind, over 3,079 poles, 1,037 of which have an attempt that passed. The pass rate runs from the fifth of poles with the lowest score to the fifth with the highest. The over-represented kinds give the share of each kind in the top tenth over its share in all poles. A p of 0.0005 is the floor that 2,000 shuffles allow.

| Measure | Isolation forest | Breiman's forest distance |
| --- | ---: | ---: |
| AUC for a pass (98.75% interval) | 0.466 (0.439 to 0.494) | 0.503 (0.476 to 0.529) |
| Pass rate by fifth, low to high score | 0.378, 0.357, 0.322, 0.328, 0.299 | 0.320, 0.345, 0.350, 0.350, 0.320 |
| Cramér's V, top tenth against the rest | 0.371 (p = 0.0005) | 0.191 (p = 0.0005) |
| Most over-represented kinds in the top tenth | position 6.3×, non-selective 5.5×, reference 2.1× | position 5.8×, reference 2.8×, other 2.1× |
| Tests passed | pass and kind | kind only |

Three of the four tests pass, so analysis 3 finds structure (Table 5). Both scores put unusual kinds in their top tenth: poles whose explanation names a position are about six times as common there as in all poles, and so are the non-selective poles under the isolation forest. These are the families that a scan's statistics describe most directly, such as a high position fit or a broad activation share. Only the isolation forest's score relates to the pass, and weakly: the most anomalous fifth passes 29.9% of the time against 37.8% for the least anomalous, an AUC of 0.466. The forest distance has no relation to the pass at all. So an unusual pole is more likely to be an unusual kind than an easy or a hard one, and a label-free score is a way to find such poles, not a way to predict a pass.

## Discussion

The results fit one picture: a pole's measurable shape, more than its history, predicts whether its explanation passes. Poles that are strong for their model, that move the next token's distribution, and whose activity is not a simple function of position, verify more often. Those are poles with a sharp and consequential role, and a sharp role is easier to state in a sentence that survives adversarial test prompts. We suggest that the weak poles may be polysemantic, or may carry a role that a short explanation cannot capture. That is where research question 1's share of clean neurons is decided.

Other explanations remain. A strong pole may pass more often only because its threshold sits further above the noise, so that the test prompts give it cleaner readings. The outcome itself is noisy. In a test on 30 explanations, a second review changed pass-or-not 18% of the time with 20 test prompts, and about 10% with 30 test prompts, today's default (`docs/analyses/verdict-stability.md`). The estimate is uncertain by about 35% of its value. That noise limits any predictor's AUC, so part of what the forest misses is not in the pole at all.

The lookahead KL's role needs care. The model that writes the explanation measures it, and the review's lookahead test reads the same measurement to test the mechanism that the explanation claims. Some of its predictive value may therefore be mechanical: a pole whose measured mechanism disagrees with a natural claim fails that test. The forest without the measure still leads by 0.080, so the result does not rest on it.

Analysis 2 extends that picture from passing to kind. The same statistics place a pole near poles whose explanations share its category, beyond what the layer does, but mostly for the families that the statistics describe directly: non-selective units, token detectors and chunk completions. A planner could use the neighbours to choose poles like a given one, which would make the draws less random, so it suits targeted runs rather than the draws that estimate a share. Analysis 3 adds that the statistics hold this structure without any label. The poles that an isolation forest finds unusual are mostly the position and non-selective families, which suggests that a label-free score could point a targeted run at rare families.

The use of such a score needs the same care that the issue set out. Weighting draws by the predicted outcome would raise the pass rate, but it would bias our set toward easy poles, and the share of clean neurons would stop measuring the model. A filter after the scan would save spend only on draws whose statistics are not used for that share, such as follow-ups. The predictor should never be shown to the model that writes the explanation, as the plan on the issue requires, because it could steer the explanation.

## Limitations

- **One set, one review, mixed versions.** The labels come from our agents and review rule, across several versions of the rule. Another rule or other agents could make other attempts pass.
- **The outcome is noisy.** A second review changed pass-or-not 10% to 18% of the time in a small test, which limits the AUC that any predictor can reach.
- **Attempts are not independent draws.** The planner chooses follow-ups from earlier attempts, so the attempt mix depends on it. Grouping by pole keeps a pole's attempts together, but not the planner's choices.
- **The lookahead measure overlaps with a test.** The review's lookahead test reads the same measurement, so its importance is partly mechanical. The ablation without it is the cleaner estimate.
- **Weights from the latest checkpoint.** The weight norms come from each model's current revision, not the revision that each record pins. If a model's weights changed between revisions, a norm could differ from the one that the scan saw.
- **The kinds are one coder's reading.** One language model coded every explanation with codebook 0.1, which is provisional: its coders were two models of one family, and no person has coded a sample. A kind is also the explanation's category, not the pole's true role, so a wrong explanation gives a wrong kind.
- **Rare kinds are not tested.** Lookahead, position and *other* poles are 0.6% to 1.7% of the poles each, too few for their recall to mean much.

## Conclusion

Values known before the review predict which attempts on neuron poles will pass, better than the layer and the activation scale do, on poles and on models that the predictor never saw. The forest's AUC is 0.742 against 0.654, and the scan's evidence alone keeps most of that lead. Its score would skip about a quarter of attempts while keeping 90% of the passing ones, but it should only filter follow-ups after their scan, never steer the draws that measure the model. The same statistics also find poles of the same kind beyond the layer, at 36.5% against 27.9% on held-out poles, mostly for the families that they describe directly. Scores that no label shapes find the same families, the position and non-selective poles, but they barely predict a pass.

## References

- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Guillame-Bert, M., Bruch, S., Stotz, R., & Pfeifer, J. (2023). *Yggdrasil decision forests: A fast and extensible decision forests library*. Proceedings of the 29th ACM SIGKDD Conference on Knowledge Discovery and Data Mining. [arXiv:2212.02934](https://arxiv.org/abs/2212.02934).
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). *Isolation forest*. 2008 Eighth IEEE International Conference on Data Mining, 413–422. [doi:10.1109/ICDM.2008.17](https://doi.org/10.1109/ICDM.2008.17).
- Huang, J., Geiger, A., D'Oosterlinck, K., Wu, Z., & Potts, C. (2023). *Rigorously assessing natural language explanations of neurons*. [arXiv:2309.10312](https://arxiv.org/abs/2309.10312).
- Oikarinen, T., Yan, G., & Weng, T.-W. (2025). *Evaluating neuron explanations: A unified framework with sanity checks*. International Conference on Machine Learning. [arXiv:2506.05774](https://arxiv.org/abs/2506.05774).
- Shi, T., & Horvath, S. (2006). *Unsupervised learning with random forest predictors*. Journal of Computational and Graphical Statistics, 15(1), 118–138. [doi:10.1198/106186006X94072](https://doi.org/10.1198/106186006X94072).

## Appendices

### Reproduce

The feature table reads the registry and each model's checkpoint, on the CPU. Both scripts take a few minutes.

```bash
uv run python scripts/verify_features.py \
    --out papers/what-predicts-verification/results-features.jsonl
uv run --with ydf==0.17.0 python scripts/verify_forest.py \
    --table papers/what-predicts-verification/results-features.jsonl \
    --out papers/what-predicts-verification/results.jsonl
uv run --with ydf==0.17.0 python scripts/verify_neighbours.py \
    --table papers/what-predicts-verification/results-features.jsonl \
    --codes docs/codebook/codes-v0.1.jsonl \
    --out papers/what-predicts-verification/results-neighbours.json
uv run --with ydf==0.17.0 python scripts/verify_anomaly.py \
    --table papers/what-predicts-verification/results-features.jsonl \
    --codes docs/codebook/codes-v0.1.jsonl \
    --out papers/what-predicts-verification/results-anomaly.json
uv run python scripts/paper_figures.py
```

The forests use one thread and seed 0, so a rerun gives the same `results.jsonl`. Each row of the table is one attempt, with its record's id. The rows with `"table": "score"` give each attempt's out-of-fold forest score.

### Models and agents

Claude Opus 5.5, as an agent in Claude Code, planned the analysis, wrote the scripts and wrote this paper. The outcomes that are its labels came from our agents that write the explanations and the test prompts.

## Addenda

### 2026-12-03

Analysis 3 grew one forest of 300 trees on one synthetic draw in each fold. Shi and Horvath (2006) find that the forest distance varies a lot with the draw, and average at least five forests. We reran the forest score with five draws in each fold and averaged their distances (#8444). The four tests did not change. The forest distance has an AUC for a pass of 0.496 (98.75% interval 0.469 to 0.523), against 0.503 with one draw, so the null stands. Its Cramér's V for the kind of its top tenth is 0.173 (p = 0.0005), against 0.191, and its top tenth still over-represents position poles, 5.3 times against 5.8. So one draw's noise did not hide a relation, and the kind result is a little weaker with averaging. Each forest still has 300 trees, not the 2,000 that Shi and Horvath use. The isolation forest ran on one thread in this rerun, because YDF's threaded run varied between runs. It passes both of its tests again (AUC 0.466, V 0.363). The rerun's full output is `results-anomaly-five-draws.json`, made with `--draws 5`.
