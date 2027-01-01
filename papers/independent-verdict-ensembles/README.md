# Independent CatBoost ensembles mark a verdict predictor's errors better than virtual ones

Predicting which attempts to explain a neuron will pass an adversarial review helps only when the prediction can be trusted. Our earlier model derived its knowledge uncertainty from ten virtual members of one CatBoost model, an estimate that barely marked errors on attempts on held-out neurons. We asked whether ten independent regularised CatBoost models give a better uncertainty estimate, and whether weighting a whole-model ranking by it helps choose experiments. On 4,400 attempts, we found that the independent estimate raised the Brier score across its terciles from 0.119 to 0.199 on held-out neurons, against 0.148 to 0.180 for the virtual estimate. Its Spearman correlation with squared error rose from 0.151 to 0.363. It cost about four times as much, a median of 44.1 seconds per fold against 12.2. On 1,675 first attempts, weighting a sweep ranking by the independent estimate raised the top decile's mean uncertainty from 0.0061 to 0.0089 nats, but lowered its pass rate from 0.491 to 0.467. Independent members sharpen uncertainty about errors, but weighting a ranking by it did not improve the choice of experiments.

**Status:** Published 2027-01-01. Changes since are in the addenda at the end.

## Introduction

A test of a neuron explanation costs a corpus scan and two language-model calls. Most attempts fail review. A predictor of a pass from values known before the agents run could send those calls to the attempts that will pass. Our earlier paper on [verdict prediction](../verdict-prediction/README.md) asked whether such a predictor saves experiments in a real run. It found that a ranking of the next attempt hardly helped, because most units pass only after a failed attempt.

That paper reported knowledge uncertainty from a virtual ensemble, a cheap estimate that comes from one CatBoost model (Malinin et al., 2021). On the newest attempts it marked errors: the Brier score rose from 0.154 in the lowest tercile to 0.278 in the highest. On held-out units it barely marked them: the thirds scored 0.148, 0.149 and 0.180, with a Spearman correlation of 0.151 with squared error. Malinin et al. (2021) found virtual ensembles weakest where their features are continuous, because the members are strongly correlated. Our scan features are mostly continuous, so the weak held-out signal might come from that correlation.

Independent ensembles are the remedy that Malinin et al. (2021) tested. They train separate models with different seeds, so their members vary more. This paper tests whether independent CatBoost ensembles give a better knowledge uncertainty for our verdict predictor. It also tests whether weighting the ranking of every pole of a model by that uncertainty sends experiments to the poles where the model knows least.

The contributions are these:

- A comparison of virtual and independent knowledge uncertainty on 4,400 attempts, by Brier score in each uncertainty tercile and by Spearman correlation with squared error, on held-out units and on the newest 20% by time.
- The cost per fold of each ensemble, measured as the fit and prediction time of its models.
- A held-out test of knowledge-uncertainty weighting on the sweep ranking over 98,304 poles and 1,675 first attempts of pythia-70m and GPT-2.

The paper bears on research question 0, *How much of each model does the registry explain?* ([research questions](../../docs/research-questions.md)). An explanation run spends most of its cost on attempts. A more accurate uncertainty can say where a predictor is likely wrong, and so where a new experiment would teach it most.

## Related work

Malinin et al. (2021) write knowledge uncertainty as the mutual information between the prediction and the model's parameters. One model with posterior sampling gives a virtual ensemble at one model's cost, but its members share the same fit. Independent models with different seeds are the stronger estimate in every test that they report. The gap is largest on continuous features, where virtual members are strongly correlated. Our features are scan statistics, which are mostly continuous. We test their finding on our own predictor and on a whole-model ranking.

CatBoost is the gradient boosting library that both our predictor and the sweep ranking use (Prokhorenkova et al., 2018). It encodes categorical features with ordered target statistics, which its authors introduce to reduce a prediction shift. Our independent members use the same library, the same features and the same training rows, but different random seeds.

Our calibrated probability comes from an inductive Venn–ABERS predictor (Vovk & Petej, 2014). It gives each attempt an interval around the model's score and merges it into one probability. We use that merged probability to measure the squared error of both uncertainty estimates. This keeps the error fixed while only the uncertainty ordering changes.

An earlier analysis, [experimentability](../../docs/analyses/experimentability.md), ranks every pole of a model from one cheap sweep pass. It scores the ranking on held-out first attempts and finds that the sweep's features predict a pass as well as a full scan (AUC 0.736 against 0.720 on the data here). This paper asks whether the ranking becomes more useful if a pole's chance is weighted by how uncertain the predictor is about it.

## Method

**Units and attempts.** Following Cammarata (2026), a *pole* is one sign of a neuron's activation, positive or negative. An *attempt* is one explanation of a unit with its adversarial review. A model writes the explanation, a second model writes test prompts meant to break it, and a fixed rule decides whether it passed. A unit can have several attempts. We keep each unit's attempts up to its first pass, as an explanation run draws them.

**Data.** We use the same snapshot as the earlier paper, taken on 2026-11-29 (commit `57e72bcfe`). It holds 4,810 attempts on 3,230 units of pythia-70m, GPT-2 small, Qwen2.5-0.5B and Qwen2.5-1.5B. Of these, 1,396 attempts passed. Keeping each unit's attempts up to its first pass leaves 4,400 attempts, 1,135 of which passed. The splits are the earlier paper's: five folds grouped by unit, and a time split whose oldest 80% train and newest 20% test. No unit is in both sides of a split.

**The predictor.** The base model is CatBoost with 600 iterations, depth 6, a learning rate of 0.05 and seed 3960. Within each fold, 80% of the training units fit the model and 20% calibrate it. The virtual ensemble sets posterior sampling on and takes ten predictions from the one fitted model. The independent ensemble fits ten separate regularised CatBoost models on the same fit rows, with seeds 3961 to 3970. Each independent model has 300 iterations, depth 5, a learning rate of 0.05, a random strength of 8.0 and L2 leaf regularisation of 3.0. These are the regularised settings that the sweep ranking uses, chosen by the tuning in the earlier paper.

**Uncertainty.** For members with chances $q_1, \ldots, q_{10}$ and mean $\bar q$, the knowledge uncertainty is the mutual information

$$
U = H(\bar q) - \frac{1}{10} \sum_{m=1}^{10} H(q_m),
$$

where $H$ is the binary entropy. We use the same formula for the virtual and the independent members. We also report the spread, which is the variance of the members' chances. The earlier paper used the virtual spread to widen a Beta interval for each attempt.

**Error and correlation.** For each held-out row we use its Venn–ABERS probability $p$. The squared error is $(y - p)^2$, where $y$ is 1 for a pass and 0 otherwise. We sort the held-out rows by each uncertainty estimate and compute the Brier score $y - p$ averaged within each of three equal-sized terciles. We also compute the Spearman correlation between the uncertainty and the squared error. Both estimates score the same rows with the same error values, so only the ordering differs.

**Cost.** We measure each ensemble's fit and prediction time per fold with a wall-clock timer. The virtual cost covers fitting the one CatBoost model, its calibration predictions and its ten virtual predictions. The independent cost covers fitting the ten models and their test predictions. It excludes data loading, Venn–ABERS calibration and the report. The timings depend on the machine, so we report medians over the folds.

**The sweep weighting.** The sweep ranking predicts whether each pole's first attempt passes, using ten cheap sweep statistics, the layer, depth, pole, family and model. We use 98,304 poles of pythia-70m and GPT-2, and 1,675 labelled first attempts with 362 passes. The held-out chance comes from five folds grouped by unit. The independent ensemble gives each held-out first attempt a knowledge uncertainty in the same folds. We weight the chance $p$ of a pole by

$$
p_w = p \left(1 + s \frac{U}{\operatorname{median}(U)}\right),
$$

where $s$ is the weight strength. We test strengths 0.5, 1, 2 and 4 in this relative form. We also test raw weights that multiply $p$ by $1 + sU$, at strengths 1 and 4. The unweighted ranking has $s = 0$. We report the AUC, the pass rate in the top tenth, and the mean knowledge uncertainty in that tenth. The first figure builds its bars from the virtual ensemble to the independent one. Every mark comes from the recorded results.

## Does independent knowledge uncertainty mark errors better?

Both estimates mark errors on the newest 20% of attempts, but the independent estimate separates the terciles more. On held-out units the virtual thirds score 0.148, 0.149 and 0.180, and the independent thirds score 0.119, 0.160 and 0.199 (Table 1, Figure 1). The independent bottom third is lower by 0.029, and its top third is higher by 0.019. On the newest 20% the virtual thirds are 0.154, 0.189 and 0.278, and the independent thirds are 0.145, 0.192 and 0.284. The gap between the low and high thirds is 0.124 for the virtual estimate and 0.139 for the independent one.

![Independent ensembles mark a wrong prediction more clearly than virtual ones](media/uncertainty.svg)

**Figure 1.** Independent ensembles mark a wrong prediction more clearly than virtual ones. Each bar is the Brier score of the Venn–ABERS probability in a tercile of knowledge uncertainty, from low to high. The grey bar is the virtual ensemble and the blue bar the independent one. The bars appear virtual then independent in each panel.

The correlation with squared error tells the same story (Table 1, Figure 2). On held-out units the virtual knowledge uncertainty has a Spearman correlation of 0.151, against 0.363 for the independent one. On the newest 20% the correlations are 0.273 and 0.397. The spread of the members also correlates with squared error. It reaches 0.480 for the virtual ensemble and 0.556 for the independent one on held-out units. The spread is larger when a prediction sits near 0.5, where squared error is large, so part of its correlation comes from that. The knowledge uncertainty more cleanly measures disagreement between models.

![The independent estimate follows the squared error more closely than the virtual one](media/correlations.svg)

**Figure 2.** The independent estimate follows the squared error more closely than the virtual one. Each bar is the Spearman correlation of an uncertainty estimate with squared error, by split. Grey bars are the virtual ensemble and blue bars the independent one.

**Table 1.** Uncertainty by tercile and its correlation with squared error. Lower Brier scores are better.

| Split | Estimate | Brier low | Brier middle | Brier high | Spearman knowledge | Spearman spread |
| --- | --- | --- | --- | --- | --- | --- |
| Held-out units | Virtual | 0.148 | 0.149 | 0.180 | 0.151 | 0.480 |
| Held-out units | Independent | 0.119 | 0.160 | 0.199 | 0.363 | 0.556 |
| Newest 20% | Virtual | 0.154 | 0.189 | 0.278 | 0.273 | 0.430 |
| Newest 20% | Independent | 0.145 | 0.192 | 0.284 | 0.397 | 0.485 |

The independent estimate meets the condition of the earlier issue. It has a positive Spearman correlation on held-out units and a higher Brier score in its top tercile than in its bottom tercile. So we test it as a weight on the sweep ranking below. The result also fits the caveat of Malinin et al. (2021). The virtual members correlated with one another, and they missed most of the held-out errors that the independent members found.

## What does the independent ensemble cost?

The independent ensemble takes about four times as long per fold as the virtual one (Table 2, Figure 3). On held-out units the median is 44.1 seconds against 12.2 seconds, a ratio of 3.6. The five folds range from 30.0 to 53.8 seconds for the independent ensemble, and from 10.6 to 23.5 seconds for the virtual one. The time split has one fold: 28.4 seconds against 6.7 seconds.

![Ten regularised independent models cost about four times the virtual ensemble per fold](media/cost.svg)

**Figure 3.** Ten regularised independent models cost about four times the virtual ensemble per fold. Each row is one fold. The grey dot is the virtual ensemble and the blue dot the independent one, and the bar joins them.

**Table 2.** Seconds per fold to fit and predict each ensemble. The time split has one fold, so its range is one value.

| Split | Ensemble | Median seconds | Range seconds |
| --- | --- | --- | --- |
| Held-out units | Virtual | 12.2 | 10.6 to 23.5 |
| Held-out units | Independent | 44.1 | 30.0 to 53.8 |
| Newest 20% | Virtual | 6.7 | 6.7 |
| Newest 20% | Independent | 28.4 | 28.4 |

The independent models are smaller than the virtual model. Each has 300 iterations at depth 5, against 600 iterations at depth 6 for the virtual one. So ten independent models cost about four times one virtual model, not ten times. The cost is in seconds on a local machine, not in model calls. It matters only if the uncertainty runs for many folds or many candidates.

## Does weighting the sweep ranking by uncertainty help?

The sweep ranking scores 0.736 AUC on held-out first attempts. The full scan scores 0.720, and the unit's layer and depth alone score 0.693. The knowledge uncertainty of the sweep model is small: its median is 0.0021 nats and its maximum is 0.0272 nats. A raw weight therefore barely changes the ranking (Table 3). At strength 4 the top-decile pass rate moves from 0.491 to 0.497, and the AUC stays at 0.736. The mean knowledge in the top decile rises only from 0.0061 to 0.0063.

A relative weight makes the change larger, because it divides each knowledge value by the median. At strength 0.5 the top-decile pass rate falls from 0.491 to 0.479, and the mean knowledge rises from 0.0061 to 0.0083. At strength 1 the pass rate is 0.473 and the mean knowledge is 0.0087. At strength 2 and 4 the pass rate is 0.467 and the mean knowledge is 0.0089. The AUC falls from 0.736 to 0.721 as the strength rises from 0 to 4 (Table 3, Figure 4).

![Weighting the sweep ranking by knowledge uncertainty sends experiments to less certain poles but lowers held-out precision](media/weighting.svg)

**Figure 4.** Weighting the sweep ranking by knowledge uncertainty sends experiments to less certain poles but lowers held-out precision. Each panel is a held-out score over the relative weight strength. The grey line is the unweighted ranking.

**Table 3.** The sweep ranking on held-out first attempts as the knowledge weight grows. The relative weight divides knowledge by its median.

| Mode | Strength | AUC | Top-decile pass rate | Top-decile mean knowledge |
| --- | --- | --- | --- | --- |
| None | 0 | 0.736 | 0.491 | 0.0061 |
| Raw | 1 | 0.736 | 0.491 | 0.0061 |
| Raw | 4 | 0.736 | 0.497 | 0.0063 |
| Relative | 0.5 | 0.731 | 0.479 | 0.0083 |
| Relative | 1 | 0.728 | 0.473 | 0.0087 |
| Relative | 2 | 0.724 | 0.467 | 0.0089 |
| Relative | 4 | 0.721 | 0.467 | 0.0089 |

The weight does what the issue asks in one sense. It sends more weight to poles where the model knows least, and the top decile's mean knowledge rises by almost half. But its held-out precision falls. The poles with high uncertainty are the ones where the predictor is likely wrong, not the ones that are likely to pass. So weighting the ranking by knowledge uncertainty trades the chance of a pass for exploration. Without a new label from such a probe, we cannot tell whether that trade teaches the model enough to pay for the lost pass.

## Discussion

The independent ensemble fixes the weak held-out signal of the virtual one. On held-out units the knowledge correlation more than doubles, from 0.151 to 0.363, and the bottom tercile's Brier score falls from 0.148 to 0.119. This matches the finding of Malinin et al. (2021) that virtual members correlate too strongly on continuous features. Our scan statistics are mostly continuous, and the ten seeds give more diverse members than ten virtual draws from one model. The gain also appears over time, from 0.273 to 0.397. So the earlier paper's weak held-out signal came at least partly from the virtual approximation, not from an absence of signal in the predictor's errors.

The cost is modest in absolute terms. A fold of the independent ensemble takes about 44 seconds on held-out units, against 12 seconds for the virtual one. The predictor's AUC and Brier score do not change, because the point prediction stays the virtual or Venn–ABERS model's. Only the uncertainty estimate changes. If a later rule needs a marker of which predictions are wrong, the independent estimate is the better input. That includes a stop rule or a Beta interval that widens for uncertain attempts.

Weighting the sweep ranking does not help choose experiments that pass. The independent estimate marks errors, so the poles that gain weight are more likely to be near the decision boundary or to be poorly predicted. The ranking's top decile loses about 2.4 pass points at its strongest relative weight, and its AUC loses 0.015. A raw weight avoids the loss only because the sweep model's knowledge values are tiny. If the aim is to learn about uncertain poles, then this weight can select them. If the aim is to reach more passing explanations per experiment, the unweighted ranking remains better on these data.

The result does not change the conclusion of our earlier paper. That paper did not use knowledge uncertainty in its replays, so its finding that the next-attempt prediction barely saves experiments stands. It does say why the earlier paper's replay rule should not simply swap in the new uncertainty: the higher correlation with error does not make a pole more likely to pass.

## Limitations

- **One snapshot and one draw.** We test one snapshot of 4,400 attempts and one ensemble size of ten members. The data grew since then, and a new draw of seeds or another number of members could give a somewhat different correlation and cost.
- **One regularised setting.** The independent members reuse the sweep ranking's regularised settings. We did not tune them for the verdict predictor or compare the virtual model's 600 iterations at depth 6.
- **One error measure.** We score both uncertainty estimates with squared error around the Venn–ABERS probability. A different point prediction or loss could rank the estimates differently.
- **Timings depend on the machine.** The seconds per fold come from a local run, and the time split has only one fold. They show the ratio between ensembles here, not a fixed cost elsewhere.
- **Two sweep models.** The sweep test covers pythia-70m and GPT-2, with 1,675 first attempts. It leaves out Qwen2.5-0.5B and Qwen2.5-1.5B, and it does not use the stop labels for dead or default-on poles.
- **Retrospective sweep test.** We measure the worth of the weighted ranking on existing first attempts. We did not run new experiments to see whether exploring uncertain poles improves the model later.

## Conclusion

An independent CatBoost ensemble gives a better knowledge uncertainty than a virtual ensemble for our predictor of which explanations pass review. On held-out units its correlation with squared error more than doubles, from 0.151 to 0.363, and its top tercile has a higher Brier score than its bottom tercile. It costs about four times as much per fold, a median of 44.1 seconds against 12.2. Weighting the sweep ranking by that uncertainty sends experiments to less certain poles, but it lowers the held-out pass rate and AUC. The better estimate of error is useful for knowing where a prediction may be wrong. It does not, by itself, improve which experiment to run next.

## References

- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Malinin, A., Prokhorenkova, L., & Ustimenko, A. (2021). *Uncertainty in gradient boosting via ensembles*. International Conference on Learning Representations. [arXiv:2006.10562](https://arxiv.org/abs/2006.10562).
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). *CatBoost: Unbiased boosting with categorical features*. [arXiv:1706.09516](https://arxiv.org/abs/1706.09516).
- Vovk, V., & Petej, I. (2014). *Venn-Abers predictors*. [arXiv:1211.0025](https://arxiv.org/abs/1211.0025).

## Appendices

### Reproduce

The verdict rows come from the commit that the earlier paper used. The sweep files need the `predict` extra and a corpus. Every CatBoost model uses a fixed seed, so all numbers except the timings repeat.

```bash
git archive 57e72bcfe wiki/experiments | tar -x -C /tmp/verdict-8225
uv sync --extra predict
mkdir -p runs data/sweeps
uv run python scripts/verdict_dataset.py --wiki /tmp/verdict-8225/wiki --out runs/verdicts.jsonl
uv run python scripts/verdict_calibration.py --rows runs/verdicts.jsonl --out runs/calibration.json
uv run open-interpretability sweep --model EleutherAI/pythia-70m --tokens 20000 \
  --out data/sweeps/EleutherAI--pythia-70m.jsonl
uv run open-interpretability sweep --model openai-community/gpt2 --tokens 20000 \
  --out data/sweeps/openai-community--gpt2.jsonl
uv run python scripts/sweep_predict.py \
  --sweep data/sweeps/EleutherAI--pythia-70m.jsonl \
  --sweep data/sweeps/openai-community--gpt2.jsonl \
  --rows runs/verdicts.jsonl --weight-knowledge \
  --out runs/sweep-weight.json --ranking runs/sweep-rank.jsonl
uv run python scripts/verdict_uncertainty_results.py \
  --calibration runs/calibration.json --weighting runs/sweep-weight.json \
  --rows runs/verdicts.jsonl --out papers/independent-verdict-ensembles/results.jsonl
uv run python scripts/paper_figures.py
```

The sweeps read `corpus.jsonl` (SHA-256 `ded48cfc4898c00bd663c4e26dd02baddc48f54f53469988097030686dd2a2ad`). The `data/sweeps/` folder is not committed, so the two sweep commands rebuild it. The cost rows depend on the machine and are not expected to match exactly.

### Models and agents

DeepSeek Flash, as an agent under the DeepSeek Harness, planned the analysis, wrote the scripts and wrote this paper. The explanations and test prompts in the earlier set of tested explanations came from the models that its records name.
