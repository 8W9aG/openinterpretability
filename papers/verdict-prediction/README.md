# Predicting which neuron explanations will pass saves few experiments in an explanation run

Testing a neuron explanation costs a corpus scan and two language-model agents, and most attempts fail. We asked whether a model trained on values known before the agents run can predict which attempts will pass, and whether ranking experiments by that prediction saves experiments. On 4,400 attempts on four language models, gradient boosting predicts a pass with an AUC of 0.764 on units it never trained on, against 0.556 for a rate by the unit's history. Venn–ABERS and tuning bring its Brier score on the newest attempts to the base rate's. More data helps slowly: about 0.015 AUC for each doubling. But in replays of a real explanation run, no rule built on a prediction of the next attempt needed fewer experiments than the plan's own order of 54. Even a perfect predictor of the next attempt needed 79, because most units pass only after a failed attempt. A perfect predictor of whether a unit ever passes needed 49. A hazard model of each unit, staking the expected cost to a pass under the Kelly criterion, needed 50 experiments on one prompt and 119 on a joint run of eight prompts, against 127.5 for the plan's order. The prediction is accurate, but it saved only about 9% of the experiments, all in units that never pass.

**Status:** Published 2027-01-01. Changes since are in the addenda at the end.

## Introduction

Explaining what one neuron of a language model does is cheap to state and expensive to test. In our setting, each attempt runs a scan of a corpus, a model that writes an explanation, and a second model that writes test prompts meant to break it. A fixed rule then decides whether the explanation passed. About 70% of attempts fail that test. When the aim is to explain one answer of a model completely, an explanation run must test dozens of neurons and attention heads, and must retry many of them. If values known before the agents run could tell which attempts will pass, a run could spend its agents where they pay back.

Earlier work measures the quality of explanations that already exist. Huang et al. (2023) test explanations of GPT-2 XL's neurons against new text and by intervention, and find them far from faithful. A companion study in our own set of tested explanations shows that a random forest can predict a pass from the scan's evidence. It reports that a threshold could skip 26% of attempts while it keeps 90% of the passes ([what-predicts-verification](../what-predicts-verification/README.md)). Neither question asks the one that matters for cost: does a better ranking of experiments make a run reach its goal with fewer of them?

This paper answers that question with replays of a real run. Figure 1 shows the central result. A predictor that knows the outcome of every next attempt still needs more experiments than the run's own plan, because a unit's failed attempts are usually the steps that lead to its pass.

![A perfect predictor of the next attempt needs more experiments than the plan's own order. Coverage of the prompt after each experiment, in replays of a pilot run.](media/paradox.svg)

**Figure 1.** A perfect predictor of the next attempt needs more experiments than the plan's own order. Each line is the coverage of the prompt after each experiment, in one replay of a pilot run on pythia-70m. Grey is the plan's own order, which reaches the pilot's coverage, the labelled horizontal line, after 54 experiments. The other two lines rank the experiments by Kelly's criterion with a perfect predictor (79 experiments) and with one of AUC 0.7, in its first draw (69). A word at the end of each line names it, and the lines draw in one experiment at a time.

The paper's contributions are these:

- A dataset of 4,810 attempts on 3,230 units of four models, with values known before the agents run, and with the outcome of each attempt.
- A comparison of gradient boosting, logistic regression and three baselines on units, models and periods held out from training. It includes text embeddings, epistemic uncertainty, Venn–ABERS calibration, tuning and feature selection.
- A learning curve that estimates how much more data would sharpen the predictor.
- Replays of one explanation run under rules that use the prediction. They include a stop rule, the Kelly criterion at four exchange rates of dollars per unit of coverage, and oracles of fixed quality.
- A replay of a joint run of eight prompts. Kelly on the unit-level hazard saved 8.5 of 127.5 experiments, and a perfect unit-level oracle saved 16.
- A decomposition of that run's experiments into the attempts that led to a pass and the attempts on units that never passed. It sets the ceiling for any prediction.

The paper bears on research question 0, *How much of each model does our set of tested explanations explain?* ([research questions](../../docs/research-questions.md)), because the cost of an experiment limits how much of a model can be explained.

## Related work

Huang et al. (2023) separate two failures of a neuron explanation: one that covers the wrong inputs, and one that does not name what the neuron mediates. Our review tests the first kind of failure in both directions, with hard negatives for precision and with prompts that the explanation predicts will fire the neuron for recall. It has no interventional test. Its outcomes are also noisy: a second review agrees with the first on pass or fail 82% of the time ([verdict stability](../../docs/analyses/verdict-stability.md)), which bounds the AUC that any predictor can reach. We therefore read our labels as the outcome of one review, not as ground truth.

The companion paper ([what-predicts-verification](../what-predicts-verification/README.md)) trains a random forest on 4,498 attempts on neuron poles and reports an AUC of 0.742 on held-out poles. Our gradient boosting model agrees with it, at 0.764 on held-out units with a similar set of features. Where it estimates the attempts that a threshold would skip, we replay a run and count the experiments that the run needs. The two measures disagree, and Section *Is the limit the predictor or the decision?* explains why.

Our predictor is CatBoost (Prokhorenkova et al., 2018), a gradient boosting library that encodes categorical features with ordered target statistics. Its authors introduce them to fight "a prediction shift caused by a special kind of target leakage". Malinin et al. (2021) derive virtual ensembles from one boosting model. They define knowledge uncertainty as the entropy of the ensemble's mean prediction less the mean entropy of its members. Venn–ABERS predictors (Vovk & Petej, 2014) fit isotonic regression twice, with the test object labelled 0 and 1. Under independent and identically distributed data, one of the two probabilities is perfectly calibrated. Vovk et al. (2015) define the inductive form that we use. We tune with Optuna (Akiba et al., 2019), a framework whose search space the user's code builds at run time.

The Kelly criterion (Kelly, 1956) bets, at each step, the fraction that maximises the expected logarithm of capital. In the even-money case, Kelly shows that this rule, with probability one, eventually gets ahead of any other fraction and stays ahead. The form for a bet with net odds $b$ that we use below is a later restatement, not Kelly's own notation. Our earlier replay of the same run ranked targets by a smoothed pass rate of three strata of a unit's history. It needed more experiments than the plan's order ([expected-gain replay](../../docs/analyses/expected-gain-replay.md)). This paper tests whether a far better predictor changes that result.

## Method

**Units and attempts.** A *pole* is one sign of a neuron's activation, positive or negative (Cammarata, 2026). A *unit* is a pole, an attention head, a feature of a learned dictionary or a set of neurons that share a direction. An *attempt* is one experiment on a unit. A model writes an explanation, a second model writes test prompts meant to break it, and a fixed rule decides whether it passed. A unit can have several attempts. A later attempt revises the explanation, writes a new one, or reviews it again with another model. Our set of tested explanations held 4,810 attempts with an outcome on 2026-11-29, on 3,230 units of pythia-70m, GPT-2 small, Qwen2.5-0.5B and Qwen2.5-1.5B. 1,396 of the 4,810 passed.

**Features.** Each attempt's features are what was known after the unit's scan and before its agents ran. They fall into five groups:

- *The unit:* its model, layer, relative depth, kind and sign, and the model's MLP width.
- *The scan:* the maximum activation, the activation histogram's mean, spread and upper share, and the first-token floor. Also the confound fits for token, position and frequency, the best fit of 14 labelled properties, the lookahead divergence, the vocabulary lens's kurtoses, overlap and direction cosine, the input attribution's distance and agreement, and the manifold's participation ratio.
- *The history:* the attempt's number on its unit, and the earlier attempts' outcomes, balanced accuracies, specificities, sensitivities and failed tests.
- *The setup:* the models that wrote the explanation and the test prompts, the protocol's version, and whether attribution or a random draw chose the unit.
- *Texts, for embeddings:* the tokens on which the unit fires most, the tokens that its output weights promote, and the earlier attempt's explanation and notes. The embedder is all-MiniLM-L6-v2, a MiniLM model (Wang et al., 2020) trained as a sentence encoder (Reimers & Gurevych, 2019), with 384 dimensions.

No feature comes from the attempt's own explanation, test prompts or outcome. We keep each unit's attempts up to its first pass, as an explanation run draws them, which leaves 4,400 attempts with 1,135 passes.

**Models and splits.** Gradient boosting is CatBoost with 600 iterations, depth 6, learning rate 0.05 and seed 3960. Its categorical features are the model, kind, protocol, the two agent models, the selection and the last outcome. Logistic regression takes the same features, imputed and scaled. The baselines are the base rate, the pass rate by model and quarter of depth, and the history strata of the earlier replay: a first attempt, a retry after a balanced accuracy of at least 0.8, and any other retry. The expected calibration error is the mean gap between the predicted and the observed pass rate in ten bins of equal size. Every score is held out in three ways: five folds grouped by unit, one model held out at a time, and a split by time, in which the oldest 80% train and the newest 20% test.

**Calibration and uncertainty.** Within each fold, 20% of the training units calibrate the model. The inductive Venn–ABERS predictor gives each test attempt an interval $[p_0, p_1]$, and we merge it as

$$
p = \frac{p_1}{1 - p_0 + p_1},
$$

which minimises the worst-case regret under log loss (Vovk & Petej, 2014). Ten virtual ensemble members, $q_1, \ldots, q_{10}$, give the knowledge uncertainty

$$
U = H(\bar q) - \frac{1}{10} \sum_{m=1}^{10} H(q_m),
$$

where $H$ is the binary entropy and $\bar q$ the members' mean (Malinin et al., 2021). Each attempt gets a Beta distribution with mean $p$. Its variance is the interval's, $((p_1 - p_0)/4)^2$, plus the members' variance, plus a drift term $\sigma^2$ with $\sigma = 0.1$ in the replays.

**Tuning and feature selection.** In each fold, Optuna runs 30 trials on an inner split by unit. It tunes depth, learning rate, L2 regularisation, random strength, bagging temperature and border count, with early stopping on log loss. Before the trials, CatBoost's recursive feature selection, which ranks features by their contribution to the model's predictions, drops features in 8 steps on the same split. It keeps the set with the lowest loss.

**The replays.** A pilot run explained one answer of pythia-70m, to the prompt "A square has four sides and a foot has five", with two frontier models as agents. Each target is a unit, ranked by the coverage that it would add to the answer. The coverage is the share of the answer's log-probability that the explained units bring back when every other unit is ablated to its mean. A replay draws targets under a rule and gives each attempt the pilot's own outcome. An attempt that the pilot never made draws its outcome from the history strata. Every rule allows 5 attempts per target, as the pilot did. A replay ends when it reaches 0.562, the coverage that the pilot's first 53 experiments on targets reached. Section *Is the limit the predictor or the decision?* gives the pilot's attempts.

**The joint replay.** The second replay uses the joint run of eight prompts of pythia-70m. That run planned the prompts together and ran five targets at once, with at most 5 attempts per target. It paused after 96 experiments, before its 90% target, at a lowest prompt coverage of 0.296. We rebuild the joint plan on the recorded explanations at the run's start. The plan has 107 joint picks among 21,634 targets. The coverage is the lowest of the eight prompts. An attempt without a recorded outcome draws from the history strata. The hazard model is fitted only on records that ended before 2026-11-29T22:07:44Z.

**The rules.** The *plan's order* takes the first target, in the plan's order, that still needs work. A *stop rule* drops a target before its next attempt when the predicted chance is below a threshold $\tau$. The *Kelly rule* stakes an experiment's cost $c$ on a target whose pass returns $v$, its coverage gain times an exchange rate of dollars per unit of coverage. With net odds $b = (v - c)/c$ and a pass probability $p$, the Kelly fraction is

$$
f = p - \frac{1 - p}{b}.
$$

The rule draws the target with the largest $f$ next, and it stops when no target has $f > 0$. Its variants use the Beta's mean, its 25th percentile, the mean scaled by $\bar p^2 / (\bar p^2 + \mathrm{Var})$, or the expected value per dollar at the 25th percentile. For the oracles, a known AUC sets each attempt's chance. A score $s = d y + e$, with $y$ the outcome, $e$ standard normal and $d = \sqrt{2}\,\Phi^{-1}(\mathrm{AUC})$, gives that AUC, and the chance is the posterior $P(y = 1 \mid s)$, which is calibrated by construction.

**Cost.** The cost of an attempt is the priced language-model calls in its record. For an attempt that ran inside an agent harness, it is that plus the harness's own session, which costs a mean of \$0.879 over 496 sessions. The models that wrote the explanations and test prompts came from three families. Their mean priced cost per record is \$0.695 for the Claude family, \$0.196 for DeepSeek and \$0.032 for Meta's Muse, so an attempt with a Claude model in the harness costs about \$1.57. Claude Opus 5.5 wrote the code and this paper, and the pilot's explanations and test prompts came from Claude Opus 5.5 and Claude Sonnet 5.5.

## Does a model predict a pass better than the history?

The first question is whether the values known before review hold more than the unit's history. They do, by a wide margin. On units that it never trained on, gradient boosting reaches an AUC of 0.764 and logistic regression 0.746, whereas the history strata reach 0.556 and the layer alone 0.542 (Figure 2, Table 1). With one model held out, gradient boosting keeps 0.690 against 0.507 for the history strata, which suggests that most of what it learns carries to a model it has never seen.

![Values known before review predict a pass far better than the unit's history alone. Each dot is a method's AUC on attempts it never trained on.](media/auc.svg)

**Figure 2.** Values known before review predict a pass far better than the unit's history alone. Each dot is a method's AUC on attempts that it never trained on, in three panels: held-out units, a held-out model and the newest 20% of attempts. The predictors are blue, and the baselines green. The line marks 0.5, a guess.

**Table 1.** AUC and Brier score on the three held-out splits. Lower Brier scores are better.

| Method | Units: AUC | Units: Brier | Model: AUC | Newest 20%: AUC | Newest 20%: Brier |
| --- | --- | --- | --- | --- | --- |
| Base rate | 0.491 | 0.191 | 0.466 | 0.500 | 0.190 |
| Layer alone | 0.542 | 0.191 | 0.466 | 0.512 | 0.191 |
| History strata | 0.556 | 0.187 | 0.507 | 0.560 | 0.197 |
| Logistic regression | 0.746 | 0.161 | 0.675 | 0.659 | 0.208 |
| Gradient boosting | 0.764 | 0.158 | 0.690 | 0.675 | 0.223 |
| Boosting with text embeddings | 0.751 | 0.161 | 0.683 | 0.674 | 0.215 |
| Boosting with embeddings, no agent identity | 0.728 | 0.167 | 0.644 | 0.659 | 0.205 |

The text embeddings do not help. With all three groups, gradient boosting loses 0.013 of AUC. Without the earlier explanation and notes it reaches 0.769, which is 0.005 above boosting with no embeddings. Each embedding has 384 dimensions, which suggests that 4,400 attempts are too few for the model to use them. The identity of the agent models carries real signal: without it, boosting with embeddings falls from 0.751 to 0.728. Attempts whose explanation came from a Claude model passed 44.6% of the time, against 26% to 33% for DeepSeek and 9.5% to 14% for Muse. So part of what the model predicts is the agent, not the unit.

## Does the calibration hold over time?

A ranking needs a good AUC, but a stop rule or a bet needs probabilities that mean what they say. On held-out units the raw model is close to calibrated, with an expected calibration error of 0.036, and Venn–ABERS halves that to 0.016 (Table 2). On the newest 20% of attempts, however, the raw model drifts: its Brier score of 0.234 is worse than the base rate's 0.190, although it still ranks the attempts with an AUC of 0.669. The share of attempts that pass changes as the agents and the protocol change, so a model fitted on older attempts overstates the newer ones.

![Venn–ABERS and tuning bring the Brier score down to the base rate's, and halve the calibration error. The newest 20% of attempts, scored by a model fitted on the older ones.](media/calibration.svg)

**Figure 3.** Venn–ABERS and tuning bring the Brier score down to the base rate's, and halve the calibration error. The newest 20% of attempts are scored by a model fitted on the older ones. The left panel gives the Brier score, with the base rate's as a vertical line, and the right panel the calibration error. The raw model is grey, and the calibrated models blue.

**Table 2.** Calibration on held-out units and on the newest 20%.

| Split | Probability | AUC | Brier | Calibration error |
| --- | --- | --- | --- | --- |
| Held-out units | Raw | 0.764 | 0.159 | 0.036 |
| Held-out units | Venn–ABERS | 0.755 | 0.159 | 0.016 |
| Newest 20% | Raw | 0.669 | 0.234 | 0.179 |
| Newest 20% | Ensemble mean | 0.671 | 0.226 | 0.165 |
| Newest 20% | Venn–ABERS | 0.667 | 0.207 | 0.108 |
| Newest 20% | Tuned, Venn–ABERS | 0.669 | 0.190 | 0.089 |
| Newest 20% | Tuned, calibrated on the newest training attempts | 0.625 | 0.211 | 0.129 |

Venn–ABERS cuts the calibration error on the newest attempts from 0.179 to 0.108, and its Brier score from 0.234 to 0.207. A tuned model with Venn–ABERS brings the Brier score to 0.190, the base rate's, and the calibration error to 0.089 (Figure 3). Optuna chose short and strongly regularised models, with 66 to 374 iterations, and a random strength between 1.2 and 9.6. They rank no better, but they drift less. A calibration fold drawn from the newest training attempts did worse, because it removes those units from training. Feature selection was unstable: it kept between 11 and 38 features in the five folds, and only four survived in every fold. They are the lookahead divergence, its flag, the maximum activation and the model that wrote the explanation.

Over time, epistemic uncertainty marks the attempts that the model gets wrong. On the newest 20%, the Brier score rises from 0.154 in the third with the least knowledge uncertainty to 0.189 and 0.278 in the other two thirds, with a Spearman correlation of 0.273 with the squared error. On held-out units the signal is weaker: the thirds score 0.148, 0.149 and 0.180, and the correlation is 0.151. The ensemble's spread correlates more strongly with the error, at 0.48, but part of that reflects predictions near 0.5, where the error is largest. The Beta distributions, however, are too narrow. Their 80% intervals hold the observed pass rate in only 6 of 10 bins on held-out units and 3 of 10 over time, which is why the replays add a drift term.

## Would more data help?

If the predictor were limited by data, more attempts would raise its AUC steadily. We trained on 25%, 50%, 75% and all of each fold's training units, with three draws of each share and one of the full set, and scored the same held-out units (Figure 4, Table 3). The AUC rises by about 0.015 for each doubling, from 0.737 at 881 attempts to 0.766 at 3,520. On the 562 held-out attempts that match the pilot's setting, with a Claude model on pythia-70m, it rises from 0.674 to 0.710, about 0.018 for each doubling, although the last step adds only 0.004.

![More data raises the AUC slowly: about 0.015 per doubling, and 0.018 in the pilot's setting. The mean AUC on held-out units, by the number of training attempts.](media/learning.svg)

**Figure 4.** More data raises the AUC slowly: about 0.015 per doubling, and 0.018 in the pilot's setting. Each dot is the mean AUC on held-out units over 3 draws at one share of the training units, and 1 at the full set. The axis doubles at each step. Blue is every held-out attempt, and orange the attempts with a Claude model on pythia-70m. A word names each line.

**Table 3.** The held-out AUC by the size of the training set, as a mean of 3 draws (1 at the full set).

| Training attempts | Every attempt | A Claude model on pythia-70m |
| --- | --- | --- |
| 881 | 0.737 | 0.674 |
| 1,754 | 0.751 | 0.695 |
| 2,640 | 0.760 | 0.706 |
| 3,520 | 0.766 | 0.710 |

At that rate, one more doubling would give an AUC near 0.78, and the pilot's setting near 0.73. This is our extrapolation from four points, not a measurement. It suggests that more data sharpens the predictor slowly. A large gain would need new features, such as statistics from one pass over every neuron of a model.

## Does ranking by the prediction save experiments?

The next question is whether the predictor makes a run cheaper. We replayed the pilot's run under each rule, with chances from a model fitted only on attempts that finished before the pilot began. The plan's order needs 54 experiments to reach the pilot's coverage of 0.562 (Table 4). No rule that uses the prediction of the next attempt needs fewer. A stop rule at $\tau = 0.10$ drops nothing that matters and needs 54. At $\tau = 0.15$ it needs 64, and from $\tau = 0.2$ it often fails to reach the goal, because it drops units that would have passed.

**Table 4.** Experiments to reach the pilot's coverage, as a median over the replays' seeds.

| Rule | Experiments | Seeds that reach it |
| --- | --- | --- |
| The plan's order | 54 | 20 of 20 |
| Expected gain with the history strata | 69 | 20 of 20 |
| Stop below 0.10 | 54 | 50 of 50 |
| Stop below 0.15 | 64 | 50 of 50 |
| Stop below 0.20 | 83 | 37 of 50 |
| Kelly's order, \$140 per unit of coverage | 58 | 20 of 20 |
| Kelly's order, \$560 | 57 | 20 of 20 |
| Kelly's order, \$1,120 | 54.5 | 20 of 20 |
| Kelly at the 25th percentile, \$560 | 60 | 20 of 20 |
| Fractional Kelly, \$560 | 54.5 | 20 of 20 |

Kelly's rule, with the cost of \$1.57 per attempt, behaves as a budget rule more than a ranking. The rate of \$140 per unit of coverage is close to the pilot's own spend, about \$126 for a coverage of 0.9 on its first prompt ([#7005](https://github.com/8W9aG/openinterpretability/issues/7005)). At that rate Kelly stops after 27 experiments, at a coverage of 0.48, because it judges the remaining targets worth less than their cost. At \$280 it stops after 55, at 0.52. Kelly's order without the stop needs 57 to 59 experiments at the lower rates. It comes within half an experiment of the plan's 54 only at \$1,120, at 54.5, where the payoff swamps the cost and the order returns to the plan's. The variants at the 25th percentile stop earlier still, at 16 experiments and a coverage of 0.32 for \$140.

## Is the limit the predictor or the decision?

A better predictor could still change these results, so we replaced it with oracles of a known AUC. The result runs the wrong way (Figure 1). Kelly's order with a perfect predictor of the next attempt needs 79 experiments. With an AUC of 0.9 it needs 74 and 84 in two draws, with 0.8 it needs 73 and 82, and with 0.7 it needs 69 and 58. In these replays, every oracle of an AUC of 0.8 or more needed more experiments than the plan's order, although the counts rest on few draws and do not fall steadily with the AUC.

The pilot's own attempts explain why. Of its 53 attempts on 22 targets, 34 went to the 17 units that passed. Six passed at the first attempt, 7 at the second, 3 at the third and 1 at the fifth, so 17 of those 34 attempts failed on the way to a pass. The other 19 attempts went to 5 units that never passed. A perfect predictor of the next attempt gives a unit's failing first attempt a chance near zero. So it defers that attempt behind every other target, and reaches the attempt that would pass only late, if at all. A failed attempt is usually the step that leads to the pass, because the next explanation revises it.

![Even a perfect unit-level oracle saves only 5 of the plan's 54 experiments on this prompt. The median experiments to reach the pilot's coverage, over the replays' seeds.](media/headroom.svg)

**Figure 5.** Even a perfect unit-level oracle saves only 5 of the plan's 54 experiments on this prompt. Each bar is the median of experiments to reach the pilot's coverage, over the replays' seeds, with its value at the bar's end. Grey is the plan's own order, green the expected gain by the history strata, blue the rules that use our predictors, including Kelly on the unit-level hazard, and orange the perfect oracles. The vertical line marks the plan's 54.

The right question is therefore whether a unit will pass within its remaining attempts. A perfect oracle of that question drops the units that never pass, and needs 49 experiments (Figure 5). It does not reach the 34 of a naive count, for two reasons. Four of the five units that failed in the pilot's window passed in later attempts, and the dropped units' attempts go to untried targets, which pass less often. A model of the same question gains little. Trained on the 1,257 units whose end is known, it needs 53 experiments at $\tau = 0.7$ and 57.5 at 0.8. Only 1,257 of the 3,230 units have a known end: they passed, or failed three times or more. The other units stopped after one or two attempts, so their outcome is censored.

## Does a unit-level hazard model close the gap?

The per-attempt model already defines a discrete-time hazard: $h_k$, the chance that attempt $k$ passes, given no pass before. To score a unit at attempt $k$, we predict $h_k$ from its own row. We predict each later hazard from a copy of the row, as a retry after a typical miss. Its attempt number rises, its last outcome becomes a partial pass, and its earlier scores take the median of the training attempts at that number. With $K = 5$ attempts, the chance of a pass and the expected attempts are

$$
P = 1 - \prod_{j=k}^{K} (1 - h_j), \qquad E = \sum_{j=k}^{K} \prod_{i=k}^{j-1} (1 - h_i).
$$

The Kelly rule then stakes the expected cost to a pass, $c E$, on the unit's coverage gain, with $p = P$. The model fits only on attempts that finished before the pilot began.

**Table 5.** Experiments to reach the pilot's coverage under the hazard rules, over 10 seeds.

| Rule | Experiments (median) | Range | Seeds that reach it |
| --- | --- | --- | --- |
| The plan's order | 54 | 54 | 10 of 10 |
| Kelly on the hazard, \$1,120 per unit of coverage | 50 | 50 | 10 of 10 |
| Kelly on the hazard, \$560 | 54.5 | 51 to 58 | 10 of 10 |
| Stop when $P < 0.5$ | 57.5 | | 10 of 10 |
| Stop when $P < 0.7$ | 63 | | 10 of 10 |
| A perfect unit-level oracle | 49 | | 10 of 10 |

At \$1,120 per unit of coverage, Kelly on the hazard needs 50 experiments in every seed, four fewer than the plan's order and one more than the unit-level oracle (Table 5, Figure 5). It is the only rule in this paper that beats the plan's order. Every attempt that it makes is one that the pilot made, so the count does not rest on simulated outcomes. At \$560 it needs 51 to 58, with a median of 54.5, and the stop rules on $P$ need more experiments than the plan, as the stop rules on the next attempt did. The gain comes from two changes together: a chance for the unit, not for its next attempt, and a stake that counts every attempt the unit is likely to need.

The hazard model's calibration is hard to check, because the outcome of most units is censored. Among the units of our set whose end is known, 1,122 of 1,295 passed within 3 attempts, and 1,160 of 1,180 within 5. A unit that fails is rarely pursued to its limit, so these units are mostly ones that passed early. On them the hazard model scores an AUC of 0.639 within 3 attempts, against 0.714 for a model trained on their labels. Within 5 attempts it scores 0.494, against 0.884, but the second model there mostly learns which units pass at the first attempt.

The #7005 joint run gives a cleaner check, because it pursued each of its targets to 5 attempts. Of the 30 units that it settled, 26 passed and 4 failed 5 times. Fitted before the run began, the hazard model scores an AUC of 0.663 on them, and two of the four failures have two of its three lowest chances. Most units that a run pursues pass in the end, so the attempts worth saving lie in a few units. That favours a rule that pays for a unit's whole cost over one that skips single attempts.

## Does the hazard rule hold on a joint run?

The pilot explains one prompt. The joint run explains eight prompts together and checks the rule on a larger plan. The run paused after 96 experiments, at a lowest prompt coverage of 0.296, with 27 targets passed. We replay it with the joint plan on the recorded explanations at the run's start (Table 6).

**Table 6.** Experiments to reach the joint run's final lowest coverage under the hazard rules, over 10 seeds.

| Rule | Experiments (median) | Range | Seeds that reach it |
| --- | --- | --- | --- |
| The plan's order | 127.5 | 117 to 171 | 10 of 10 |
| Kelly on the hazard, \$1,120 per unit of coverage | 119 | 94 to 179 | 10 of 10 |
| Kelly on the hazard, \$560 | 144.5 | 94 to 201 | 10 of 10 |
| Stop when $P < 0.5$ | 123.5 | 113 to 167 | 10 of 10 |
| Stop when $P < 0.7$ | 123.5 | 111 to 156 | 10 of 10 |
| A perfect unit-level oracle | 111.5 | 92 to 146 | 10 of 10 |

Kelly on the hazard at \$1,120 per unit of coverage needs a median of 119 experiments, 8.5 fewer than the plan's order (Table 6). At \$560 it needs 144.5, which is 17 more than the plan's order. The stop rules on $P$ need 123.5 at both thresholds, 4 fewer than the plan's order. The perfect unit-level oracle needs 111.5, the lowest count in the table.

The saving is small against the spread over seeds. The plan's order ranges from 117 to 171 experiments, while Kelly on the hazard at \$1,120 ranges from 94 to 179. Today's plan orders the targets differently from the plan of the run and leaves out two targets that the run passed, so the plan's order needs 127.5 experiments, above the run's 96. The replay also draws attempts that the run never made from the history strata. Kelly at \$1,120 beats the plan's order in 7 of 10 seeds, and the oracle beats it in every seed.

## Discussion

The results separate two questions that the companion paper joins: whether an outcome can be predicted, and whether the prediction can save experiments. The first answer is yes. A model trained on the scan, the history and the agents' identity predicts a pass far better than the history alone, and carries to a held-out model. Over time, calibration brings its Brier score to the base rate's, but no further. The second answer, for this run, is barely. The plan ranks targets by the coverage that each would add. The best of them are worth retrying, and in the pilot the retries after a large miss passed about as often as fresh units ([expected-gain replay](../../docs/analyses/expected-gain-replay.md)). So a rule that skips likely failures gives up gains that it cannot replace.

The companion paper estimates that a threshold could skip 26% of attempts while it keeps 90% of the passes. That count treats attempts as interchangeable. In a run, an attempt is not interchangeable: its value is the coverage that its unit adds, and a failed attempt often leads to the next attempt's pass. Our replays measure that directly. They suggest that a saving per attempt overstates the saving per run, at least where the plan already puts high-value units first.

The headroom that remains lies in units that never pass. In the pilot, 19 of 53 attempts went to them. A predictor at the unit level, rather than at the attempt, aims at those attempts. The hazard model of Section *Does a unit-level hazard model close the gap?* aims at those attempts, and with Kelly's stake it saves 4 of them on this run. A run that takes each unit to its attempt limit also produces the uncensored outcomes that such a model needs.

The joint run repeats the pattern on a larger plan. Kelly on the hazard at \$1,120 saved 8.5 of the plan's 127.5 experiments, and the perfect unit-level oracle saved 16. The stop rules saved only 4, and Kelly at \$560 cost 17 more than the plan, because a low exchange rate stops before it reaches the goal. The saving remains small next to the spread of the plan's order over seeds, so the joint run supports the same conclusion as the pilot.

The data suggest that the identity of the agent is a lever. A Claude attempt in the harness costs about \$1.57 and passed 44.6% of the time. A Muse attempt, which runs without the harness, costs about \$0.03 in its priced calls and passed 9.5% to 14% of the time. This comparison is confounded, because the agents worked on different units, with different protocols and at different times. It suggests that choosing the agent for each unit may save more than choosing the unit. That claim needs a test in which the same units go to each agent.

## Limitations

- **Few runs and one model.** The replays use 53 experiments of one pilot prompt and 96 experiments of one joint run of eight prompts, all on pythia-70m. A prompt with more units that never pass would leave more headroom.
- **Simulated outcomes.** An attempt that a run never made draws its outcome from the history strata. Rules that reach untried targets rest partly on that draw.
- **Joint run and changed plan.** The joint run paused at a lowest prompt coverage of 0.296, below its 90% target. Its replay uses today's joint plan at the run's start, because the planner now excludes exhausted units. That plan leaves out two targets that the run passed and orders the targets differently, so its plan-order count (127.5) is above the run's 96.
- **Static gains.** Every rule uses the plan's gains, measured once at the start. A unit's real gain changes as other units are explained.
- **Labels from one review.** A pass is the outcome of one adversarial review under one protocol version, and the protocol changed over the data's period.
- **Confounded agent effects.** The agents worked on different units at different times, so their pass rates are not a controlled comparison.
- **Costs from records.** A record prices only its own language-model calls. The harness's session cost is a mean over the logs of one machine.
- **Few oracle draws.** Each noisy oracle ran with two draws of noise and three seeds, so its experiment counts have a wide spread.

## Conclusion

Values known before review predict which attempts on a neuron explanation will pass, with an AUC of 0.764 on held-out units, and calibration brings their Brier score over time to the base rate's. But on a real explanation run, no rule built on a prediction of the next attempt needed fewer experiments than the plan's own order, and even a perfect predictor of the next attempt needed more. Most failed attempts are steps toward a pass. The waste is in units that never pass, which make up at most about 9% of this run. A hazard model of each unit, with Kelly's stake set to the expected cost to a pass, recovered 4 of those 5 experiments on the pilot and 8.5 of 127.5 on a joint run of eight prompts. So a prediction helps when it judges a unit's whole cost, not one attempt.

## References

- Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). *Optuna: A next-generation hyperparameter optimization framework*. [arXiv:1907.10902](https://arxiv.org/abs/1907.10902).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Huang, J., Geiger, A., D'Oosterlinck, K., Wu, Z., & Potts, C. (2023). *Rigorously assessing natural language explanations of neurons*. [arXiv:2309.10312](https://arxiv.org/abs/2309.10312).
- Kelly, J. L. (1956). *A new interpretation of information rate*. Bell System Technical Journal, 35(4), 917–926. [doi:10.1002/j.1538-7305.1956.tb03809.x](https://doi.org/10.1002/j.1538-7305.1956.tb03809.x).
- Malinin, A., Prokhorenkova, L., & Ustimenko, A. (2021). *Uncertainty in gradient boosting via ensembles*. International Conference on Learning Representations. [arXiv:2006.10562](https://arxiv.org/abs/2006.10562).
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). *CatBoost: Unbiased boosting with categorical features*. [arXiv:1706.09516](https://arxiv.org/abs/1706.09516).
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence embeddings using Siamese BERT-networks*. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084).
- Vovk, V., & Petej, I. (2014). *Venn-Abers predictors*. [arXiv:1211.0025](https://arxiv.org/abs/1211.0025).
- Vovk, V., Petej, I., & Fedorova, V. (2015). *Large-scale probabilistic predictors with and without guarantees of validity*. [arXiv:1511.00213](https://arxiv.org/abs/1511.00213).
- Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). *MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers*. [arXiv:2002.10957](https://arxiv.org/abs/2002.10957).

## Appendices

### Reproduce

The predictor needs the `predict` extra, and the replays need the corpus and pythia-70m on the CPU. Every model uses seed 3960, and the replays use seeds 0 to 49.

```bash
uv sync --extra predict
R=runs; mkdir -p $R
uv run python scripts/verdict_dataset.py --wiki wiki --out $R/verdicts.jsonl
uv run python scripts/verdict_predict.py --rows $R/verdicts.jsonl --out $R/predict.json --cache $R/emb
uv run python scripts/verdict_calibration.py --rows $R/verdicts.jsonl --out $R/calibration.json
uv run python scripts/verdict_tuned.py --rows $R/verdicts.jsonl --out $R/tuned.json --trials 30
uv run python scripts/verdict_learning.py --rows $R/verdicts.jsonl --out $R/curve.json
# The replays, on the registry as it stood when the pilot began.
mkdir $R/start && git archive 9133631dc wiki | tar -x -C $R/start
python3 -c "import json;json.dump([json.loads(l) for l in open('docs/analyses/expected-gain-replay-outcomes.jsonl')],open('$R/outcomes.json','w'))"
uv run python scripts/replay_draws.py world --wiki $R/start/wiki --out $R/world.json
A="--world $R/world.json --outcomes $R/outcomes.json --wiki $R/start/wiki --until 2026-11-28T14:52:00Z"
uv run python scripts/verdict_chances.py --rows $R/verdicts.jsonl --before 2026-11-27T14:27:00Z --out $R/chances.json
uv run python scripts/replay_draws.py replay $A --seeds 50 --chances $R/chances.json \
  --skip-below 0.1 --skip-below 0.15 --skip-below 0.2 --skip-below 0.25 --skip-below 0.3 --out $R/replay-skip.json
uv run python scripts/verdict_chances.py --rows $R/verdicts.jsonl --before 2026-11-27T14:27:00Z \
  --calibrated --drift 0.1 --out $R/calibrated.json
uv run python scripts/replay_draws.py replay $A --seeds 20 --calibrated $R/calibrated.json \
  --rate 140 --rate 280 --rate 560 --rate 1120 --out $R/kelly.json
for spec in "1.0 0" "0.9 0" "0.9 1" "0.8 0" "0.8 1" "0.7 0" "0.7 1"; do set -- $spec
  uv run python scripts/verdict_oracle.py --outcomes $R/outcomes.json --auc $1 --seed $2 --out $R/oracle-$1-$2.json
  uv run python scripts/replay_draws.py replay $A --seeds 3 --calibrated $R/oracle-$1-$2.json --rate 560 \
    --variant kelly_order --variant kelly --out $R/replay-oracle-$1-$2.json
done
uv run python scripts/verdict_chances.py --rows $R/verdicts.jsonl --before 2026-11-27T14:27:00Z --eventual --out $R/eventual.json
uv run python scripts/replay_draws.py replay $A --seeds 10 --chances $R/eventual.json \
  --skip-below 0.5 --skip-below 0.7 --skip-below 0.8 --skip-below 0.9 --out $R/replay-eventual.json
# replay-oracle-eventual.json: the same replay with each pilot attempt's chance set to 0.999 when its
# unit passes at it or later, else 0.001, and --skip-below 0.5.
# The unit-level hazard model (#7959).
uv run python scripts/verdict_hazard.py check --rows $R/verdicts.jsonl --within 3 --out $R/hazard-check3.json
uv run python scripts/verdict_hazard.py check --rows $R/verdicts.jsonl --within 5 --out $R/hazard-check5.json
uv run python scripts/verdict_hazard.py joint --rows $R/verdicts.jsonl --run logs/explain-run-20261129T220746Z \
  --start 2026-11-29T22:07:44Z --out $R/hazard-joint.json
uv run python scripts/verdict_hazard.py chances --rows $R/verdicts.jsonl --before 2026-11-27T14:27:00Z --out $R/hazard.json
python3 -c "import json;d=json.load(open('$R/hazard.json'));json.dump({u:[c[0] for c in v] for u,v in d.items()},open('$R/hazard-p.json','w'))"
uv run python scripts/replay_draws.py replay $A --seeds 10 --chances $R/hazard-p.json --skip-below 0.3 \
  --skip-below 0.5 --skip-below 0.6 --skip-below 0.7 --skip-below 0.8 --out $R/replay-hazard-skip.json
uv run python scripts/replay_draws.py replay $A --seeds 10 --calibrated $R/hazard.json --rate 140 --rate 280 \
  --rate 560 --rate 1120 --variant kelly --variant kelly_order --out $R/replay-hazard-kelly.json
# The joint run (#8049), on the recorded explanations at its start (2026-11-29T22:07:44Z).
mkdir $R/joint-start && git archive 57e72bcfe wiki | tar -x -C $R/joint-start
uv run python scripts/replay_draws.py outcomes --run logs/explain-run-20261129T220746Z \
  --wiki wiki --out $R/joint-outcomes.json
uv run python scripts/replay_draws.py world --prompts docs/analyses/joint-replay-prompts.txt \
  --target 0.9 --wiki $R/joint-start/wiki --out $R/joint-world.json
uv run python scripts/verdict_hazard.py chances --rows $R/verdicts.jsonl \
  --before 2026-11-29T22:07:44Z --out $R/joint-hazard.json
python3 -c "import json;d=json.load(open('$R/joint-hazard.json'));json.dump({u:[c[0] for c in v] for u,v in d.items()},open('$R/joint-hazard-p.json','w'))"
uv run python scripts/verdict_oracle.py --outcomes $R/joint-outcomes.json --eventual \
  --out $R/joint-eventual.json
uv run python scripts/replay_draws.py replay --world $R/joint-world.json \
  --outcomes $R/joint-outcomes.json --wiki $R/joint-start/wiki --no-expected --no-first \
  --seeds 10 --chances $R/joint-eventual.json --skip-below 0.5 --out $R/replay-joint-oracle.json
uv run python scripts/replay_draws.py replay --world $R/joint-world.json \
  --outcomes $R/joint-outcomes.json --wiki $R/joint-start/wiki --no-expected --seeds 10 \
  --chances $R/joint-hazard-p.json --skip-below 0.5 --skip-below 0.7 \
  --calibrated $R/joint-hazard.json --rate 560 --rate 1120 --variant kelly \
  --out $R/replay-joint-hazard.json
uv run python scripts/verdict_results.py --runs $R --wiki wiki --out papers/verdict-prediction/results.jsonl
uv run python scripts/paper_figures.py
```

The oracle loop needs `bash`, which splits `$spec` and `$A` into words. The cost rows read the registry and the session logs, which grow, so the paper keeps the rows of 2026-11-30.

### The pilot's attempts

**Table 7.** The pilot's attempts on its targets before the replays' window ends.

| Measure | Value |
| --- | --- |
| Attempts on targets | 53 |
| Targets attempted | 22 |
| Targets that passed | 17 |
| Attempts on targets that never passed | 19 |
| Failed attempts before a target's pass | 17 |
| Targets that passed at attempt 1, 2, 3 and 5 | 6, 7, 3 and 1 |

## Addenda

### 2027-01-01

Independent CatBoost ensembles mark the verdict predictor's errors better than its virtual ensemble ([independent-verdict-ensembles](../independent-verdict-ensembles/README.md), #8225). On the same 4,400 kept attempts, the independent knowledge uncertainty raised Brier across its terciles from 0.119 to 0.199 on held-out units, against 0.148 to 0.180 for the virtual one. Its Spearman correlation with squared error rose from 0.151 to 0.363 on held-out units and from 0.273 to 0.397 on the newest 20%. The independent ensemble cost a median of 44.1 seconds per fold against 12.2 for the virtual one. Weighting the sweep ranking of pythia-70m and GPT-2 by this uncertainty sent experiments to less certain poles, but lowered the top decile's held-out pass rate from 0.491 to 0.467 and AUC from 0.736 to 0.721.
