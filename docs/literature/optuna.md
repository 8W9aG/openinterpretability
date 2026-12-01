# Optuna: a next-generation hyperparameter optimization framework

**Citation.** Takuya Akiba, Shotaro Sano, Toshihiko Yanase, Takeru Ohta and Masanori Koyama, all of Preferred Networks, Inc. "Optuna: A Next-generation Hyperparameter Optimization Framework". [arXiv:1907.10902](https://arxiv.org/abs/1907.10902), one version, of 25 July 2019. The arXiv comment says "Accepted at KDD 2019 Applied Data Science track". The PDF itself is the preprint: its header reads "Preprint, compiled July 26, 2019", and it names no venue. The code is at [github.com/pfnet/optuna](https://github.com/pfnet/optuna/), under the MIT licence. The paper states no funding. Its acknowledgement thanks nine people for feedback.

**Status.** Used. `scripts/verdict_tuned.py` tunes CatBoost with Optuna's TPE sampler for `papers/verdict-prediction/` (#3960).

**Read.** On 2026-12-01, a model (Claude) read the whole PDF from its extracted text. That covers Sections 1 to 7, Tables 1 and 2, every caption, the references and Algorithm 1. It checked Algorithm 1 against a rendered image, because the text extract garbles two symbols. It read Figures 8 to 12 only as images, so their counts below the text's own numbers are estimates. It did not read the system diagram, Figure 6, beyond its caption.

## Summary

**Claim.** A hyperparameter search works better when the objective's code builds its own search space as it runs ("define-by-run"). Efficient sampling, pruning of bad trials and easy distribution make such a search fast and practical.

**Method.**

- **The define-by-run API.** The objective function receives "a living trial object", and calls such as `trial.suggest_int` build the search space inside ordinary Python code. A parameter can then depend on another's value.
- **Samplers.** The paper separates independent sampling, such as TPE, from relational sampling, such as CMA-ES and Gaussian-process Bayesian optimisation. Optuna can infer which parameters occur together from independent samples, and then use a relational sampler. The benchmark uses "TPE for the first 40 steps and … CMA-ES for the rest."
- **Pruning.** A trial reports intermediate values, and a variant of asynchronous successive halving stops it early. At each rung, a trial goes on only if it ranks in the top 1/η of the trials at that step. The variant keeps no snapshots, so a pruned trial never comes back.
- **Storage.** Workers share the trials through a storage back end: memory by default, or a relational database such as SQLite. More workers need only the same study name and storage URL.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| 56 black-box test functions, 80 trials, 30 repeats, a Mann-Whitney test at α = 0.0005 (Section 5.1) | TPE+CMA-ES is worse than random search in 1 of 56 cases, Hyperopt in 1, SMAC3 in 3 and GPyOpt in 34 |
| The same, time per study (Figure 10) | GPyOpt "required twenty times longer" than the others |
| A small AlexNet on SVHN, one P100 GPU, 4 hours, 40 repeats (Section 5.2) | Without pruning, TPE ran 35.8 trials per study and random search 36.0. With pruning, TPE ran 1,278.6 trials, of which 1,271.5 were pruned. |
| RocksDB, 34 of over 100 parameters (Section 6) | 372 s with the default settings, against 30 s with the tuned ones. In 4 hours, pruning tried 937 settings against 39 without it. |

## Where the claims go beyond the evidence

- **The benchmark tests TPE and CMA-ES together.** Section 5.1 tests only the mixture. It never compares Optuna's TPE alone with Hyperopt's TPE. Against Hyperopt, more than half the cases in Figure 9 show no significant difference, by our reading of the bars.
- **The pruning results have no spread.** Section 5.2 repeats each study 40 times but reports only means, with no intervals or tests. "Significantly outperforms Median pruning" has no test behind it.
- **An unclear test.** The paper names a "Paired Mann-Whitney U test". The Mann-Whitney test is unpaired, and the paired test would be the Wilcoxon signed-rank test. The paper doesn't say what it paired.
- **No seeds and no noisy objectives.** The paper reports no seeds. It doesn't test an objective whose value is noisy, such as a validation score on a small set.
- **The applications have one run each.** They compare only with defaults or presets.

The authors state some limits themselves. GPyOpt finds better values in 34 of 56 cases, and they advise a Gaussian-process method when each evaluation is costly. They also note that more workers help a sequential sampler such as TPE less than one might expect.

## Use in this repo

- **What the repo does.** `scripts/verdict_tuned.py` runs 30 Optuna trials per fold, with `TPESampler(seed=3960)`, on an inner split by unit. Each trial tunes CatBoost's depth, learning rate, L2 regularisation, random strength, bagging temperature and border count, and minimises the inner log loss. CatBoost's own early stopping sets the iterations. The repo sets the sampler and its seed itself, so its result doesn't depend on Optuna's default, which the paper never names.
- **The paper's budget matches ours, but not its noise.** Thirty trials is close to the paper's 36 unpruned trials. But our objective is noisy. The inner split holds only a few hundred units, so two trials can differ by noise alone. The paper says nothing about noisy objectives. That may be why the tuned model ranked no better than the fixed one (AUC 0.755 against 0.764 on held-out units). It drifted less over time, with a Brier score of 0.190 against 0.207 on the newest 20%.
- **Pruning wouldn't save much here.** Each trial is one CatBoost fit of seconds, with early stopping already inside it. The paper's large savings come from long trials, such as networks that train for minutes.
- **What would change.** Repeated inner splits per trial would reduce the objective's noise, and the paper's mixture of TPE then CMA-ES could be tested against TPE alone. Neither is worth a follow-up issue on its own. The tuning didn't change the paper's main result, and its cost is small.
