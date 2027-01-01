# Uncertainty in gradient boosting via ensembles

**Citation.** Andrey Malinin (Yandex, and HSE University, Moscow), Liudmila Prokhorenkova (Yandex, HSE University, and the Moscow Institute of Physics and Technology) and Aleksei Ustimenko (Yandex, Moscow). The authors contributed equally and are listed in alphabetical order. "Uncertainty in Gradient Boosting via Ensembles". *International Conference on Learning Representations (ICLR 2021)*, as every page header says. [arXiv:2006.10562](https://arxiv.org/abs/2006.10562), version 4 of 2 April 2021. Version 1 is of 18 June 2020. The methods are in the open-source CatBoost library, and the experiments' code is at [github.com/yandex-research/GBDT-uncertainty](https://github.com/yandex-research/GBDT-uncertainty). The paper discloses no funding. Its acknowledgements thank two people for the CatBoost implementation.

**Status.** Used. `papers/verdict-prediction/` (#3960) estimates each experiment's knowledge uncertainty with CatBoost's virtual ensembles, as this paper defines them (`scripts/verdict_calibration.py`, `scripts/verdict_chances.py`).

**Read.** On 2026-12-01, a model (Claude) read the abstract page and the full text of version 4 (17 pages), extracted from the PDF. The text below comes from that extract. It covers Sections 1 to 6, the references and Appendices A to C, with Tables 1 to 7. It did not see Figures 1 to 4, only their captions and the text about them. It did not see the bold marks of the best or insignificant results in the tables, or the code.

## Summary

**Claim.** Ensembles of gradient-boosted decision trees can estimate knowledge uncertainty, the uncertainty from too little data, apart from the data's own noise. A virtual ensemble, from the iterations of one model, gives such an estimate at one model's cost, though less well than independent models.

**Method.**

- **The decomposition.** For classification, total uncertainty is the entropy of the ensemble's mean prediction. Knowledge uncertainty is the mutual information: total uncertainty less the members' mean entropy, which is the data uncertainty. For regression, the law of total variance splits the same way. The authors note that the regression split uses only the first two moments and is "not scale-invariant".
- **The ensembles.**
  - *SGB:* independent stochastic gradient boosting models with different seeds. The paper says that there are "no guarantees" that they sample the true posterior.
  - *SGLB:* stochastic gradient Langevin boosting. It adds Gaussian noise to the gradients and shrinks the model at each step, so its models sample the true posterior "asymptotically".
  - *Virtual SGLB:* every K-th iterate from the second half of one SGLB model's training is a member. In the experiments, one model of 1,000 trees gives 10 members, from every 50th tree between 501 and 1,000. The explicit ensembles have 10 models of 1,000 trees each.
- **Data.**
  - *Synthetic:* two sets, a "heart" with no training data inside it and a three-class spiral.
  - *Classification:* eight binary datasets: Adult, Amazon, Click, Internet, three KDD Cup sets and Kick.
  - *Regression:* ten UCI datasets, from Yacht (308 rows) to Year MSD (515,345 rows).
- **Measures.** The prediction rejection ratio scores error detection (100 is best and 0 is random). AUC-ROC scores out-of-domain detection. The out-of-domain sets are synthetic: an equal number of rows from another dataset, with the features normalised by the in-domain statistics.
- **Baselines.** Single SGB and SGLB models, random forests, NGBoost and deep ensembles. The last two are compared only on accuracy.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Error detection, total uncertainty (Table 1) | Ensembles barely beat single models. Adult's prediction rejection ratio is 72 for every model. Naval's is 75 to 76 single, and 81 to 82 as an ensemble. |
| Out-of-domain detection, knowledge uncertainty, classification (Table 1, AUC %, SGB ensemble / SGLB ensemble / virtual SGLB) | Adult 89, 89 and 85. Amazon 88, 74 and 67. Churn 99, 98 and 92. Upselling 97, 97 and 78. |
| The same, regression | Energy 100, 100 and 32. Concrete 92, 92 and 56. Boston 80, 80 and 49. Kin8nm 45, 45 and 45. |
| Total uncertainty for out-of-domain detection (Adult) | About 50 to 53, near chance |
| Accuracy (Table 4) | Adult negative log-likelihood 0.276 single, 0.271 SGLB ensemble |

The authors write that virtual ensembles "performed consistently worse (with one exception)" than independent ones, "explained by the presence of strong correlations between the models". On the spiral, "virtual ensembles struggle to detect out-of-domain regions and separate them from class boundaries".

## Where the claims go beyond the evidence

- **The out-of-domain data is synthetic.** The rows come from another dataset, with in-domain normalisation and categorical values drawn at random. The authors say so: "obtaining 'real' OOD examples for the datasets considered in this work is challenging". A real shift, such as a drift in time, may be harder to detect.
- **No intervals on the main results.** Table 1 has no intervals and no significance tests for the rejection ratio or the AUC. The text only marks the best value. Only Table 2 gives ± values, and the paper doesn't say how many seeds or folds lie behind Table 1.
- **Virtual ensembles are weak on continuous features.** They do well on classification sets with categorical features, but on the regression sets their AUC falls to 32 to 56. The authors give that reason themselves: categorical features "may have a noticeable effect on the diversity" of the members.
- **The posterior guarantee holds only in the limit.** Virtual ensembles "behave similarly to true ensembles in the limit (for large K and T)". At 10 members from one model of 1,000 trees, that limit is far away.
- **No calibration measure.** The paper reports negative log-likelihood and no calibration error, so it does not show whether the ensembles' probabilities are better calibrated.

## Use in this repo

- **What the repo does.** `papers/verdict-prediction/` takes 10 virtual members from one CatBoost model per fold (`posterior_sampling=True`, `virtual_ensembles_predict`). It computes the knowledge uncertainty as the mutual information, as Section 2 defines it. On the newest 20% of attempts, the Brier score rose with knowledge uncertainty. It was 0.154 in the third with the least and 0.278 in the third with the most. On held-out units the signal was weaker: 0.148, 0.149 and 0.180, with a Spearman correlation of 0.151 with the squared error.
- **The paper's caveat fits the repo's result.** The repo's features are mostly continuous scan statistics. This paper finds virtual ensembles weakest on continuous features, and reports that knowledge uncertainty is much smaller than data uncertainty. That may explain why the repo's knowledge uncertainty marked errors over time but barely on held-out units. Independent models are the remedy that the paper tests. With 10 CatBoost models of the regularised size, the cost is seconds per fold.
- **Drift is the repo's shift, not synthetic rows.** The repo's hard case is the pass rate drifting as agents and protocols change. The paper tests no shift of that kind. So the repo can't take the paper's out-of-domain AUCs as a guide for drift, and needs its own check, the time split.
- **The decomposition doesn't calibrate.** The repo calibrates with Venn–ABERS and widens each Beta for drift. The paper's measures rank inputs by uncertainty, but they don't give calibrated intervals. That's why the repo's Betas from the ensemble spread alone held the observed rate in only 3 of 10 bins over time.
- **What would change.** A test of independent CatBoost ensembles against the virtual one would show how much of the weak held-out signal comes from correlated members. The ranking of every pole (`scripts/sweep_predict.py`, #3961) could then weight its top by knowledge uncertainty, to send experiments where the model knows least. Follow-up #8225 tested both on 2027-01-01 in `papers/independent-verdict-ensembles/`. On held-out units, the independent estimate raised the Spearman correlation with squared error from 0.151 to 0.363. On the newest 20%, it raised the correlation from 0.273 to 0.397. The cost was about four times per fold. Weighting the sweep ranking sent experiments to less certain poles, but lowered the top decile's pass rate from 0.491 to 0.467.
