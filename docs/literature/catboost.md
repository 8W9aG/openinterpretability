# CatBoost: Unbiased Boosting with Categorical Features

**Citation.** Liudmila Prokhorenkova, Gleb Gusev, Aleksandr Vorobev, Anna Veronika Dorogush and Andrey Gulin. All five are at Yandex, Moscow. Prokhorenkova and Gusev are also at the Moscow Institute of Physics and Technology. "CatBoost: unbiased boosting with categorical features". arXiv 1706.09516v5, 20 January 2019 (v1, 28 June 2017). [Paper](https://arxiv.org/abs/1706.09516). [Library](https://github.com/catboost/catboost). [Benchmark code](https://github.com/catboost/benchmarks/tree/master/quality_benchmarks). The v5 PDF's footer says "Preprint. Work in progress", and it names no venue, so we cite it as a preprint.

**Status.** Used. `papers/verdict-prediction/` and `docs/analyses/experimentability.md` train their predictors with the CatBoost library (`scripts/verdict_*.py`, `scripts/sweep_predict.py`). They pass the model, the unit's kind, the protocol, the agents, the selection and the last status as categorical features.

**Read.** The abstract page and the v5 PDF, on 2026-11-30. The arXiv page has no HTML version. We extracted the PDF's text with `pdftotext`. We read the abstract, the introduction and the conclusion in the paper's own words. We also read Section 3.2 (ordered target statistics) and Section 6 (the experiments, with Tables 2 and 3). We did not read the proofs, Sections 4 and 5 in full, or the appendices, and we did not see the figures.

## Summary

**Claim.** Every gradient-boosting implementation of the time suffers a *prediction shift*. The model's predictions on its training examples are distributed differently from its predictions on new examples. The cause is that each step relies on the targets of the training examples. The common encoding of categorical features by their target statistics has the same flaw. One principle, *ordering*, fixes both.

**Method.**

- **The problem.** In the introduction's words, a model after several boosting steps "relies on the targets of all training examples". This shifts the distribution of its prediction on a training example from that on a test example. The paper calls this "a special kind of target leakage". A target statistic, a category's mean target, can leak the target in the same way.
- **Ordered target statistics (Section 3.2).** CatBoost draws a random permutation of the training examples as an artificial time. It computes each example's target statistic from the examples before it in that order, and a test example's from all of them. Each boosting step uses another permutation, because the first examples in one order have noisy statistics.
- **Ordered boosting (Section 4).** The same principle applied to the gradients: an example's residual comes from a model that never saw its target.
- **Experiments (Section 6).** CatBoost against XGBoost and LightGBM, on nine datasets, from Adult (under 40,000 training examples) to Epsilon. Every library gets the same ordered target statistics for its categorical features. Each library is tuned on four fifths of the data and tested on the last fifth, and scored by log loss and zero-one loss.

**Findings, as the source reports them.**

| Finding | Setting |
| --- | --- |
| CatBoost has the lowest log loss and zero-one loss on all nine datasets | Table 2, tuned, ordered boosting |
| LightGBM +17% log loss and +21% zero-one loss, the largest gaps | Amazon dataset |
| Gaps of +0.04% to +0.5% log loss | Appetency, Churn and Upselling, which are not significant |
| Improvements significant at $p < 0.01$, paired one-tailed $t$-test | Every dataset but Appetency, Churn and Upselling |
| Ordered mode about 1.7 times slower than Plain mode and LightGBM | Running time on Epsilon |
| Ordered mode helps most on small datasets, such as Adult and Internet | Table 3: Plain mode's log loss is 1.1% and 3.9% higher there |

The abstract states the purpose of both techniques. They "were created to fight a prediction shift caused by a special kind of target leakage". That leakage is "present in all currently existing implementations of gradient boosting algorithms".

## Where the claims go beyond the evidence

**"All existing implementations" rests on an argument, not a survey.** The paper proves the shift for a model of plain gradient boosting, and shows its effect on nine datasets. It does not test each implementation it names.

**One split, nine datasets.** Each dataset gets one split of four fifths and one fifth. The paired $t$-test gives the significance, but the paper reports no repeats over splits or seeds in Table 2. Epsilon used default parameters, with only the number of trees tuned.

**The baselines get CatBoost's encoding.** XGBoost and LightGBM receive the ordered target statistics too. That isolates the boosting scheme, but it is not each library as its users run it.

**A preprint's numbers may move.** A footnote says that Table 2's CatBoost numbers "may slightly differ" from those in the authors' repository, which used another version.

The authors say themselves that the bias, and so Ordered mode's benefit, can depend on more than the dataset's size.

## Use in this repo

**The verdict predictor's claims hold.** `papers/verdict-prediction/README.md` says that CatBoost "encodes categorical features with ordered target statistics", and it quotes "a prediction shift caused by a special kind of target leakage". Section 3.2 describes the encoding, and the abstract has the quote word for word.

**Ordered target statistics fit the verdict predictor's features.** Its categories (the model, the protocol, the agents, the selection and the last status) take few values, and some values have few attempts. A plain mean-target encoding would let an attempt's own label shape its feature. CatBoost's ordering avoids that without a held-out split for the encoding.

**Two predictors on one question.** `papers/what-predicts-verification/` answers a close question with a YDF random forest on numeric features (`yggdrasil-decision-forests.md`), with an AUC of 0.742 on held-out poles. The verdict predictor, with CatBoost and categorical features, reports 0.764 on held-out units. The two use different rows and features, so the gap is not a test of the two libraries.

**Ordered mode matters most for small data.** The registry's attempt tables have thousands of rows, the size at which the paper finds Ordered mode most useful. The scripts don't set the boosting mode, so the library's default applies. We did not check which mode that default picks for these tables. A comparison of the two modes would be a small follow-up, if a predictor here needs more accuracy.

**No follow-up issue.** The paper bears on no protocol or code beyond these predictors.
