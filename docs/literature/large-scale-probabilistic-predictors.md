# Large-Scale Probabilistic Predictors With and Without Guarantees of Validity

**Citation.** Vladimir Vovk, Ivan Petej and Valentina Fedorova. "Large-scale probabilistic predictors with and without guarantees of validity". arXiv 1511.00213v2, 13 November 2015 (v1, 1 November 2015). [Paper](https://arxiv.org/abs/1511.00213). The PDF's own title differs: "Large-scale probabilistic prediction with and without validity guarantees". It is Working Paper #13 of the On-line Compression Modelling Project (alrw.net). It says that "The conference version of this paper is to appear in Advances in Neural Information Processing Systems 28, 2015". Vovk was partly supported by EPSRC (grant EP/K033344/1) and AFOSR. No code is linked.

**Status.** Used. `papers/verdict-prediction/` calibrates its predictor with this paper's inductive Venn–Abers predictor (`scripts/verdict_calibration.py`). The method it builds on is reviewed in `venn-abers-predictors.md`.

**Read.** The abstract page and the v2 PDF, on 2026-11-30. We extracted the PDF's text with `pdftotext`. We read the abstract and the introduction in the paper's own words. We also read the definition of IVAPs with Propositions 1 and 2 (Section 2), and CVAPs (Section 3). We also read the merge (Section 4), the setup of the experiments on the Adult data set (Section 6) and the conclusion. We did not read the proofs, Section 5, or the other data sets. We did not see the figures, which hold most of the results.

## Summary

**Claim.** Two efficient forms of Venn–Abers prediction turn any scoring algorithm into a probabilistic predictor. The inductive form (IVAP) is perfectly calibrated under i.i.d. data. The cross-validated form (CVAP) gives up that guarantee, but does better than Platt's method and isotonic regression in experiments.

**Method.**

- **IVAP (Section 2).** Split the training set into a *proper training set* and a *calibration set*. Train the scoring algorithm once, on the proper training set, and score the calibration objects. For a test object with score $s$, fit isotonic regression to the calibration scores and labels with $(s, 0)$ added. Fit it again with $(s, 1)$ added. The two fits at $s$ give $(p_0, p_1)$, and $p_0 < p_1$.
- **Validity (Proposition 1).** For i.i.d. observations, "There is a selector $S$ such that $P_S$ is perfectly calibrated for $Y$".
- **Cost (Proposition 2).** With $k$ calibration objects, the prediction rule takes $O(k \log k)$ time to build, and $O(\log k)$ for each test object.
- **CVAP (Section 3).** Split the training set into $K$ folds, and run one IVAP with each fold as its calibration set. Then merge the $K$ pairs as
  $$
  p = \frac{\mathrm{GM}(p_1)}{\mathrm{GM}(1 - p_0) + \mathrm{GM}(p_1)},
  $$
  where GM is the geometric mean. For $K = 1$ this is the minimax merge of one pair under log loss (Section 4).
- **Experiments (Section 6).** Six Weka algorithms on the UCI Adult data set (32,561 training and 16,281 test observations), and on other data sets. The methods are IVAP, CVAP, Platt's method and isotonic regression, scored by mean log loss and mean Brier loss.

**Findings, as the text reports them.**

| Finding | Setting |
| --- | --- |
| "The CVAP lines tend to be at the bottom in all plots" | Adult, both losses, across the proper-training-to-calibration ratios |
| Isotonic regression often has an infinite log loss | Adult, log loss |
| CVAPs "consistently outperform the two existing methods" | The introduction's summary of Section 6 |
| Calibrating on the training set itself sometimes does well, and sometimes very badly | J48 with bagging |

Most of the numbers are in figures, which we did not see.

## Where the claims go beyond the evidence

**CVAP has no guarantee.** The paper says itself that CVAPs lose perfect calibration. Its evidence that they keep it is that "the experimental results reported in this paper suggest that it is inherited".

**Results in figures, without intervals.** The comparisons are plotted lines on one train and test split of each data set. The text gives no intervals, repeats or tests.

**Weka's classic algorithms only.** The underlying algorithms are J48, J48 with bagging, logistic regression, naive Bayes, neural networks and SVM. Gradient boosting, which this repo uses, is not among them.

**The interval is not studied.** The conclusion says so itself. The distance between $p_0$ and $p_1$ "provides information about the reliability of the merged probability prediction", and using it is left to further work.

## Use in this repo

**The verdict paper's claim holds.** `papers/verdict-prediction/README.md` says "Vovk et al. (2015) define the inductive form that we use". Section 2 defines IVAPs. The verdict paper calibrates on 20% of each fold's training units, which is the paper's calibration set. The model is trained on the rest, its proper training set.

**IVAP keeps the guarantee, and CVAP the best results.** The verdict paper uses IVAP, with one calibration set of 20%. The paper's experiments favour CVAP, which uses every training example for calibration once. A CVAP over the verdict predictor's folds could lower its losses, but it would give up the guarantee. Under the registry's drift over time the guarantee doesn't hold anyway: the newest attempts aren't exchangeable with the older ones. So the trade costs little here.

**A split by unit fits the guarantee.** The verdict paper picks its calibration units at random within each fold. The guarantee needs the calibration set and the test object to be exchangeable. Grouping by unit keeps one unit's attempts on one side of the split, which is the closest the registry's data come to that.

**No follow-up issue.** The method is used as defined. CVAP and the interval's width are small extensions of the verdict paper's own calibration, and the Venn–Abers page names the interval too.
