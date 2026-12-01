# Venn–Abers Predictors

**Citation.** Vladimir Vovk and Ivan Petej. The PDF gives only their email addresses, one at rhul.ac.uk, and no affiliations. "Venn–Abers Predictors". arXiv 1211.0025v2, 21 June 2014 (v1, 31 October 2012). [Paper](https://arxiv.org/abs/1211.0025). A footnote says it is "To appear in the Proceedings of UAI 2014". Vovk was partly supported by EPSRC (grant EP/K033344/1). The experiments used R's `isoreg`. No code is linked.

**Status.** Used. `papers/verdict-prediction/` calibrates its predictor of which attempts pass with the inductive form of this method (`scripts/verdict_calibration.py`). That form comes from Vovk et al. (2015), which #7966 reviews.

**Read.** The abstract page and the v2 PDF, on 2026-11-30. We extracted the PDF's text with `pdftotext`. We read the abstract, the introduction and the conclusion in the paper's own words. We also read the definition of validity with Theorem 1 (Section 2) and the definition with Algorithm 1 (Section 3). The merge of two probabilities (Section 4) and Table 1 (Section 5) were read too. We did not read the proofs in full, Table 2, or the description of the simplified method, and we did not see the figures.

## Summary

**Claim.** Venn predictors give two probabilities for a binary label, and under i.i.d. data they are well calibrated by construction. Venn–Abers predictors are Venn predictors built on isotonic regression, so they inherit that guarantee. In tests they calibrate a scoring classifier better than direct isotonic regression does.

**Method.**

- **Validity (Theorem 1).** A prediction $P$ is *perfectly calibrated* for a label $Y$ if $E(Y \mid P) = P$. For i.i.d. observations, a Venn predictor's output $(P_0, P_1)$ has "a selector $S$ such that $P_S$ is perfectly calibrated". The proof takes $S := Y$. In the paper's own gloss, "at least one of the two probabilities output by the Venn predictor is perfectly calibrated".
- **The Venn–Abers predictor (Algorithm 1).** For each label $y \in \{0, 1\}$, add the test object with label $y$ to the training sequence. Train the scoring classifier on it, and fit the isotonic calibrator to the scores and labels. That calibrator's value at the test object is $p_y$. Proposition 1 shows that the result is a Venn predictor, so Theorem 1 applies.
- **One probability from two (Section 4).** Under log loss, the prediction with the least worst-case regret is
  $$
  p = \frac{p_1}{1 - p_0 + p_1}.
  $$
  Under square loss it is $p = p_1 + p_0^2/2 - p_1^2/2$. Lemma 2 shows that neither gives 0 or 1.
- **Experiments (Section 5).** Six Weka classifiers (J48, J48 with bagging, logistic regression, naive Bayes, neural networks and SVM with Platt scaling) on nine binary UCI datasets. Each classifier's own probability is compared with three calibrations: direct isotonic regression (DIR), Venn–Abers (VA) and simplified Venn–Abers (SVA). The scores are log loss and square loss.

**Findings, as the source reports them.**

| Finding | Setting |
| --- | --- |
| DIR's log loss is infinite on every dataset | Table 1, all six classifiers |
| J48's own log loss is infinite on every dataset, and VA's is 0.134 to 0.662 | Table 1 |
| Naive Bayes on Hepatitis: 0.936 alone, 0.365 with VA | Table 1, log loss |
| SVA has the best log loss on seven of nine datasets | Introduction's summary of the results |

The authors don't recommend that the two probabilities be merged into one in practice. In their words, "the size of a multiprobabilistic prediction carries valuable information about the uncertainty of the prediction". The merge is there to compare methods under the usual loss functions.

## Where the claims go beyond the evidence

**Small datasets, one tool.** Nine UCI datasets and six Weka classifiers. The paper reports no repeats, intervals or tests for Table 1. Its conclusion says that the results "suggest" that the method "can potentially lead to better calibrated" predictions, which is as strong as the data allow.

**The guarantee picks the calibrated probability with the label.** Theorem 1 proves that some selector makes one of $p_0$ and $p_1$ calibrated, and the selector is the true label. So no rule known in advance names the calibrated one. The paper says so itself: when the two are close, "we expect them (or, say, their average) to be well calibrated". That is an expectation, not a theorem.

**The simplified method's standing is unread here.** It does best in the experiments. We did not read its description, so this page doesn't say whether the paper proves it a Venn predictor.

## Use in this repo

**The verdict paper's three claims hold.** `papers/verdict-prediction/README.md` attributes three things to this work. Each matches the source:

- "fit isotonic regression twice, with the test object labelled 0 and 1" is Algorithm 1. The full method also retrains the scoring classifier for each label, and the inductive form that the paper uses doesn't (Vovk et al., 2015).
- "one of the two probabilities is perfectly calibrated" is the paper's own gloss of Theorem 1. Only the true label picks which one.
- "$p = p_1/(1 - p_0 + p_1)$ minimises the worst-case regret under log loss" is Equation (10).

**What the guarantee covers here.** The guarantee needs i.i.d. data. The verdict paper reports that calibration is good on held-out units, where its expected calibration error falls from 0.036 to 0.016. On the newest 20% of attempts it is worse: 0.179 raw, and 0.108 with Venn–Abers. That fits this paper. Attempts drawn later, under newer agents and protocols, aren't exchangeable with the older ones. So the guarantee doesn't hold for them, though the method still helps.

**The interval is information we discard.** The verdict paper merges $[p_0, p_1]$ into one probability, as this paper's Section 4 does for comparison. The authors advise keeping the interval as a measure of uncertainty. A wide interval marks an attempt whose chance the calibration set can't pin down. The verdict paper already measures uncertainty with virtual ensembles, so the interval's width is a second measure that it could report alongside them.

**No follow-up issue.** The method is used as intended, and the interval's width is a small extension that belongs to the verdict paper's own work.
