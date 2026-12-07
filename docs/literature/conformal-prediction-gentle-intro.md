# A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification

**Citation.** Anastasios N. Angelopoulos and Stephen Bates. "A Gentle Introduction to Conformal Prediction and Distribution-Free Uncertainty Quantification". arXiv:2107.07511, version v6, 7 December 2022 (v1 15 July 2021). [Paper](https://arxiv.org/abs/2107.07511). Code: [aangelopoulos/conformal-prediction](https://github.com/aangelopoulos/conformal-prediction), with a Jupyter notebook for each worked example. arXiv also links a [blog post and tutorial video](http://angelopoulos.ai/blog/posts/gentle-intro/). The PDF names no affiliation and no funding. arXiv gives no journal reference, so this page treats it as a preprint with no venue given.

**Mismatch.** The PDF of v6 is dated "December 8, 2022". The arXiv HTML of the same version shows "August 24, 2026", which looks like the date of the HTML build. The issue's arXiv ID, 2107.07511, is correct.

**Status.** Used. `papers/conformal-line/` and `scripts/conformal_line.py` give each VERIFIED pole a split-conformal activation line with this paper's recipe, and cite it. `docs/literature/conformal-forecasting-study.md` reviews a study of conformal methods for time series. This page does not repeat that review.

**Read.** On 2026-12-03, for this page's author, a model (Claude Opus 5.5). We read the arXiv HTML and the PDF of v6 as text. We read these parts in the source's own text: the abstract, sections 1, 1.1, 3.2 and 4.3 to 4.6, and Appendix D. We also read the end of section 7 ("Current Trends"). We read the other sections by their headings only. They are section 2 (examples of scores), 5 (worked examples), 6 (full conformal) and Appendices A to C. We did not see the figures or run the notebooks.

## Summary

**Claim.** Conformal prediction turns any heuristic score from any model into prediction sets with a guarantee. If the calibration data and the test point are exchangeable, the set contains the true label with probability at least 1 − α. The guarantee needs no model of the data. The score decides how useful the sets are.

**Method.**

- **Split conformal prediction (§1.1).** Hold out n calibration points that the model never saw. Define a score s(x, y), larger when x and y agree worse. Take q̂ as the ⌈(n+1)(1−α)⌉/n quantile of the n calibration scores. The prediction set for a new x is every y with s(x, y) ≤ q̂.
- **Theorem 1 (§1.1, after Vovk, Gammerman and Saunders).** If the calibration points and the test point are i.i.d., then P(Y_test ∈ C(X_test)) ≥ 1 − α. Appendix D adds that the theorem "also holds if the observations [satisfy] the weaker condition of exchangeability".
- **The upper bound.** Equation 1 gives coverage at most 1 − α + 1/(n+1). A footnote says that, for discrete scores, the upper bound needs a tie-breaking step. Appendix D says that the upper bound holds only when the score has no ties.
- **Calibration-set size (§3.2).** For one calibration set, coverage follows a Beta(n + 1 − l, l) law, with l = ⌊(n+1)α⌋.
- **Extensions (§4).** Conformal risk control bounds the expected value of a bounded loss that falls as the set grows (Theorem 2). Outlier detection calibrates a score on clean data, and calls a point an outlier when its score is above q̂ (Proposition 3). Weighted conformal prediction handles a known covariate shift with the likelihood ratio dP_test/dP (Theorem 3), or a drift with decaying weights (Theorem 4).

**Findings, as the source reports them.**

This is a tutorial, so its results are theorems and worked examples, not new measurements.

| Setting | Result |
| --- | --- |
| Split conformal, i.i.d. or exchangeable data | Coverage of at least 1 − α, for any score and any distribution (Theorem 1) |
| Calibration-set size | With n = 1,000, coverage is "typically between .88 and .92" at α = 0.1. The authors call 1,000 points "sufficient for most purposes" |
| Conformal risk control | Expected loss at most α, for a loss bounded by B and monotone in λ (Theorem 2) |
| Outlier detection | P(C(X_test) = outlier) ≤ α for a fresh point from the clean distribution (Proposition 3) |
| Known covariate shift | Coverage of at least 1 − α with weights from the likelihood ratio (Theorem 3) |
| Drift | Coverage of at least 1 − α − 2 Σ w̃ᵢ εᵢ, where εᵢ is the TV distance between point i and the test point (Theorem 4) |
| Weighted methods | The variance of coverage scales as 1/√n_eff, so it "can explode when n_eff is small" |

The authors write that all the methods before §4.5 "rely on Theorem 1". That theorem "assumes that the incoming test points come from the same distribution as the calibration points".

## Where the claims go beyond the evidence

**The guarantee is marginal.** It averages over calibration sets and test points. It says nothing about coverage for one kind of input. The authors say this, and §7 notes that conditional coverage is impossible in general.

**The shift methods need what is rarely known.** Theorem 3 needs the likelihood ratio between the test and calibration distributions. Theorem 4 needs the TV distances εᵢ. The authors say that "the εᵢ are never known exactly in advance", and call covariate shift "a somewhat restricted case".

**A tutorial, not a test.** The worked examples show the methods running. They do not compare methods on held-out benchmarks. `docs/literature/conformal-forecasting-study.md` covers such a comparison for time series.

**The authors state their scope.** They focus on split conformal prediction, and point to the literature for the rest. The text is clear about every assumption it uses.

## Use in this repo

**The conformal line follows the recipe.** `scripts/conformal_line.py` takes the ⌈(n+1)(1−α)⌉-th smallest of n = 1,000 calibration peaks, the paper's q̂. The score is a window's peak activation, with no label. The paper's outlier detection (§4.4) states this case most directly. A window "fires" when its peak is above q̂, and Proposition 3 bounds that rate by α. `papers/conformal-line/` cites Theorem 1 instead, which gives the same bound. Its citations of §1.1, Theorem 1 and the tie-breaking footnote match the source. For distribution shift it cites §7, which mentions shift only briefly. §4.5 and §4.6 treat it in full.

**The line's tie step is the paper's rule, read from the other side.** The review counts a probe as firing when its peak *reaches* the line. Proposition 3 calls a point an outlier only when its score is strictly above q̂. The script puts the line one floating-point step above q̂, so "reaches the line" means "strictly above q̂". So the bound holds when peaks tie, which `papers/conformal-line/` reports for many layer-0 poles.

**The paper's n = 1,000 matches the conformal line's.** By §3.2, coverage for one calibration set follows Beta(n + 1 − l, l). With n = 1,000 and α = 0.05, l = 50. The standard deviation is then about 0.007, our own calculation. The conformal line reports a median coverage of 0.950 and a lowest of 0.913 over 784 poles. Its 1,000 held-out windows give a sampling SE of about 0.007. Two sources of spread of about 0.007 each give about 0.010 together. The lowest of 784 draws then sits near 0.92, close to the 0.913 reported. That is our rough check, not a test. A comment on #6692 records it, because a spread wider than this law would show that the windows are not exchangeable.

**Exchangeability holds for corpus windows only in part.** The guarantee needs calibration and test windows that are exchangeable. The conformal line splits by window, so one document's windows can fall on both sides. #6692 asks for a split by document.

**The reviewer's probes are not exchangeable with the corpus.** The reviewer writes probes to break an explanation, so they come from another distribution on purpose. Theorem 1 then gives no bound. The paper's evidence agrees: in Qwen2.5-1.5B, 26.2% of the probes predicted quiet fired at the α = 0.05 line, five times the bound. In Pythia-70m it is 3.1%. The paper's remedy, weighted conformal prediction, needs the likelihood ratio between probe text and corpus text, which nobody knows. Adversarial probes also do not fit the covariate-shift model, because the reviewer chooses them by what the explanation says. #6552 calibrates on uncovered windows only, which changes the calibration set but not this shift.

**Conformal risk control could bound the gates, with labels the repo lacks.** Theorem 2 bounds the expected value of a monotone loss. #6551 asks whether such a bound could choose the specificity and sensitivity gates (0.80 and 0.60, `ReviewPolicy` in `openinterpretability/core/schemas.py`). A bound on false VERIFIED verdicts needs exchangeable, labelled examples of wrong explanations. The paper's theorem applies only if those labels come from the same distribution as future reviews. #6415 reviews the conformal-risk-control paper itself, and #6414 Learn then Test.

**Any change to the line or the gates changes the decision rule.** That needs a `PROTOCOL_VERSION` bump (`docs/PROTOCOL.md` §6) and the maintainer's decision. The conformal line is reported, not gated.
