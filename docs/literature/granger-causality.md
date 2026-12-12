# Investigating causal relations by econometric models and cross-spectral methods

**Citation.** C. W. J. Granger (The University of Nottingham). "Investigating causal relations by econometric models and cross-spectral methods". *Econometrica*, 37(3), 424–438, 1969. [doi:10.2307/1912791](https://doi.org/10.2307/1912791). The paper has no code or data. It gives no funding statement in the text that we read. JSTOR's cover page dates the issue August 1969, but the header of page 424 says "(July, 1969)".

**Status.** Used. `papers/granger-development/` cites it for its definition of causality and for its conditioned tests. `scripts/granger_stats.py` and `scripts/granger_development.py` run the test that follows from the definition.

**Read.** On 2026-12-11 a model (Claude) read all fifteen pages, 424 to 438, as the text layer of a JSTOR scan (#12755). The scan came from an open course page at mimuw.edu.pl, because the publisher and JSTOR pages refused automated access. We have the source's own words for all seven sections and the references. The text layer garbles most equations, and cuts off some lines at the right margin. So this page quotes the definitions and the prose, and not the spectral formulas. The paper has no figures.

## Summary

**Claim.** Causality between two time series can be defined by prediction, and the definition can be tested. When there is feedback, the cross spectrum of the two series is the sum of two parts, one for each direction of causality. From each part one can measure the strength and the lag of that direction.

**Method.** Definitions and proofs, with constructed models and no data. Let U_t be all the information in the universe up to time t − 1. Let σ²(X|U) be the error variance of the best least-squares predictor of X_t from it. The four definitions (Section 4) are:

1. **Causality.** "If σ²(X|U) < σ²(X|U − Y), we say that Y is causing X." That is, X_t is better predicted with all the information than with all the information except Y.
2. **Feedback.** X causes Y and Y causes X.
3. **Instantaneous causality.** The current value of X is better predicted when the current value of Y is included.
4. **Causality lag.** The smallest k such that leaving out Y's values from lag k onward makes the prediction worse than leaving them out from lag k + 1.

The definitions assume stationary series. The paper then makes them testable in three steps. It replaces U by a set D of relevant series. It uses linear predictors. It measures the prediction by its error variance. So "causality" means "linear causality in mean with respect to a specified set D" in the rest of the paper. Section 5 proves the results for a two-variable linear model with lagged terms (5.1), and with instantaneous terms (5.2). Section 6 extends them to three variables with the partial cross spectrum.

**Findings, as the source reports them.**

| Result | Setting |
| --- | --- |
| With D = {X, Y}, Y causes X if σ²(X\|X̄) > σ²(X\|X̄, Ȳ), where X̄ and Ȳ are the past values | Section 4, page 429 |
| "If relevant data has not been included in this set, then spurious causality could arise." A third series Z that causes both X and Y can make X and Y appear to cause each other | Section 4, page 429. The paper compares this with spurious correlation |
| A simple causal mechanism "can appear to be a feedback mechanism" when the sampling period is too long to show the details of causality | Section 3, page 427, from Granger (1963) and Granger and Hatanaka (1964) |
| If Y causes X with lag 1 but the data are sampled every 2 time units, the definitions show instantaneous causality that is not real | Section 4, page 430 |
| X_t = A_{t−1} + ε_t, Y_t = A_t + η_t, Z_t = A_t + γ_t: within (X, Y), Y causes X. Within (X, Y, Z), neither does. The paradox goes when A is in the set | Section 4, pages 430–431. Two noisy readings of one driver, read at different delays |
| A purely deterministic series cannot be said to have any cause other than its own past | Section 4, page 430 |
| In the model (5.1), Y causes X exactly when some lag coefficient b_j is not zero. Then the error variance of X with past Y is smaller than with past X alone | Section 5, pages 431 and 436, proved with the formula (5.11) for the error variance of a prediction from the past |
| The cross spectrum is C₁(ω) + C₂(ω). C₂ vanishes when Y does not cause X, and C₁ when X does not cause Y | Equation 5.7, page 433 |
| In X_t = bY_{t−1} + ε_t, Y_t = cX_{t−2} + η_t, the plain coherence and phase are "of little use". The causality phases give lags of 2 and 1, which are correct | Equation 5.8, page 434 |
| With instantaneous causality, "the measures of causal strength and phase lag will lose their meaning" | Equations 5.9–5.10, page 435 |
| For three variables, the parts of the plain cross spectrum can't be linked with causalities. The parts of the partial cross spectrum can | Section 6, pages 437–438 |

The paper doesn't give a statistical test or an estimator. Its conclusion says: "Hopefully, the problem of estimating the causal cross spectra will be discussed in a later publication."

## Where the claims go beyond the evidence

- **"Testable" definitions, but no test.** The paper calls its definitions testable. But it gives no test statistic, no distribution and no estimator. The F-test on lagged regressions, which most work now calls "the Granger test", came later. The paper says itself that estimation is left for later.
- **No data.** Every example is a constructed model. The paper shows that the decomposition gives the right lags in one model with known coefficients. It doesn't show that the measures can be estimated from a series of finite length.
- **The causes of instantaneous causality are suggested, not shown.** The abstract says the problem "often arises" from slow recording or from missing variables. The paper shows one constructed case of the first. It gives no count of how often either happens.
- **The restrictions are the author's own.** The paper says that the linear predictor and the variance criterion are choices, and that another criterion could give another answer. It says that nonstationary series take it "further away from testable definitions", and leaves them. It says that the results are relative to the set D.

## Use in this repo

- **The two claims that our paper makes about this source hold.** `papers/granger-development/README.md` says that a series causes another when it improves the other's prediction beyond the other's own past. That is the definition with D = {X, Y}, on page 429. The paper also says that a third series that drives both can make two series appear to cause each other. That is the warning on the same page. Our paper calls the method "Granger's test (Granger, 1969)". The name is the usual one, but the F-test itself isn't in this source. Our paper doesn't say that it is.
- **The conditioned tests are Granger's own remedy.** Granger resolves spurious causality "by widening the set of data within which causality is defined". `scripts/granger_development.py` does this: it adds the loss and the mean of the other poles to D. Of 5,966 links, 158 survive both drivers. That is the result that Granger's warning predicts when one shared driver causes most of the links.
- **Granger's paradox is a precedent for our paper's reading.** Our Discussion suggests that each pole follows one shared change at its own delay. So poles with short delays predict poles with long delays. Granger's example on pages 430–431 is this case. It has two noisy readings of A at different delays, and the earlier reading appears to cause the later one. Our paper could cite this example for its reading. #12824 asks for this.
- **The sampling caveat is stronger than our paper says.** Our Limitations say that an order faster than 1,000 steps can't be seen. Granger says more: a sampling interval that is too long can make one-way causality appear as feedback. It can also make a lagged effect appear as instantaneous causality. Our paper reports links in both directions between layers 0 and 5, and it tests no instantaneous causality. #12824 asks for the count of two-way pairs and the correlation of the differences at lag 0.
- **Stationarity holds for each series, but maybe not for the relation.** The paper tests the first differences, and 691 of 693 pass the Dickey–Fuller test. But Granger says that, for nonstationary series, causality can change over time (page 429). Our own results show this: 5,966 links over all 142 differences, and 6 from step 16,000. So the full-window test averages two regimes. The late-window test separates them. The early window has only 15 differences, too few for the test.
- **The cross-spectral part isn't used.** The repo doesn't estimate causality coherence or phase. With 142 points and a regime change, spectral estimates would be poor. We don't plan to use them.
