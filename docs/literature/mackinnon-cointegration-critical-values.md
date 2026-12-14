# Critical values for cointegration tests

**Citation.** James G. MacKinnon (Department of Economics, Queen's University, Kingston, Ontario). "Critical values for cointegration tests". Queen's Economics Department Working Paper No. 1227, dated January 2010. [AgEcon Search](https://ageconsearch.umn.edu/record/273723/files/qed_wp_1227.pdf). Working paper, no peer-reviewed venue. The text of January 1990 first appeared as UCSD Discussion Paper 90-4. It later became Chapter 13 of *Long-Run Economic Relationships* (Engle and Granger, eds., 1991). The 2010 reissue adds a foreword, small corrections and an appendix with new Tables 2 to 4. Grants from the Social Sciences and Humanities Research Council of Canada supported the work in part. The paper releases no code or data.

**Status.** Used. `scripts/granger_stats.py::adf_critical` evaluates the τc, N = 1, 5% row of Table 2. `papers/granger-development/` compares each augmented Dickey–Fuller statistic with that value.

**Read.** On 2026-12-12 a model (Claude) read all 17 pages of the PDF as text from `pdftotext`. It read the foreword, Sections 1 to 4, Table 1 and its explanation, the appendix, Tables 2 to 4 and the references. The tables came out as plain columns, and the page copies its numbers from that text. The PDF has no figures.

## Summary

**Claim.** Simulation and response-surface regressions give critical values for Dickey–Fuller (DF) and Engle–Granger (EG) tests that are much more accurate than the earlier tables. A user can compute the critical value for any sample size T from three or four coefficients.

**Method.** The tests are the DF unit-root test with no constant, a constant, or a constant and a trend (N = 1). The EG cointegration test applies a DF-type test to the residuals of a regression on N I(1) series. Section 3 defines T as "the number of observations in the unit root test regression". Each experiment draws many replications at one T and one N, and takes the 1%, 5% and 10% quantiles. A feasible GLS regression then fits each quantile as C(p) = β∞ + β₁/T + β₂/T² (equation 8). β∞ is the asymptotic critical value. The 2010 appendix adds a term β₃/T³ (equation A.1), the τctt case, and N up to 12.

**Findings, as the source reports them.**

| Result | Setting |
| --- | --- |
| 25,000 replications per experiment. 480 experiments (12 million replications) for N = 1 | Original paper, Section 3. T from 18 to 500 |
| 200,000 replications per experiment, 500 experiments at each of 30 values of T | Appendix. T from 20 to 1,400, usually 15,000 observations per surface |
| τc, N = 1, 5%: β∞ = −2.86154 (s.e. 0.000068), β₁ = −2.8903, β₂ = −4.234, β₃ = −40.040 | Table 2 |
| No-trend DF, N = 1, 5%: β∞ = −2.8621 (s.e. 0.0011), β₁ = −2.738, β₂ = −8.36 | Table 1, the 1990 estimate of the same case |
| The standard errors of β∞ are smaller than in Table 1 by factors of about 15 to 20 | Appendix |
| Few if any 1% critical values in Table 1 are off by as much as 0.01. 5% and 10% values are very unlikely to be off by that much | Section 3 |
| τct, N = 5, T = 100, 5%: −4.89111 from Table 3, against −4.8914 from Table 1 | Appendix, worked example |

## Where the claims go beyond the evidence

- **The reported standard errors are too small.** They are conditional on the form of the response surface. The author says this himself: minor changes in the form moved β∞ by up to twice its standard error, so he suggests doubling them.
- **The values assume IID normal errors.** The appendix says the values are "strictly valid only under the assumption that the errors are IID normal". Section 2 says that heteroskedasticity and serial correlation leave the asymptotic distributions unchanged. The paper simulates no lag-augmented (ADF) test. So for an ADF test at a finite T, the tables are an approximation that the paper doesn't measure.
- **The constant case needs no drift.** Section 2 notes that the no-trend DF statistic has the Dickey–Fuller distribution only when the process has no drift (α₁ = 0). With drift, the statistic is asymptotically N(0, 1).
- **Small T is the weak point.** The response surfaces dropped T = 18, and sometimes T = 20 or 25, when they fit badly.

## Use in this repo

- **`adf_critical` copies the correct row.** `scripts/granger_stats.py::adf_critical` returns −2.86154 − 2.8903/n − 4.234/n² − 40.040/n³. Each coefficient matches the τc, N = 1, 5% row of Table 2. `adf_stat` fits a constant and no trend, so τc is the correct case. `tests/test_granger_development.py::test_adf_critical_is_mackinnons_five_percent_value` checks the formula.
- **The repo uses the series length as T, not the regression's observations.** `scripts/granger_development.py` calls `adf_critical(n)` with n = 142, the length of the series of differences. MacKinnon's T is the number of observations in the test regression. `adf_stat` drops the first 4 differences for its lags, so T is 137 for the differences and 138 for the levels. The critical value changes from −2.88212 to −2.88288 or −2.88272. A recount with those values gives the same counts as the paper: 691 of 693 series of differences pass, and 230 series of levels pass. The nearest statistic of a series of differences is 0.15 from the critical value. #12880 corrects the function and the paper's text "for the length of the series".
- **The Granger paper's other claims match the source.** It says "MacKinnon (2010)'s 5% critical value", and the citation's title, series and number match the PDF. Its loss statistic of −9.09 against "−2.88" holds at either T.
- **The IID-normal limit applies to the Granger series.** The series of peak strengths come from one training run, with a shared change early in training. Their errors are not IID normal. The Dickey–Fuller test is only a screen there: every pole stays in the Granger test whether it passes or fails. So the limit doesn't change a result.
- **No p-values come from this paper.** The repo uses only the 5% critical value. MacKinnon (1996) gives P values for the same tests, and the repo doesn't need them now.
