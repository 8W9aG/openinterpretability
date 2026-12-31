# Controlling the false discovery rate

**Citation.** Yoav Benjamini and Yosef Hochberg (Tel Aviv University, Israel). "Controlling the false discovery rate: a practical and powerful approach to multiple testing". *Journal of the Royal Statistical Society, Series B (Methodological)*, 57(1), 289–300, 1995. [doi:10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x). Received January 1993, revised March 1994. The paper has no code or data beyond its worked example. The acknowledgements thank J. P. Shaffer and J. W. Tukey for comments, Yetty Varon for the simulation programs, and Yechezkel Kling for a tighter proof of Theorem 1. The paper gives no funding.

**Status.** Used. `scripts/granger_stats.py::bh` implements the paper's procedure (1). `papers/granger-development/` uses it at q = 0.05 to keep its links, and cites this paper.

**Read.** On 2026-12-12 a model (Claude) read all twelve pages, 289 to 300, as page images. The source was a JSTOR scan on the first author's web page, with no text layer. It read the summary, Sections 1 to 5, Table 1, Figure 1, the acknowledgements, Appendix A and the references. The publisher's page gave only the abstract. The formulas on this page are copied from the scan by eye. Figure 1's curves were read by eye, so this page uses only the numbers in the text.

## Summary

**Claim.** When many hypotheses are tested, the familywise error rate (FWER) is often too strict a target. The paper proposes the false discovery rate (FDR), the expected share of false rejections among the rejections. A simple step-wise procedure controls it for independent test statistics, with much more power than FWER methods.

**Method.** Of m null hypotheses, m₀ are true. R hypotheses are rejected, and V of them are true nulls. Let Q = V/R, with Q = 0 when R = 0. The FDR is Q_e = E(Q) (Section 2.1). The paper proves two properties:

1. When all nulls are true, FDR equals FWER. So control of the FDR controls the FWER in the weak sense.
2. When m₀ < m, FDR ≤ FWER. So a procedure that controls the FDR only can reject more.

The procedure (1) orders the p-values P₍₁₎ ≤ … ≤ P₍ₘ₎. It finds the largest k for which P₍ₖ₎ ≤ (k/m) q\*, and it rejects H₍₁₎ to H₍ₖ₎. A simulation (Section 4) compares its power with Bonferroni and with Hochberg's (1988) FWER procedure. It uses z-tests of m independent normal means, m = 4 to 64, with 0% to 75% true nulls. The non-null means sit at L/4, L/2, 3L/4 and L, with L = 5 or 10, in three spreads. Each setting has 20,000 repetitions.

**Findings, as the source reports them.**

| Result | Setting |
| --- | --- |
| E(Q) ≤ (m₀/m) q\* ≤ q\* | Theorem 1 and its lemma. Independent test statistics, any configuration of false nulls. The lemma needs only the true-null p-values to be independent |
| The procedure is the solution of: choose α to maximise r(α), subject to αm/r(α) ≤ q\* | Theorem 2 |
| It rejects at least as many hypotheses as Hochberg's method in every sample | Section 3.1. The ratio of the two methods' constants reaches 4m/(m + 1)² at i = (m + 1)/2 |
| Bonferroni and Hochberg reject 3 of 15, and the FDR procedure rejects 4 | Section 3.2, 15 p-values from Neuhaus et al. (1992), q\* = 0.05. The fourth is mortality, p = 0.0095 ≤ 0.013 |
| Power 0.42 (Bonferroni) against 0.65 (FDR) | 32 hypotheses, equally spread from 1.25 to 5, none true |
| Power 0.62 against 0.70 | 4 hypotheses, half of them true |
| The FDR method's power is uniformly larger than the other two methods' | All settings of Figure 1. The advantage grows with m and with the number of non-null hypotheses |
| Standard errors of the power are about 0.0008–0.0016 | Section 4.1 |
| E(V/m₀) is 0.0132, 0.0063, 0.0033, 0.0017 and 0.0009 | m₀ = m = 4, 8, 16, 32 and 64. Closer to q\*/m₀ than to q\* |

## Where the claims go beyond the evidence

- **The proof needs independence.** Theorem 1 holds for independent test statistics, and the paper proves nothing for dependent ones. The summary states this limit. The paper doesn't say how far the procedure fails under dependence.
- **The simulation tests only the easy case.** Its test statistics are independent, unit-variance normals, with m at most 64. So it shows power, not robustness. The paper says that the shared normal deviates correlate the methods' estimates, and that this makes comparisons more precise.
- **"Practical" rests on one example.** The Neuhaus et al. family is the only real data, and the paper chose it to show the gain.
- **The paper calls procedure (1) "step-down".** It describes the procedure as starting from P₍ₘ₎ and moving to smaller p-values. Later work calls this order step-up. The procedure is the same. Only the name differs from the modern use.

## Use in this repo

- **`bh()` matches procedure (1).** `scripts/granger_stats.py::bh` sorts the p-values and finds the largest rank k with p₍ₖ₎ ≤ q k/m. It then rejects ranks 1 to k. On the paper's 15 p-values at q = 0.05 it rejects 4, as Section 3.2 does, and Bonferroni rejects 3. It leaves NaN p-values out of m. Those are pairs with no test, so a smaller m is correct for them. `tests/test_granger_development.py::test_bh_keeps_the_largest_rank_under_its_line` tests these cases.
- **The Granger paper describes the work correctly.** It calls the FDR "the expected share of false rejections among all rejections". That is E(V/R) with Q = 0 when R = 0. It applies the procedure over all 479,556 ordered pairs at once, with q = 0.05.
- **The Granger p-values aren't independent.** Each pole is the cause in 692 pairs and the effect in 692. The Granger paper also reports a shared change in early training. There, the median absolute correlation between two poles' differences is 0.26. So Theorem 1 doesn't apply as it stands. The paper's nulls show that the number of links (5,966) is far beyond chance, with at most 22 in any null draw. They don't bound the share of false links. The paper's own *Limitations* already says that the nulls don't show that each link is real. #12864 recounts the links with a procedure that holds under any dependence, and adds the assumption to the paper.
- **The site's false discovery estimate is a different quantity.** `openinterpretability/builder/registry/tree.py::false_discovery` sums 1 − P(useful) over the VERIFIED claims. That is a Bayesian expected number of false claims. It applies no procedure from this paper, and this paper doesn't bear on it.
