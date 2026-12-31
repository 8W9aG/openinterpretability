# The control of the false discovery rate in multiple testing under dependency

**Citation.** Yoav Benjamini and Daniel Yekutieli (School of Mathematical Sciences, Department of Statistics and Operations Research, Tel Aviv University, Israel). "The control of the false discovery rate in multiple testing under dependency". *The Annals of Statistics*, 29(4), 1165–1188, 2001. [doi:10.1214/aos/1013699998](https://doi.org/10.1214/aos/1013699998). Received February 1998, revised April 2001. Benjamini received support from the FIRST foundation of the Israeli Academy of Sciences and Humanities. The article formed part of Yekutieli's Ph.D. dissertation at Tel Aviv University under Benjamini. The paper releases no code or data beyond three worked examples from earlier studies. An X post by `@probnstat` (2026-12-19 UTC, [post](https://x.com/probnstat/status/2134300729624211650)) prompted this review.

**Status.** Planned. Open issue #12864 uses Theorem 1.3 to recount the Granger links of `papers/granger-development/` next to Benjamini–Hochberg.

**Read.** On 2026-12-27 a model read all 24 pages (1165 to 1188) verbatim from the first author's copy of the published PDF (`benjamini_yekutieli_ANNSTAT2001.pdf`). It read the title page, abstract, Sections 1 to 5, Table 1, the Appendix, the acknowledgements and the references. It also checked Table 1 and page 1183 as page images. The paper has no figures. Project Euclid blocked automated access with an anti-bot challenge. The `@probnstat` X post sits behind an X login wall, so the model read only its truncated oEmbed excerpt.

## Summary

**Claim.** The Benjamini–Hochberg (BH) step-up procedure still controls the false discovery rate (FDR) under a positive dependence condition called PRDS. Under arbitrary dependence among test statistics, dividing the BH level $q$ by the harmonic sum $\sum_{i=1}^m 1/i$ always controls the FDR.

**Method.** The paper considers $m$ simultaneous null hypotheses $H_1^0, \dots, H_m^0$, of which $m_0$ are true nulls (index set $I_0$). Let $R$ be the total rejections and $V$ the rejected true nulls. Let $Q = V/R$ when $R > 0$, and $Q = 0$ otherwise. The FDR is $E(Q)$. The BH procedure orders the p-values $p_{(1)} \le \cdots \le p_{(m)}$, finds the largest $k$ with $p_{(k)} \le (k/m) q$, and rejects $H^0_{(1)}, \dots, H^0_{(k)}$.

A set $D$ is increasing if $x \in D$ and $y \ge x$ implies $y \in D$. Test statistics $\mathbf{X}$ satisfy **Property PRDS** on $I_0$ when $P(\mathbf{X} \in D \mid X_i = x)$ never decreases with $x$. This holds for every increasing set $D$ and every $i \in I_0$. The paper proves FDR control under PRDS (Theorem 1.2) and under arbitrary dependence (Theorem 1.3). It also proves distributional cases for multivariate normal, latent-variable and multivariate-$t$ statistics. It runs no new simulation study. It illustrates the procedure on three published datasets, comparing BH with Bonferroni, Hochberg (1988) and Westfall–Young (1993) familywise error (FWE) methods at level 0.05.

**Findings, as the source reports them.**

| Result | Setting |
| --- | --- |
| $E(Q) \le (m_0/m) q$ for BH | Theorem 1.2. Test statistics are PRDS on $I_0$. Holds for discrete statistics too |
| $E(Q) \le (m_0/m) q$ for BH run at $q / \sum_{i=1}^m (1/i)$ | Theorem 1.3. Arbitrary joint distribution of test statistics |
| $E(Q) = (m_0/m) q$ for continuous independent statistics | Theorem 5.1. Inequality holds for discrete independent statistics |
| $E(Q) \le (m_0/m) q$ for composite one-sided nulls | Theorem 5.2. Independent one-sided tests stochastically smaller than the null |
| BH controls FDR for $\mathbf{X} \sim N(\boldsymbol{\mu}, \Sigma)$ if $\Sigma_{ij} \ge 0$ for all $i \in I_0, j \ne i$ | Section 3.1, Case 1. Correlations among false nulls can take any sign |
| BH controls FDR for one-sided Studentized normal $\mathbf{Y}/S$ when $q < 1/2$ | Section 3.1, Case 4. Not globally PRDS, proved separately via Remark 4.2 |
| BY beats Holm (1979) FWE once it rejects about $\log(m)/m$ of hypotheses | Section 5, p. 1183. Constant ratio reaches $(m+1) / (4\log m)$ |
| Bonferroni and Hochberg reject 2 of 18, and BH rejects 4 | Example 1.1, Paterson et al. (1993) clinical trial, $m = 18$, level 0.05 |
| Westfall–Young FWE rejects 3 of 6, and BH rejects 4 | Example 3.4, Steel & Torrie (1980) mice weights, $m = 6$, level 0.05 |
| Hochberg rejects 6 within families and 2 jointly, while BH rejects 9 in both | Example 3.5 and Table 1, Needleman et al. (1979), $m = 35$, level 0.05 |

## Where the claims go beyond the evidence

- **No worked example runs the BY adjustment.** All three empirical examples apply plain BH and assume positive dependence or Case 4. None shows how many rejections survive after dividing $q$ by $\sum_{i=1}^m 1/i$.
- **No simulation study checks power or tightness.** The paper cites earlier simulations for BH under dependence and runs none of its own. The authors warn that the harmonic factor $\sum_{i=1}^m 1/i \approx \log(m) + 1/2$ is often unneeded and too conservative. They also note that every bound stays below $q$ by $m_0/m$.
- **Two-sided and pairwise tests stay largely open.** The authors note that two-sided multivariate $t$-tests (Case 3) need stronger conditions than one-sided tests. They explicitly leave the general scope of two-sided tests and all-pairs comparisons of normal means as open problems.
- **The paper leaves out nonparametric statistics.** Section 3 studies normal and related parametric families and explicitly puts nonparametric test statistics outside the paper's scope.
- **The `@probnstat` framing overstates interpretability applicability.** The X post excerpt highlights BY for testing thousands of correlated features in neural networks. Theorem 1.3 gives valid FDR control there, but the paper never tests neural networks or high-dimensional feature correlation structures.

## Use in this repo

- **Theorem 1.3 directly backs open issue #12864.** `papers/granger-development/` applies `scripts/granger_stats.py::bh` at $q = 0.05$ over $m = 479{,}556$ ordered pairs of Pythia-70m poles, keeping 5,966 plain links and 180 conditioned links. Those p-values are not independent, because each pole appears in 692 pairs as cause and 692 as effect. They also do not clearly satisfy PRDS. The paper reports a median absolute correlation of 0.26 in early training, and signed correlations take both signs. Dividing $q$ by $\sum_{i=1}^{479{,}556} 1/i \approx 13.66$ (BY, Theorem 1.3) guarantees FDR control under any dependence. Issue #12864 already tracks recounting the paper's links with BY next to BH.
- **`tree.false_discovery` is a different quantity.** `openinterpretability/builder/registry/tree.py::false_discovery` calls `openinterpretability/core/stats.py::expected_false_discoveries`, which sums $1 - P(\text{useful})$ over VERIFIED claims. In `docs/analyses/retries.md`, that gives 22.1 expected false claims out of 522 (4.2%), or at most 26.1 (5.0%) under a union bound over retries. That is a Bayesian expected count from per-unit Beta posteriors, not a frequentist step-up rule on p-values. BY neither replaces it nor fixes dependence across correlated neurons' probe sets.
- **Compare BY against e-BH (#15947) before adding model-wide FDR control.** When testing thousands of correlated neurons with p-values, BY pays a steep harmonic factor. That factor is about 9.79 at $m = 10{,}000$ and 13.66 at $m = 479{,}556$. By contrast, e-BH (#15947) controls FDR under arbitrary dependence with no harmonic penalty when valid e-values exist. E-values also compose sequentially across follow-up and revision rounds. Converting p-values into e-values carries its own calibration cost. Any move to frequentist FDR control over registry claims should compare both once #15947 lands.
- **This review opens no new issue.** #12864 already covers adding BY counts to `papers/granger-development/`, and #15947 covers e-values and e-BH.
