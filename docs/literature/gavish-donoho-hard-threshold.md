# The Optimal Hard Threshold for Singular Values is 4/√3

**Citation.** Matan Gavish and David L. Donoho (Department of Statistics, Stanford University). Gavish's biography also notes collaboration with Yale University's Applied Mathematics program. "The Optimal Hard Threshold for Singular Values is $4/\sqrt{3}$". [arXiv:1305.5870](https://arxiv.org/abs/1305.5870) [stat.ME], version 3 of 4 June 2014 (v1: 24 May 2013, v2: 13 November 2013). The arXiv page lists no journal reference or publisher DOI. The TeX source uses the `IEEEtran` journal class with a commented-out header for *IEEE Transactions on Information Theory, To Appear*. An external search gives volume 60, issue 8, pages 5040–5053 (August 2014, DOI `10.1109/TIT.2014.2323359`). We didn't check that against the published PDF. The paper cites a MATLAB code supplement at [purl.stanford.edu/vg705qn9070](http://purl.stanford.edu/vg705qn9070), which we didn't read. Funding: NSF DMS 0906812 (ARRA) and a William R. and Sara Hart Kimball Stanford Graduate Fellowship. A note added in proof credits P. Perry's PhD thesis with an equivalent threshold.

**Status.** Used. `papers/spectral-cut-keep/` (#7491) applies this paper's exact unknown-noise optimal hard threshold $\omega(\beta) y_{\text{med}}$ (DG-Hard) to all 197 in-scope weight matrices of Qwen2.5-1.5B's base-to-instruct update (`scripts/spectral_cut_keep.py`). Open issue #3552 also plans to fit the Marchenko–Pastur bulk edge on weight matrices, where this paper's median noise estimator is one candidate. No skill or protocol on `main` depends on the paper yet.

**Read.** On 2026-12-29 a `web-fetch` subagent read the arXiv abstract page and the full LaTeX source of version 3 (`arxiv.tex`, 2,514 lines) for this page's author, a model. We have the source's own text for Sections I to VIII, the proofs, Tables I to IV and the references. We also read the captions of Figures 1 to 7. We didn't see the plotted figures, the published IEEE PDF or the MATLAB supplement.

## Summary

**Claim.** To recover a low-rank matrix from additive white noise under squared Frobenius error, cutting at the Marchenko–Pastur bulk edge is asymptotically suboptimal. A single higher hard threshold dominates all other hard thresholds and oracle truncated SVD asymptotically. For square matrices it is $4/\sqrt{3} \approx 2.3094$ times $\sqrt{n}\sigma$, or about $2.858$ times the median singular value when $\sigma$ is unknown.

**Method.**

- **Model.** Observe $Y_n = X_n + Z_n/\sqrt{n} \in \mathbb{R}^{m_n \times n}$ with $m_n \le n$ and aspect ratio $m_n/n \to \beta \in (0, 1]$. The signal $X_n$ has a fixed rank $r$ and fixed positive singular values $(x_1, \dots, x_r)$. The noise entries are i.i.d. with zero mean, unit variance and finite fourth moment. The main proofs assume $Z_n$ is orthogonally invariant. Section VI drops that assumption if $X_n$'s singular vectors are Haar-uniform random.
- **Loss.** Asymptotic mean squared error (AMSE): the almost-sure limit of $\|\hat{X}(Y_n) - X_n\|_F^2$ as $n \to \infty$. For general $Y = X + \sigma Z$, thresholds scale by $\sqrt{n}\sigma$ and MSE scales by $n\sigma^2$.
- **Known noise.** Keep observed singular values $y_i \ge \tau_* = \lambda_*(\beta)\sqrt{n}\sigma$, where
  $$\lambda_*(\beta) = \sqrt{2(\beta + 1) + \frac{8\beta}{(\beta + 1) + \sqrt{\beta^2 + 14\beta + 1}}}.$$
- **Unknown noise.** Estimate $\sigma$ from the empirical median singular value $y_{\text{med}}$ and the Marchenko–Pastur median $\mu_\beta$ as $\hat{\sigma} = y_{\text{med}}/\sqrt{n\mu_\beta}$. This gives $\hat{\tau}_* = \omega(\beta) y_{\text{med}}$ with $\omega(\beta) = \lambda_*(\beta)/\sqrt{\mu_\beta}$, which achieves the same AMSE asymptotically (Lemma 5).
- **Baselines.** The paper compares arbitrary hard thresholds $\lambda > 1 + \sqrt{\beta}$ (including the bulk edge $\lambda \to 1 + \sqrt{\beta}$) and Chatterjee's USVT ($\lambda = 2.02$). It also compares oracle-rank truncated SVD (TSVD), optimal soft thresholding (SVST, $s_* = 1 + \sqrt{\beta}$) and the optimal smooth shrinker ($\hat{X}_{\text{opt}}$).
- **Finite-sample check (Section VII).** Monte Carlo runs use 50 draws of $Z$ per point, paired across estimators, at $\beta = 1$. They compare empirical MSE against AMSE for four noise laws: Gaussian, Rademacher ($\pm 1$), uniform and Student's $t$ with 6 degrees of freedom.

**Findings, as the source reports them.**

| Result | Setting | Value |
| --- | --- | --- |
| Optimal threshold $\lambda_*(1)$, known $\sigma$ | Square ($\beta = 1$, Theorem 1) | $4/\sqrt{3} \approx 2.3094$ (vs. bulk edge $2$) |
| Optimal factor $\omega(1)$, unknown $\sigma$ | Square ($\beta = 1$, Table IV) | $2.8582$ (text rounds to $2.858$) |
| Selected $\lambda_*(\beta)$ / $\omega(\beta)$ | Tables I and IV | $\beta = 0.05$: $1.5066$ / $1.5194$. $\beta = 0.25$: $1.7580$ / $1.8371$. $\beta = 0.50$: $1.9786$ / $2.1711$. $\beta = 0.75$: $2.1561$ / $2.5011$ |
| Polynomial fit to $\omega(\beta)$ | $0.001 < \beta \le 1$ (Eq. 5) | $0.56\beta^3 - 0.95\beta^2 + 1.82\beta + 1.43$, max error $\le 0.02$ |
| Gap above bulk edge $1 + \sqrt{\beta}$ | Section I-A | $15\text{–}20\%$ higher for $\beta > 0.2$, up to $\sim 40\%$ as $\beta \to 0$ |
| Least favorable signal $x_*(\lambda_*)$ | Square ($\beta = 1$, Eq. 10) | $\sqrt{3}$ (the cut drops signals in $(1, \sqrt{3})$ even above bulk edge $2$) |
| Worst-case AMSE, rank $r$ | $\beta = 1$, $Y = X + Z/\sqrt{n}$ (Table II) | Optimal shrinker $2r$, optimal SVHT $3r$, USVT $4.26r$, TSVD $5r$, SVST $6r$ |
| Worst-case AMSE, nuclear norm $\le \xi$ | $\beta = 1$, constant $C$ in $C\xi$ (Table III) | Optimal shrinker $1$, SVST $1.38$, optimal SVHT $\sqrt{3} \approx 1.73$, USVT $3.70$, TSVD $5$ |
| Bulk-edge penalty | $\beta = 1$, $x_i$ barely above $1$ | Keeping $y_i$ near $2$ gives $\sim 5\times$ the AMSE of dropping it |
| Low/moderate SNR gain | Against TSVD and other rules (Section I) | $30\%\text{–}80\%$ lower AMSE |

## Where the claims go beyond the evidence

- **Strict white-noise and fixed-rank assumptions.** The theorems require i.i.d. zero-mean, unit-variance noise with finite fourth moment, plus orthogonal invariance (or Haar-random signal vectors) and fixed rank $r \ll n$. Real matrices with correlated noise, heavy tails or growing rank lie outside the proof. The authors note that non-white models such as stochastic block models are outside scope.
- **Hard thresholding is not the best singular-value estimator.** Tables II and III show that optimal hard thresholding ($3r$ for rank $r$, $1.73\xi$ for nuclear norm) loses to the optimal smooth shrinker $\hat{X}_{\text{opt}}$. The smooth shrinker reaches $2r$ and $1\xi$. At low SNR ($x = \sqrt{3}$), soft thresholding also beats it ($2.38r$ against $3r$).
- **Frobenius error only.** Optimality holds only for squared Frobenius loss. The cut drops any real singular value between $1 + \sqrt{\beta}$ and $\lambda_*(\beta)$ because its rotated singular vectors hurt Frobenius MSE. That happens even though the value is asymptotically guaranteed to be non-null signal.
- **Finite-sample breakdown and no rates.** The authors state that AMSE breaks down when $r/n$ is nontrivial (such as $n = 50, r = 4$). It also breaks down when $\lambda$ sits near the bulk edge $1 + \sqrt{\beta}$, where Tracy–Widom fluctuations matter. They leave convergence rates and exact bulk-edge thresholding ($\lambda = 1 + \sqrt{\beta}$) outside scope.
- **Thin simulation statistics.** Section VII uses 50 Monte Carlo draws per point with no seeds, standard errors, intervals or tests. The text lists Uniform on $[-0.5, 0.5]$ as a unit-variance law, though that interval has variance $1/12$.
- **Minor errors in the v3 TeX source.** The MATLAB snippet in Section I-D writes `diag(Y)` for `diag(D)` and drops a closing parenthesis. Section IV-B writes "intersect at $\lambda \approx 0.55$" for $\beta \approx 0.55$. Section III-E's Marchenko–Pastur median integral omits the $1/\beta$ factor. Theorem 5 has no formal proof in Section V.

## Use in this repo

- **This paper is the formula behind #7491 and [`spectral-unforgetting.md`](spectral-unforgetting.md).** Abro and Tahir's DG-Hard keeps singular values of a fine-tune weight change $\Delta = W_{\text{ft}} - W_{\text{base}}$ above $\omega(\beta) y_{\text{med}}$. Issue #7491 runs DG-Hard on Qwen2.5-1.5B's instruct change (`papers/spectral-cut-keep/`). This paper's proof shows two limits of that cut. First, the cut drops real signal spikes between $1 + \sqrt{\beta}$ and $\lambda_*(\beta)$ (15–40% higher) to cut Frobenius error, not downstream loss. Second, if a weight change is heavy-tailed or has rank that grows with width, both the white-noise assumption and fixed-rank AMSE fail.
- **Smooth shrinkage beats hard thresholding in the paper's own model.** Gavish and Donoho prove that optimal smooth shrinkage ($\eta_{\text{opt}}(y) = \sqrt{(y^2 - 4)_+}$ for square matrices) cuts worst-case AMSE from $3r$ to $2r$. Neither `spectral-unforgetting.md` nor #7491 tests smooth shrinkage. Whether to test smooth shrinkage on explanations depends on whether #7491 finds that DG-Hard helps. We don't open a follow-up issue yet.
- **Separate the noise estimator from the threshold in #3552.** [`spectral-catastrophic-forgetting.md`](spectral-catastrophic-forgetting.md) uses this paper's median estimator $\hat{\sigma} = y_{\text{med}}/\sqrt{n\mu_\beta}$ to place the Marchenko–Pastur bulk edge $(1 + \sqrt{\beta})\sqrt{n}\hat{\sigma}$ on trained weights. It does not use the higher hard threshold $\omega(\beta) y_{\text{med}}$. Issue #3552 asks whether VERIFIED neurons load more on out-of-bulk modes. Using $\omega(\beta) y_{\text{med}}$ there would misclassify true spikes in $(1 + \sqrt{\beta}, \lambda_*(\beta))$ as bulk. Because trained weights are also heavy-tailed, #3552's shuffled-entry null (shared with [`anti-grokking-weightwatcher.md`](anti-grokking-weightwatcher.md)) stays necessary beside the median estimator.
- **A general lesson on null edges.** A central finding of this paper is that crossing the white-noise bulk edge $1 + \sqrt{\beta}$ does not mean keeping the component helps recovery. Noise still rotates the direction. That distinction matches our own separation between detecting a non-random effect and showing that a unit's explanation or edit is useful.
- **No units, explanations or probes.** This is a random-matrix and statistics paper. It studies no neural network, neuron, explanation or probe.
