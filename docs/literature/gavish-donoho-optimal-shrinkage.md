# Optimal Shrinkage of Singular Values

**Citation.** Matan Gavish (School of Computer Science and Engineering, Hebrew University of Jerusalem) and David L. Donoho (Department of Statistics, Stanford University). "Optimal Shrinkage of Singular Values". *IEEE Transactions on Information Theory*, volume 63, issue 4, pages 2137–2152 (April 2017, DOI `10.1109/tit.2017.2653801`). Preprint: [arXiv:1405.7511](https://arxiv.org/abs/1405.7511) [math.ST], version 3 of 15 May 2016 (v1: 29 May 2014, v2: 31 May 2014). Crossref metadata matches the journal, volume, issue, pages and year that our papers cite. The arXiv page lists no journal reference or publisher DOI. The paper cites a MATLAB supplement at [purl.stanford.edu/kv623gt2817](http://purl.stanford.edu/kv623gt2817), which we did not read. Funding in arXiv v3: NSF DMS-0906812 (ARRA) and a William R. and Sara Hart Kimball Stanford Graduate Fellowship. Crossref adds NSF-DMS-1418362, NSF-DMS-1407813 and Israel Science Foundation 1523/16.

**Status.** Planned. Open issue #16312 (`papers/spectral-cut-narrow/`) applies the paper's Frobenius-loss optimal shrinker to fine-tune weight changes. `papers/spectral-cut-keep/` (#7491) uses the companion hard-threshold paper (`gavish-donoho-hard-threshold.md`) and names smooth shrinkage as untested work. No code, skill or protocol on `main` implements the smooth shrinker yet.

**Read.** On 2027-01-02 a `web-fetch` subagent read the arXiv abstract page, the full LaTeX source of version 3 (`arxiv.tex`, 2,232 lines) and Crossref metadata. It read these for this page's author, a model. We have the source's own text for Sections 1 through 9, Theorem 1, Lemmas 1 through 15, the figure captions and the references. We did not see the plotted `.eps` figures, the paywalled IEEE PDF or the MATLAB code supplement.

## Summary

**Claim.** To denoise a low-rank matrix in additive white noise under an orthogonally invariant loss, every univariate singular-value rule has a unique asymptotically optimal shrinker. That shrinker depends on the loss and beats optimal hard and soft thresholding. Under squared Frobenius loss on square matrices, it cuts worst-case asymptotic MSE from $3r$ (hard) and $6r$ (soft) to $2r$.

**Method.**

- **Model.** Observe $Y_n = X_n + Z_n/\sqrt{n} \in \mathbb{R}^{m_n \times n}$ with $m_n \le n$ and aspect ratio $m_n/n \to \beta \in (0, 1]$. The signal $X_n$ is of fixed rank $r > 0$ with distinct positive singular values $x_1 > \dots > x_r > 0$. The noise entries are i.i.d. with zero mean, unit variance and finite fourth moment. Main proofs assume $Z_n$ is orthogonally invariant. Section 7.2 relaxes that assumption when $X_n$'s singular vectors are independent Haar-uniform orthogonal matrices.
- **Estimator class.** Apply a univariate map $\eta : [0, \infty) \to [0, \infty)$ to the singular values of $Y_n = \sum_{i=1}^{m_n} y_i \mathbf{v}_i \tilde{\mathbf{v}}_i'$. This gives $\hat{X}_\eta(Y_n) = \sum_{i=1}^{m_n} \eta(y_i) \mathbf{v}_i \tilde{\mathbf{v}}_i'$. A *conservative* shrinker vanishes on $[0, 1 + \sqrt{\beta} + \varepsilon]$ for some $\varepsilon > 0$.
- **Losses.** Orthogonally invariant, sum-decomposable or max-decomposable losses: squared Frobenius ($L^{\mathrm{fro}}$), operator norm ($L^{\mathrm{op}}$), nuclear norm ($L^{\mathrm{nuc}}$) and Schatten-$p$ norms ($0 < p \le \infty$).
- **Frobenius shrinker.** For $y \ge 1 + \sqrt{\beta}$, Eq. (4) gives
  $$\eta^*(y) = \frac{1}{y}\sqrt{(y^2 - \beta - 1)^2 - 4\beta},$$
  and $\eta^*(y) = 0$ for $y \le 1 + \sqrt{\beta}$. For square matrices ($\beta = 1$), $\eta^*(y) = \sqrt{(y^2 - 4)_+}$.
- **Operator and nuclear shrinkers.** For operator norm (Eq. 6), $\eta^*(y) = x(y) = \frac{1}{\sqrt{2}}\sqrt{y^2 - \beta - 1 + \sqrt{(y^2 - \beta - 1)^2 - 4\beta}}$ for $y \ge 1 + \sqrt{\beta}$, and $0$ below. For nuclear norm (Eq. 7), $\eta^*(y) = \frac{1}{x^2 y}(x^4 - \beta - \sqrt{\beta} x y)$ when $x^4 \ge \beta + \sqrt{\beta} x y$, with $x = x(y)$, and $0$ below.
- **Unknown noise.** For $Y = X + \sigma Z$, rescale $\eta^*$ by $\sqrt{n}\hat{\sigma}(Y)$ (Eq. 34). Estimate $\sigma$ from the median singular value $y_{\text{med}}$ and the Marchenko–Pastur median $\mu_\beta$ as $\hat{\sigma}(Y) = y_{\text{med}} / \sqrt{n\mu_\beta}$ (Eq. 32).
- **Baselines and simulations.** Compares against truncated SVD, optimal hard thresholding ($\lambda_*(\beta)$), optimal soft thresholding ($s_*(\beta) = 1 + \sqrt{\beta}$) and the zero shrinker. Section 8 runs 50 Monte Carlo iterations at $(n, r) \in \{(20, 1), (100, 1), (50, 2), (50, 4)\}$ across Gaussian, Uniform and Student-$t_6$ noise. A second study runs a $20 \times 20$ brute-force test with 10 draws.

**Findings, as the source reports them.**

| Result | Setting | Value |
| --- | --- | --- |
| Bulk edge $\beta_+$ and detection edge | $Y_n = X_n + Z_n/\sqrt{n}$, $\beta \in (0, 1]$ | $\beta_+ = 1 + \sqrt{\beta}$. Signal threshold $x \ge \beta^{1/4}$ |
| Optimal Frobenius shrinker $\eta^*(y)$ | $y \ge 1 + \sqrt{\beta}$ (Eq. 4) | $\frac{1}{y}\sqrt{(y^2 - \beta - 1)^2 - 4\beta}$ ($\sqrt{(y^2 - 4)_+}$ at $\beta = 1$) |
| Optimal Frobenius shrinker, general $\sigma$ | Square $n \times n$, $Y = X + \sigma Z$ (Abstract) | $\sqrt{y^2 - 4n\sigma^2}$ for $y \ge 2\sqrt{n}\sigma$, else $0$ |
| Worst-case asymptotic MSE, natural scale | $\beta = 1$, rank $r$ (Section 1.1) | Optimal shrinker $2r$, optimal hard $3r$, optimal soft $6r$ |
| Worst-case asymptotic MSE, general $\sigma$ | Square $n \times n$, rank $r$ (Abstract) | Optimal shrinker $2nr\sigma^2$, hard $3nr\sigma^2$, soft $6nr\sigma^2$ |
| Unknown-noise estimator $\hat{\sigma}(Y)$ | $Y = X + \sigma Z$ (Eq. 32, Lemma 15) | $y_{\text{med}} / \sqrt{n\mu_\beta}$ (consistent a.s.) |
| Schatten-$p$ numerical grid | Section 6, $\beta \in \{1, 0.25\}$ | 200 grid points. $p = 10{,}000$ matches $p = \infty$ visually |
| Finite-sample low-rank regime | Section 8, 50 Monte Carlo runs | Asymptotics hold qualitatively when $r/m \le 0.1$ |
| Brute-force empirical test | Section 8, $20 \times 20$, $r = 1$, Gaussian, 10 draws | Empirical optimum matches Frobenius, operator and nuclear formulas |

## Where the claims go beyond the evidence

- **Strict white-noise, fixed-rank and invariance assumptions.** The proofs assume i.i.d. zero-mean, unit-variance noise with finite fourth moment, fixed rank $r \ll m, n$ and orthogonal invariance (or Haar-random signal vectors). Correlated noise, heavy-tailed entries and rank that grows with width lie outside the theory. The authors state these assumptions explicitly.
- **Theorem 1 does not strictly cover the Frobenius or operator shrinkers.** Theorem 1 proves optimality only among *conservative* shrinkers that vanish up to $1 + \sqrt{\beta} + \varepsilon$ for some $\varepsilon > 0$. Only the nuclear shrinker satisfies that condition. Both Frobenius and operator shrinkers vanish only up to $1 + \sqrt{\beta}$ ($\varepsilon = 0$). Extending the proof to $\varepsilon = 0$ needs Gaussian noise and a Lipschitz loss. The authors defer that proof to a companion paper.
- **No numerical tables and thin simulation statistics.** The paper reports no quantitative tables of simulation error. Section 8 runs 50 Monte Carlo iterations in Study 1 and 10 draws in Study 2, with no random seeds, confidence intervals or error bars.
- **Open problems left unresolved.** The authors note that closed-form shrinkers for general Schatten-$p$ norms, extensions to Ky-Fan norms and an analytical formula for the Marchenko–Pastur median $\mu_\beta$ remain open.
- **Typos in the arXiv v3 TeX source.** Section 5.3 prints a `+` sign instead of `-` in the restated nuclear-norm shrinker and cites the operator-norm equation label. Section 7.1 writes the Marchenko–Pastur median integral with $\beta_\pm = 1 \pm \sqrt{\beta}$ and denominator $2\pi t$. That omits the squares $(1 \pm \sqrt{\beta})^2$ and the $1/\beta$ factor. The Figure 7a and 7b captions swap the labels of $\hat{X}_{\lambda_*}$ and $\hat{X}_{s_*}$. We could not check whether the paywalled IEEE PDF fixes these typos.

## Use in this repo

- **Both formulas and the venue citation for #16312 check out.** The Frobenius shrinker planned in #16312 ($\eta(y) = \sqrt{(y^2 - \beta - 1)^2 - 4\beta}/y$ for $y \ge 1 + \sqrt{\beta}$, else $0$) matches Eq. (4) of `arXiv:1405.7511v3` verbatim. Scaling by $c = \sqrt{n}\hat{\sigma}(Y) = y_{\text{med}}/\sqrt{\mu_\beta}$ matches Eqs. (32) and (34). Crossref also matches the IEEE citation (`63(4), 2137–2152`, 2017, DOI `10.1109/tit.2017.2653801`).
- **Our Marchenko–Pastur median code avoids the source's integral typo.** `scripts/spectral_cut_math.py` (`mp_cdf` and `mp_median`) integrates the exact Marchenko–Pastur density on $[(1-\sqrt{\beta})^2, (1+\sqrt{\beta})^2]$ with the $1/(\pi\beta)$ factor and 60 bisection steps. It does not reproduce the missing squares or missing $1/\beta$ factor in Section 7.1 of `arxiv.tex`.
- **Smooth shrinkage cuts at a lower edge than DG-Hard.** DG-Hard (`papers/spectral-cut-keep/`, `gavish-donoho-hard-threshold.md`) zeroes every singular value below $\lambda_*(\beta)$, which sits 15–40% above the bulk edge $1 + \sqrt{\beta}$. The Frobenius shrinker zeroes only below $1 + \sqrt{\beta}$ and damps values above it smoothly. On a heavy-tailed weight update whose singular values sit well above the bulk, smooth shrinkage keeps more directions than DG-Hard. It also barely moves large spikes. Early #16312 results fit this on Qwen2.5-0.5B SST-2 fine-tunes. Across three seeds, smooth shrinkage keeps 395, 388 and 371 of 475 explanations, matching DG-Hard (393, 388, 367) and the raw fine-tune (394, 387, 370).
- **Optimality is for Frobenius reconstruction, not explanation survival.** As with `gavish-donoho-hard-threshold.md`, the shrinker minimises squared matrix error under i.i.d. white noise. It does not target neuron activation drift or downstream loss. The paper also derives an operator-norm shrinker (Eq. 6) and a nuclear-norm shrinker (Eq. 7). The nuclear-norm shrinker sets a higher threshold than $1 + \sqrt{\beta}$ and damps large spikes more strongly. That matches #16312's finding that stronger cuts recover more explanations. We do not open a new issue while #16312 stays open. We note these checks on #16312 instead.
- **No units, explanations or probes.** This is a random-matrix and mathematical statistics paper. It studies no neural network, single neuron, explanation or probe. Its null is the generalized quarter-circle (Marchenko–Pastur) bulk, which also informs #3552 alongside `spectral-catastrophic-forgetting.md`.
