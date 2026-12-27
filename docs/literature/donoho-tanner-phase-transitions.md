# Observed Universality of Phase Transitions in High-Dimensional Geometry

**Citation.** David L. Donoho (Department of Statistics, Stanford University) and Jared Tanner (School of Mathematics, University of Edinburgh). "Observed Universality of Phase Transitions in High-Dimensional Geometry, with Implications for Modern Data Analysis and Signal Processing". arXiv 0906.2530v1, submitted 14 June 2009. The manuscript gives the date 14 May 2009. [Paper](https://arxiv.org/abs/0906.2530). The arXiv page lists the DOI [10.1098/rsta.2009.0152](https://doi.org/10.1098/rsta.2009.0152), which is the *Philosophical Transactions of the Royal Society A* version. The issue gives it as volume 367, pages 4273–4293. We did not see the journal version, so we did not check those numbers. The arXiv text has 47 pages, so the journal version is probably shorter. The authors name an electronic supplement but give no link, and we found no code. Funding: NSF DMS 05-05303 (Donoho), and Sloan and Leverhulme Fellowships (Tanner). Mosek gave the solver licences, and the Edinburgh Compute and Data Facility ran the jobs.

**Status.** Used. `papers/compressed-sensing-units/` cites it for the sharp boundary of sparse recovery. That paper compares its own number of random keep-masks with the scale $k \ln(N/k)$, and reports that its coverage rises with no sharp step.

**Read.** On 2026-12-24, a `web-fetch` subagent (a model) read the arXiv abstract page and the HTML text of v1 in four parts. Then we extracted the arXiv PDF with `pdftotext`, and checked the scale, the trial counts, Tables 3 to 5 and the quotes below against that text. We have the source's own text for the abstract, §1 to §5 and Tables 1 to 10. We did not see the 24 figures as images, only their captions. We did not see the electronic supplement or the journal version.

## Summary

**Claim.** Some convex programs recover a sparse vector from few random linear measurements. Success changes from almost certain to almost impossible across a narrow band of sparsity. Theory predicts where that band lies for Gaussian measurement matrices. The authors show by experiment that many non-Gaussian random matrices have the band in the same place as $N$ grows. They call this weak, asymptotic, universality. At finite $N$ the ensembles differ by a small amount, so the authors reject a strict universality.

**Method.**

- **Problems.** A vector $x_0$ of length $N$ has $k$ nonzero entries. The solver sees $y = A x_0$, with $A$ of size $n \times N$, and not $x_0$. For positive vectors it minimises $\mathbf{1}' x$ subject to $y = Ax$ and $x \ge 0$. For signed vectors it minimises $\lVert x \rVert_1$ subject to $y = Ax$. A trial succeeds when the result equals $x_0$ to six digits.
- **The phase plane.** The undersampling ratio is $\delta = n/N$ and the sparsity ratio is $\rho = k/n$. The theory for Gaussian $A$ gives a curve $\rho(\delta)$, the boundary of success.
- **Matrices.** A Gaussian baseline and eight others: Bernoulli, random rows of the DCT, three ternary ensembles, random rows of a Hadamard matrix, an expander and Rademacher. With positive and signed vectors this gives 16 non-Gaussian suites.
- **Sizes and trials.** $N$ = 200, 400 and 1,600 for most ensembles, and 256 and 512 for Hadamard. $\delta$ runs from 0.1 to 0.9. For each $(N, n)$, $k$ covers the band from 5% to 95% success. Each cell has $M = 200$ trials, and the Gaussian baseline has $M = 1{,}000$.
- **Analysis.** The 50% point of success (LD50) comes from a linear spline in $\rho$. The width $w$ of the band is the distance between 10% and 90% success, scaled to a probit curve. A two-sample Z-score for proportions compares each non-Gaussian cell with the Gaussian cell. Regression models then ask how the mean Z-score shrinks with $N$.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Scale of the study | 2,948,000 optimisations over 16,984 situations, up to 200 CPUs, 6.8 CPU years |
| Gaussian signed suite, $\sqrt{N} \cdot w$ over $\delta$ = 0.2 to 0.8 and $N$ = 200 to 1,600 | 0.6240 to 0.7277 (Table 5) |
| Same suite, median of $\sqrt{N}$ (LD50 − $\rho(\delta)$) | 0.094, 0.079, 0.047 for $N$ = 200, 400, 1,600 (Table 4) |
| Same suite, median of $N$ (LD50 − $\rho(\delta)$) | 1.324, 1.581, 1.881 (Table 4) |
| Suite 19, cells with $\lvert Z \rvert < 1$, observed against expected | 101/99.67, 146/140.6, 258/267.6 for the three $N$ (Table 2) |
| Suites 3–10, F-test of a model with no extra $N$ terms | F = 0.7467, p = 0.7475 |
| Exceptional ensembles | Ternary(1/10) and the expander at small $N$ and small $\delta$, and Hadamard at $N$ = 256. Their 50% point lies below the Gaussian one |

The success rate fits a probit curve $\Phi((\rho - \rho(\delta))/w(\delta, N))$, and the authors find $w \propto N^{-1/2}$. In their words, success is "overwhelmingly likely" below $\rho(\delta) - 3w$ and "overwhelmingly unlikely" above $\rho(\delta) + 3w$. With $\sqrt{N} \cdot w$ near 0.65, the band from $-3w$ to $+3w$ is about 0.1 wide in $\rho$ at $N$ = 1,600.

## Where the claims go beyond the evidence

- **One measurement of the width.** The text measures the scaling $w \propto N^{-1/2}$ for the Gaussian signed suite only. For the other ensembles, it says that their bands have the same order of width.
- **The rate of the LD50 is not clear.** The text says that the LD50 approaches its limit "at roughly the rate 1/N". In Table 4 the offset scaled by $N$ grows from 1.324 to 1.881, so the rate is between $N^{-1/2}$ and $N^{-1}$ on these sizes.
- **No correction for multiple tests.** The study makes about 17,000 Z-tests and corrects none of them. For one exception in a t-test, the authors say that it "must be treated as unimpressive owing to multiple comparison effects". They give no intervals for the LD50 or the width, and no seeds.
- **The model was chosen on the same data.** The exponent $\gamma = 1/2$ and the shifted-LD50 model of the exceptional ensembles come from the data that they describe. The authors kept the Rademacher and Hadamard runs back to check them. Hadamard at $N$ = 256 showed the same lack of fit as the exceptional ensembles, and the shifted model described it. That is one held-out check, at one size.
- **A small inconsistency.** The conclusion says that "all but two" non-Gaussian ensembles behave alike. But §5.7 and §5.8 name three that do not at small $N$: Ternary(1/10), the expander and Hadamard.
- **One problem class, one family of algorithms.** The study covers linear programs and L1 minimisation on random matrices. The authors say that other algorithms have other transitions, and that matrices with structure, such as cyclic polytopes, break the result.

The authors state most of these limits themselves (§3.7), and they reject the strict form of their own hypothesis. That is to their credit.

## Use in this repo

**The repo already compares with it.** `papers/compressed-sensing-units/` recovers an answer's units from random keep-masks with an L1 fit. As a scale of its own, $k \ln(N/k)$ is 167, 148 and 330 masks for its three prompts. Its coverage rises smoothly from one to about ten times that scale, and reaches 0.9 on one prompt only (Table 1 there). The held-out $R^2$ of its L1 fit stays at or below 0.52. Donoho and Tanner's transition needs exact linear measurements, $y = Ax$. A mask's coverage is not a linear function of the mask. So the smooth rise fits the paper's own warning in §3.7: the boundary holds for its problem class only. The page supports that paper's reading. It gives no reason to rerun it.

**The width is the useful number.** The sharpness of the transition depends on $N$: the probit width $w$ is about $0.65/\sqrt{N}$ in $\rho$. A claim that something "fails abruptly" must say at what size. #14147 (adaptive and low-keep keep-sets) changes the keep probability. If it sees a step, it can compare the step's width with this scale.

**The issue's hunch about neuron explanations is an analogy.** The issue suggests that superposition makes neuron explanations fail abruptly as more features are active at once. The paper is about recovering a sparse vector by a convex program, not about a neuron's response. Our reading is that a link is possible. A neuron that reads a sparse code makes a measurement of it. Too many active features can stop a linear readout from separating them. `docs/literature/toy-models-of-superposition.md` reports a sharp phase change in a toy model. But that change is in how the model stores features, not in how a neuron reads them. Nothing in this repo measures a detection or fuzzing score against the number of concepts in a text. #15526 holds that test.

**Hard negatives.** The issue also asks whether dense text, which activates many features at once, makes a good hard negative for reviewers. The paper does not bear on that directly. #15526 measures it first, so that the reviewer guide changes only on evidence.
