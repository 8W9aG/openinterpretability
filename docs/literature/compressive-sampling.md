# An Introduction to Compressive Sampling

**Citation.** Emmanuel J. Candès (Applied and Computational Mathematics, California Institute of Technology) and Michael B. Wakin (Electrical Engineering and Computer Science, University of Michigan). "An Introduction To Compressive Sampling". *IEEE Signal Processing Magazine*, March 2008, pages 21–30. DOI [10.1109/MSP.2007.914731](https://doi.org/10.1109/MSP.2007.914731). The issue gives volume 25, number 2. The PDF shows the month and the pages but not the volume, so we did not check it. The article is a tutorial with no code or data. It gives no funding statement. Wakin's biography says that he was an NSF postdoctoral fellow at Caltech in 2006–2007.

**Status.** Planned. #14147 (adaptive and low-keep keep-sets) would use its measurement bound, its noise theorem and its reweighted L1 decoder. `papers/compressed-sensing-units/` uses the same scale, $k \ln(N/k)$, but cites Donoho and Tanner (2009) for it, not this article.

**Read.** On 2026-12-25, a model (Claude Opus 5.5) read the PDF that the maintainer attached to #5601. It read all 10 pages as page images: the text, the four figures and their captions, and the references. We did not read the cited works, such as [10], [16] and [30], that hold the proofs and the details of the examples.

## Summary

**Claim.** A signal that is sparse in some basis can be recovered from far fewer linear measurements than its length. The measurements must be incoherent with that basis, and random measurements are. Recovery uses a convex program, L1 minimisation, and it is stable when the signal is only near sparse and the data has noise.

**Method.** The article is a tutorial and survey, not a new study. It states the theory for discrete signals $f \in \mathbb{R}^n$ and gives one worked example for each main idea.

- **Sparsity.** $f = \Psi x$ for an orthonormal basis $\Psi$. The signal is $S$-sparse when $x$ has at most $S$ nonzero entries. It is compressible when the sorted magnitudes of $x$ decay quickly.
- **Coherence.** For a sensing basis $\Phi$ and a basis $\Psi$, $\mu(\Phi, \Psi) = \sqrt{n} \cdot \max_{k,j} \lvert\langle \varphi_k, \psi_j \rangle\rvert$. It lies in $[1, \sqrt{n}]$.
- **Recovery.** Of all coefficient vectors that agree with the $m$ measurements, take the one with the smallest L1 norm. With noise of size at most $\epsilon$, relax the constraint to $\lVert A\tilde{x} - y \rVert_2 \le \epsilon$.
- **The restricted isometry property (RIP).** $\delta_S$ is the smallest number such that $(1 - \delta_S)\lVert x \rVert_2^2 \le \lVert Ax \rVert_2^2 \le (1 + \delta_S)\lVert x \rVert_2^2$ for all $S$-sparse $x$. In words, every set of $S$ columns of $A$ is nearly orthogonal.
- **Random sensing matrices.** Four ensembles: random unit columns, Gaussian entries of variance $1/m$, a random projection, and symmetric Bernoulli entries $\pm 1/\sqrt{m}$ or other sub-gaussian entries.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Theorem 1: $S$-sparse $x$, $m$ measurements chosen at random from $\Phi$ | Exact recovery with overwhelming probability if $m \ge C \cdot \mu^2(\Phi, \Psi) \cdot S \cdot \log n$. It holds for nearly all sign patterns on a fixed support |
| Coherence of spikes and sinusoids | $\mu = 1$, the smallest possible |
| Coherence of noiselets against Haar, Daubechies D4 and D8 wavelets | $\sqrt{2}$, about 2.2 and about 2.9 |
| Coherence of a random orthobasis with any fixed basis | about $\sqrt{2 \log n}$, with high probability |
| Theorem 2: RIP with $\delta_{2S} < \sqrt{2} - 1$, no noise | $\lVert x^\star - x \rVert_2 \le C_0 \lVert x - x_S \rVert_1 / \sqrt{S}$. Exact for $S$-sparse $x$. The result holds with no probability |
| Theorem 3: the same, with noise of size at most $\epsilon$ | $\lVert x^\star - x \rVert_2 \le C_0 \lVert x - x_S \rVert_1 / \sqrt{S} + C_1 \epsilon$. With $\delta_{2S} = 1/4$, $C_0 \le 5.5$ and $C_1 \le 6$ |
| The four random ensembles | Obey the RIP with overwhelming probability when $m \ge C \cdot S \log(n/S)$ (eq. 13). The authors add that no matrix and no algorithm can do this with substantially fewer measurements |
| $m$ random rows of an orthobasis pair | RIP when $m \ge C \cdot S (\log n)^4$. The best known exponent is five for a failure probability $O(n^{-\beta})$ |
| Figure 1: a megapixel image, 25,000 largest wavelet coefficients kept | The difference is hardly noticeable, with 97.5% of the coefficients set to zero. 96,000 incoherent measurements recover this image perfectly |
| The "four-to-one" rule | Exact recovery needs about four incoherent samples per unknown nonzero term. The authors call it a practical rule, from many reported successes |
| Figure 2: a sparse real signal | L1 recovers it exactly from 60 complex Fourier coefficients. The L2 solution is not a reasonable approximation |
| Figure 3: $n = 512$, $m = 256$, 64-sparse, Gaussian $A$, $\lVert Ax \rVert_2 / \lVert z \rVert_2 = 5$ | $\lVert x^\star - x \rVert_2 \approx 1.3 \epsilon$ |
| Figure 4: $n = 512$, two pulses, $m = 30$ Bernoulli measurements, a Gabor dictionary about 43× overcomplete | Relative error 0.67 by L1 synthesis. With L1 analysis and four rounds of reweighting, 0.022 |

The article also surveys applications: data compression, channel coding, inverse problems such as magnetic resonance imaging, and analog-to-information converters. For the converters, it describes two designs, a nonuniform sampler and a random modulation preintegrator.

## Where the claims go beyond the evidence

- **The constants are not given.** Theorem 1 and eq. 13 hold "for some positive constant $C$", which the article does not state. So the bounds give a scale, not a number of measurements. The four-to-one rule fills that gap by experience, not by proof.
- **Two theorems had no published proof.** The authors say that Theorems 2 and 3 are "unpublished as stated" and are variations on [16]. We did not read [16].
- **One example for each idea.** Each figure is one signal and one draw of the measurements. The article reports no repeated trials, no seeds and no rate of success. Donoho and Tanner (2009) measure that rate.
- **The hardware results are a summary.** The authors say that numerical tests, "and in some cases physically", showed that the converters tolerate noise and timing errors. The article gives no data for this.
- **The model is linear.** Every result assumes $y = Ax + z$ with a fixed $A$. The article does not discuss measurements that are a nonlinear function of the signal.

The authors state some limits themselves. Theorem 1 holds for nearly all sign patterns, not all, and the $(\log n)^4$ bound is not believed to be tight. That is to their credit.

## Use in this repo

**The repo already uses the same scale.** `papers/compressed-sensing-units/` recovers an answer's units from random keep-masks with an L1 fit. It takes $k \ln(N/k)$ as "a scale of our own", which is 167, 148 and 330 masks for its three prompts. This article gives that scale as eq. 13, the bound for the RIP of Gaussian and Bernoulli matrices. The paper cites Donoho and Tanner (2009) at that point. A revision could cite this article for the scale.

**The four-to-one rule makes the gap larger.** The paper's greedy sets have 25, 22 and 38 units. Four masks per unit gives 100, 88 and 152 masks. Below 400 masks, no ranked set in the paper reached a coverage of 0.25. So the budget of masks is not what fails. This agrees with the paper's own reading: the coverage is not a linear function of the mask. Its first-order fit explains at most about half of the held-out variance.

**Theorem 3 treats that misfit as noise, and gives little.** If the variance that the fit cannot explain counts as noise $z$, the noise is about as large as the signal. In Figure 3 the signal is five times the noise. Theorem 3 bounds the error by $C_1 \epsilon$ with $C_1$ up to 6, so it promises nothing useful at the paper's level of noise. Better recovery needs a better model of the coverage, not more masks.

**Reweighted L1 is a cheap arm for #14147.** In Figure 4, four rounds of reweighting cut the relative error from 0.67 to 0.022 on one signal. Each round refits the same measurements. It puts a smaller penalty on the coefficients that it expects to be large. #14147 plans adaptive rounds that draw new masks around the units found so far. Reweighting reuses the masks already drawn, so it costs no forward passes. We put this on #14147 as a comment. It is one example, on a linear model, so it is a candidate to test, not evidence that it will help.

**The issue's link to superposition is weaker than its tag.** The issue says that the article bounds how many sparse features a layer holds, and gives the interference, about $\sqrt{k/d}$, that one neuron picks up. The article does neither. It is about acquiring a signal with measurements that one designs, not about how a model stores features. The nearest result is the RIP: any $S$ columns of a random matrix are nearly orthogonal. Another is the coherence of a random basis, about $\sqrt{2 \log n}$. Recovery also needs many measurements and a nonlinear decoder, whereas one neuron is one linear measurement. So the article is background for the superposition argument in `docs/dictionaries.md`, not its source.
