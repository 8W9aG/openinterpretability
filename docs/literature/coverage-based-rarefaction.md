# Coverage-based rarefaction and extrapolation

**Citation.** Anne Chao (Institute of Statistics, National Tsing Hua University, Hsin-Chu, Taiwan) and Lou Jost (EcoMinga Foundation, Baños, Ecuador). "Coverage-based rarefaction and extrapolation: standardizing samples by completeness rather than size". *Ecology*, 93(12), 2012, pages 2533–2547. Received 29 October 2011, revised 7 May 2012, accepted 12 June 2012. DOI: [10.1890/11-1952.1](https://doi.org/10.1890/11-1952.1). The paper has appendices A to H, which hold its proofs, a bootstrap method and more examples. The PDF that we read does not contain them. The paper states no funding in the pages that we read.

**Status.** Used. `papers/unseen-neuron-types/` takes its sample-coverage estimator and its Chao1 estimator from this paper, and so does `docs/analyses/unseen-types.md`.

**Read.** On 2026-12-02, a model (Claude) read the whole PDF as extracted text. The PDF is the copy that the maintainer supplied on #3542. The text has the main article, the plate caption, the examples and the reference list. It does not have the figures as images, and it does not have the appendices. The model did not read Good (1953) or Chao (1984), which the paper credits for the two estimators.

## Summary

**Claim.** Compare communities at equal sample completeness, not at equal sample size. A sample of a given size can describe a poor community in full. It describes a rich community only in part. So size-based rarefaction "systematically biases the degree of differences" between richnesses. The paper joins rarefaction and extrapolation into one curve of richness against coverage.

**Method.**

- **Unit.** A species accumulation curve from a sample of individuals. Each species has a relative abundance, or more generally a detection rate. The derivations assume a random sample with replacement.
- **Coverage.** The proportion of a community's individuals that belong to species in the sample. One minus the coverage is the *coverage deficit*. The paper gives it as the probability that a new species "would be found if one individual joined the sample". It also equals the slope of the expected accumulation curve (the "slope-coverage relationship", Eqs. 3, 6 and 10).
- **Estimating coverage.** The common estimator is 1 − f₁/n, with f₁ the number of species seen once and n the sample size. The paper says that Turing discovered it (Good 1953). It adopts a form that uses f₂, the number of species seen twice: Ĉₙ = 1 − (f₁/n) · ((n − 1)f₁ / ((n − 1)f₁ + 2f₂)) (Eq. 4a).
- **Rarefaction.** An unbiased analytic formula and an unbiased algorithm give richness at a chosen coverage below the sample's own.
- **Extrapolation.** Richness is Sₒᵦₛ + f̂₀[1 − (1 − f₁/(nf̂₀ + f₁))^m*] (Eq. 7). The paper takes f̂₀ from the Chao1 estimator, which it credits to Chao (1984). For f₂ > 0 it is (n − 1)f₁² / (n · 2f₂). For f₂ = 0 it is (n − 1)f₁(f₁ − 1) / (n · 2(f₂ + 1)) (Eq. 8). It states that Chao1 is the limit of the extrapolation as m* grows.
- **Intervals.** A bootstrap method, described in Appendix C.
- **Examples.** Hypothetical communities, a butterfly example with a closed-form richness, and real data sets of trees, birds and others.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Community A (50 species), expected sample of 20 | 12 species and a coverage of 57%, so a coverage deficit of 43% (Table 1 and Eq. 2) |
| Communities A and A + B, true richness ratio 2.0, size-based sample of 20 | Expected richness 12.00 and 14.17, a ratio of 1.18. The ratio reaches 2.00 only at a sample of 2000. |
| Same, at equal coverage | Under the replication principle, A + B needs twice the sample of A, and its expected richness is then twice that of A |
| Ranking two communities, size-based | A common size of at least 476 each, 952 individuals in total |
| Ranking the same two communities, coverage-based | An expected coverage of 0.66, with 216 and 314 individuals, 530 in total. The paper says this halves the sampling effort. |
| Guideline for the reference sample | The estimated coverage should be at least 50% (Chao and Lee 1992) |
| Extrapolation range | Extrapolate "at most only up to a doubling" of the reference sample, when the goal is how much richer one community is |

## Where the claims go beyond the evidence

- **The efficiency gain comes from simulated communities.** The 476 against 216 and 314 figures are from a stated example with known abundances. The gain depends on the abundance distribution of the communities. The authors show it in examples, not in a general proof. The proofs are in the appendices, which we did not read.
- **The paper's own limits are clear and honest.** It says that the aim is to compare defined parts of communities, "not to rank communities according to their true species richnesses". It says that "there is never a guarantee that the ranking obtained will not reverse itself". It says that "the best we can do is to establish lower bounds". Readers should credit these.
- **The sampling model is simple.** The derivations take a random sample with replacement from a community whose species keep one relative abundance or detection rate each. A clustered sample breaks the model. The paper gives no test of how well the model fits.
- **The estimators need a reasonable sample.** The paper writes that the reference sample must be "reasonably large", and that coverage should be at least about 50%. It gives no bound for f₁ and f₂ that are small or zero. The two Chao1 forms differ most in that range.
- **The choice of estimator form is not argued.** The paper gives both Chao1 forms and prefers the f₂-based coverage estimator. It does not say which Chao1 form to use for a given n.

## Use in this repo

**What our paper claims from this source, and whether it matches.** `papers/unseen-neuron-types/README.md` makes five claims that rest on this source. We checked each against the text.

- **Coverage and the quote.** The paper gives the coverage deficit as the probability of finding "a new, previously unsampled species" when one individual joins the sample. This matches.
- **1 − f₁/n is the commonly used estimator, found by Turing and published by Good (1953).** The paper says "commonly used" and "originally discovered by Alan Turing (Good 1953)". This matches.
- **Chao1.** The paper gives Chao1 as f̂₀ for f₂ > 0 and for f₂ = 0 (Eq. 8), and as the limit of the extrapolation. Our f₂ = 0 form matches Eq. 8, and our f₂ > 0 form matches the form in the text.
- **Credit for Chao (1984) and Good (1953).** The paper credits both, and our paper says that we did not read them. This is honest.
- **The paper prefers the f₂-based coverage estimator (Eq. 4a).** Our paper says this, and it uses the simple form 1 − f₁/n. We use it as a choice, not as the paper's pick.

**What our paper does that the source does not.**

- **Log-normal interval.** The source gives a bootstrap interval (Appendix C). Our log-normal 95% interval on f̂₀ is our own choice. Our paper says so and makes no claim about its coverage.
- **Bias-corrected form for every sample.** Eq. 8 gives it for f₂ = 0 only. Our paper applies it to every sample and also reports the f₂ > 0 form.
- **The simple coverage estimator.** The source says that Eq. 4a "generally has smaller mean squared error". For the samples with f₁ > 0, the difference between Eq. 4a and 1 − f₁/n could be tested on our twelve model and layer samples. The paper that we have gives only the simple form. This is a small check, and the review opens no issue for it.

**Where the argument applies, and where it does not.**

- **Our samples are not communities of individuals.** The source samples individuals from a community with set abundances. Our draws are poles, each drawn once, from a finite set of poles in a model, and the kinds are categories of a provisional codebook. The assumption of random draws with replacement is close to true when a model has many poles, but the draws are not with replacement. Our paper says that the estimates depend on the codebook.
- **The coverage floor.** The guideline of 50% coverage is far below the values that we find (0.91 to 1.000). It supports using the estimators on all our samples.
- **The extrapolation limit.** The source says to extrapolate up to a doubling. We do not extrapolate, and we report Chao1 as a point estimate. A future paper that extends the draws should stay inside this range.
- **Equal-coverage comparison.** The source's main purpose is to compare communities at equal coverage. Our paper says that we do not attempt this. A comparison of the kinds of pole in two models would need it, because our samples differ in size. An open issue for it would need a protocol decision on which models to compare, so this review opens none.

**A question for the maintainer.** Should the repo compare the kinds of pole of two models at equal coverage? The source's method would give the richness of each model at one coverage, without a size effect. It needs the same codebook for both models, and it needs the appendices (bootstrap, Appendix C). This review opens no issue for it.
