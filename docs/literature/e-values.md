# E-values for sequential hypothesis testing and FDR control

## Citation

Probability and Statistics (@probnstat), [X post](https://x.com/probnstat/status/2134266123113898355), 19 December 2026. The title above follows issue #15947.

- Aaditya Ramdas (Carnegie Mellon), Peter Grünwald (CWI), Vladimir Vovk (Royal Holloway) and Glenn Shafer (Rutgers).
  [Game-Theoretic Statistics and Safe Anytime-Valid Inference](https://arxiv.org/abs/2210.01948v2), version 2, 17 June 2023, *Statistical Science* (2023).
  The survey links to [confseq](https://github.com/gostevehoward/confseq). I found no funding statement in this version.
- Ruodu Wang (Waterloo) and Aaditya Ramdas (Carnegie Mellon).
  [False discovery rate control with e-values](https://arxiv.org/abs/2009.02824v5), version 5, 15 December 2021, *Journal of the Royal Statistical Society, Series B* (2022).
  The title page says 16 December. NSERC and NSF supported the work. I found no code or data link for the simulations.

## Status

**Not applicable.** Our review gates give no bound on the chance that a false claim passes the next review. The registry has no valid e-value for each claim.

## Read

On 28 December 2026 a model subagent extracted both PDFs as text, including tables and appendices.
I checked the rules and Table 2(a) in that text. I did not inspect the plots.
Only the issue summary was available for the X post. The results below come from the papers.

## Summary

**Claim.** A test can control the chance of a false alarm even when the analyst can stop at any round.
A separate rule controls the expected fraction of false discoveries across many tests, even when they depend on each other.

**Method.** An e-value is a nonnegative measure of evidence with mean at most one under every distribution in the null hypothesis.
For the same null, a weighted average keeps that bound if the weights are nonnegative, sum to one and the analyst fixes them in advance.
Linearity of expectation needs no independence.

For a product, start at one. Each new factor must have conditional mean at most one under the null given the history so far.
The product then forms a nonnegative supermartingale. By Ville's inequality, the chance it ever reaches $1/\alpha$ under the null is at most $\alpha$.
Ramdas and colleagues give these rules in §2.

For a family of $m$ tests, base e-BH ranks e-values from largest to smallest.
At target $q$, take the largest rank $k$ with $E_{(k)} \ge m/(qk)$.
Reject the first $k$ nulls, or none if no rank qualifies.
With $m_0$ true nulls, Wang and Ramdas bound the false discovery rate (FDR) by $q m_0/m$ under arbitrary dependence (Theorem 2).

**Findings.** Wang and Ramdas simulate 500 independent arms with lognormal observations, a budget of 50 pulls per arm on average and mean signal one.
They expect a quarter of arms to have a signal. Table 2(a) gives means over 500 trials at a 5% target.

| Rule | True discoveries | False discoveries as a share of discoveries |
| --- | ---: | ---: |
| e-BH | 73.2 | 1.58% |
| Benjamini and Hochberg (BH) | 75.3 | 2.13% |
| Benjamini and Yekutieli (BY) | 70.4 | 0.31% |
| Compliant BH (cBH) | 70.8 | 0.36% |

## Where the claims go beyond the evidence

- **Power depends on the experiment.** e-BH finds more signals than BY here. The authors show cases where BY wins in Appendix A. Table 2 gives no seed or intervals.
- **An observed rate below 5% proves no guarantee.** The authors warn that adaptive sampling can invalidate ordinary BH even with independent arms.
- **Dependence across tests differs from dependence over time.** Theorem 2 allows dependent inputs. It does not justify multiplying marginal e-values from successive rounds.

## Use in this repo

- **Keep the claim fixed for `confirm`.** Under [protocol §4](../PROTOCOL.md), version 0.12 requires at least two passes and a strict majority for new claims.
  Suppose the null bounds the chance of passing each new probe set by one half, given all previous choices and results.
  A factor of two on a pass and zero on a failure then has conditional mean at most one.
  Two passes give four, short of the threshold of 20 at 5%.
  The [reprobe study](../analyses/reprobe-verdicts.md) saw 21 of 40 previously VERIFIED records pass again.
  Those records have no known truth labels. That fraction cannot justify the assumed bound.
- **Start a new test when `revise` changes the claim.** `openinterpretability/planning/planner.py` offers revision after failed gates.
  Freeze the new wording before collecting fresh evidence. Count each version in the testing family. Restarting at 5% after every failure gives repeated chances to pass.
- **Average dependent reviews only with valid inputs.** For example, two reviewers might always return the same value, zero or two with equal probability under the null.
  Their average has mean one but their product has mean two. Neither gate scores nor verdicts supply the required calibration.
- **Include failures in the family.** At 5%, ten discoveries among 100 claims require the tenth e-value to reach 200.
  Counting only ten survivors would lower that threshold to 20. Fix the family before screening and retain the original denominator (Wang and Ramdas §5.1).
  Use valid terminal e-values at one reporting date. Repeatedly publishing whichever list looks best needs a separate guarantee.
- **Keep the registry estimate distinct.** `builder.registry.tree.false_discovery` sums posterior probabilities of error.
  The [retry analysis](../analyses/retries.md) estimated 22.1 false claims among 522 (4.2%). This describes that snapshot.
  Unlike [BY](benjamini-yekutieli-fdr.md), e-BH avoids a harmonic correction, but neither rule turns posterior estimates into valid test inputs.
- **Maintainer question.** Should VERIFIED ever test a specified minimum chance of passing a fresh blind review?
  That would require a sampling rule, a null bound and a `PROTOCOL_VERSION` change under §6. This review leaves the decision rule unchanged.
