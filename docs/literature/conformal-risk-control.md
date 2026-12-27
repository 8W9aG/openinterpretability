# Conformal Risk Control

**Citation.** Anastasios N. Angelopoulos and Stephen Bates (University of California, Berkeley), Adam Fisch (MIT), Lihua Lei (Stanford University) and Tal Schuster (Google Research). "Conformal Risk Control". arXiv:2208.02814, version v4, 13 June 2025 (v1, 4 August 2022). [Paper](https://arxiv.org/abs/2208.02814). Code: [aangelopoulos/conformal-risk](https://github.com/aangelopoulos/conformal-risk). Preprint, no venue given on arXiv or in the PDF. Funding: NSF GRFP, Berkeley Fellowship, NSF FODSI, Simons Institute and MIT MLPDS.

**Mismatch.** External web search reports an ICLR 2024 Spotlight, but OpenReview gated the page and neither arXiv nor the v4 PDF names a venue. Section 4.1 writes "non-decreasing" once where the proof uses a non-increasing loss.

**Status.** Planned. Open issue #6551 asks whether conformal risk control can choose the specificity and sensitivity gates to bound false VERIFIED verdicts.

**Read.** On 2026-12-21, through a web-fetch subagent (Gemini Flash). We read the arXiv abstract page, the HTML and the PDF of v4 in the source's own text. We read the abstract, Sections 1 to 5, Acknowledgements, References [1] to [40] and Appendices A and B. We inspected Figures 1 to 4 visually on rendered PDF pages 6 to 9. We did not read the OpenReview page (blocked by a browser check) or the GitHub repository.

## Summary

**Claim.** Conformal risk control extends split conformal prediction from binary miscoverage to the expected value of any bounded, monotone loss. On exchangeable calibration and test data, a single 1D threshold rule keeps the expected test loss at or below α in finite samples.

**Method.**

- **Setup (§1.1).** Take n + 1 exchangeable random loss functions Lᵢ(λ) ∈ (−∞, B] indexed by a 1D conservativeness parameter λ ∈ Λ with λ_max = sup Λ ∈ Λ. Each Lᵢ(λ) must be non-increasing and right-continuous in λ, with Lᵢ(λ_max) ≤ α almost surely.
- **Calibration rule (Eq. 4, Theorem 1).** Compute the empirical calibration risk R̂_n(λ) = (1/n) Σ Lᵢ(λ). Choose λ̂ = inf{λ : (n/(n+1)) R̂_n(λ) + B/(n+1) ≤ α}, or λ_max if the set is empty. Theorem 1 proves E[L_{n+1}(λ̂)] ≤ α over the joint calibration and test draw. Setting Lᵢ(λ) = 1{s(Xᵢ, Yᵢ) > λ} with B = 1 recovers split conformal prediction (§2.3).
- **Lower bound (Theorem 2, §2.2).** If Lᵢ are i.i.d., non-negative and have no fixed discontinuity points, E[L_{n+1}(λ̂)] ≥ α − 2B/(n+1). The authors note that whether the factor of 2 can drop to 1 remains open.
- **Non-monotone losses (§2.4, Appendix A).** Proposition 1 shows that without monotonicity, E[L_{n+1}(λ̂)] can reach B − ε for any α. Corollary 1 restores finite-sample control via per-point upper envelopes sup_{λ' ≥ λ} Lᵢ(λ'), which loses power unless Lᵢ is nearly monotone. Theorem A.1 proves asymptotic control when monotonizing the empirical risk on i.i.d. data with 1D λ.
- **Extensions (§4).** Proposition 2 handles known covariate shift w(x) = dP_test(x)/dP_train(x) via weighted calibration. Proposition 3 bounds arbitrary shift by adding B Σ TV(Zᵢ, Z_{n+1}). Proposition 4 controls unconditional quantiles via indicator losses. Proposition 5 controls multiple risks with one scalar λ̂ = sup_γ λ̂_γ. Propositions 6 and 7 cover adversarial sup-losses and U-statistics.

**Findings, as the source reports them.**

All four experiments use nested prediction sets with B = 1, 1,000 random calibration and validation splits, and no baseline methods.

| Task and loss | Model and data | Calibration n, val, α | Mean test risk (std) |
| --- | --- | --- | --- |
| Tumor segmentation FNR (§3.1, Fig. 1) | PraNet, pooled gut polyp datasets (1,781 images) | n = 1,000, val = 781, α = 0.1 | 0.0987 (0.0114) |
| Multilabel FNR (§3.2, Fig. 2) | TResNet, MS COCO (80 classes, 5,000 images) | n = 4,000, val = 1,000, α = 0.1 | 0.0996 (0.0052) |
| Hierarchical graph distance (§3.3, Fig. 3) | ResNet152, ImageNet + WordNet (D = 14, 50,000 images) | n = 30,000, val = 20,000, α = 0.05 | 0.0499 (0.0011) |
| Open-domain QA token F1 (§3.4, Fig. 4) | DPR Retriever-Reader, Natural Questions (3,610 items) | n = 2,500, val = 1,110, α = 0.3 | 0.2996 (0.0150) |

## Where the claims go beyond the evidence

**One-dimensional threshold only.** Every theorem and experiment calibrates a single scalar λ. The paper does not address two or more thresholds chosen together. Even Proposition 5 (multiple risks) takes the supremum over one scalar λ.

**Monotonicity is strict.** Proposition 1 proves that non-monotone losses can fail up to the maximum loss B. The empirical monotonization in Appendix A gives only an asymptotic bound, not a finite-sample guarantee.

**Expected risk is marginal, not high-probability.** Theorem 1 bounds E[L_{n+1}(λ̂)] averaged over both the calibration draw and the test point. It gives no high-probability guarantee for one fixed calibration set, and analyzes no variance bound on conditional risk.

**Shift remedies need unknown quantities.** Proposition 2 needs the exact density ratio w(x), and leaves estimated weights to future work. Proposition 3 needs total variation distances TV(Zᵢ, Z_{n+1}), which are unknown in practice.

**No baseline comparisons or seeds.** Section 3 tests conformal risk control alone on four datasets, with no competing calibration baselines, no confidence intervals and no reported random seeds.

**The authors state their main limits.** They flag the monotonicity failure, the open factor of 2 in Theorem 2, estimated covariate shift, unconditional CVaR and candidate truncation in QA.

## Use in this repo

**Which registry losses are monotone in a 1D threshold.** In `ReviewPolicy` (`openinterpretability/core/schemas.py`), the firing line is 0.25 of the maximum, `min_specificity` is 0.80 and `min_sensitivity` is 0.60. Along a 1D firing line τ, the false-fire rate on hard negatives falls as τ rises. The miss rate on positive holdouts falls as −τ rises. Conformal risk control can therefore bound either probe-level loss separately along a 1D line. At the verdict level, hold one probe gate fixed. Then the binary indicator of a false VERIFIED verdict on a wrong explanation falls as the other gate rises.

**Conformal risk control cannot choose both probe gates jointly.** Because Theorem 1 needs a 1D parameter λ, it cannot search over pairs of (`min_specificity`, `min_sensitivity`) freely. To use conformal risk control on both gates, the protocol must tie them into one 1D path. Examples include a fixed ratio or a single balanced-accuracy threshold. Choosing two independent gates needs a multi-dimensional procedure such as Learn then Test (`docs/literature/learn-then-test.md`).

**Exchangeability breaks between corpus windows and adversarial probes.** `papers/conformal-line/` shows that quiet test prompts fire at 16.7% and 26.2% in Qwen2.5 at the α = 0.05 corpus line. The reviewer writes probes to break the explanation, so they do not share the corpus distribution. That is not covariate shift with a known density ratio w(x), so Proposition 2 does not apply. Bounding the expected false VERIFIED rate directly requires exchangeable labelled wrong explanations reviewed under the same protocol and agent pipeline. Even then, Theorem 1 gives an expected-risk bound with an O(1/n) offset B/(n+1), rather than a high-probability bound for one fixed set of gates. Open issue #6551 works out the labelled sample size and compares both methods for `papers/conformal-line/`.

**No neuron or probe findings.** The paper contains no mention of single neurons, explanations, probes, false discovery rates or random baselines.

**Changing the gates needs a protocol bump.** Adopting conformal-risk-controlled gates changes the decision rule, which needs a separate issue, a maintainer decision and a `PROTOCOL_VERSION` bump (`docs/PROTOCOL.md` §6).
