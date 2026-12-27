# Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control

**Citation.** Anastasios N. Angelopoulos, Stephen Bates, Emmanuel J. Candès, Michael I. Jordan and Lihua Lei. "Learn then Test: Calibrating Predictive Algorithms to Achieve Risk Control". arXiv:2110.01052, version v5, 29 September 2022 (v1, 3 October 2021). [Paper](https://arxiv.org/abs/2110.01052). Code: [aangelopoulos/ltt](https://github.com/aangelopoulos/ltt). Preprint, no venue given. The source lists no affiliations and no funding disclosures.

**Mismatch.** The arXiv abstract page and PDF margin date v5 as 29 September 2022. The PDF title block shows 3 October 2022, and the arXiv HTML shows 24 August 2026. Section 4 writes target levels α = [0.5, 0.5, 0.75], whereas Figures 8 and 9 write α₃ = 0.25 (matching 1 − 0.25 = 0.75 for coverage). Appendix B Eq. 31 writes n − 1 instead of √(n − 1) in the sample standard deviation.

**Status.** Planned. Open issue #6551 asks whether Learn then Test can choose the specificity and sensitivity gates together to bound false VERIFIED verdicts.

**Read.** On 2026-12-21, through a web-fetch subagent (Gemini Flash). We read the arXiv abstract page, the HTML and the PDF of v5 in the source's own text. We read the abstract, Sections 1 to 5, Appendices A to F, every figure caption, every table and the PDF-extracted axis labels. We did not inspect the violin plots or graph diagrams in Figures 1 to 13 as images. So this page leaves out values shown only inside plots. We did not read References [9] to [35] line by line.

## Summary

**Claim.** Learn then Test (LTT) chooses low-dimensional hyperparameters of any pre-trained predictor. It keeps one or more risks below target levels α with probability at least 1 − δ. Unlike conformal prediction, it handles non-monotone risks, multiple risks and multi-dimensional thresholds by casting calibration as multiple hypothesis testing on a held-out i.i.d. set.

**Method.**

- **Setup (§1.1, Definition 1).** Hold out n i.i.d. calibration pairs (Xᵢ, Yᵢ) and a finite grid Λ = {λ₁, …, λ_N} of hyperparameters. A chosen λ̂ yields an (α, δ)-risk-controlling prediction if P(R(λ̂) ≤ α) ≥ 1 − δ over the calibration draw. LTT abstains if no setting passes.
- **Multiple testing (§2.1, Theorem 1).** For each λⱼ ∈ Λ, test the null hypothesis Hⱼ: R(λⱼ) > α with a finite-sample valid p-value pⱼ. Apply a family-wise error rate (FWER) algorithm at level δ to produce a certified set Λ̂. Theorem 1 proves P(sup_{λ ∈ Λ̂} R(λ) ≤ α) ≥ 1 − δ. Any λ̂ ∈ Λ̂ can then be picked on the same calibration data without invalidating the bound.
- **Valid p-values (§2.2, §3.2, Appendix B).** For losses in [0, 1], Proposition 1 uses the Hoeffding–Bentkus (HB) bound: p_j^HB = min(exp(−n h₁(R̂ⱼ ∧ α, α)), e · P(Bin(n, α) ≤ ⌈n R̂ⱼ⌉)). For binary losses, §3.2 drops the factor e to use the exact binomial tail. For unbounded losses, Appendix B gives an asymptotic CLT p-value.
- **FWER algorithms (§2.3, §3.4, §4, Appendices D–E).** Bonferroni tests each λⱼ at δ / |Λ|. Fixed Sequence Testing (FST) walks a pre-specified order at level δ until the first non-rejection. Multi-start FST splits δ across starts. Sequential Graphical Testing (SGT) passes rejected budgets along a directed graph (Fallback and Hamming variants in 2D). Split FST uses part of the calibration set to pick a 1D path and tests it on the rest.
- **Multiple risks (§2.4, Proposition 6).** To control R₁(λ) ≤ α₁, …, R_m(λ) ≤ α_m at once, LTT tests each λⱼ with pⱼ = max_l p_{j,l}.
- **Uniform concentration (§2.5, Appendix F).** A self-normalized upper confidence bound gives an alternative baseline, which is much more conservative.

**Findings, as the source reports them.**

Most experimental risk distributions appear only as violin plots. The table lists the exact settings and verbatim numerical findings.

| Setting | Model and data | Calibration n, splits, δ | Result |
| --- | --- | --- | --- |
| Multi-label FDR (§3.1, Fig. 3) | Base classifier, MS COCO (80 classes), α = 0.2, \|Λ\| = 1,001 | n = 4,000, 100 splits, δ = 0.1 | Median / 90th / 99.9th set size: 3 / 7 / 14 for FST and Bonferroni, 3 / 6 / 13 for Uniform |
| Multi-label FDR (App. A.2, Fig. 11) | Same, α = 0.5 | n = 4,000, 100 splits, δ = 0.1 | Median / 90th / 99.9th set size: 6 / 13 / 26 for FST, 5 / 13 / 24 for Bonferroni, 5 / 12 / 24 for Uniform |
| Selective classification (§3.2, Fig. 4) | ResNet, ImageNet, α = 0.15, exact binomial tail | n = 5,000, 100 splits, δ = 0.1 | Controls conditional error (violin plots only) |
| Selective regression (§3.3, Fig. 5) | Gradient boosting, 2019 MEPS, α = 0.1 | n = 3,946, 100 splits, δ = 0.1 | Controls conditional MSE (violin plots only) |
| 2D OOD + coverage (§3.4, Fig. 6) | DenseNet + ODIN + APS, CIFAR-10 and ImageNet, α = (0.05, 0.01), \|Λ\| = 1,001² | n = 8,000, 1,000 splits, δ = 0.1 | Identifies >99% of ImageNet as OOD. SGT violates risk 10% of the time at δ = 10% |
| 3D instance segmentation (§4, Figs. 8–9) | `detectron2`, MS COCO, \|Λ\| = 6,250 | n = 3,000, 1,000 splits, δ = 0.1 | All three risks controlled across splits. Recall and IOU stay conservative after optimizing coverage first |
| Synthetic V-shaped risk (App. A.1, Fig. 10) | AR(1) Gaussian, corr = 0.9, \|Λ\| = 1,000, α = 0.1 / 0.15 / 0.2 | n = 5,000, δ = 0.1 | Rightmost certified λ: FST ∅ / 0.53 / 0.56, Bonferroni ∅ / ∅ / 0.56, Uniform ∅ / ∅ / ∅ |

## Where the claims go beyond the evidence

**Guarantees are marginal only.** Section 5 notes that all guarantees average over the data distribution. Errors can pile up in one subgroup or model slice while the overall risk stays below α.

**Calibration requires i.i.d. data and proves no shift bound.** Section 1.1 assumes i.i.d. calibration and test pairs. The paper never mentions exchangeability, and proves no guarantee under distribution shift. Section 1.2 only cites other conformal shift papers.

**No closed-form sample-size guidance.** The paper gives no formula for n in terms of α, δ and |Λ|. Every experiment uses n between 3,000 and 8,000, which hides how quickly HB and binomial p-values lose power at small n.

**Plot-only reporting and missing seeds.** Sections 3.2, 3.3 and 4 report no summary tables for the risk or abstention rates, only violin plots. No experiment lists its random seeds or confidence intervals on table entries.

**Hand-designed testing graphs.** Section 5 acknowledges that its FST orderings and SGT graphs are hand-designed heuristics. Split FST avoids manual design by splitting the calibration set, which reduces the testing sample size.

**The authors state their main limits.** They flag marginal coverage, abstention when α is unachievable, heuristic graphs and the high sample cost of uniform concentration (n around 10⁵ in Figure 13).

## Use in this repo

**LTT can choose the two probe gates together, unlike conformal risk control.** `ReviewPolicy` (`openinterpretability/core/schemas.py`) sets two probe gates: `min_specificity = 0.80` and `min_sensitivity = 0.60`, alongside the 0.25 firing line. Neither states an error rate. LTT accepts a 2D grid Λ of (specificity, sensitivity) pairs, or a 3D grid that includes the firing line, and needs no monotonicity assumption. Its exact binomial tail p-value (§3.2) applies directly to the binary indicator of a false VERIFIED verdict on a wrong explanation.

**The calibration unit is a labelled review, not a corpus window.** `papers/conformal-line/` shows that adversarial probes break exchangeability with corpus windows: quiet probes fire at 16.7% and 26.2% in Qwen2.5 at the α = 0.05 corpus line. LTT would not calibrate on corpus windows. Instead, each calibration point i must be an explanation with a ground-truth label (wrong or right) reviewed under the same protocol and agent pipeline. Its guarantee holds for future reviews only if those calibration explanations are i.i.d. with future submissions. Swapped-unit nulls (`docs/analyses/null-calibration.md`, 0/40 VERIFIED with fresh probes, 5/255 without proposer gates on reused probes) are easier to reject than partly right real hypotheses. Calibrating on swapped nulls alone therefore violates the i.i.d. assumption.

**Sample sizes are steep for small α and 2D grids.** Take binary loss and exact binomial p-values with zero observed false passes. Certifying R(λ) ≤ α at level δ requires (1 − α)^n ≤ δ / |Λ| under Bonferroni, or (1 − α)^n ≤ δ at the start of a fixed sequence. At α = 0.05 and δ = 0.10, a single test with zero errors needs n ≥ 45 labelled wrong explanations. A 10 × 10 Bonferroni grid needs n ≥ 135 with zero errors, and hundreds more once any wrong explanation passes. Open issue #6551 will work out the exact sample requirements and candidate data sources for `papers/conformal-line/`.

**No neuron or probe findings.** The paper contains no mention of single neurons, explanations, probes or random-feature nulls.

**Changing the gates needs a protocol bump.** Adopting LTT-chosen gates changes the decision rule, which requires a separate issue, a maintainer decision and a `PROTOCOL_VERSION` bump (`docs/PROTOCOL.md` §6).
