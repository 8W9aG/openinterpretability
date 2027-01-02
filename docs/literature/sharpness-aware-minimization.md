# Sharpness-Aware Minimization for Efficiently Improving Generalization

**Citation.** Pierre Foret, Ariel Kleiner, Hossein Mobahi (Google Research) and Behnam Neyshabur (Blueshift, Alphabet). "Sharpness-Aware Minimization for Efficiently Improving Generalization". ICLR 2021, [arXiv:2010.01412](https://arxiv.org/abs/2010.01412) [cs.LG], version 3 of 29 April 2021 (version 1 of 3 October 2020). License: arXiv perpetual non-exclusive license. Official code: [google-research/sam](https://github.com/google-research/sam). No grant or AI-tool disclosures appear in the text.

**Status.** Planned. Open issues #16472 and #16477 test whether penalizing loss-landscape sharpness prevents the 12× local learning coefficient surge and late plasticity drop observed in `papers/neuron-development/`. No code, skill or protocol here depends on it yet.

**Read.** On 2027-01-02 a reading subagent fetched the arXiv abstract page, HTML render and full LaTeX source (`main.tex` and `iclr2021_conference.sty`) of version 3. It read Sections 1 through 6, Acknowledgments, Appendices A.1, B.1 and C.1–C.6, all 11 tables and 9 figure PDFs verbatim. It did not fetch `main.bbl` or the remaining 6 figure graphics.

## Summary

**Claim.** Minimizing worst-case training loss in an $\ell_p$ weight neighborhood (Sharpness-Aware Minimization, SAM) finds flatter minima and cuts Hessian top eigenvalues. It also improves generalization and label-noise robustness across vision CNNs.

**Method.**

- **Objective and 1-step approximation.** Derived from a PAC-Bayes bound, SAM solves $\min_w \max_{\|\epsilon\|_p \le \rho} L_{\mathcal{S}}(w + \epsilon) + \lambda \|w\|_2^2$. A first-order step sets $\hat{\epsilon}(w) = \rho \nabla L_{\mathcal{B}}(w) / \|\nabla L_{\mathcal{B}}(w)\|_2$ for $p = 2$, then updates $w$ using $\nabla L_{\mathcal{B}}(w + \hat{\epsilon}(w))$, dropping second-order terms. Each update requires two backpropagations.
- **$m$-sharpness.** Computing independent perturbations $\hat{\epsilon}$ on disjoint micro-batches of size $m$ improves generalization. It also correlates more strongly with the generalization gap than full-batch sharpness.
- **Models and datasets.** Vision CNNs only: WRN-28-10, Shake-Shake and PyramidNet on CIFAR-10, CIFAR-100, SVHN and Fashion-MNIST. ImageNet tests ResNet-50/101/152 from scratch, EfficientNet-b7/L2 fine-tuning on 9 tasks, and ResNet-32 on noisy CIFAR-10.
- **Controls.** Five independent runs with 95% confidence intervals cover the main vision tables. CIFAR baselines receive up to 2× epochs (reporting the better of 1× or 2×) to match SAM's 2× gradient cost. ImageNet compares 100, 200 and 400 epochs.

**Findings, as the source reports them.**

| Result | Setting |
| --- | --- |
| WRN-28-10 (200 ep, Basic) error: CIFAR-10 2.7 ± 0.1% vs. 3.5 ± 0.1%, CIFAR-100 16.5 ± 0.2% vs. 18.8 ± 0.2% | 5 runs, 95% CI, SGD given up to 2× epochs (Table 1) |
| ResNet-50 ImageNet Top-1 error: 21.4 ± 0.1% (200 ep SAM) vs. 22.3 ± 0.1% (400 ep SGD) | Matched 2× backprop budget, 5 runs, 95% CI (Table 2) |
| ResNet-101 ImageNet Top-1 error: 19.4 ± 0.1% (200 ep SAM) vs. 22.3 ± 0.1% (400 ep SGD) | Matched 2× backprop budget, 5 runs, 95% CI (Table 2) |
| EfficientNet-L2 ImageNet fine-tuning Top-1 error: 11.39 ± 0.02% vs. 11.8% | 10 epochs, 5 runs, 95% CI (Table 3) |
| Noisy CIFAR-10 clean acc (40% / 80% noise): 93.4% / 77.9% (SAM) vs. 68.8% / 26.2% (SGD) | ResNet-32, 200 epochs (Table 4) |
| Epoch 300 Hessian $\lambda_{\max}$: 1.0 (SAM) vs. 24.2 (SGD), $\lambda_{\max}/\lambda_5$: 2.6 vs. 11.4 | WideResNet40-10 without BatchNorm on CIFAR-10 (Section 4.2, Figure 3) |

## Where the claims go beyond the evidence

- **Zero language-model, transformer or neuron experiments.** Neither transformers, text tasks, single neurons nor continual-learning plasticity appear anywhere in the paper. All results come from image CNNs.
- **2× backpropagation cost and uneven compute controls.** Every SAM update doubles gradient compute. CIFAR and ImageNet control for 2× epochs, yet fine-tuning (Table 3), noisy CIFAR (Table 4) and SVHN/Fashion-MNIST (Table 5) report no 2×-epoch baseline.
- **Unexplained approximation behavior and missing intervals on ablations.** Dropping second-order terms improves performance for unknown reasons (Appendix C.4). Table 4 (noisy labels) and Tables 9–10 report no confidence intervals or seed counts, and no formal significance tests appear.
- **Weak 1-step inner maximization near convergence.** Appendix C.6 notes that 1-step perturbation finds less sharpness than 5-step ascent near convergence, even though test error barely changes.

The authors note the 2× gradient cost, the unexplained second-order drop, the 1-step convergence caveat and the BatchNorm confound on Hessian spectra themselves.

## Use in this repo

- **Directly targets the post-plateau sharpness surge in `papers/neuron-development/`.** Pythia-70m's local learning coefficient surges 12× after step 16,000 while final-checkpoint Pile plasticity degrades. SAM's 24× drop in Hessian $\lambda_{\max}$ makes it the primary flatness arm for #16477 (Study 3c).
- **Test post-plateau periodic SAM to cut the 2× FLOP penalty.** Because #16474 compares arms at matched FLOPs, #16477 should test both full SAM and periodic SAM after the loss plateau. Both arms should log $\hat{\lambda}$, SVA $k_{50}$ and final-checkpoint Pile/MATH plasticity.
- **Control micro-batch size ($m$-sharpness).** Section 4.1 shows perturbation sub-batch size $m$ strongly affects SAM's gain, so #16477 must keep $m$ fixed and explicitly documented across runs.
- **No change to the protocol.** Nothing here changes the review gates or `PROTOCOL_VERSION`.
