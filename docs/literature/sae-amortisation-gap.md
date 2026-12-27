# Compute Optimal Inference and Provable Amortisation Gap in Sparse Autoencoders

**Citation.** Charles O'Neill (Australian National University), Alim Gumran (Nazarbayev University) and David Klindt (Cold Spring Harbor Laboratory). "Compute Optimal Inference and Provable Amortisation Gap in Sparse Autoencoders". [arXiv:2411.13117](https://arxiv.org/abs/2411.13117). Version 1 is from 20 November 2024 and version 2 from 30 January 2025. We read version 2. The abstract page has no comment and names no venue. The issue that asked for this page gives ICML 2025, and the paper's keyword line says "ICML". We did not find an acceptance statement, so this page treats the work as a preprint. We found no code or data link, and no funding or tool disclosure.

**Status.** Done. Issue #15542 re-evaluated the GPT-2 small and Qwen2.5-0.5B baseline latents with L0-matched FISTA on each frozen decoder (`papers/native-vs-learned/README.md`, 2026-12-25 addendum). Under protocol 0.13, GPT-2 passes dropped from 27/40 to 19/40 and Qwen2.5-0.5B skip-transcoder passes dropped from 31/40 to 3/40.

**Read.** On 2026-12-24, by this page's author, a model (Claude Opus 5.5), through a web-fetch subagent. It read the abstract page and the HTML of version 2 in three parts by offset. We have Sections 1 to 6, Appendices A to J, Table 1 and the references in the source's own text. We did not see the figures, so the synthetic curves and any error bars in them are unknown to us. We did not read version 1.

## Summary

**Claim.** A sparse autoencoder (SAE) has a one-step encoder: a linear map, then a nonlinearity. That encoder cannot recover sparse codes exactly, even where compressed sensing says that recovery is possible. More inference compute, from a deeper encoder or iterative sparse coding, recovers the codes better. On GPT-2 small, a one-hidden-layer encoder also gives more interpretable latents.

**Method.**

- **Theory.** Theorem 3.1 takes N sources with at most K ≥ 2 active, projected to M dimensions with the restricted isometry property, where K log(N/K) ≤ M < N. It states that "a sparse autoencoder (SAE) with a linear-nonlinear (L-NL) encoder must have a non-zero amortisation gap". The proof is a worst-case argument over pairs of K-sparse codes, through the rank bound on the encoder.
- **Inference methods.** An SAE encoder, ReLU(Wx). An MLP encoder with the same decoder, hidden widths 32 to 1,024 on synthetic data and 8,448 on GPT-2. Sparse coding by gradient descent on an L1-penalised loss. SAE+ITO, which keeps the SAE's dictionary and optimises the codes at inference. LCA, 100 sparse-inference steps, on GPT-2 only.
- **Synthetic data.** By default N = 16, M = 8, K = 3, with standard normal values. Three settings: known codes, known dictionary, and neither known. Appendix C scales to N = 1,000, M = 200, K = 20. Appendix D draws activations from a Zipf distribution.
- **Metrics.** Mean correlation coefficient (MCC) of matched codes or dictionary columns, normalised MSE, L0 and FLOPs.
- **GPT-2 small.** Residual-stream activations at layer 9, 406 million OpenWebText tokens for training and 13.1 million for test. Each method has 16,896 latents. GPT-4o writes an explanation from the top 10 activating tokens and logit effects. A second GPT-4o predicts activations on new text, and the score is F1. 500 random latents per method.

**Findings, as the source reports them.**

| Setting | Result |
|---|---|
| Known codes, N = 16, M = 8, K = 3 | The MLP encoder with H = 1,024 reaches an MCC "approximately 0.1 higher than the SAE at convergence" |
| Known dictionary | The MLP reaches "an MCC nearly 10% higher at convergence" than the SAE |
| Neither known, 5 runs | SAE, SAE+ITO and MLP reach similar code MCC. Sparse coding is "over 10%" higher. MLP and sparse coding beat the SAE's dictionary MCC by "approximately 10%" |
| N = 1,000, M = 200, K = 20 | The gap is "slightly more substantial". MLPs pass the SAE at "approximately 3×10^14 FLOPs" |
| GPT-2 L9, SAE | Normalised MSE 0.061, mean L0 35.66, 11% dead, median F1 about 0.6 |
| GPT-2 L9, MLP encoder | Normalised MSE 0.055, mean L0 31.13, 22% dead, median F1 0.83 |
| GPT-2 L9, LCA | Normalised MSE 0.070, mean L0 about 18.56, no dead columns, median F1 about 0.6 |
| F1 across the three methods | Kruskal–Wallis H = 1856.33, p < 0.001. Dunn's tests with Bonferroni correction: SAE and LCA each below the MLP, p < 0.001 |

## Where the claims go beyond the evidence

**The theorem says the gap is non-zero, not that it is large.** It is a worst-case statement over uniform K-sparse codes. It gives no size for the gap on any data distribution, and the size is what matters for a trained SAE on a language model.

**The synthetic gains are read from figures.** The text gives each gap as a rough difference, such as "approximately 0.1". It gives no seeds, no intervals and no per-run values. Only Section 4.3 says how many runs it used, five.

**Sparse coding wins on synthetic data but not on GPT-2.** The theory argues for iterative inference. On GPT-2, LCA scores no better than the SAE, and the authors say that their LCA "was not optimised for the scale of experiments". The GPT-2 gain comes from the MLP encoder, which also has twice the SAE's dead latents.

**The interpretability gain has no null.** The F1 test is large, but no arm scores random or shuffled latents, or latents of an untrained model. Heap et al. show that such scores can stay high on a random-init model ([`random-transformers-autointerp.md`](random-transformers-autointerp.md)). The authors say that the MLP's gain "requires investigation".

**One model, one layer, one dictionary size.** The language-model result is GPT-2 small, layer 9, 16,896 latents. Top-k and JumpReLU SAEs were not tested, which the authors state.

**Credit.** The authors list their own limits in Section 6: constant sparsity, uncorrelated channels, no matching pursuit for SAE+ITO, and top activations only in the scoring. They correct for multiple comparisons on the F1 tests.

## Use in this repo

**Our latents come from one-step encoders.** The learned-basis baseline audits transcoder latents through `Dictionary.feature` in `openinterpretability/harness/dictionaries.py`. Each latent is a JumpReLU of one linear map of the MLP input (`docs/dictionaries.md`). So the theorem's linear-nonlinear encoder is the encoder that our latent arms read.

**The gap changes what a latent verdict is about, not whether it holds.** An audit explains the unit that the dictionary computes, and the review measures that unit. A VERIFIED latent is a true statement about its encoder. The paper's point is that the encoder can differ from the dictionary's best sparse code. So a latent verdict may not transfer to the "feature" that the decoder column stands for.

**It bears on research question 3.** `papers/native-vs-learned/` finds that 37 of 40 live latents pass on GPT-2 small and on Qwen2.5-0.5B, against 20 and 30 of 40 positive poles. Part of the latents' lead could come from the encoder, not the dictionary. This paper's GPT-2 result points that way: the encoder alone moved median F1 from about 0.6 to 0.83. But that is a different score, and the paper has no null for it.

**Follow-up #15542.** `scripts/native_vs_learned_reevaluate.py` already measures the stored probes again with no LLM call. #15542 would do that with codes from sparse coding on each transcoder's frozen decoder, the SAE+ITO arm. Barin-Pacela et al. find that frozen-decoder inference gains little in their synthetic setting ([`compositional-generalisation-sae.md`](compositional-generalisation-sae.md)). So a small change is the likely outcome. The test is cheap, and it closes the question for the published comparison.

**Skip transcoders change the inference problem.** Our Qwen and Pythia dictionaries are skip transcoders: a linear path carries part of the MLP output, and the latents fit the rest. The paper treats autoencoders only. Sparse inference for a transcoder must fit the MLP output less the skip path. #15542 has to state that choice.

**Neuron poles have no amortisation gap to close.** A pole is the model's own activation, so there is no other code it could stand for. The paper does not discuss neurons. Its argument does not reach the native arms.
