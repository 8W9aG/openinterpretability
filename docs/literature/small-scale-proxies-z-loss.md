# Small-scale proxies for large-scale Transformer training instabilities

**Citation.** Mitchell Wortsman, Peter J. Liu, Lechao Xiao, Katie Everett, Alex Alemi, Ben Adlam, John D. Co-Reyes, Izzeddin Gur, Abhishek Kumar, Roman Novak, Jeffrey Pennington, Jascha Sohl-Dickstein, Kelvin Xu, Jaehoon Lee, Justin Gilmer and Simon Kornblith (Google DeepMind). "Small-scale proxies for large-scale Transformer training instabilities". [arXiv:2309.14322](https://arxiv.org/abs/2309.14322) [cs.LG], version 2 of 16 October 2023 (version 1 of 25 September 2023). Preprint on arXiv (published at ICLR 2024, though neither the abstract page nor HTML states the venue). License: arXiv perpetual non-exclusive license. No code link or grant/AI-tool disclosures appear in the text.

**Status.** Planned. Open issues #16472, #16474 and #16477 use small-LM proxies to test Z-loss, logit stability and higher learning rates before scaling. No code, skill or protocol here depends on it yet.

**Read.** On 2027-01-02 a reading subagent fetched the arXiv abstract page and full HTML text of version 2. It read Sections 1 through 5, Acknowledgments, Appendices A through D and all figure captions verbatim. It also inspected Figures 1–13, C.1, E.10 and E.13 visually, leaving the other Appendix E graphics unrendered.

## Summary

**Claim.** Small Transformers trained at high learning rates reproduce two major large-scale slow-divergence instabilities: attention logit explosion and output logit divergence. They allow cheap prediction of large-scale failures before committing compute.

**Method.**

- **Interventions.** Z-loss adds $10^{-4} \log^2 Z$ (where $Z = \sum_j e^{y_j}$) to keep output logits near zero. Per-head QK-LayerNorm normalizes queries and keys before dot-product attention. Independent weight decay decouples $\lambda$ from the learning rate $\eta$.
- **LR sensitivity metric.** Across $\eta \in \{3\times 10^{-4}, \dots, 3\times 10^{-1}\}$, LR sensitivity measures expected excess validation loss $\mathbb{E}_\eta[\min(\ell(\mathcal{A}(\eta)), \ell_0) - \ell^*]$ over the best learning rate.
- **Models and data.** Pre-norm GPT-2-style Transformers (2.4M to 1.2B non-embedding parameters, plus 4.8B runs) train in `bfloat16` on C4 (batch 256, context 512, 100k steps = 13.1B tokens). They use a 32,101-token SentencePiece vocabulary, RoPE, GELU, no biases and untied embeddings.
- **Diagnostics.** Block-0 max attention logit at step 2,000, output logit mean, Transformer block output RMS and final-500-step MLP gradient RMS.

**Findings, as the source reports them.**

| Result | Setting |
| --- | --- |
| QK-LayerNorm enables training a 1.2B model at LR 0.3 | C4, 100k steps, per-head QK-LayerNorm (Section 3.1.1) |
| All models whose step-2,000 max attention logit exceeds $10^4$ diverge | Quadratic extrapolation correctly predicted 4.8B divergence at LR $10^{-2}$ (Section 3.3, Figure 9) |
| Fixed max attention logit $\kappa = 10^4$ degrades loss below a 0-layer bigram model | 10M-parameter model on C4. Loss starts worsening near $\kappa = 10^3$ (Section 3.3, Figure 10) |
| Z-loss ($10^{-4} \log^2 Z$) stops late output logit divergence at all scales | Illustrated on 2.4M model at LR 0.1 with no weight decay (Section 3.1.2, Figure 4) |
| Lowering AdamW $\epsilon$ from $10^{-8}$ to $10^{-15}$ prevents gradient-RMS collapse and improves loss | 4.8B model at LR 0.3. Raising $\epsilon$ to $10^{-6}$ causes divergence (Section 3.4, Figures 12–13) |
| Independent weight decay ($\lambda = 10^{-4}$) lowers LR sensitivity vs. coupled decay | Fixed 100k-step cosine schedule on C4 (Section 3.2.2) |

## Where the claims go beyond the evidence

- **No numerical tables, seeds or confidence intervals.** The paper contains zero numerical results tables, zero multi-seed runs, zero error bars and zero hypothesis tests. Every main comparison is a single deterministic-data run read from plots.
- **No FLOP or wall-clock reporting.** Runs match token budget (13.1B tokens) rather than compute, and no TPU hours or FLOPs appear.
- **Limited to slow divergence, excluding fast loss spikes.** Footnote 1 and Section 4 note that the study omits fast recoverable loss spikes and focuses only on slow divergence.
- **LR sensitivity breaks when an intervention shifts or rescales learning rate.** Appendix B notes that LR sensitivity ignores loss scale (a random model scores zero). It also fails when methods change the meaning of learning rate.
- **Zero single-neuron or interpretability analysis.** The paper never mentions individual neurons or interpretability, tracking only aggregate block-level RMS and logit statistics.

The authors explicitly state the slow-divergence scope and devote Appendix B to the three failure modes of LR sensitivity.

## Use in this repo

- **Supports our small-LM testbed design (#16474).** Reproducing 4.8B-scale output logit divergence at 2.4M and attention explosion at 9.4M is encouraging. It shows a 15M–30M testbed (#16474) can surface real training-stability differences across learning rates.
- **Makes Z-loss (`1e-4`) and QK-LayerNorm cheap controls for #16477.** Z-loss stops late output logit drift at negligible FLOP cost, and per-head QK-LayerNorm unlocks high learning rates. That enables controlled tests of #9646's claim that higher learning rates shrink circuits.
- **Flags AdamW $\epsilon$ as a hidden testbed confound.** Section 3.4 shows residual-stream RMS growth shrinks LayerNorm backward gradients until they hit AdamW $\epsilon = 10^{-8}$. Logging MLP gradient RMS in #16474 prevents mistaking an $\epsilon$ stall for a loss-function failure.
- **No change to the protocol.** Nothing here changes the review gates or `PROTOCOL_VERSION`.
