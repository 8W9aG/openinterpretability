# Weight-sparse transformers have interpretable circuits

**Citation.** Leo Gao, Achyuta Rajaram, Jacob Coxon, Soham V. Govande, Bowen Baker and Dan Mossing (OpenAI). "Weight-sparse transformers have interpretable circuits". [arXiv:2511.13653](https://arxiv.org/abs/2511.13653) [cs.LG], version 1 of 17 November 2025. Preprint (HTML keywords list ICML, no proceedings metadata on arXiv). License: CC BY 4.0. Code, weights and circuits: [openai/circuit_sparsity](https://github.com/openai/circuit_sparsity/). No funding or AI-writing disclosures appear in the text (synthetic Python training data used GPT-4-base and GPT-4o-base).

**Status.** Planned. Open issues #16472, #16476 and #3311 evaluate weight sparsity as a training-time route to small, clean circuits. No code, skill or protocol here depends on it yet.

**Read.** On 2027-01-02 a reading subagent fetched the arXiv abstract page and full HTML text of version 1. It read Sections 1 through 6, Acknowledgements, Appendices A through G, Tables 1 and 2, all 20 footnotes and all 41 figure captions verbatim. It did not inspect the PDF or visual plots, so plotted coordinates from Figures 1–41 remain unread.

## Summary

**Claim.** Pretraining transformers with extreme weight sparsity (1 in 1,000 nonzero weights) and mild activation sparsity cuts circuit size roughly 16-fold vs. dense models. The cost is a 100–1000× compute penalty.

**Method.**

- **Architecture.** GPT-2-style decoder-only transformers (mostly 8 layers, $d_{\text{model}} = 2{,}048$, $d_{\text{head}} = 16$, $n_{\text{ctx}} = 256$) with RMSNorm and untied embeddings. Most runs drop positional embeddings and add a dense bigram table plus optional attention sinks.
- **Sparsity rule.** After each dense AdamW step, each weight matrix keeps only its largest-magnitude entries, annealed linearly over the first 50%–80% of training. A floor of $j = 4$ nonzero entries per neuron or channel reduces dead units. Learning rate scales by $1/\sqrt{L_0}$, and AbsTopK keeps 1 in 4 activations per node location.
- **Circuit pruning and bridges.** Learned Heaviside masks (trained via CARBS over 256 jobs and 16 LBFGS steps) find minimal circuits at loss 0.15 across 20 Python tasks. Separate linear+AbsTopK bridges map dense 4-layer models to sparse twins via NMSE and hybrid KL losses.
- **Data and baselines.** Pretrained on 35B synthetic Python tokens (10B simple idioms, 25B broader Python) from GPT-4-base and GPT-4o-base. Compared against pretraining-loss-matched dense models, gradient pruning and HardConcrete $L_0$.

**Findings, as the source reports them.**

| Result | Setting |
| --- | --- |
| Minimal circuits are roughly 16-fold smaller than dense models | Geometric mean edges across 20 Python tasks at target loss 0.15, matched pretraining loss (Section 3.1, Figure 2) |
| Training and inference compute overhead: 100–1000× higher | Sparse vs. dense models of comparable capability (Section 5) |
| `single_double_quote` circuit: 12 nodes and 9 edges | Manual cleanup of 2 MLP neurons and 1 attention head (Section 3.2.1, Figure 4) |
| `bracket_counting` circuit: 7 nodes and 4 edges (simplified) | 6 main channels with 283 total edges, plus 11 attention channels and 48 MLP neurons elided (Section 3.2.2) |
| `set_or_string_fixedvarname`: 4 QK and 3 V channels across 2 heads | 100 total edges connecting those components to the rest of the network (Section 3.2.3) |

## Where the claims go beyond the evidence

- **Comparisons match pretraining loss, not compute.** Dense baselines match sparse models on pretraining cross-entropy while sparse models cost 100–1000× more compute. Unstructured sub-1% sparsity defeats Tensor Cores and requires dense Adam moments.
- **Narrow synthetic Python scope and small scale.** All pretraining uses synthetic Python from GPT-4 models, and all 20 tasks are simple binary next-token checks. Scaling beyond tens of millions of nonzero weights remains open.
- **More training tokens hurt circuit size.** Appendix A.2 reports that increasing token budget lowers pretraining loss yet generally makes pruned circuits larger.
- **No multi-seed statistics or random-circuit nulls.** The text reports no seed counts, standard deviations, confidence intervals, hypothesis tests or random-node circuit nulls. Appendix A also notes that settings drifted across plots, hindering cross-plot comparisons.
- **Pruning needs manual cleanup and uncalibrated logit rescaling.** Automated pruning leaves prunable nodes (~1 researcher-day per circuit) and requires 16 LBFGS logit scale-and-shift steps. Circuits also fail full Causal Scrubbing resampling (Appendix E) and retain some polysemantic and continuous-magnitude nodes.

The authors state the 100–1000× compute cost, scaling limit, residual polysemanticity, Causal Scrubbing gap and cross-plot setting drift themselves.

## Use in this repo

- **Shows hard $L_0$ weight sparsity is a capability trade-off, not a training speedup.** For #16476 (Study 3b), extreme unstructured weight sparsity buys smaller circuits at a massive compute penalty. Our testbed must plot the Pareto frontier of held-out loss and SVA $k_{50}$ at matched FLOPs, not just matched loss.
- **Connects directly to #3311 and `sparse-transformer-testbed.md`.** Both Gao et al. (weight sparsity + AbsTopK) and Korznikov et al. (Top-K MLP activations) trade dense compute for cleaner units. Unlike Gao et al.'s mean-ablated circuits, our testbed (#16474) always tests circuits against 64 layer-matched random neuron sets.
- **Warns against over-pruning activation density.** Figure 37 / Appendix A.1 shows that pushing AbsTopK too sparse becomes Pareto-dominated, so #16476 should sweep moderate activation sparsity before extreme ratios.
- **No change to the protocol.** Nothing here changes the review gates or `PROTOCOL_VERSION`.
