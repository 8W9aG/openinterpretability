# Harmonic Loss Trains Interpretable AI Models

**Citation.** David D. Baek, Ziming Liu, Riya Tyagi and Max Tegmark (MIT). "Harmonic Loss Trains Interpretable AI Models". [arXiv:2502.01628](https://arxiv.org/abs/2502.01628) [cs.LG], version 2 of 10 July 2025 (version 1 of 3 February 2025). Preprint, no venue given. License: CC BY 4.0. The text gives no code or data links. Funding: National Science Foundation Cooperative Agreement PHY-2019786 (NSF AI Institute for Artificial Intelligence and Fundamental Interactions). No AI-tool disclosure appears in the text.

**Status.** Planned. Open issues #16472, #16474 and #16477 evaluate alternative training losses on a controlled small-LM testbed. Harmonic loss is a candidate replacement for Softmax cross-entropy in #16477. No code, skill or protocol here depends on it yet.

**Read.** On 2027-01-02 a reading subagent fetched the arXiv abstract page and the full HTML5 text of version 2. It read Sections 1 through 8, Acknowledgements, References, Appendices A through H and all 14 figure captions verbatim. It did not inspect the embedded figure images, the PDF or the LaTeX source. Every number below comes from verbatim text and tables, not from plotted curves.

## Summary

**Claim.** Replacing dot-product logits and Softmax with Euclidean distance logits and inverse-power normalization (HarMax) reduces grokking, raises sample efficiency and yields more interpretable embeddings.

**Method.**

- **Loss.** Given unembedding columns $w_i$ and penultimate representation $x$, standard cross-entropy uses $y_i = w_i \cdot x$ and Softmax. Harmonic loss sets $d_i = \|w_i - x\|_2$ and $p_i = d_i^{-n} / \sum_j d_j^{-n}$ (HarMax), then minimizes $-\log p_c$. The authors suggest $n \approx \sqrt{d_{\text{embed}}}$ for language models.
- **Algorithmic models.** Two-hidden-layer SiLU MLPs (widths 100 and 16, 7,000 epochs) and two-layer transformers (2 heads, MLP width 64, 10,000 epochs). Both use $n = 1$, AdamW at learning rate $2 \times 10^{-3}$, weight decay $10^{-2}$ and embedding $L_2$ penalty $0.01$ ($0.005$ for permutation transformers). Tasks: 5×5 lattice in-context learning, addition modulo 31, equivalence modulo 5, 127-node binary-tree genealogy and $S_4$ permutation composition.
- **Vision models.** A one-layer 784×10 MNIST classifier (10 epochs, batch size 64, lr $10^{-3}$). ResNet-50 with AutoAugment on ImageNet (90 epochs, initial lr 0.1).
- **Language model.** GPT-2 small (128M, NanoGPT) with tied embeddings ($d_{\text{embed}} = 768$, $n = 28$) on OpenWebText for 10,000 steps (block size 1,024, batch size 480). Standard GPT uses 2,000 warmup steps, peak lr $6 \times 10^{-4}$ and end lr $3 \times 10^{-5}$. Harmonic GPT uses 1,000 warmup steps, peak lr $6 \times 10^{-3}$ and end lr $3 \times 10^{-4}$.
- **Measures.** The authors measure PCA explained variance, test accuracy versus training fraction, and epochs to 90% accuracy. They also report $S_4$ coset silhouette scores, validation loss, and 1-layer MLP probe F1 on CoLA and SST2. For GPT-2, they compute 2D-PC parallelogram loss on 10,000 quadruples across 12 tasks.

**Findings, as the source reports them.**

| Result | Setting |
| --- | --- |
| 100% explained variance in first 2 PCs across 20 seeds | Harmonic models on 5×5 lattice in-context learning (Section 3.2) |
| Test accuracy 92.49% (harmonic) vs. 92.50% (cross-entropy) | 1-layer MNIST linear classifier, 10 epochs (Section 4) |
| Validation loss 3.146 (harmonic) vs. 3.159 (standard) | GPT-2 128M on OpenWebText, 10,000 steps, 10× higher peak lr for harmonic (Section 5) |
| ResNet-50 Top-1 / Top-5: 75.08% / 92.12% (harmonic) vs. 74.17% / 91.88% (CE ours) | ImageNet, 90 epochs. Cited external baselines reach 77.6% CE and 78.7% SupCon (Table 1) |
| Layer 0 probe F1: SST2 77.9 ± 1.1% vs. 76.2 ± 1.5%, CoLA 74.3 ± 1.0% vs. 73.9 ± 1.0% | GPT-2 128M, 1-layer MLP probe hidden dim 16 (Table 2) |
| Layer 6 probe F1: SST2 79.9 ± 1.7% vs. 79.9 ± 1.3%, CoLA 77.1 ± 4.2% vs. 78.2 ± 1.7% | Same GPT-2 128M probe setup (Table 2) |

## Where the claims go beyond the evidence

- **The GPT-2 comparison confounds loss with learning rate.** Harmonic GPT uses a 10× higher peak learning rate ($6 \times 10^{-3}$ vs. $6 \times 10^{-4}$) and half the warmup (1,000 vs. 2,000 steps). The authors note this partial confound, yet run no matched-schedule comparison.
- **Single runs and missing statistics at scale.** GPT-2, MNIST and ImageNet each report one run with no seed count, confidence interval or significance test. Table 2 prints `±` ranges without stating whether they are standard deviations or standard errors, or how many seeds produced them.
- **Dropped failures in grokking plots.** The 20-seed grokking scatter plots omit runs that fail to reach 90% accuracy. Figure 3(b) captions a mean over 3 seeds while Figure 14(b) captions a fixed seed.
- **Zero analysis of neurons or superposition.** The text never mentions single neurons or superposition. Its interpretability evidence covers only class/token embeddings and Layer 6 residual-stream projections.
- **Flat downstream probes and a heavy Layer 6 tail.** Layer 6 SST2 and CoLA probe scores match cross-entropy within error bars. Appendix C reports a heavier tail of Layer 6 parallelogram loss under HarMax and leaves open whether that tail is a feature or a bug.
- **No untrained null and no public code.** No experiment includes an untrained or random-embedding null for PCA variance, parallelogram loss or probing. The paper provides no code repository link.

The authors state that larger-scale testing remains open and note the GPT-2 learning-rate difference and Layer 6 heavy tail themselves.

## Use in this repo

- **Directly motivates a controlled arm in #16477.** `papers/neuron-development/` shows that Pythia-70m's loss plateaus at step 16,000 while neurons keep moving and $\hat{\lambda}$ surges 12×. Harmonic loss targets the same Softmax norm-growth mechanism as StableMax (#16486) and Z-loss (#16489) by replacing dot-product Softmax with finite Euclidean targets.
- **Fixes the paper's missing controls in our testbed (#16474, #16477).** To test whether Harmonic loss beats cross-entropy, #16477 must run matched learning-rate sweeps without a 10× LR advantage. It must also use at least 3 seeds at matched FLOPs and matched tokens.
- **Tests the unmeasured neuron claim.** The paper never audits hidden MLP neurons or circuit compactness. Our SVA $k_{50}$ circuit test, adjacent-checkpoint pole correlations and blinded audit (#16478) will test whether finite-target geometry yields cleaner MLP neurons.
- **Keep `n` as a swept hyperparameter.** Appendix E notes that transformers are sensitive to the harmonic exponent $n$, and Section 5 uses $n = \sqrt{d_{\text{embed}}}$. Any arm in #16477 should verify $n$ on a short pilot before committing compute.
- **No change to the protocol.** Nothing here changes the review gates or `PROTOCOL_VERSION`.
