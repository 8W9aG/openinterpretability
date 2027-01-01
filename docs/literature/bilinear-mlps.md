# Bilinear MLPs enable weight-based mechanistic interpretability

**Citation.** Michael T. Pearce (Independent) and Thomas Dooms (University of Antwerp), equal contribution. Alice Rigg (Independent), Jose Oramas (University of Antwerp, sqIRL/IDLab) and Lee Sharkey (Apollo Research). "Bilinear MLPs enable weight-based mechanistic interpretability". arXiv:2410.08417 [cs.LG], v1 10 October 2024, v2 25 June 2025, under CC BY 4.0. The arXiv comments field states "Accepted to ICLR'25". We did not check the proceedings page. [Paper](https://arxiv.org/abs/2410.08417) and [code](https://github.com/tdooms/bilinear-decomposition) (MIT licence, live). No model or demo links appear in the paper. The work began at AI Safety Camp. MATS supported Pearce and Rigg, CoreWeave gave compute for fine-tuning, and the Flemish Government funded the work through AI Vlaanderen. The paper states no tool disclosure. **Mismatches:** the arXiv abstract page writes "Jose M. Oramas", while the paper HTML writes "Jose Oramas". The v2 Reproducibility Statement and Appendix G still say they omit the code link for anonymity, although Footnote 0 prints the GitHub URL. The MATS link contains a double `https://https://`.

**Status.** Not applicable. None of the registry's models uses bilinear MLPs. Fine-tuning a SwiGLU model to become bilinear changes the model and raises its loss. In language models, the method also relies on data-trained SAEs rather than reading single neurons from weights alone.

**Read.** On 2026-12-06 a `web-fetch` subagent read the abstract page and the full v2 HTML at `https://arxiv.org/html/2410.08417`. A script converted the downloaded HTML to plain text, so no model summarised the source text. We read the abstract, Sections 1–6, all nine tables, all figure captions, the statements and Appendices A–O in the source's own words. We did not see the raster or SVG figure images, so numbers shown only in plots are missing. We did not read v1 or the PDF. The reader was this page's author, a model, through that subagent's report.

## Summary

**Claim.** Dropping the elementwise activation from a gated linear unit (GLU) gives a bilinear MLP whose weights form a third-order tensor. For any chosen output direction, eigendecomposition of the resulting symmetric interaction matrix reveals low-rank input features and circuits from the weights.

**Method.**

- **Architecture.** A GLU computes `P((Wx) ⊙ σ(Vx))`. A bilinear layer removes `σ`, giving `P((Wx) ⊙ (Vx))`. Folding `P` into the weights gives a third-order tensor `B` with entries `b_ijk`. For an output direction `u`, the symmetric interaction matrix `Q = u · B` decomposes as `Σ λ_i v_i v_i^T`. Its output is `Σ λ_i (v_i^T x)^2`.
- **Three analysis paths.** Given input and output features, project `B` into both bases. Given only an output direction `u`, eigendecompose `Q` and keep the top `k` eigenvalues by magnitude. Given neither, flatten `B` and run higher-order SVD (HOSVD).
- **Image models.** Single bilinear layer (hidden width 512 in Figure 3) between linear embedding and unembedding, trained on MNIST, Fashion-MNIST and the Casper (2023) binary similarity task. Default MNIST training uses input noise norm 0.5, weight decay 1.0, AdamW and 20–100 epochs (Table 1). Adversarial masks use rows of the pseudoinverse of the top 10 positive eigenvectors, against a random permutation baseline.
- **Language models.** Three bilinear Transformers: `ts-tiny` (6 layers, 512 width, ~33M parameters) trained on ~2B deduplicated TinyStories tokens with a 4,096-token lowercase BPE vocabulary. Two FineWeb models, `fw-small` (12 layers, 162M) and `fw-medium` (16 layers, 335M), train on ~32B tokens (Tables 2 and 3).
- **SAEs and baselines.** TopK SAEs (`4x` expansion, `k = 30`, ~150M tokens, Table 4) on `resid_mid` and `mlp_out` supply input and output directions in language models. Appendix I compares Bilinear, ReGLU and SwiGLU on a 6-layer ~30M TinyStories model. Appendix J fine-tunes TinyLlama-1.1B (pretrained on 3T tokens) on 400M FineWeb tokens while ramping Swish `β` from 1 to 0 over the first 30% of steps.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| MNIST top eigenvector cosine across 5 runs (Sec 4.2) | 0.8–0.9 depending on size (90% CI in Fig 5) |
| MNIST truncation to a handful of eigenvectors (Sec 4.2) | Accuracy drop of 0.01% (details in App F) |
| `ts-tiny` Layer 4 `not-good` / `not-bad` SAE decoders (Sec 5.1) | Features 1882 and 1179, decoder cosine −0.975 |
| `not-good` interaction spectrum vs cross-interaction SD (Sec 5.1, App N) | Outlier eigenvalues +0.62 and −0.66, typical SD 0.004 |
| Two-eigenvector correlation with `not-good` activation (Sec 5.1) | 0.66 overall, 0.76 at large activations (when active) |
| Active-only correlation across 3 LMs at ~2/3 depth (Sec 5.2) | ~0.65 with 1 eigenvector, >0.75 for most features with 2 |
| `fw-medium` L12 `16x` SAE over 1× to 16× steps (Table 5) | Normalized MSE 0.17 to 0.15, loss recovered 0.60 to 0.66, mean correlation 0.17 to 0.59 |
| 6-layer TinyStories loss, constant epochs (Table 6) | Bilinear 1.337, ReGLU 1.332, SwiGLU 1.321 (6% more epochs for bilinear) |
| 6-layer TinyStories loss, constant time (Table 6) | Bilinear 1.337, ReGLU 1.337, SwiGLU 1.336 |
| TinyLlama-1.1B fine-tuned to `β = 0` over 400M tokens (App J) | Loss about 0.05 above continued SwiGLU baseline |

## Where the claims go beyond the evidence

- **"From weights alone" breaks down in language models.** The abstract says the method finds language model circuits from weights alone. Section 5 still needs SAEs trained on ~150M tokens to supply both input and output directions. Appendix H shows mean two-eigenvector correlation jumps from 0.17 to 0.59 across 16× SAE steps while MSE moves from 0.17 to 0.15. The low-rank fit is thus a joint property of the data-trained SAE and the weights.
- **Active-only correlation hides inactive noise.** Section 5.2 computes correlations only on tokens where the SAE feature is already active. It drops inactive tokens because noise lowers their correlation. Without unconditional correlation or false-positive rates, the paper does not show that two eigenvectors separate active contexts from inactive ones.
- **No causal test in the language circuit.** Section 5.1 cherry-picks one layer-4 sentiment-negation circuit in a 33M-parameter TinyStories model. Unlike the MNIST experiments, it runs no ablation, patching or steering on that circuit, only correlation and projection plots. Multi-layer bilinear composition is never tested.
- **No interpretability baseline on standard MLPs.** The paper calls bilinear layers an interpretable replacement for SwiGLU and GELU. It never compares its circuits against transcoders, attribution patching or SAE circuits on a matched SwiGLU or GELU model.
- **Few nulls, few seeds and no statistical tests.** Only Figure 5 reports multi-run intervals (5 runs, 90% CI). Table 6 calls bilinear equally compute efficient from single-run losses of 1.337 and 1.336 on one 30M model with no seeds or intervals. Only two random baselines appear: permuted adversarial masks and a Gaussian random matrix in Appendix N. There is no random-direction baseline for Section 5.2's correlations, and the paper reports zero p-values.
- **Small contradictions and unfinished links in v2.** Section 5.1 calls blue squares negative-sentiment features in one paragraph and positive-sentiment features in the next. Figure 19's caption swaps its left and right panels against the Appendix E text. Appendix G.2 points TinyStories to Table 3 instead of Table 2. Appendix G.2 calls 16-layer `fw-medium` a GPT2-medium architecture, though GPT-2 medium has 24 layers. The bias augmentation in Section 2 repeats `b_2`, and Section 3.1 swaps tensor indices. The Reproducibility Statement promises public models and an interactive demo with no links, and Contributions omits three of the five authors.

The authors state several limits themselves. Deeper models need dataset-trained output directions such as SAEs, and HOSVD on MNIST is no more interpretable. Orthogonal eigenvectors give no guarantee of monosemanticity in high-rank spectra. The method does not work on standard architectures without fine-tuning, and the language circuit is cherry-picked. Footnote 1 also notes that fused kernels could remove Table 6's wall-clock tie.

## Use in this repo

- **The issue tag points too narrowly at `vocab-projection-lookahead`.** That skill and `vocabulary_lens` in `openinterpretability/harness/readouts/jlens.py` read a single neuron pole's weights through the Jacobian lens and embedding on GELU and SwiGLU models. This paper does not read single neurons. In language models it relies on SAE directions rather than unembedding projections, apart from one two-token difference in Figure 8B.
- **None of the registry's models is bilinear.** Pythia-70m and GPT-2 small use GELU, and Qwen2.5-0.5B and Qwen2.5-1.5B use SwiGLU (`openinterpretability/harness/hooks.py`). Fine-tuning TinyLlama-1.1B to `β = 0` leaves a loss gap of about 0.05 after 400M tokens and yields a different model, not a reading of the registry's weights.
- **The paper bypasses the hidden neuron basis.** The word "neuron" appears once in the paper. Folding `P` into `B` sums away the hidden units and gives a separate eigenvector basis for each output direction `u`. That cannot test whether a model's native neuron basis is clean, which is the registry's unit (`papers/spd-input-projections/`).
- **Deep language models agree with our weight-only ceiling.** In [`papers/token-set-ceiling/README.md`](../../papers/token-set-ceiling/README.md), only 147 of 826 passing explanations across four models (17.8%, 95% interval 15.3%–20.6%) are token-set rules. In the middle third of layers, that share is 0%–9%. Static weight-projection kurtosis also fails to predict VERIFIED in [`docs/analyses/weight-kurtosis.md`](../analyses/weight-kurtosis.md), with output AUC 0.51 (0.45–0.57) and input AUC 0.54 (0.48–0.60). Pearce et al. hit the same wall: unembedding directions work in one-layer image models, but deeper language models still need data-trained SAEs. That context bears on #3446 and [`rotate.md`](rotate.md).
- **One mathematical link to Qwen's SwiGLU.** [`glu-variants.md`](glu-variants.md) and `papers/default-on-poles/` note that a SwiGLU neuron multiplies two input directions, `silu(gate) * up`. Appendix J writes SwiGLU as `Swish_β` at `β = 1` and bilinear as `β = 0`. When a Qwen gate is strongly open, `silu(z)` is close to `z`, so one neuron acts locally like a rank-one bilinear interaction of `gate` and `up`. That link connects to #7127's check of gate-open activity, without changing the protocol or requiring a new issue.
- **No question for the maintainer.**
