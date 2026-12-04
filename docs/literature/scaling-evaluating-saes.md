# Scaling and Evaluating Sparse Autoencoders

**Citation.** Leo Gao, Tom Dupré la Tour, Henk Tillman, Gabriel Goh, Rajan Troll, Alec Radford, Ilya Sutskever, Jan Leike and Jeffrey Wu, all of OpenAI. The Superalignment Interpretability team did the work. "Scaling and evaluating sparse autoencoders". [arXiv:2406.04093](https://arxiv.org/abs/2406.04093), version 1 of 6 June 2024, the only version. Preprint, no venue given. The code is at [github.com/openai/sparse_autoencoder](https://github.com/openai/sparse_autoencoder), with a feature viewer that OpenAI hosts. The acknowledgements give no outside funding. The work ran at OpenAI, on GPT-4 among other models.

**Status.** Used. `scripts/train_transcoders.py` trains the `qwen2.5-0.5b-transcoders` with this paper's top-k activation and AuxK loss, and cites it. The model card in `hf_models/qwen2.5-0.5b-transcoders/README.md` does too.

**Read.** On 2026-12-03, by this page's author, a model (Claude Opus 5.5). It fetched the abstract page and the HTML of version 1 and read the whole text as plain text. That covers Sections 1 to 7 and Appendices A to G and I. We did not read Appendix H, the probe results by task. We did not see the figures or the PDF. Most scaling results are in figures, so this page gives the fitted constants but no plotted values.

## Summary

**Claim.** k-sparse (top-k) autoencoders set sparsity directly and beat ReLU autoencoders on the sparsity–reconstruction frontier. With a tied encoder start and an auxiliary loss, they keep dead latents few even at 16 million latents. Their loss follows clean scaling laws in width and k. New metrics of feature quality "all generally improve with autoencoder size".

**Method.**

- **Models and site.** The residual stream of GPT-2 small at layer 8, and of GPT-4-family models at 5/6 of the depth. All runs use a context of 64 tokens.
- **Inputs.** The authors subtract the mean over `d_model` and scale each input to unit norm. They report MSE divided by the error of always predicting the mean activation.
- **TopK.** `z = TopK(W_enc(x − b_pre))`, with loss `‖x − x̂‖²`. The code also applies a ReLU.
- **Dead latents.** The encoder starts as the transpose of the decoder. AuxK models the main error `e` with the top `k_aux` dead latents, with loss `‖e − ê‖²` added at a coefficient α. A latent is dead after "typically 10 million" tokens without firing. Typical values are `k_aux` = 512 and α = 1/32.
- **Baselines.** ReLU autoencoders with an L1 penalty, Gated SAEs and ProLU (a JumpReLU), each swept over learning rate and L1 coefficient.
- **Quality metrics.** Downstream loss when the reconstruction replaces the residual stream. 1-d logistic probes on 61 binary tasks. Neuron-to-Graph (N2G) explanations scored by precision and recall. The sparsity of a latent's ablation effect on the logits.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Dead latents, largest autoencoder (16M latents) | "only 7% of latents are dead". Ablations without mitigations reach "up to 90%" dead |
| AuxK cost | Raises compute "by about 10%" |
| Tokens to convergence | About Θ(n^0.6) for GPT-2 small and Θ(n^0.65) for GPT-4 |
| Joint scaling fit on GPT-4, Equation 3 | α = −0.50, β_k = 0.26, β_n = −0.017, γ = −0.042, ζ = −1.32, η = −0.085 |
| 16M autoencoder spliced into GPT-4 | Loss equal to that of a model with "10% of the pretraining compute of GPT-4". Zero-ablation fidelity 98.2% |
| N2G explanations, TopK against ReLU at the same n and L0 | Recall ">1.5x" better, precision ">0.9x" as good |
| Ablation sparsity, GPT-2 small layer 8 | Latents affect 10–14% of `V·T` logits. Residual stream channels affect 60% |
| Activation shrinkage | Refinement raises ReLU activations on average but not TopK ones |
| TopK model, JumpReLU or TopK at test time | The two curves match only for an L0 below the training L0. Above it, JumpReLU is worse. Multi-TopK removes the gap |
| Random Gaussian data, 768 dimensions, k = 32 | L(N) exponent −0.04, against about −0.26 on GPT-2 small activations |
| Dense latents | Many appear from about k = 256, "especially for k = 512" |

The authors list their limits in Section 6. TopK forces exactly k latents per token. Many random activations of GPT-4 features "are not yet adequately monosemantic". The probe metric is "quite noisy". N2G catches only "very simple patterns". A 64-token context "is potentially too few".

## Where the claims go beyond the evidence

**No neuron baseline for interpretability.** The probe and ablation metrics compare latents with residual stream channels, not with MLP neurons. No metric compares a latent's explanation with a neuron's.

**The explanation metric is narrow.** N2G explanations are n-grams with wildcards. They rank dictionaries by how well n-grams predict their latents, not by how well a written explanation does.

**No intervals or seeds.** The scaling fits give constants with no intervals. The text names no seeds and no repeat runs. The authors call the probe metric noisy, and the GPT-4 baselines less certain than the GPT-2 ones.

**Short contexts.** Every run uses 64 tokens. The paper's own Appendix F.2 finds that later positions are harder to reconstruct. So the fits may not hold for longer windows.

**No GPT-4 weights.** The release covers GPT-2 small autoencoders and a viewer. The GPT-4 results cannot be checked from released weights.

**A small inconsistency.** Equation 2 defines TopK with no encoder bias, but Appendix C.3 discusses the effect of `b_enc`.

**Credit.** The authors state the illusion of broad explanations themselves. Section 4.3 shows that an explanation with good recall can have poor precision. They give a random-data control for the irreducible loss, and list their limits in full.

## Use in this repo

**The Qwen2.5-0.5B transcoders use this recipe.** `scripts/train_transcoders.py` trains with top-k (k = 32) and AuxK at α = 1/32. Its AuxK takes no ReLU, so a dead latent's negative pre-activation still receives a gradient. At most 0.59% of latents per layer were dead at the end of training (`hf_models/qwen2.5-0.5b-transcoders/README.md`). That is well below the paper's 7% at 16M latents, at a far smaller width of 16,384.

**Two settings differ from the paper, for reasons.** The script marks a latent dead after 500,000 tokens, not 10 million, because the whole run is 13.5M tokens. It uses `k_aux` = 256. The paper's rule, "a power of two close to d_model/2", gives 512 for Qwen2.5-0.5B's width of 896. The dead share is already small, so this choice does not need a change.

**The script does not tie the encoder start.** It starts `W_enc` as `W_dec` transposed only when input and output widths match. A transcoder maps the MLP input to the MLP output, so Gemma Scope and Llama Scope skip the tied start for transcoders too. The paper names the tied start as half of its dead-latent fix. Here AuxK alone kept the dead share small.

**The JumpReLU step has a measured cost.** The script converts each layer to one JumpReLU threshold whose L0 matches k. The paper finds that this matches top-k only below the training L0. On 11,479 held-out tokens, the conversion changes explained variance by −0.0097 to +0.0009 per layer (`layer_*.json`). JumpReLU L0 ranges from 29.1 to 34.8 against k = 32. So the cost is under one point at every layer.

**The repo's fit is the paper's normalised MSE.** The harness and the script both divide the error by the variance about the mean, as the paper does. So "explained variance" in `docs/dictionaries.md` is one minus the paper's normalised MSE.

**The precision point supports the review.** Section 4.3 warns that broad explanations score well on recall and poorly on precision. The adversarial review tests precision with hard negatives. In the GPT-2 transcoder baseline, 13 of 20 failed positive poles failed on specificity (`docs/analyses/transcoder-baseline.md`).

**The first token is a known outlier.** Appendix F.2 finds first positions easy to reconstruct but large in norm. Appendix E.6 finds a dense first-position latent in every GPT-2 small run. The repo's fits leave each piece's first token out, and so does the transcoder training.

**No new issue.** The paper supports the current recipe. #6042 already changes the training script for GPU runs.
