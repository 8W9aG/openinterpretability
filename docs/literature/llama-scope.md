# Llama Scope

**Citation.** Zhengfu He, Wentao Shu, Xuyang Ge, Lingjie Chen, Junxuan Wang, Yunhua Zhou, Frances Liu, Qipeng Guo, Xuanjing Huang, Zuxuan Wu, Yu-Gang Jiang and Xipeng Qiu. "Llama Scope: Extracting Millions of Features from Llama-3.1-8B with Sparse Autoencoders". The affiliations are Fudan University, the Shanghai Innovation Institute and the Shanghai Artificial Intelligence Laboratory. [arXiv:2410.20526](https://arxiv.org/abs/2410.20526), version 1 of 27 October 2024, the only version. Preprint, no venue given. The checkpoints are at [huggingface.co/fnlp/Llama-Scope](https://huggingface.co/fnlp/Llama-Scope). The training code is at [github.com/OpenMOSS/Language-Model-SAEs](https://github.com/OpenMOSS/Language-Model-SAEs). We saw no funding statement.

**Status.** Used. Three presets in `openinterpretability/harness/dictionaries.py` read Llama Scope's 8x dictionaries for Llama 3.1 8B: `llama-scope-8b-res-saes`, `llama-scope-8b-mlp-saes` and `llama-scope-8b-transcoders`. `_from_lm_sae` converts their checkpoint format. `scripts/train_transcoders.py` copies their move from top-k to one JumpReLU threshold.

**Read.** On 2026-12-03, by this page's author, a model (Claude Opus 5.5). It fetched the abstract page and the HTML of version 1 and read the whole text as plain text. That covers Sections 1 to 6 and Appendices A to D. We did not see the figures or the PDF. Most fidelity results are in Figures 2, 5, 6 and 10, so this page has no fidelity number per layer.

## Summary

**Claim.** Llama Scope is a suite of 256 top-k SAEs and transcoders on every layer and sublayer of Llama-3.1-8B-Base. The authors say that their changes to top-k SAEs train well, and that the SAEs carry over to longer contexts and to the Instruct model.

**Method.**

- **Sites.** Four per layer: the post-MLP residual stream (R), the attention output (A), the MLP output (M) and a transcoder (TC). The transcoder "takes in the layer-normalized residual stream as input and attempts to predict MLP output".
- **Widths.** 8x (32K latents) and 32x (128K latents) the hidden size of 4,096, for all 32 layers.
- **Changes to top-k.** The top-k choice weighs each latent by its decoder norm, so the decoder is not renormalised during training. K anneals from the model width to K over the first 10% of steps. There is no auxiliary loss, because dead latents are "rarely an issue".
- **JumpReLU at inference.** After training, the authors set one threshold θ so that "K features fire at each position in expectation". So a latent fires on its own pre-activation alone.
- **Normalisation.** Training scales inputs, and for transcoders outputs too, to a norm of √D. Section 3.3.4 folds the scales back into the weights and sets decoder columns to unit norm.
- **Data.** SlimPajama, in bfloat16, with each document cut to 1,024 tokens. Training leaves out start and end tokens.
- **Training.** Adam, learning rate 8e-4, warmup over 10K steps, linear decay over the last 20%.
- **Metrics.** L0, explained variance and delta LM loss, on 50 million held-out tokens. The paper defines explained variance as `1 − ‖x − x̂‖² / ‖x‖²`, which does not subtract the mean.
- **Interpretability.** GPT-4o reads the 20 top contexts of each latent and gives a score from 1 to 5. It scores 128 random latents from each of six SAEs, 768 in all.
- **Baselines.** Vanilla ReLU SAEs of the same width and site, and a random-projection bound for decoder cosines.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Top-k against vanilla, residual SAEs at quartile layers | L0 falls "from around 150 to 50", with equal or better explained variance and delta LM loss |
| All 256 SAEs (Figure 10, text only) | Top-k matches or slightly beats vanilla on reconstruction, with "significantly better L0" |
| Interpretability, 768 latents, GPT-4o | "no significant difference between TopK and Vanilla SAEs". About 10% "are not interpretable" (score 1), by a manual check of a subset |
| Inactive latents, the authors' target | about 10% that do not fire in 100,000 tokens. Latents with firing rate above 0.1 kept below 2% |
| Long context, 166 L-Eval documents cut to 8,192 tokens (1.3M tokens) | Loss in the last 1,024 tokens is 0.0086, "a 12% increase". L0 rises "from 50 to 55" |
| L15R-32x on the Instruct model, Wildchat, 4K chats | Delta LM loss 0.162 on the base model, 0.090 on Instruct, at the same L0 |
| Instruct model, all residual SAEs | No significant drop "with the exception of L31R-8x and L31R-32x" |
| Random cosine bound (Johnson–Lindenstrauss) | ε = 0.174 for 8x and 0.186 for 32x. Random maxima 0.09 and 0.10 |
| JumpReLU at inference, 32 LXR-8x SAEs (Appendix C) | Results with and without it are "nearly identical" (Figure 11) |
| Decoder norm in top-k (Appendix C) | The unit-norm version is worse by "at least a 0.05 drop in variance explained" |

The authors state that their interpretability scores look only at top activations. They also suspect "bugs in replicating" the unit-norm baseline in their last ablation.

## Where the claims go beyond the evidence

**The interpretability test is thin.** GPT-4o scores latents from their 20 top contexts on a scale it judges itself. The test has no neuron or random-direction arm, and covers three residual layers. The manual check covers "a subset", of unstated size.

**"Significant" has no test behind it.** The text uses "significantly" for L0, for interpretability and for cosine similarity. It reports no seeds, intervals or statistical tests.

**The threshold's scaling is not given.** Section 3.3.4 shows how weights and biases change when the authors fold the normalisation in. It does not say how θ changes. A user must recover it from the code or from Neuronpedia.

**Explained variance is not the usual one.** The paper's formula divides by ‖x‖², not by the variance about the mean. On a residual stream with a large mean, that inflates the figure. So these numbers do not compare with fits that subtract the mean, as Gemma Scope's FVU does.

**Small inconsistencies.** Section 3.3.2 says that without annealing some latents fire only after "halfway". Appendix C says "about 1/3 of the training steps". Section 4.5.1 says that degradation "converges at around 8192 tokens", but the test documents stop at 8,192.

**Credit.** The authors report the cost of their online activation method in Appendix A.3. They flag that their last baseline may be buggy, and they give a random baseline for decoder cosines.

## Use in this repo

**The repo reads three of these dictionaries.** The presets take the 8x checkpoints, which the Llama Scope README recommends. On our scan corpus, through position 1,024, the residual SAEs fit 54–86%, the MLP SAEs 30–84% and the transcoders 44–87% (`docs/dictionaries.md`). Those fits subtract the mean, so they are lower than the paper's formula would give.

**The transcoders' input matches the text.** The transcoder preset reads `mlp_in_normalized`. That is the best of three input sites at every layer that the repo checked, and it agrees with "the layer-normalized residual stream".

**The threshold came from Neuronpedia.** `_from_lm_sae` reads θ as Neuronpedia does. A latent is active where its pre-activation exceeds θ times the input scale. With that reading, two layer-15 latents match Neuronpedia's activations to bf16 precision. But it gives L0 33 at layer 15 on our corpus, against the paper's K of 50. Taking θ unscaled gives L0 228. #8878 measures L0 on SlimPajama to tell a corpus effect from a misread threshold.

**The repo's own transcoders copy the JumpReLU step.** `scripts/train_transcoders.py` trains with top-k, then picks one threshold that keeps k·T activations on a batch. That gives a latent an activation that depends on its own pre-activation only, which `Dictionary.feature` needs. On 11,479 held-out tokens, the conversion changes explained variance by −0.0097 to +0.0009 per layer (`hf_models/qwen2.5-0.5b-transcoders/layer_*.json`). This agrees with the paper's "nearly identical" result.

**The Instruct result bears on the signed model.** The registry's signed model is Llama-3.1-8B-Instruct, but the presets name the base model. The paper tests only residual SAEs on Instruct, and finds them sound except at layer 31. It does not test the transcoders or MLP SAEs. #6047 would train skip transcoders on the Instruct model itself.

**One follow-up.** #8878 holds the L0 question above, at priority low. No Llama Scope latent has a verdict yet, so no record depends on it.
