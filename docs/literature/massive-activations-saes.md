# Massive Activations Confound Sparse Autoencoders

**Citation.** Nathan Delisle and Chenhao Tan (University of Chicago). "Massive Activations Confound Sparse Autoencoders". [arXiv:2611.13548](https://arxiv.org/abs/2611.13548), version 1 of 10 November 2026, the only version. The arXiv comments say "Accepted at NeurIPS 2026 (poster)". Code is at [github.com/nathandelisle/massive-saes](https://github.com/nathandelisle/massive-saes), and the trained SAEs are at [huggingface.co/nathandelisle/massive-saes](https://huggingface.co/nathandelisle/massive-saes). Funding: AWS Activate compute credits, and the authors declare no competing interests. LLMs explain and score features in Section 6.3 and Appendix G. The paper makes no statement about LLM help with the text or the code.

**Mismatch.** The arXiv journal reference says NeurIPS volume 39, but the PDF footer says the "40th Conference". The abstract and the body give different ranges for the main result (see *Where the claims go beyond the evidence*).

**Status.** Planned. The repo trains no residual-stream SAEs, and its transcoder fits already leave out the first token. But `docs/dictionaries.md` reports each preset's fit as total variance explained only. #13566 measures the fit with the dominant direction removed, as the paper proposes.

**Read.** On 2026-12-16 a `web-fetch` subagent read the paper for this page's author, a model (Claude Opus 5.5). The HTML came back only as a summary, and it stopped in Appendix I. The subagent then read the PDF of version 1 as text. It had the abstract, Sections 1 to 8 and the checklist in the source's own words. It also had Appendices A, B, C.1, D.2 to D.4, E, G to J and L, and the start of K and M. It did not read Appendices C.2, C.3, D.1, F.2 to F.4, the tables of K.2, the results of M.2 or the references closely. Nobody saw the figures as images.

## Summary

**Claim.** In most language models, one direction of the residual stream holds most of the variance. A sparse autoencoder (SAE) spends its most important features on that direction. These features don't recur across training seeds, and total variance explained hides how badly the SAE fits the rest. Training the SAE on the activations with that direction removed ("PC1 bypass") fixes much of this.

**Method.**

- **Models and sites.** The residual stream "after the layer's attention and MLP, before the next layer's normalization". Models: GPT-2, Pythia-70M-deduped, 160M, 1.4B and 6.9B, Qwen-2.5-7B, Llama-3.1-8B and 70B, and Gemma-2-2B and 9B. One default layer for each, for example GPT-2 layer 6 and Qwen layer 14.
- **SAEs.** TopK SAEs with 4d features and k = 64, trained for 20,000 steps. Also BatchTopK, JumpReLU, Gated and ReLU with an ℓ1 penalty. Other runs use crosscoders on Pythia-1.4B and a DINOv2 vision model.
- **Data.** 5M tokens of WikiText-103, in 128-token sequences. Special tokens stay in, so the first position is part of the fit. Activations are mean-centred, and PC1 is the first principal component of 50,000 activations.
- **Metrics.**
  - FVU, and "content FVU": the FVU after the projection onto PC1 is removed.
  - A feature's importance: the rise in cross-entropy when the feature is set to zero in the reconstruction.
  - A feature is shared with another seed when some decoder direction there has a cosine of at least 0.7 with it. Sharing is from seed 42 to seeds 137, 0, 1 and 2.
- **Baselines.** The dictionary-wide sharing rate, 50 random features, three untrained models, random-direction bypass and fixed PCA.

**Findings, as the source reports them.** Every number is from the PDF text.

| Setting | Result |
| --- | --- |
| PC1's share of variance, across models | "70–99.9%", up to 99.9% for Qwen-2.5-7B layer 14 |
| PC1's share in untrained Pythia-160M | About 3.7–5.0% at every layer, against 92.7% trained at layer 3 |
| Top 50 features by importance, GPT-2 | 47 of 50 have no match in another seed, against about 27 of 50 random features |
| Top 50 features, five models | "43.5–48 of the top 50 features fail to recur", against "19–27" random |
| Sharing against PC1's share, across models | Pearson r = −0.93, Spearman ρ = −0.73 |
| Qwen-2.5-7B SAE fit | 99.96% of total variance explained, 33.0% of content variance unexplained |
| PC1 bypass, top-50 sharing | From 4–39.5% to 73–99.5% (Table 5) |
| PC1 bypass, cost of splicing the SAE in | Up to 44% less degradation (Qwen) |
| PC1's share with the first position left out (Table 53) | GPT-2 96.66% → 3.89%. Llama-3.1-8B 96.59% → 2.85%. Pythia-160M 92.41% → 88.16%. Pythia-1.4B 95.65% → 91.60%. Qwen 99.87% → 99.68% |
| Position 0 left out of the importance ranking only (Table 26, GPT-2) | Top-50 sharing from 5.5% to 70.0%, with no retraining |
| Released SAEs, content FVU over total FVU | Gemma Scope, Llama Scope and OpenAI's GPT-2 SAEs 1.02–1.05. Gemma Scope 2: 2.1. Unfiltered Qwen Scope: 98.8 |
| Autointerp AUROC, Pythia-1.4B | 0.551 standard, 0.732 with bypass |
| Autointerp, Llama-3.1-8B | Bypass is worse: −0.093, 95% CI [−0.139, −0.048] |
| Sparse probing | Bypass changes accuracy by less than one percentage point in every model |

## Where the claims go beyond the evidence

- **The abstract states one model's number as the average.** The abstract says "an average of 47 of the 50 most important features are unmatched", against "about 27 of a random 50". The body gives 43.5–48 and 19–27 across five models, and Figure 1 gives 47 and 27 for GPT-2 alone.
- **Tables disagree on the main measure.** Table 1's TopK column differs from Table 5, for example 10.0 and 6.0 for Pythia-1.4B. Appendix D.2 says that Table 1 ranks features by mean squared activation, not by importance as Section 5.2 says.
- **The first position carries much of the effect in some models, and the main text doesn't say so.** In GPT-2 and Llama-3.1-8B, PC1's share falls to under 4% once the first position is left out. Leaving position 0 out of the ranking alone gives about as much sharing as bypass in GPT-2 (Table 26). So for these models a simpler fix exists, and only an appendix reports it. In Pythia and Qwen the direction stays dominant at every position, so there the claim holds.
- **Bypass does not help everywhere.** On Llama-3.1-8B the autointerp score falls under bypass, with a 95% interval that excludes zero. In the vision model, dictionary-wide sharing falls from 28.84% to 16.62% (Table 60).
- **Few seeds and few intervals.** The default is five seeds, three for the 7–9B models and two for Llama-3.1-70B. The main-text numbers have no intervals, and the authors apply no correction for multiple comparisons.
- **One corpus and one context length.** Every SAE reads 128-token sequences of WikiText-103.
- **The authors state some limits themselves.** They say that SAEs "still leave 12–33% of the content variance unexplained", that resample-ablation results depend on the replacement, and that one Qwen run diverged. They also report two bugs of their own (Appendices A.4 and B.3). There is no separate limitations section.

## Use in this repo

- **The repo's own dictionaries are transcoders, not residual SAEs.** `qwen2.5-0.5b-transcoders` and `qwen2.5-1.5b-transcoders` read the MLP input and reconstruct the MLP output ([`dictionaries.md`](../dictionaries.md)). The paper measures only the residual stream. Its PC1 shares do not carry over to the MLP sites without a measurement.
- **The first token is already left out of the fits.** `scripts/train_transcoders.py` (`mlp_io`) skips each row's first token. `docs/dictionaries.md` measures fits "leaving out each piece's first token". By the paper's Table 53, that removes the dominant direction in GPT-2 and Llama, but not in Pythia or Qwen. The registry's main models are Qwen2.5 and Pythia-70m, so leaving out the first token may not be enough there.
- **The fits in `dictionaries.md` are total variance explained only.** For example, 59–93% for the Qwen2.5-0.5B transcoders. The paper shows that a total fit can hide a poor fit of everything but one direction. #13566 measures PC1's share and the content FVU for the Qwen transcoders. It also checks the residual-SAE presets against the paper's ratio of 1.02–1.05 for Gemma Scope and Llama Scope. The same check bears on the Pythia-70m transcoders of #6046.
- **The learned-basis baseline draws latents at random, not by importance.** The paper's main failure is in the most important features. The baseline audits random live latents, so it does not select the PC1-tiling features on purpose. But a dictionary that spends features on one direction can still lower the share of latents that a proposer can explain.
- **Protocol 0.8 agrees with the paper on the first token.** [`position-zero.md`](../analyses/position-zero.md) decides for each unit whether to leave out the first token. It reads the unit's activity there across the vocabulary. The paper's Table 53 also argues against one rule for every unit and model. The first position matters in GPT-2 and Llama, and not in Qwen.
- **An earlier analysis ruled out massive activations at the MLP's input.** [`pythia-float32-sensitivity.md`](../analyses/pythia-float32-sensitivity.md) zeroed the largest dimensions before Pythia-70m's MLP, and the head drift stayed within the spread. That is a different question from the fit of a dictionary.
- **Related pages.** [`massive-activations.md`](massive-activations.md) reviews Sun et al. (2024), whom this paper builds on.
- **No question for the maintainer.**
