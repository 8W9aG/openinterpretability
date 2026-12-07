# Gemma Scope

**Citation.** Tom Lieberum, Senthooran Rajamanoharan, Arthur Conmy, Lewis Smith, Nicolas Sonnerat, Vikrant Varma, János Kramár, Anca Dragan, Rohin Shah and Neel Nanda, all of Google DeepMind. "Gemma Scope: Open Sparse Autoencoders Everywhere All At Once on Gemma 2". [arXiv:2408.05147](https://arxiv.org/abs/2408.05147). Version 1 is from 9 August 2024 and version 2 from 19 August 2024. We read version 2. Preprint, no venue given. The weights are at [huggingface.co/google/gemma-scope](https://huggingface.co/google/gemma-scope) under CC-BY-4.0, and a demo is on [Neuronpedia](https://neuronpedia.org/gemma-scope). The text gives no funding statement. The SAEs trained on TPUv3 and TPUv5p chips.

**Status.** Used. Three presets in `openinterpretability/harness/dictionaries.py` read Gemma Scope dictionaries for Gemma 2 2B and cite this report. They are `gemma-scope-2b-transcoders`, `gemma-scope-2b-mlp-saes` and `gemma-scope-2b-res-saes`. The `commenting` skill uses its citation as the example of an arXiv locator.

**Read.** On 2026-12-03, by this page's author, a model (Claude Opus 5.5). It fetched the abstract page and the HTML of version 2 and read the whole text as plain text. That covers Sections 1 to 5, the author contributions, and Appendices A, B and C. We did not see the figures or the PDF. Almost every evaluation result in the report is a figure, so this page has few numbers.

## Summary

**Claim.** Gemma Scope is an open suite of JumpReLU SAEs on every layer and sublayer of Gemma 2 2B and 9B. It also covers some layers of 27B. The authors release it so that groups outside industry can do "more ambitious safety and interpretability research".

**Method.**

- **Architecture.** JumpReLU SAEs, with a learned threshold per latent. The loss adds an L0 penalty to the squared error. Straight-through estimators train the thresholds, with a bandwidth ε = 0.001.
- **Sites.** Attention head outputs before `W_O`, MLP outputs after the post-MLP RMSNorm (Section 3.1), and the post-MLP residual stream. Appendix B adds one suite of transcoders on Gemma 2 2B.
- **Transcoders.** They read the MLP input "just after the pre-MLP RMSNorm", with the norm's gain folded into the MLP weights. They reconstruct "the MLP sublayer's output". They do not use the SAEs' tied encoder start or pre-encoder bias.
- **Data.** Text from the pretraining distribution of Gemma 1. The data leaves out BOS, EOS and padding tokens. SAEs of 16.4K latents train on 4B tokens, 1M-wide ones on 16B, and the rest on 8B.
- **Training.** Adam with β = (0, 0.999), learning rate 7 × 10⁻⁵, batch 4,096. The sparsity coefficient warms up over 10,000 steps. A fixed scalar scales the inputs to unit mean squared norm, and Appendix A folds it back into the weights.
- **Metrics.** Mean L0, delta LM loss and fraction of variance unexplained (FVU). FVU divides by the error of always predicting the mean. Each runs on 2,048 sequences of 1,024 tokens.
- **Interpretability.** The report repeats the human and LLM ratings of Rajamanoharan et al. (2024b) for some 9B SAEs. It runs no new interpretability study.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Size of the release | "more than 400" SAEs in the main release, over 2,000 with all sparsities, more than 30 million latents |
| Compute and storage | "over 20% of the training compute of GPT-3", and about 20 PiB of saved activations |
| Delta loss by site | "consistently higher for residual stream SAEs" than for MLP and attention SAEs. FVU is "roughly comparable across sites" |
| Reconstruction by position, 9B middle layer, 131K width | MLP SAE loss "peaks at around the tenth token before gradually declining slightly". Attention and residual losses rise with position |
| Interpretability (from Rajamanoharan et al.) | "little discernible difference between JumpReLU, TopK and Gated SAEs" |
| Base SAEs on 9B IT rollouts | Loss increases "almost as small" as those of SAEs trained on the IT model |
| Pile subsets | Best on DeepMind mathematics, worst on Europarl |
| bfloat16 inference | "negligible impact" against float32 |
| Transcoders against MLP-output SAEs, Gemma 2 2B (Appendix B) | Transcoders "cause a greater increase in loss" at a fixed L0. This "reverses the trend from GPT-2 Small" in Dunefsky et al. |

The authors state that "there is no consensus on what constitutes a reliable metric" for SAE quality. For the transcoder result, they list four possible causes, among them errors in their own implementation.

## Where the claims go beyond the evidence

**A release, not a test.** The report shows that the dictionaries reconstruct well at low L0. It does not test whether their latents are interpretable, except through a figure copied from earlier work on three 9B layers.

**Results live in figures.** The text gives almost no fidelity numbers per layer or site. A reader must take them from Figures 2 to 23 or from the released files.

**The transcoders' target is not stated exactly.** Gemma 2 normalises the MLP's output before adding it to the residual stream. Appendix B says only "the MLP sublayer's output", which could mean before or after that norm. Section 3.1 is exact for the MLP SAEs, which read the output after the norm.

**No seeds or intervals.** The text reports no repeat of any run and no interval on any metric. Delta loss by position is "noisy", in the authors' words.

**Small inconsistencies.** The text writes "Gemma 2B", "Gemma 2.6B PT" and "Gemma 2 2B" for the same model. The caption of Figure 18 says "Gemma 2 2B has 42 layers", which is the 9B model's count.

**Credit.** The authors run a test on a data set they did not train on (Pile subsets) and on an IT model. They report that their transcoders lose to their SAEs, and they list their own possible errors as one cause.

## Use in this repo

**The repo had to find the transcoders' target by measurement.** The comment on `gemma-scope-2b-transcoders` says that they reconstruct the output after Gemma 2's post-MLP norm. Against the down projection's raw output, the fit is −180. Read at `mlp_in_normalized`, they explain 63% at layer 5 and 32% at layer 12. The report's wording leaves this open, so the measurement settles it.

**The repo's fits agree with Appendix B.** `docs/dictionaries.md` gives 32–63% for the Gemma Scope transcoders, 63–70% for the MLP-output SAEs and 76–93% for the residual SAEs. These are fits on our scan corpus through position 1,024, with each piece's first token left out. The report measures delta loss, not variance, so the two do not compare one for one. But both say that the transcoders fit worse than the MLP SAEs on Gemma 2.

**That matters for the baseline design.** `docs/dictionaries.md` plans to compare a transcoder, an MLP-output SAE and a residual SAE on one model. The aim is to separate the effect of the basis from that of the site. On Gemma 2 the transcoders are also the weakest fit. A gap between transcoder latents and MLP-SAE latents could then come from fit quality as well as from the objective. Each scan records its dictionary's fit (`dictionary_profile`), so a reader can check this.

**Canonical widths come from Neuronpedia, not from the report.** The presets choose, for each layer, the 16k SAE whose L0 is closest to 100. That rule is Neuronpedia's. The report releases several sparsities per site, and the text we read names no canonical one.

**Gemma 2 is not a registry model.** No configured or signed model in `pyproject.toml` is a Gemma model. #3332 would add Gemma 3 1B with Gemma Scope dictionaries for its baseline arm. Until a Gemma model is in the registry, these presets support the dictionary comparison only.

**The commenting skill's example is right.** `(Lieberum et al., 2024, arXiv:2408.05147)` names the first author, the year of both versions and the right identifier.

**No new issue.** #3332 and the next steps in `docs/dictionaries.md` already hold the work that this report bears on.
