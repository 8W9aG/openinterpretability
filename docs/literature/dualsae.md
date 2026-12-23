# Separating Interpretability and Reconstruction in Sparse Autoencoders (DualSAE)

**Citation.** Anh Tien Nguyen (Stony Brook University), Dimitris Samaras (Stony Brook University) and Mahdi S. Hosseini (Concordia University and Mila–Quebec AI Institute). The title is *Separating Interpretability and Reconstruction in Sparse Autoencoders*. It is arXiv 2611.25165 [cs.LG], v1 of 18 November 2026, v3 of 26 November 2026. The page reviews v3. Preprint, no venue given. Code: <https://github.com/AtlasAnalyticsLab/DualSAE>. No data repository is linked. Funding: NSERC-DG, an Amazon Research Award, a Gina Cody RIF and two NSF grants. The authors used Claude Code for code and ChatGPT for proofreading. The arXiv licence is CC BY-NC-SA 4.0.

**Status.** Not applicable. DualSAE changes how an SAE is trained. The repo trains plain dictionaries as baselines, and it audits latents with the same protocol as neurons. The paper has no null and no unit-level test. Its monosemanticity score does not replace our gates.

**Read.** On 2026-12-23 a reading subagent fetched `https://arxiv.org/abs/2611.25165` and the v3 HTML at `https://arxiv.org/html/2611.25165`. It returned Sections 1 to 6, the references, the LLM-usage statement, Appendices A to C and most of D in the paper's own text. It did not read Appendix E in full (topic modelling, hypothesis generation, LLM steering) or the end of Appendix D. It saw no figures, so chart values are unverified. Numbers below come from tables, captions and text only. I did not run the authors' code.

## Summary

**Claim.** A standard SAE must use one code for both reconstruction and interpretability. DualSAE adds a residual branch that takes the part of the input that the sparse code misses. The authors say this leaves the sparse code more monosemantic and the total reconstruction better. They report both gains on vision and language encoders.

**Method.**

- **Architecture.** The Sparse Branch is a standard SAE. It gives x^M. The Residual Branch reads r = x − x^M and gives r̂ through one Linear(d,d) layer and a GELU. The output is x^M + r̂.
- **Loss.** Reconstruction loss, sparsity loss and a decorrelation loss that penalises overlap of r̂ with the active sparse decoder directions. The decorrelation weight γ is 0.01 in the main runs.
- **Training.** The Sparse Branch trains alone for 2,500 steps. Then both branches train together.
- **Vision.** Frozen ViT, CLIP and SigLIP2 embeddings on ImageNet-1K and OpenImagesV7. Six SAE variants (TopK, BatchTopK, JumpReLU, Gated, Matryoshka, CB-SAE) and their DualSAE versions. 8,192 latents, k = 64, 50 epochs, three seeds.
- **Language.** Pythia-410m-deduped, residual stream after block 12. OpenWebText and a GitHub code set. 8,192 latents, L0 = 64, 64M training tokens, two held-out sets of 200K tokens.
- **Metrics.** Pooled R², MonoScore (an activation-weighted cosine similarity of co-activating inputs), class purity, KNN and linear-probe accuracy. For language, also ΔCE and KL.
- **Baselines.** The standard SAE of each variant, a parameter-matched wider SAE and a "sequential" SAE with a frozen Sparse Branch. Ablations vary γ, the projector and the expansion ratio.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Abstract | About 29% relative gain in reconstruction and 34% in monosemanticity score. The pooling is not stated |
| ImageNet-1K, 18 settings (Section 5.1) | R² +27.1% on average, KNN +1.8%, linear probe +1.2%, MonoScore +31.2%, purity +113.8% |
| ViT, TopK, ImageNet-1K (Table 5, mean of 3 seeds) | R² 0.8081 → 0.9661. MonoScore 0.2375 → 0.4874 |
| SigLIP2, TopK, OpenImagesV7 (Table 5) | R² 0.5846 → 0.9690 |
| Pythia layer 12, OpenWebText, BatchTopK (Table 2) | ΔCE 0.6587 → 0.2118. R² 0.9432 → 0.9887. MonoScore 0.4982 → 0.9695 |
| Sequential baseline (Figure 8) | DualSAE raises MonoScore 10.5–43.3% over it |
| All 36 pairs (Appendix C.5) | R² higher in 36 of 36, by 0.12 to 0.33. MonoScore higher in 35 of 36 |
| Expansion ×16 | Dead latents reach 60% for DualSAE and 80% for the standard SAE |

## Where the claims go beyond the evidence

- **No null or random baseline.** The reading found no random-direction, shuffled-token or random-init control for R² or MonoScore. The closest controls are the wider SAE and the frozen-branch baseline.
- **The score uses the same encoder.** MonoScore measures similarity in the encoder that the SAE decomposes. The authors say this can favour latents that group inputs close in that space. They add that their values do not compare with the original MonoScore paper.
- **The split depends on labels.** The separation of semantic from non-semantic content is defined by label predictiveness. The KNN and linear-probe checks use the same labels.
- **No intervals.** Results are mean ± standard deviation over three seeds. The reading saw no confidence interval or significance test.
- **Unclear headline averages.** The abstract's 29% and 34% do not match Section 5.1's 27.1% and 31.2%. The pooling is not stated.
- **No trade-off curve.** The paper claims a better trade-off, but most comparisons use one k, 64. It shows no frontier.
- **Narrow scope.** One language model, one layer and 410M parameters. The authors say that end-to-end trained and multimodal reasoning models remain untested.
- **Qualitative figures.** The selection rule for the example latents is not stated.

The authors name two limits themselves. DualSAE adds training choices: the decorrelation weight, the residual design and the warm-up length. And their absolute MonoScore values do not compare with earlier work.

## Use in this repo

**What the repo does that matches.** `docs/dictionaries.md` trains plain SAEs and transcoders as the learned baseline. It records each dictionary's fit next to its latents (`dictionary_profile`). A latent is read against that fit, which is the quantity DualSAE changes.

**Where the argument applies.** The paper's point is that a code with a residual branch is a different object. A latent of a DualSAE explains less of the input on its own. A comparison of our native poles with a DualSAE's latents would pair our unit with a unit whose reconstruction share is lower by design. The baseline's share VERIFIED would then say little about the dictionary as a reconstruction.

**Where it does not apply.** Our baseline takes random latents of a published or locally trained dictionary. The repo has no DualSAE for its models, and the paper trains none for Qwen2.5-0.5B or GPT-2. Our verdicts come from scans, review and gates, not from MonoScore. MonoScore needs an encoder and image-style label sets, and the repo has neither for its poles.

**What would change.** Nothing now. If a DualSAE for a registry model appears, the baseline could take its sparse latents as a third arm. Its verdicts would then be read against the sparse branch's own fit, not the total fit. I opened no issue, because the repo has no such dictionary and the paper has no null that would carry over.

**Question for the maintainer.** None.
