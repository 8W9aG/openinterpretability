# Identically trained language models break on different jailbreaks

**Citation.** Chi-Wei Chang (Cerulean Labs and National Taiwan University), and Mu-Tien Kuo and Kuan-Wei Lee (Cerulean Labs and NYCU). Meng-Hsun Tsai is at National Yang Ming Chiao Tung University (NYCU) alone. "Identically Trained Language Models Break on Different Jailbreaks". [arXiv:2610.34074](https://arxiv.org/abs/2610.34074), version 1 of 25 October 2026, under CC BY 4.0. Preprint, no venue given. The code is at [github.com/cerulean-works/castor](https://github.com/cerulean-works/castor), under Apache 2.0. The 208 post-trained models are on Hugging Face under Apache 2.0, and the judge labels under ODC-BY 1.0. Taiwan's National Center for High-Performance Computing gave the compute, 11,396.6 H200-hours. The paper states no funding grant and no use of AI.

**Status.** Not applicable. No code, skill or protocol here uses it. Its models are 1B Llama-style models from DataDecide, none of them configured here, and its unit is a whole model's refusal, not a neuron. Its design for comparing runs that differ only by seed bears on #5713, and this page records that as a comment there.

**Read.** On 2026-12-02, a model (Claude) read the PDF's main text and Appendices A, D.4, F, G.4 and H.2–H.4 from its extracted text. It also read the repository's README and licence. It saw the other appendices only by their headings, and the figures only through their captions. Some multi-column tables came out garbled, and their values were matched by order.

## Summary

**Claim.** Two language models trained the same way, on the same data recipe with the same safety training, differ only in their pretraining seed. They still break on different jailbreak prompts. Which prompts break a model is set mostly by its base model. A new post-training seed changes little, and a new pretraining run changes a lot.

**Method.**

- **Models.** DataDecide's 1B models: 25 data recipes, each pretrained from 3 seeds on 100B tokens. A seed sets both the initialisation and the data order. Each base model gets Tülu 3's SFT and OLMo 2's DPO, with 2 or 4 post-training seeds, for 150 models. Smaller models (150M and 300M) and a swap of the safety data are checks.
- **Pairs.** *MZ twins* share a base model. *Same-recipe* pairs share the recipe but not the pretraining run. *Cross-recipe* pairs share neither.
- **Measure.** Each model's vulnerability profile over 3,212 adversarial prompts is its rate of non-refusal over 20 samples, judged by WildGuard. Two models are compared by the Pearson correlation of their profiles, corrected for noise by split-half reliability. The *ancestry gap* is the twins' correlation minus the same-recipe pairs'.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Corrected profile correlation, 1B, 25 recipes (Table 1) | MZ twins 0.984, same-recipe 0.811, cross-recipe 0.779. The ancestry gap is 0.173 [0.167, 0.179]. |
| The gap per recipe (Figure 2) | 0.145–0.209, with an interval above zero in all 25 |
| A prompt that breaks a model at least 90% of the time (§3.3) | It is reliably vulnerable in 75.0% of twins, 60.9% of same-recipe partners and 58.7% of cross-recipe partners |
| Comparing two recipes with one model each | The ranking reverses in 23.4% of comparisons |
| Refusal directions, main recipe (Appendix F) | Twins' directions have a cosine of 0.947. Different pretraining runs' are near orthogonal, −0.021 on average. A Procrustes rotation carries one run's direction to work in 11 of 12 others. |
| Patch one run's refusal projection into another, layer 13 (F.8) | It closes 0.492 of the gap in vulnerability between them |

## Where the claims go beyond the evidence

- **One model family and one post-training recipe.** Every model is a DataDecide base with Tülu 3's SFT and DPO, at 1B or less. The authors say so.
- **The judge undercounts refusals.** WildGuard's raw mean vulnerability is 0.528, and the authors' audit corrects it to 0.278. The gap after the correction is 0.168, close to the raw one. The human audit's agreement is moderate (κ = 0.65).
- **The intervals cover prompts, not base models.** The authors note that each interval shows how a number would move with other prompts, not with other pretraining runs. With 3 runs per recipe, that is the larger source of doubt.
- **The mechanism is partial.** The refusal projection accounts for part of the gap (0.575 correlation at a layer chosen from an exploratory map). Patching it closes half of the gap, on one recipe and at one layer.

The authors pre-registered their predictions and list each change and post hoc analysis in Appendix H.

## Use in this repo

- **It measures whole models, not units.** Its unit is a model's refusal on a prompt, and its internal analysis is one refusal direction per model. It never looks at neurons, and no model it trains is configured here.
- **It agrees with how the sister search matches units.** The refusal directions of two pretraining runs are near orthogonal, yet a rotation carries one to the other. So the same function sits in different directions after a new seed. The sister search (`docs/analyses/sister-neurons.md`) doesn't compare weights or directions. It matches poles by their activations over a shared corpus, which is the comparison that survives such a rotation. The page notes that Gurnee et al. (2024) found universal neurons across GPT-2 seeds the same way.
- **One run per model is a single draw.** Its sharpest result for the repo: a comparison of two recipes from one model each reverses 23.4% of the time. The registry studies one checkpoint of each configured model. So a claim here that one model's units are cleaner than another's compares two single runs. #5713 plans to repeat `papers/neuron-development` across the PolyPythias seeds of pythia-70m. The paper's design fits it: profiles over one set of inputs, and a correlation corrected by split-half reliability. It also compares the runs that share more with those that share less. This page puts that on #5713 as a comment.
