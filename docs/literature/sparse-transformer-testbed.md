# Sparse Transformer: a Controlled Testbed for Mechanistic Interpretability

**Citation.** Anton Korznikov, Alexey Dontsov and Elena Tutubalina. "Sparse Transformer: a Controlled Testbed for Mechanistic Interpretability". [arXiv:2610.19907](https://arxiv.org/abs/2610.19907) [cs.AI], v1 of 14 October 2026, the only version. Preprint, no venue given. The text that was read gives no affiliations. Code: [AntonKorznikov/SparseTransformer](https://github.com/AntonKorznikov/SparseTransformer). The 35 models are on Hugging Face (`AntonKorznikov/SparseTransformer`), with a checkpoint at every 10% of training. It is under CC BY 4.0. The text states no funding and no use of AI in the writing. GPT-4o-mini is the AutoInterp judge.

**Status.** Not applicable. The paper trains its own small models. The registry audits fixed open models, and planted units already give it known structure (#3201, #3565). The paper's one transferable idea is a TopK constraint that makes each neuron fire rarely. That idea is the subject of #3311, so this page opens no new issue.

**Read.** On 2026-12-25 a `web-fetch` subagent (Claude) read the abstract page and the full HTML text. Its first call cut off after about 40,000 characters and returned a summary of the rest. It fetched the rest again by offset, so every section below is from the source's own text, apart from the abstract. It read the figures only as captions, and it did not run the code. A model (Claude Sonnet 5.5) read the source through that report.

## Summary

**Claim.** Each MLP applies TopK after the ReLU, so exactly K neurons fire per token. The authors say this gives neurons that are more monosemantic than a dense model's, at little cost in loss. Its circuits are small. The authors offer it as a testbed in which the neuron basis is a good ground truth for judging SAEs and transcoders.

**Method.**

- **Model.** A decoder-only transformer with 5 layers, d_model 256, 8 heads, RoPE and RMSNorm. Each MLP has N = M × d_model neurons, and TopK keeps K of them.
- **Grid.** M in {1, 2, 4, 8, 16, 32, 64} and K in {8, 16, 32, 64, none}: 35 models, one seed and one data order. K = none is the dense model.
- **Training.** TinyStories, 300,000 steps, about 4.9 billion tokens. Every 1,000 steps, training resamples neurons that fire less often than 5e-6. The primary model is M = 32, K = 8, with validation loss 1.466.
- **Measures.** A power law for the loss. AutoInterp for monosemanticity: GPT-4o-mini describes a neuron from its top contexts, then labels 20 held-out contexts, 10 active and 10 silent. Faithfulness (F) and completeness (C) for circuits, found by beam search over neurons with a budget of 50. MMCS and NMSE for SAEs and transcoders.

**Findings, as the source reports them.**

| Result | Setting |
| --- | --- |
| L(M, K) = c·M^α·K^β, with α = −0.038 [−0.041, −0.034], β = −0.015 [−0.018, −0.013], R² = 0.944 | Fit to all 35 models, in sample |
| Dead neurons: 22.9% at M = 64, K = 8, and 3.5% at M = 32, K = 8 | After training |
| AutoInterp accuracy: dense M = 1 0.565, dense M = 4 0.605, dense M = 32 0.667, ST M = 32, K = 8 0.866 [0.82, 0.91]. Chance is 0.500 | 100 random neurons per model, one seed |
| Circuit for the main prompt: F = 0.95 and C = 0.2 with 11 neurons. Eleven random neurons leave the target probability almost unchanged (C ≈ 0.998) | One prompt, p = 0.98 |
| Median 12 neurons (range 3–49) reach F ≥ 0.95, and 15 of 16 prompts reach it | 16 prompts, each with target probability 0.80 or more |
| Transcoder NMSE 0.0094 ± 0.0005 against SAE 0.0358 ± 0.0020. Value MMCS 0.709 against 0.464 | Layer 2 of the primary model, 8,192 latents, K = 8, 3 seeds |
| A dense student with 1,024 neurons, distilled from the layer-2 teacher, spreads 80% of a teacher neuron's mass over about 20 student neurons | One student, 50,000 steps, NMSE 0.078 |

## Where the claims go beyond the evidence

- **One seed for the scaling grid.** All 35 models share one seed and one data order. The power law has intervals and R² = 0.944, but no held-out model. The "2.3 times more width for K = 8 than K = 64" figure extrapolates the fit.
- **The loss match is not shown.** The "loss-matched" dense baseline is M = 4, but the text gives no validation loss for it. The 43% gain in AutoInterp accuracy is against that baseline.
- **AutoInterp has no empirical null.** Chance is the 10-of-20 rate. Random or shuffled descriptions are not scored, and the judge is one model. The human check is 20 dashboards, with no rating study.
- **The ground truth is not tested.** The sparse model's neurons are the reference for the SAE comparison. The paper does not test whether they are themselves in superposition. In Case Study 1, the transcoder reads the MLP's input and the SAE does not, so the comparison is not symmetric. The authors argue that the gap is not due to architecture. Case Study 1 has no random-dictionary baseline for MMCS.
- **One small dataset.** TinyStories, 5 layers and d_model 256. The authors say this limits the features to surface syntax, character states and story conventions.
- **Circuit values on the selection prompts.** F and C appear to be computed on the same prompts that chose the neurons. The text describes no held-out split.
- **Internal inconsistencies.** The dead-neuron threshold is 1e-6 in Section 3.3 and 5e-6 in training. The text says dead neurons are negligible for M ≤ 32, but a figure caption says M ≤ 16.

The authors state their scale limit and the open question of a larger model themselves.

## Use in this repo

- **We already have known structure, by a different route.** `docs/analyses/ground-truth-calibration.md` (#3201) rewrites GPT-2 small neurons into plants with known rules, and asks whether the pipeline names them. Its gate kept 7 of 12 plants. The paper's route asks the opposite: train a model so that its neurons are easy to read. Plants test the pipeline on a model that people use. The sparse model tests how a constraint changes the neurons. The two answer different questions.
- **The TopK constraint belongs to #3311.** That issue covers OpenAI's weight-sparse transformers, which make a model sparse in its weights. The paper's constraint is on activations. Both give a model that is easier to read, and neither is an open model that the registry audits. The agent that works #3311 should cite this page.
- **A way to test the AutoInterp-style score, not a reason to run it.** The paper's AutoInterp accuracy on dense neurons (0.565 to 0.667) sits near its chance level 0.500, and the sparse model's reads 0.866. Our detection and fuzzing scores have a null-explanation control (`score_sanity.py`). The paper has none, so its numbers don't change our gates.
- **The released checkpoints could serve as an external check.** A family of 35 settings with a known trend in monosemanticity could show whether our verified rate follows the same trend. That needs the registry to scan a model of a new architecture. The registry holds back new models until every configured model reaches `coverage_target`, so this page opens no issue.
- **No question for the maintainer.** Nothing here changes the decision rule or `PROTOCOL_VERSION`.
