# Transcoders Beat Sparse Autoencoders for Interpretability

**Citation.** Gonçalo Paulo, Stepan Shabalin and Nora Belrose, all of EleutherAI. "Transcoders Beat Sparse Autoencoders for Interpretability". [arXiv:2501.18823](https://arxiv.org/abs/2501.18823). Version 1 is from 31 January 2025 and version 2 from 12 February 2025. We read version 2. Preprint, no venue given. The HTML carries the keyword "ICML", which is the template's, not a stated venue. Section 7 says that the training code is in EleutherAI's `sparsify` repository. It says that the Llama 3.2 1B skip transcoders are on the Hugging Face Hub, and that "others will be uploaded to the Hub soon". The rendered text drops the links themselves. The authors state funding "by a grant from Open Philanthropy", and thank Coreweave for compute.

**Status.** Used. `scripts/train_transcoders.py` trains the skip transcoders of the `qwen2.5-0.5b-transcoders` preset, and cites this paper for the skip term. `openinterpretability/harness/dictionaries.py` and the `attention-head-audit` skill cite it for the learned-basis baseline.

**Read.** On 2026-12-03, by this page's author, a model (Claude Opus 5.5). It fetched the abstract page and the HTML of version 2 and read the whole text as plain text. That covers Sections 1 to 7, the impact statement, the references and Appendices A and B, with Tables 1 to 4. A first try through a web-fetch tool came back only as a summary, so this page uses none of it. We did not see the figures or the PDF. We know Figure 1, the Pareto plot, only from its caption.

## Summary

**Claim.** Transcoders that replace an MLP have latents that are "significantly more interpretable" than SAE latents trained on the same MLP's output. A skip transcoder adds an affine skip path. It lowers the reconstruction error "with no effect on interpretability". The authors conclude that researchers should move from MLP-output SAEs to skip transcoders.

**Method.**

- **Architectures.** An SAE on the MLP output (SAE), a transcoder from MLP input to MLP output (ST), and a skip transcoder (SST). The SST computes `W2 TopK(W1 x + b1) + W_skip x + b2`.
- **Initialisation.** `W2` and `W_skip` start at zero, and `b2` at the mean MLP output. So the SST starts as a constant function.
- **Training.** TopK activation, after Gao et al. (2024), with k of 32, 64 and 128. MSE against the MLP output, "with no auxiliary loss terms". Adam, sequences of 2049 tokens, batches of 64 sequences.
- **Models and data.** Pythia 160M with all three kinds, on the first 8B tokens of the Pile. SAEs and SSTs on Llama 3.2 1B and Gemma 2 2B, on 8B tokens of RedPajama v2. Pythia 410M appears in Table 1 and Section 3, but Section 2.1 does not list it.
- **Interpretability scores.** The EleutherAI autointerp pipeline (Paulo et al., 2024). Activations come from 10M tokens of the Pile or FineWeb. Llama 3.1 70b explains each latent from 40 examples, four from each of ten quantiles. It then scores detection, fuzzing and simulation on 50 activating and 50 non-activating examples.
- **Other measures.** SAEBench gives variance explained, cross-entropy increase over 500K tokens of OpenWebText, sparse probing and feature absorption.
- **Baselines.** The SAE on the same MLP's output. The paper has no neuron arm, no random-direction arm and no untrained model.

**Findings, as the source reports them.**

| Setting (Table 1 unless noted) | SAE | ST | SST |
| --- | --- | --- | --- |
| Pythia 160M, 2^15 latents, k = 32: fuzzing, detection (%) | 74.6, 70.2 | 85.4, 78.7 | 86.4, 80.9 |
| Pythia 160M, k = 32: simulation, CE increase (%) | 0.28, 1.10 | 0.46, 1.23 | 0.47, 0.73 |
| Pythia 160M, k = 64: fuzzing, detection (%) | 71.8, 67.2 | 83.7, 77.5 | 86.9, 81.1 |
| Pythia 160M, k = 64: CE increase (%) | 0.79 | 1.46 | 0.59 |
| Pythia 410M, 2^16, k = 32: fuzzing, detection, CE increase | 78.4, 72.7, 0.49 | not run | 89.5, 83.8, 0.43 |
| Llama 3.2 1B, 2^17, k = 32: fuzzing, detection, CE increase | 77.2, 71.7, 1.50 | not run | 85.7, 79.4, 1.00 |
| Gemma 2 2B, 2^17, k = 32: fuzzing, detection, CE increase | 80.5, 75.8, 1.60 | not run | 84.6, 79.6, 0.53 |
| Gemma 2 2B, variance explained (%), layers 10 to 22 (Table 2) | 16.5–21.6 | not run | 67.1–81.7 |
| Pythia 160M, variance explained (%), layers 0 to 10 (Table 3) | 75.9–99.4 | 74.3–99.4 | 85.3–99.9 |
| Llama 3.2 1B, variance explained (%), layers 0 to 14 (Table 4) | 57.8–93.0 | not run | 75.8–93.8 |
| Sample sizes | 500 latents for fuzzing and detection, 50 for simulation, 0.5M tokens for CE | | |

Sparse probing is "similar for SSTs and SAEs", with SSTs ahead "by a small margin" in later layers. Absorption results are "noisy". The absorption columns carry ± values with no stated meaning, for example 36.3 ± 20.2 against 28.6 ± 13.3 at Gemma layer 10.

The authors name one downside of transcoders: they must be trained on a component, while SAEs can read the residual stream. They state that they ran no circuit experiments, and that they could not port SAEBench's unlearning and concept-erasure tests.

## Where the claims go beyond the evidence

**"Significantly" has no test behind it.** The text reports no seeds, no intervals and no significance test for the interpretability scores. Each cell is one dictionary scored on 500 latents. The ± values appear only in the absorption columns, with no stated meaning.

**The plain transcoder is not a Pareto gain.** On Pythia 160M the ST's cross-entropy increase is above the SAE's: 1.23% against 1.10% at k = 32, and 1.46% against 0.79% at k = 64. The Figure 1 caption says that skip transcoders beat both. The gain in loss comes from the skip path, not from the transcoder objective.

**The Gemma SAE fit looks wrong.** Table 2 gives the Gemma 2 2B SAE 16.5–21.6% variance explained, with a cross-entropy increase of 1.1–2.1%. The same table gives the SST 67.1–81.7%. The text does not discuss this gap. Gemma 2 normalises the MLP output after the MLP, so the SAE may read a different site from the one the scores assume. The paper does not say which output it used.

**No neuron arm.** The introduction motivates the work by neuron polysemanticity, but no experiment scores neurons. The claim is about latents against latents.

**One explainer and one scorer.** Llama 3.1 70b both writes and scores every explanation. Detection and fuzzing reward recall on top examples. Section 3 reads a slower fall in accuracy across quantiles as "more monosemantic". It has no human check of that reading.

**Code and checkpoints are partly promised.** The text says that the other checkpoints "will be uploaded to the Hub soon". We did not check whether they now exist.

**Credit.** The authors train all arms on the same data with the same k, which makes the comparison fair. They report the absorption result that does not favour them. They state the limits of the transcoder objective in Section 5.

## Use in this repo

**The Qwen2.5-0.5B transcoders follow this design.** `scripts/train_transcoders.py` trains a TopK transcoder with a linear skip term `W_skip`, initialised at zero as here. It adds an AuxK loss, which this paper does not use. The skip path carries most of the fit. With it, the 24 layers explain 0.589–0.925 of the MLP output's variance on the scan corpus. Without it, they explain between −0.65 and 0.34 (`hf_models/qwen2.5-0.5b-transcoders/README.md`). That gap is larger than this paper's, and it agrees with its argument for the skip path.

**Other presets are skip transcoders too.** The `llama-3.2-1b-transcoders` preset reads circuit-tracer's skip transcoders. Its comment says that without the skip term the latents alone explain 9% of the variance, against 78% with it.

**The repo supplies the neuron arm that the paper lacks.** On GPT-2 small, 37 of 40 live transcoder latents passed the adversarial review, against 20 of 40 positive neuron poles (`docs/analyses/transcoder-baseline.md`). Those transcoders are Dunefsky et al.'s, with no skip path. Counting dead draws, latents fall to 37 of 61, and the gap is no longer significant (Fisher p = 0.31). So the repo's result agrees with the paper's direction for live latents only. #3769 would run the same comparison on the Qwen2.5-0.5B skip transcoders.

**Skip transcoders change what a latent explains.** The skip path carries the MLP's linear part, so a latent explains only the nonlinear rest. A neuron pole carries both. `docs/dictionaries.md` notes this. A comparison of latents with poles should keep it in mind when a pole's explanation is mostly linear in its input.

**The scores here are not ours.** The paper's detection and fuzzing come from the same pipeline that the repo's explanation scores follow (`explanation-simulation-scoring`). But the repo gates on adversarial probes, not on these scores. A 10-point fuzzing gain does not predict a VERIFIED share.

**No new issue.** #6041 already trains skip transcoders for every configured model. #6042 prepares the script, and #6043, #6045, #6046 and #6047 cover one model each.
