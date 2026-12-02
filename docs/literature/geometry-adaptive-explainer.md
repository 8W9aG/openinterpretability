# Geometry-adaptive explainer for faithful dictionary-based interpretability under distribution shift

**Citation.** Sungjun Lim, Heedong Kim and Kyungwoo Song (Yonsei University), and Andrew Lee (Harvard University). "Geometry-Adaptive Explainer for Faithful Dictionary-Based Interpretability under Distribution Shift". [arXiv:2605.21849](https://arxiv.org/abs/2605.21849), version 1 of 21 May 2026 and version 2 of 4 November 2026, under CC BY 4.0. The PDF's footer names NeurIPS 2026. The code is at [github.com/MLAI-Yonsei/GAE](https://github.com/MLAI-Yonsei/GAE/), under Apache 2.0. Korean government grants (NRF, NIMS) and the Korea Medical Institute funded the work. The paper's checklist says that LLMs are used only as the models it evaluates.

**Status.** Not applicable. The paper adapts a sparse dictionary's decoder to a new distribution, and leaves its encoder, and so every latent's activations, unchanged. The repo audits latents by their activations, against the dictionary's published weights. So no code, skill or protocol here would use it, and the paper never compares latents with neurons.

**Read.** On 2026-12-02, a model (Claude) read version 2's PDF from its extracted text: Sections 1 to 6 and Appendices A.8 to H, with the checklist. It skimmed the proofs in A.1 to A.7, and saw the figures only through their captions. It also read the repository's README and licence. It didn't read version 1 or the project page.

## Summary

**Claim.** A sparse dictionary, a sparse autoencoder or a transcoder, trained on one distribution, loses faithfulness on another. Its decoder's subspace no longer matches the new activations' main subspace. A closed-form adaptation of the decoder alone, from unlabelled activations of the new data, brings the faithfulness back in seconds. Retraining takes minutes to hours.

**Method.**

- **The gap.** $\Delta = \lVert \Pi_{OOD} - \Pi_{dec} \rVert_F$, between the projector onto the decoder's top-$r$ singular directions and the projector onto the new data's top-$r$ eigenvectors.
- **GAE.** Step 1 rotates the decoder into the new subspace, by orthogonal Procrustes. Step 2 refits it by ridge regression. One penalty is on decoder mass outside the new subspace, and one is on moving far from Step 1. The encoder stays fixed.
- **Setup.**
  - Dictionaries. The authors trained TopK SAEs and transcoders on GPT-2 small (layer 8) and Pythia-1.4B (layer 15), at 32 times the width. They also used a public LlamaScope SAE on Llama-3.1-8B.
  - Shifts. Three kinds: newer web text (FineWeb), financial filings (Edgar) and adversarial prompts (HaluEval).
  - Faithfulness. Two measures are the logit drop when the top latents at the last token are removed (nAOPC, nComp). The third is the change in cross-entropy when the reconstruction replaces the activations.
  - Baselines. Fixed, fine-tuning, retraining, SAEBoost, FaithfulSAE, and three geometric methods (PCA, SA, CORAL).

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Time to adapt (Table 1) | 0.5 s on GPT-2 and 2.9 s on Pythia-1.4B, against about 39 minutes to retrain and about 4 hours for SAEBoost |
| GPT-2 transcoder, HaluEval (Table 2) | nComp 0.963 against 0.921 for SAEBoost, and a cross-entropy change of 0.0014 against 0.0212 |
| Pythia-1.4B transcoder, Edgar (Table 2) | nAOPC 0.988 against 0.725 for the fixed dictionary |
| Pythia-1.4B SAE (Table 3) | Retraining wins nComp on FineWeb (1.681 against 1.677) and nAOPC on Edgar (0.970 against 0.968) |
| Llama-3.1-8B SAE (Table 5) | nComp 0.7892 to 0.7936, with fine-tuning at 0.7913 |
| Step 1 only, GPT-2 transcoder, HaluEval (Figure 4b) | The gap falls from 7.63 to 0, but nComp falls from 0.74 to 0.44. Both steps give 0.96. |
| Concept retention (Table 11) | Each latent's direct logit attribution keeps its sign 92.8–96.1% of the time |

## Where the claims go beyond the evidence

- **No intervals and one seed.** The checklist says so: the main results are means over 1,000 prompts, with no error bars, and the stochastic baselines ran with one seed. Several margins are in the third decimal place.
- **Tuned on the metrics that it reports.** GAE's settings were chosen per setting on held-out shifted data, by the same faithfulness metrics. The paper doesn't say that the baselines had the same tuning.
- **A faithful decoder is not the same explanation.** The authors note that the activations stay fixed while the decoder directions change, and "Preserving feature activations does not ensure unchanged semantics or causal effects". The semantic check is direct logit attribution on hand-picked token classes. No explanation was rewritten or scored.
- **Small gains on the largest model.** On Llama-3.1-8B the gain in nComp is 0.004, and fine-tuning is close behind.

The authors state the dropped singular directions, the cost of the dense eigendecomposition and the missing causal guarantee themselves.

## Use in this repo

- **The repo audits latents by their activations, which GAE leaves alone.** A dictionary latent's scan, top examples and review read its encoder's activations (`harness/dictionaries.py`). GAE changes only the decoder, so an explanation of a latent would read the same text before and after. What changes is the latent's write: its causal metrics and its direct effect on the logits.
- **Our dictionaries are already read off their training distribution.** Dunefsky et al.'s GPT-2 transcoders were trained on OpenWebText, and the repo scans them on pile-10k. `docs/dictionaries.md` reports each preset's fit on the scan corpus, which is the measure that this paper says can fall under a shift. The repo's own Qwen2.5-0.5B transcoders hold out the scan corpus's documents. So the fits that `dictionaries.md` lists already include any loss from the shift.
- **An adapted dictionary would be a new dictionary.** A submission pins the dictionary's weights, and the learned-basis baseline compares a published dictionary with the native neurons. Adapting the decoder to the scan corpus would make the comparison about a dictionary that no one published, and it would need its own preset. Neurons need no such step: they are the model's own units on any text.
- **No follow-up.** Nothing here would change if the decoders were adapted, because the verdicts read activations. This page opens no issue.
