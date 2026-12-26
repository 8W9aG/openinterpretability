# Neural networks are more modular than single neurons suggest

**Citation.** Shreya Saha (Electrical and Computer Engineering), Benjamin Bergen (Cognitive Science) and Meenakshi Khosla (Cognitive Science and Computer Science and Engineering), all at UC San Diego. The HTML header misspells the last author as "Meenalshi Khosla". "Neural networks are more modular than single neurons suggest". [arXiv:2610.12842](https://arxiv.org/abs/2610.12842) [cs.AI]. Version 1 is of 9 October 2026, and version 2, the version we read, is of 14 October 2026. Preprint, no venue given, formatted with a NeurIPS Paper Checklist. An abstract footnote links the code at [NeuroML-Lab/Disentangling-representations](https://github.com/NeuroML-Lab/Disentangling-representations), which returns HTTP 200 and states no licence. Checklist item 5 contradicts this and states no public code release exists yet. The paper states no funding. Checklist item 16 marks language-model use as N/A (writing support only), yet Appendix E.2 uses Gemini 2.5 Flash to generate synthetic language pairs.

**Status.** Not applicable. On language models, the paper pools penultimate-layer hidden states and runs retrieval on synthetic pairs, with no MLP neurons and no causal ablation. So it does not test the registry's neuron-pole premise. Its RNN double-dissociation metric and spectrum-matched random-map null still strengthen #3229.

**Read.** On 2026-12-26, a `web-fetch` subagent read the arXiv abstract page and the full HTML of version 2, which rendered with no LaTeXML errors. It checked that the GitHub code link resolves. We have the source's own words for the abstract, Sections 1 to 4, Tables 1 and 2 and References. We also have Appendix E (E.1 to E.12, Tables E1 to E13), the NeurIPS Checklist and all figure captions. We did not read the compiled PDF, the LaTeX source or the code files inside the repository. The figures are images and were not seen, so Section 3.4's brain-alignment numbers (Figure 8 only) are absent here. A model (Gemini) wrote this review from that report.

## Summary

**Claim.** Networks with mixed-selective neurons that fail unit-level modularity tests can still contain modular subspaces rotated off the coordinate axes. A nested hierarchy of linear maps (permutation, orthogonal, invertible) reveals task- and attribute-selective subspaces across multitask RNNs, vision models and language models.

**Method.**

- **Transformations.** A square matrix $Q$ maps layer activations $h(x)$ to blocks $[z_A, z_B, z_{\mathrm{res}}]$. Permutation relaxes via Sinkhorn and projects with the Hungarian algorithm. Orthogonal restricts $Q \in \mathrm{SO}(n)$ via `geotorch`. Invertible uses an SVD form with softplus singular values ($W \in \mathrm{GL}^+(n)$).
- **RNNs.** Continuous-time RNNs (256 units) train on Mante context-dependent integration (`tanh`, 10 seeds) and 11 Yang cognitive tasks (`softplus` and `tanh`). $Q$ trains with linear readout heads, saving the best checkpoint every 100 epochs by an offline DDI proxy. Causal ablation zeroes $z_A$ or $z_B$ at every timestep on 500 held-out trials. The Double Dissociation Index (DDI) is selective accuracy drop minus collateral drop, floored at 0.
- **Vision.** 22 pretrained vision models (ResNet, ConvNeXt, Swin, ViT, DINO ViT and VGG), penultimate layer average pooled. $Q$ trains with contrastive InfoNCE on 640,000 stylized MS-COCO × Paint by Numbers images, tested on 10,000 held-out images. Nearest-neighbor retrieval measures content matching (CM), style matching (SM) and 99-NN selectivity ratios $R_c$ and $R_s$.
- **Language.** Pythia-160M, Pythia-410M and GPT-2 XL (1.5B), penultimate layer averaged across all tokens. $Q$ trains with InfoNCE on 3,900 MSRPC paraphrase pairs plus one Gemini 2.5 Flash syntactic counterpart per anchor. Retrieval tests 627 Pereira sentences, each with 70 Gemini paraphrases and 70 syntactic counterparts, reporting syntactic selectivity $S_1$ and semantic selectivity $S_2$.
- **Brain alignment.** Encoding models predict NSD visual fMRI (4 subjects, 1,000 images) and Pereira language fMRI (5 subjects, 627 sentences) from each subspace.
- **Baselines and controls.** FTV unit partitioning, 1D regression axes (TDR) on Mante, 100 spectrum-matched random maps per Mante network and 5 shuffled-target fits per network. Vision adds random-label permutation on Swin-B. Overlapping task pairs serve as negative controls (Yang inclusive and mixed pairs, Stylized-MNIST content vs category).

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Yang RNN, Anti vs DM1 (disjoint), `softplus` (Section 3.1, Table E4) | 74% units with $\|\mathrm{FTV}\| > 0.5$. DDI: unit 0.59, orthogonal 0.73, linear 0.70 (max 0.704) |
| Yang RNN, Anti vs DM1 (disjoint), `tanh` (Section 3.1, Table E4) | 30% units with $\|\mathrm{FTV}\| > 0.5$. DDI: unit 0.00, Sinkhorn 0.08, orthogonal 0.37, linear 0.47 (max 0.472) |
| Yang RNN, inclusive (DM1 vs DlyDM1) and mixed (DM1 vs CtxDM1), max linear DDI (Table E4) | `softplus` 0.052 and 0.048, `tanh` 0.000 and 0.002 |
| Mante RNN, `tanh`, 10 seeds, intact 87.5% motion and 87.1% color (E.6, Table E5) | Unit and orthogonal DDI near zero. Linear at $d = 15$: DDI $0.277 \pm 0.026$. Table E5 reports $0.261 \pm 0.084$ against $0.0009 \pm 0.0004$ (spectrum-matched random) and $0.010 \pm 0.008$ (shuffled targets) |
| Mante RNN, 1D TDR axes, 10 seeds (E.4.6, E.6) | Regression $R^2$: motion 0.77, color 0.76, context > 0.999, cosine −0.03. Ablating TDR axes drops accuracy by < 0.5% |
| Mante RNN, residual subspace ablated (Table E10) | Motion drops 0.872 to 0.724, color drops 0.872 to 0.720 |
| Vision, Swin-B retrieval (Table 1) | Permutation Top-1 CM 0.0063, SM 0.0738 ($R_c$ 1.02, $R_s$ 1.10). Orthogonal CM 0.1381, SM 0.7542 ($R_c$ 2.56, $R_s$ 7.23). Invertible CM 0.3107, SM 0.8632 ($R_c$ 5.26, $R_s$ 16.08) |
| Vision, Swin-B random-label control, invertible (Table E6) | Top-1 CM 0.0048, SM 0.0148, $R_c$ 1.03, $R_s$ 0.97 |
| Vision, ResNet-18 to 152, invertible (Table E11) | Top-1 CM 0.0035 to 0.0433, $R_c$ 1.14 to 1.17, $R_s$ 1.08 to 1.25 |
| Language, Pythia-410M retrieval (Table 2, Table E12) | Permutation Top-1 $S_1$ 0.3333, $S_2$ 0.1564. Orthogonal $S_1$ 0.8485, $S_2$ 0.6667. Invertible $S_1$ 0.9375, $S_2$ 0.6556 |
| Language, Pythia-160M and GPT-2 XL, invertible (Table E12) | Pythia-160M Top-1 $S_1$ 0.9806, $S_2$ 0.7970. GPT-2 XL $S_1$ 0.9452, $S_2$ 0.7857 (permutation 0.0000 and 0.0000) |

Section 3.4 gives no numbers for brain alignment in the text or tables. It reports qualitatively that V1 and V2 align with style, higher visual cortex aligns with content and language cortex aligns more with semantics than syntax.

## Where the claims go beyond the evidence

- **No causal ablation ran on vision or language models.** The abstract claims content vs style and syntax vs semantics "dissociate under subspace ablation". Sections 2.3 and 4 admit that vision and language ran nearest-neighbor retrieval only, with no behavioral or causal test.
- **Condition numbers are not bounded as defined.** Section 2.1 defines linear modularity with a bound $\kappa(Q) \le \kappa_{\max}$. The text states no $\kappa_{\max}$ value, and Appendix E.9 reports Swin-B condition numbers near $10^4$.
- **Thin statistics and missing nulls.** Vision and language tables use one split with no seeds, intervals or tests. Yang RNNs state no seed count or spread. Neither vision nor language has an untrained-model null or a spectrum-matched random-map null, and language has no random-label control.
- **Small language models and flawed synthetic prompts.** Language tests cover three small decoder models on Gemini-generated minimal pairs. The prompts in Tables E1 and E2 even keep leftover image-caption text ("generate 70 NEW captions") for Pereira sentences.
- **Offline DDI selection in RNN training.** Every 100 epochs, training saves the checkpoint with the highest offline DDI proxy, including the FTV start. The text does not say whether that proxy runs on a separate validation split.
- **ResNet failures and shared residual load.** All five ResNets fail linear content–style separation ($R_s \le 1.25$). In Mante, ablating the residual subspace cuts both tasks by about 15 percentage points (Table E10).
- **Many manuscript errors and contradictions.** Section 3.3 calls Table 2 "GPT-2 XL", but Table 2's caption and Table E12 show the numbers are Pythia-410M. Table E7 repeats the exact same four-decimal CM scores (`0.8157`, `0.8725`, `0.9351`) for both `Content-Style` and `Content-Category`. Checklist items 5 and 16 contradict the abstract's live code link and Appendix E.2's Gemini prompts. Table E13 lists licences for over ten unused models and datasets, including ImageNet, Qwen2.5, Qwen3 and Gemma 2.
- **Stated limits.** The authors state the lack of behavioral interventions in vision and language, hyperparameter sensitivity and the open role of the residual subspace.

## Use in this repo

- **It does not test our native MLP neuron premise.** Our protocol audits individual MLP neuron poles (`docs/PROTOCOL.md` §1). On language models, this paper averages penultimate-layer hidden states across all tokens and runs retrieval. It reads no MLP neuron and runs no causal ablation on any language model. So it leaves the native-neuron question untouched, unlike [`neurons-as-an-interpretable-basis.md`](neurons-as-an-interpretable-basis.md).
- **Our rotation null already tests random rotations of MLP neurons.** On Qwen2.5-0.5B MLP hidden activations, native positive poles pass review 18 of 30 times (60.0%). A random orthogonal rotation passes 1 of 30 times (3.3%, $p = 1.5 \times 10^{-5}$, `docs/analyses/null-calibration.md`, `papers/native-vs-learned/README.md`). This paper optimizes a task-specific rotation rather than a random one. An arbitrary rotation destroys single-unit readability, while a trained map can still isolate a task subspace.
- **The repo already studies multi-neuron directions and groups.** `docs/PROTOCOL.md` §1 includes the `Superposition` unit for sparse directions in one MLP layer (`docs/analyses/superposition-finders.md`), and #13585 tests SNMF neuron groups on GPT-2 small. In `docs/analyses/probe-comparison.md`, four VERIFIED Qwen poles trail dense probes by 0.08 to 0.26 in balanced accuracy, and 32 neurons match them. That fits a distributed representation while leaving single poles readable.
- **The TDR result matches our probe-intervention finding.** In Mante RNNs, 1D TDR axes decode motion ($R^2 = 0.77$) and color ($R^2 = 0.76$), yet ablating them cuts accuracy by under 0.5%. In `docs/analyses/probe-comparison.md`, residual logistic probes reach AUROC 0.99 to 1.00 on Qwen concepts, yet projecting them out leaves 0.88 to 0.98 of the downstream readout gap. Both show that linear decodability does not imply causal use.
- **Two controls strengthen #3229.** Issue #3229 compares a pole's interchange accuracy with a learned 1D orthogonal DAS direction. We post two notes from this paper on #3229. First, a 1D direction can miss a higher-dimensional causal subspace. In Mante, 1D TDR fails while a 15D linear subspace reaches DDI $0.277 \pm 0.026$. Second, any non-orthogonal relaxation needs a condition-number check and a spectrum-matched random-map null (Table E5), because unconstrained invertible maps reach condition numbers near $10^4$.
- **No question for the maintainer.** Nothing here changes the decision rule or `PROTOCOL_VERSION`.
