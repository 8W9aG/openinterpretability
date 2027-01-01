# Linear Explanations for Individual Neurons

**Citation.** Tuomas Oikarinen (CSE, UC San Diego) and Tsui-Wei Weng (HDSI, UC San Diego). "Linear Explanations for Individual Neurons". arXiv 2405.06855v1, 10 May 2024. [Paper](https://arxiv.org/abs/2405.06855). [Code and results](https://github.com/Trustworthy-ML-Lab/Linear-Explanations). The arXiv comment says "Published in ICML 2024". Funded in part by US National Science Foundation awards, the University of California and a Hellman Fellowship. We found no statement about LLM use in the writing.

**Status.** Not applicable. The method needs a concept-probability matrix from labels or from SigLIP, and it explains vision neurons as weighted sums of nouns. The registry explains language-model poles in free text. Its parts that carry over, simulation on the full activation range and loss-based scoring of a simulation, are already in the repo.

**Read.** The abstract page and the v1 HTML, on 2026-12-14. A model read the text and reported it to us, with quotes. We have the source's own text for Sections 1–7, the acknowledgements, Appendix A, Appendix B and Tables 10–12 of Appendix C.1. The rest of Appendix C came back only as a summary: Table 13 (ViT by layer), C.2 (dead neurons, Tables 14–15) and C.3. We did not see the figures, only their captions. We did not open the code repository.

## Summary

**Claim.** A neuron's activation on most inputs matters to the model, not only its top activations. An explanation that is a sparse linear combination of concepts, such as "w1 × dog + w2 × pet", predicts a vision neuron's activations better than one-concept explanations.

**Method.**

- **The explanation.** A neuron's simulated activation is Σ w_i · P(c_i | x), over a few concepts c_i. P comes from human labels (LE(Label)) or from a calibrated SigLIP ViT-L-16-384 (LE(SigLIP)).
- **The fit.** An elastic net (GLM-Saga, η = 0.99) ranks the concepts. A greedy search then adds up to 10 concepts, 10 candidates per step, and stops when the validation correlation gains less than 0.02. Least squares refits the final weights.
- **Data.** The validation split of each model's training dataset, cut 70/10/20 into fit, validation and test.
- **Units.** Every neuron of the second-to-last layer: CNN channels after global average pooling, or MLP neurons of the last ViT block. Earlier layers appear in Appendix C.
- **Models.** ResNet-50 and ViT-B/16 and ViT-L/32 on ImageNet, ResNet-18 on Places365, VGG-16 on CIFAR-100.
- **Concept set.** For LE(SigLIP), the label names, the Broden labels and 6,800 English nouns, filtered to concepts that SigLIP finds on the probe data: 8,438 concepts.
- **Simulator.** A different SigLIP model (SO400M-14-384) predicts each concept on each test input. The score needs no fixed concept set.
- **Metrics.** The correlation score is the correlation between simulated and real activations on the test split. The ablation score replaces the neuron with its scaled simulation. It is 1 − (loss rise under the simulation) / (loss rise under mean ablation).
- **Baselines.** Network Dissection, MILAN and CLIP-Dissect.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Share of a neuron's impact from its top 0.02% of inputs, ResNet-50, all layers (Table 1, β = 0.0003) | 0.258% |
| Share from the top 50% of inputs, same setting (Table 1, β = 0.5) | 77.46% |
| Correlation score, ResNet-50 second-to-last layer (Table 2) | NetDissect 0.1242, MILAN 0.0920, CLIP-Dissect 0.1871, LE(Label) 0.2924, LE(SigLIP) 0.3772 |
| Correlation score, ResNet-18 Places365 (Table 2) | CLIP-Dissect 0.2208, LE(Label) 0.3388, LE(SigLIP) 0.4372 |
| Correlation score, ViT-L/32 ImageNet (Table 2) | CLIP-Dissect 0.0549, LE(Label) 0.1879, LE(SigLIP) 0.2182 |
| Ablation score, ResNet-50 layer4 (Table 3) | NetDissect 0.0165, MILAN 0.0137, CLIP-Dissect 0.0215, LE(Label) 0.0433, LE(SigLIP) 0.0727 |
| Mean explanation length, LE(SigLIP) (Table 4) | 4.68 concepts on ResNet-50, 1.82 on ViT-B/16, 6.08 on VGG-16 |
| Correlation, ResNet-50 layer4, with a CLIP simulator in place of SigLIP (Table 5) | CLIP-Dissect 0.1725, LE(SigLIP) 0.2961 |
| LE(SigLIP), fixed 5 concepts with no greedy search (Table 8) | 0.3767, against 0.3772 with it |
| LE(SigLIP) by ResNet-50 layer, layer1 to layer4 (Table 10) | 0.2313, 0.2180, 0.2652, 0.3772 |

The tables give ± values, which the text we read does not define. The authors' cost is about 4 seconds per neuron on one V100, after a 30-minute SigLIP pass.

## Where the claims go beyond the evidence

- **Most of the signal is not explained.** The best ablation score is 0.0727, so the simulation brings back about 7% of what mean ablation removes. The authors say so: the scores "are still quite low, especially ablation". They name three possible causes and don't separate them.
- **The explainer and the simulator are close relatives.** LE(SigLIP) picks concepts with one SigLIP model, and another SigLIP model scores them. The CLIP simulator of Table 5 lowers every score, but LE(SigLIP) keeps its lead. That control helps, but its explainer is still a contrastive image-text model like the simulator, and the baselines are not.
- **LE(Label) and LE(SigLIP) differ in more than the labels.** They use different concept sets. Table 6 shows that the concept set alone moves the score from 0.3378 to 0.3772. So the gap between the two variants is partly the concept set.
- **No untrained-network control.** A score of 0 is the mean-prediction floor. A random-init network, whose neurons can also correlate with concepts, is not tested.
- **The unit counts and the error bars are not given.** The tables say "all neurons" of a layer, without a count. The ± values are not defined, and there are no seeds or tests.
- **Vision only, mostly late layers.** The method ignores where in the image a neuron fires, and the authors say this "hinders our ability to explain and simulate lower layers well". The authors name language models as an application, but test none.
- **A small inconsistency.** Network Dissection on ResNet-50's last layer is 0.1242 in Table 2 and 0.1231 in Table 10.

## Use in this repo

**The concept matrix has no text equivalent here.** LE needs P(concept | input) for thousands of named concepts on every input. A vision-language model gives that cheaply for images. For a language-model token, the nearest source is an LLM judge, one call per concept and window. That is far more cost than the explanation-judge already spends on one free-text explanation. So the weighted-noun form doesn't carry over as a method.

**The proposer's free-text claims already hold several concepts.** The registry's claims list families of words, with strong and weak members and the contexts that turn them off (`docs/analyses/n2g-baseline.jsonl` has many examples). That is LE's idea of a graded mix, in words. The two-concept census (#3216, `docs/analyses/two-concept-census.md`) found that a missed second concept seldom causes a failure. None of 20 sampled too-narrow failures had an unnamed unrelated second concept, and 11 needed one broader concept. So the registry's failures don't call for a linear mix of concepts.

**Our scoring already samples the full activation range.** The paper's case against top activations matches the repo's. `open-interpretability score` draws active windows from activation quantile bins plus random inactive windows (`openinterpretability/harness/scoring/explanation_scores.py`, `sample_heldout`). `measure_simulate.py` mixes top, weak-band and random windows. The [Beyond Top Activations](beyond-top-activations.md) page, by the same group, covers the inactive side (#3595).

**Our simulated coverage is the ablation score at registry scale.** LE's ablation score puts a neuron's simulation in place of the neuron and compares the loss with mean ablation. `coverage --simulation` (#3487, `openinterpretability/coverage_simulation.py`) does the same for every VERIFIED pole of a layer at once. On GPT-2 with resample ablation, layers L1–L11 bring back 2.12% with real activations and 0.41% with simulated ones (`docs/analyses/registry-coverage.md`, *Simulated activations*). The order of size agrees with the paper's 0.0727. On both sides, an explanation keeps only a small part of what its unit does to the loss.

**No new issue.** A per-pole simulation correlation is already described as supplementary evidence in the `explanation-simulation-scoring` skill. The paper gives no reason to change the decision rule.
