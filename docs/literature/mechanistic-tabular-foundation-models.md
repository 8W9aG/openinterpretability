# A Mechanistic Study of Tabular Foundation Models

**Citation.** Marin Biloš, James T. Wilson, Anderson Schneider and Yuriy Nevmyvaka (Machine Learning Research, Morgan Stanley). "A Mechanistic Study of Tabular Foundation Models". arXiv 2605.21288v1, 20 May 2026. [Paper](https://arxiv.org/abs/2605.21288). Preprint, no venue given. We found no code or data link and no funding statement in the text that we read.

**Status.** Not applicable. It studies tabular transformers, with no language model and no neuron. One test carries over: forcing an attention pattern to be uniform. The registry has no such test for heads, so the page proposes it as a follow-up issue.

**Read.** We read the abstract page and the v1 HTML on 2026-12-25. A model read the text for us in three passes, and gave short quotes. We have the abstract, sections 1 to 7, the references and Appendix A in the paper's own words. We did not read Appendices B to M. We did not see the figures or the PDF. The abstract does not name the models. The text names TabPFNv2, TabICLv2 and Mitra, and uses TabICLv1 for two experiments.

## Summary

**Claim.** Tabular foundation models with different architectures run one in-context algorithm. Attention takes a weighted vote over the context labels. Then a class-conditional mean reads out the answer. The authors confirm each step by intervention. They also trace the models' row, column and class-permutation invariances to specific positional parameters.

**Method.**

- **Models.** TabPFNv2 (7.24M parameters, 12 blocks), TabICLv2 (27.55M) and Mitra v1 and v1.1 (75.67M). The authors use TabICLv1 for the invariance and collapse experiments, including a retrain from scratch.
- **Data.** 49 classification datasets (4 synthetic, 3 from scikit-learn, 42 from OpenML) and 10 regression datasets. Each run splits 80/20 into context and query rows.
- **Tests.** Layer-wise linear probes, block knockouts, surrogate readout rules that they test by intervention and transplant, and edits that remove positional parameters. There are also eight attacks on the context.
- **Baselines.** Majority class, a probe on a randomly initialised copy, XGBoost, a tuned MLP, kNN and a prototype readout.
- **Statistics.** The unit is the dataset, with seeds averaged first. Intervals come from a paired bootstrap, and the attack table uses Holm correction. Classification leaderboards have no correction.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| TabPFNv2 probe accuracy, 49 datasets | Jumps between L8 and L9, from 0.47 to 0.78 |
| TabPFNv2, L9 attention made uniform | Accuracy falls from 0.87 to 0.49 |
| TabPFNv2, vote against native probabilities | Mean Pearson r = 0.89. Fidelity falls with class count (ρ = −0.60) |
| Vote transplant, 49 datasets | TabPFNv2 0.854 to 0.523, TabICLv2 0.864 to 0.470, Mitra 0.860 to 0.815 |
| Mitra vote | 4.5 points below native, above the authors' 3-point threshold |
| TabICLv1 retrained, invariance edits | Both switches off cost 2.6 points (0.829 to 0.803) |
| TabICLv1 without RoPE | Falls 44 points on balance-scale |
| Hub-poison attack, 24 datasets × 5 seeds | TabPFNv2 −3.7 [−5.5, −2.1] points. All three models are significant |
| Rank-warp attack | TabPFNv2 −8.0, TabICLv2 −10.1. Mitra −0.4 [−1.0, +0.1] is not significant |

## Where the claims go beyond the evidence

- **"The same algorithm" rests on a fit threshold.** A readout rule counts as faithful when it comes within 3 points of the native accuracy. TabPFNv2 meets it on 40 of 49 datasets and TabICLv2 on 43. Mitra misses it by 1.5 points. The authors say so, and they blame its column attention.
- **The rules are not claims about internal computation.** Section 3.4 says this. The abstract says that causal intervention shows each step, which is stronger.
- **Uniform attention is a large edit.** It moves the model far from its input distribution. The text says that TabPFNv2's MLPs at L9 to L11 may still contribute. So the fall from 0.87 to 0.49 shows that the model needs the pattern, but not that the vote is the whole computation.
- **Small models and one pretraining mixture.** The authors hold the pretraining mixture fixed. They leave out very large contexts.
- **Not read.** We did not read the appendices, so we can't say how its activation patching and its random-initialisation probes came out. The page renders some numbers twice, and we normalised them.
- **An inconsistency.** Section 4.1 calls the loss of RoPE in TabICLv1 "catastrophic (∼15 pp drop)". The collapse section gives 44 points on one dataset.

The authors state their limits, and they report intervals and a Holm correction for the attacks. The majority-class and row-permutation nulls are in the design.

## Use in this repo

**It doesn't study what the registry studies.** The registry explains one neuron or head of a language model in free text, then tests the text on new inputs. This paper explains a whole algorithm of tabular transformers and has no unit-level explanations. Research question 4 (`docs/research-questions.md`) asks whether one unit's explanation carries across models. The paper's claim is that one algorithm carries across architectures. Its evidence is whole-layer interventions, not matched units.

**Its causal tests compare with ours as follows.** Our sufficiency and necessity scores patch one unit between a clean and a corrupted run. Then they rank the effect against 32 matched neurons of the same layer (`docs/PROTOCOL.md` §4, *Causal metrics*). The paper's interventions act on a layer or a block and report accuracy change. The only comparison is the majority class. Its tests would pass a layer that any layer-wide edit damages. A matched control, as ours, would tell them apart.

**"Causal attention forcing" is not the same as our knockout.** `openinterpretability/knockout/` blocks chosen source positions for one query position, as in Geva et al. (2023). The softmax then gives the blocked weight to the other positions. The paper replaces a whole layer's pattern with a uniform one. This tests whether a head's selectivity matters, not which source it reads. The registry's head audit has no such test. We propose it as a follow-up for heads, scored against uniform patterns in matched heads of the same layer. It would be an extra reading, not a gate. A gate would need a `PROTOCOL_VERSION` bump (`docs/PROTOCOL.md` §6).

**Its invariance result has no match in our work.** Removing positional parameters to get exact invariances needs a model that we train. The registry audits released models, so it can't use it.
