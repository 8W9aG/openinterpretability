# Who Modulates Verbatim Memorization?

**Citation.** Zeyu Zhang and Weiwei Liu (Wuhan University), Yutong Ke and Kaizhu Huang (Duke Kunshan University), and Yansu Wang (Xi’an Jiaotong-Liverpool University).
[Who Modulates Verbatim Memorization? Identifying One Single Neuron to Reduce It yet Preserve LLM Capability](https://arxiv.org/abs/2612.36559v1), 22 December 2026.
Preprint, no venue given. The paper names [the Pile](https://arxiv.org/abs/2101.00027) but links no study code or sample split.
It gives no funding or tool disclosure.

**Status.** Not applicable. The authors tune a neuron to interrupt copying. Our audit asks what activates a neuron and tests the explanation on new examples.

**Read.** On 28 December 2026 a web agent retrieved the abstract and [full paper](https://arxiv.org/pdf/2612.36559v1).
We had the original text of all sections, limitations, references and appendices, including tables and captions. No section came only as a summary.
I did not read values off the plots or run the models.

## Summary

**Claim.** Zhang and colleagues find one feed-forward neuron per model that can reduce copying while keeping repetition low.

**Method.** Given a 50-token prompt, the model generates 50 more tokens by greedy decoding. Token accuracy counts the fraction that match the source at the same position.
Each prediction uses the model’s own preceding tokens.
V-NERVE ranks neurons by how well their contributions to the residual stream distinguish perfect copies from sequences with zero matches on Wikipedia.
The authors test groups of 107 to 189 neurons with separate probes on Wikipedia, Pile-CC and USPTO Backgrounds.
They fix one activation at each generation step. They try clamps on the top 20 candidates and choose the highest ranked neuron in a layer range that limits repetition.
They sample 10,000 examples per held-out subset with initial accuracy above 80%.
They compare the clamp with bypassing the last four attention layers at a similar level of copying.

**Findings, as the authors report them.** The abstract reports a drop of over 70% in verbatim memorization across five models.
It reports two to five times fewer repetitive tokens than the attention intervention.
Table 5 gives LAMBADA perplexity at the following settings. Lower values are better.

| Model | Neuron and clamp | Original | Clamp | Attention bypass |
| --- | --- | ---: | ---: | ---: |
| GPT-Neo-1.3B | L13N2408 at −29 | 7.4960 | 8.0147 | 12.4318 |
| GPT-Neo-2.7B | L21N7097 at −18 | 5.6242 | 5.8861 | 7.1644 |
| Pythia-1.4B | L12N4026 at −11 | 6.0840 | 7.5684 | 7.3693 |
| Pythia-2.8B | L20N6128 at +25 | 5.0388 | 5.2455 | 7.7684 |
| Pythia-6.9B | L18N2588 at −34 | 4.4507 | 4.7973 | 5.3821 |

## Where the claims go beyond the evidence

**The average hides a reversal.** Averaging the five percentage increases gives the reported 9.6% for the clamp and 37.9% for the bypass.
On Pythia-1.4B the clamp costs 24.4% and the bypass costs 21.1%.
LAMBADA accuracy also falls further with the clamp, from 61.52% to 56.36% against 58.17% with the bypass.
Table 5 gives standard errors for each score. These point estimates alone cannot establish a reliable difference between interventions.

**A mismatch can propagate.** One early insertion can shift all later tokens out of alignment even if the model continues to quote the passage.
The score measures copying under this prompt. It cannot tell us how much training data a different prompt could recover.
The authors acknowledge that selection needs access to training data and that many Pile subsets lack enough examples.

**One effective neuron need not be unique.** The authors compare random groups in the projection plots and random neurons on MemoTrap.
Neither comparison repeats the selection and clamp search on random candidates for the main copying task.
The paper gives no seeds or correction for that search.

## Use in this repo

**A clamp can create a new effect.** Pythia-2.8B needs a positive clamp in Table 4. The other four clamps go negative.
Our [protocol](../PROTOCOL.md) zeros one pole and measures how the next-token distribution changes.
Forcing a value such as +25 cannot show that removing the natural positive activation would disrupt copying.

**Keep the output test separate.** Under the same protocol a judge picks one of three sets of continuations after a clamp calibrated by next-token KL.
That score does not decide VERIFIED. A drop in copying could support a prediction about output while leaving the activation explanation untested.
The paper gives no reason to change the decision rule.
