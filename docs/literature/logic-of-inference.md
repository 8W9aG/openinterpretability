# Mechanistic Interpretability Needs a Logic of Inference

**Citation.** Zhimin Hu (Georgia Tech), Chen Jiang (McGill University), Hanbo Xie, N. Apurva Ratan Murty and Sashank Varma (Georgia Tech). "Mechanistic Interpretability Needs a Logic of Inference". [arXiv:2611.14483](https://arxiv.org/abs/2611.14483), version 1 of 10 November 2026, the only version. The arXiv comment gives "NeurIPS 2026 Interp4Discovery (Oral)", a workshop, "Interpretability for Discovery". It is a position paper with no code or data. The text gives no funding and no disclosure of AI tools. The authors thank Guillaume Lajoie (Mila) and Zhiyue Han (University of Washington).

**Status.** Not applicable. The paper gives principles, not a method or a test that the repo could run. The protocol already does most of what the principles ask, and the protocol already names the gaps.

**Read.** On 2026-12-14 a `web-fetch` subagent read the source for this page's author, a model (Claude Opus 5.5). It read the arXiv abstract page and the HTML of version 1. It had the abstract, Sections 1 to 6, the acknowledgements and the references in the source's own words. It kept each quote short, so the abstract came back in fragments. We did not see Figure 1, only its caption, or the PDF. The HTML has no appendix.

## Summary

**Claim.** Mechanistic interpretability can now find neurons, features, circuits and population structure. But inference from these findings to mechanisms meets "recurring inferential bottlenecks". The authors "propose five principles and organize them into a recursive logic for a more rigorous procedure of mechanistic inference."

**Method.** A position paper. It reports no experiments, models, datasets, metrics or numbers. It argues from cited studies in neuroscience and in interpretability. The principles are these:

| Principle | What it asks, in the source's words where quoted |
| --- | --- |
| P0, measurement | "Mechanistic inference is measurement-dependent." Ask "how much of the interpretation depends on how it is measured." |
| P1, hypothesis | "Treat the explanatory object as an empirical hypothesis, not an a priori assumption." |
| P2, represented or used | Separate "total decodable information" from information "used by downstream computations". Remove or change the information and see if downstream computation changes. |
| P3, relevance or role | "Identifying causal role requires designing interventions that can distinguish between competing explanations." State "the operation a component is hypothesized to perform". |
| P4, organization | Ask "what possible dependencies must hold" between components, with "a series of perturbations on particular inputs, outputs, or paths." |
| P5, recursion | Test validity across conditions, such as seeds, training, task and scale. Apply the principles again, "than as a static checklist." |

**Findings, as the source reports them.** The paper has no findings of its own. Examples from the studies that it cites:

| Principle | Example the paper cites |
| --- | --- |
| P0 | Activation patching results change with the corruption and the metric (Zhang and Nanda, 2024). |
| P1 | Unit selectivity is a poor predictor of a unit's importance to performance (Morcos et al., 2018). |
| P3 | After an attention head is ablated, "downstream components can partially compensate for the perturbation" (Rushing and Nanda, 2024). |
| P5 | Single features of independently trained SAEs can be unstable while the subspaces stay reproducible (Gerasimov et al., 2026). |

## Where the claims go beyond the evidence

- **No test of the principles.** The paper does not show that a study which follows the principles reaches more reliable claims than a study that does not.
- **No nulls and no statistics.** The text does not discuss random baselines, intervals or corrections for many tests. These are the usual tools that make a claim falsifiable in practice.
- **Five principles or six.** The abstract gives five. The body adds P0 as a precondition on all five.
- **Limits stated by the authors.** Section 6 warns that interpretations "may be overgeneralized beyond the evidence supporting them". Section 5 says that independent evidence "ultimately determines what they reveal beyond the model."

## Use in this repo

- **P1 is the registry's unit of work.** Each explanation is a hypothesis that an adversarial reviewer tries to break with hard negatives and holdouts (`docs/PROTOCOL.md` §2 and §4). Rival readings (#3197) put competing hypotheses on the same probes.
- **P0 and P5 match the stability analyses.** A new probe set from the same reviewer kept 21 of 40 VERIFIED verdicts (`docs/analyses/reprobe-verdicts.md`). So protocol 0.12 needs a confirmation review. Another scan corpus changes about 17% of first readings, and another sample seed about 5% (`docs/analyses/scale-seed-stability.md`). The paper asks for this kind of check but gives no measure of it.
- **The repo has the null that the paper leaves out.** On a random-init GPT-2, 2 of 20 poles verified, against 9 of 20 trained poles (`docs/analyses/untrained-null.md`). Our reading: this is the check that tells a finding from an artefact of the measure, which is P0's concern.
- **P2 and P3 are the known gap.** A VERIFIED verdict is a claim about detection: where the pole fires. The output effect and the causal metrics test what the pole does, but they are reported, not gated (§4). The protocol says a gate needs a pre-registered prediction format first. So the paper's argument applies here, and the protocol already states the same limit.
- **P4 is the circuit work.** Circuit records (`wiki/circuits/`, §4 *Circuits*) test dependencies between units, not single units. The paper gives no test that the circuit rule lacks.
- **Question for the maintainer.** Should a VERIFIED neuron pole also need a passing causal-role test, such as the output effect, as P3 asks? That changes the decision rule and needs a `PROTOCOL_VERSION` bump (§6). We open no issue for it.
- **No follow-up issue.** The paper gives no method or number that the repo can use.
