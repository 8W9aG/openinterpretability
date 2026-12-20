# Discovering Neuron Communities in Language Models

**Citation.** Igor Shilov (Goodfire and Imperial College London), Thomas Fel, Tal Haklay, Lucius Bushnaq and Owen Lewis (Goodfire). "Large-scale Neuron Community Discovery Reveals Neuron-Sparse Behaviors in Language Models". arXiv [2611.23112](https://arxiv.org/abs/2611.23112) v1, 17 November 2026. The Goodfire research post of the same day has another title, "[Discovering Neuron Communities in Language Models](https://www.goodfire.com/research/neuron-communities)". The code README gives a third title. [Code](https://github.com/goodfire-ai/neuron-communities), MIT licence. Its tests use a tiny random Llama, and the README says that they "check that the stages work together, not the paper's results". The [explorer](https://www.goodfire.com/demos/neuron-communities) shows 1,941 labelled communities. The paper links no data release. Preprint, no venue given. It states no funding. Its only AI disclosure is the taxonomy classifier, "an auto-interp pipeline with gpt-5.6-terra".

**Status.** Planned. #13863 builds co-attribution communities on GPT-2 small and tests them as circuit candidates, against the wiring clusters of `docs/analyses/circuit-pilot.md`. The paper also supports the registry's choice of native MLP neurons as its unit.

**Read.** On 2026-12-17, a model (Claude) read the source for this review. It read the arXiv v1 text, Sections 1–8 and Appendices A–F, as the source's own text. It read the post's prose and footnotes as text, and the code README. Figures came through only as extracted text, so the curves are not here. Table 2's layout came back scrambled, and the row order below is rebuilt from the prose. The explorer renders by script, so its contents were not seen. The z-score formula is not in the paper, and the code was not read.

## Summary

**Claim.** Many of a model's next-token predictions depend on small groups of MLP neurons that span layers. A co-attribution graph over 10 million prompts finds these groups without supervision. Each group is necessary and sufficient, within its layers, on held-out prompts.

**Method.**

- **Model and units.** Llama-3.1-8B. A unit is "the post-nonlinearity activation of MLP neuron j in layer ℓ". Neurons are unsigned. The paper does not say which point of the SwiGLU MLP it reads. The post's footnote 2 says that "hundreds of thousands" of communities were also found in Qwen 3.6 35B-A3B. The paper gives no numbers or tests for Qwen.
- **Attribution.** At the final token only, the score is activation times the gradient of log p of the model's top-1 token (Eq. 1). The 5 top neurons of each layer, layers 0–29, are kept per prompt. Layers 30–31 are left out "because their attributions appear less neuron-sparse".
- **Data.** 10 million prompts: 50% FineWeb-Edu, 25% English Wikipedia, 25% FineMath, plus 500,000 prompts from smaller sources. A further 8,862,662 held-out prompts, after deduplication, test the communities.
- **Graph.** One node per neuron. An edge counts the prompts that attribute both neurons. Its weight is a z-score of that count against the two neurons' own frequencies. An edge needs a count of at least 5 and a z-score of at least 8.
- **Communities.** Leiden with the Constant Potts Model, at six resolutions, γ from 32 to 1024. The 17 "always on" neurons, in the top 5 for more than 20% of prompts, are removed. Communities of at most 128 neurons are kept.
- **Tests.** Zero ablation at the final position. The metric is KL(clean ‖ intervened). *Necessity* ablates the community's neurons in a span of its layers. *Layer necessity* ablates every neuron in the span except the always-on ones. *Sufficiency* ablates every neuron in the span except the community and the always-on ones. A community passes on a prompt when necessity and layer necessity are at least 0.7 and sufficiency is at most 0.2. Every span of the community's layers is tested. A prompt counts only when one member is in its top 5.
- **Baselines.** A shuffled dictionary moves neurons across communities within each layer, and keeps each community's layers and size. For the "an" community, a figure shows six random neurons, with no numbers.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Held-out prompts with at least one layer's contribution explained, communities of at most 128 neurons | 10.3% |
| The same, with at least 4 layers or at least 12 layers explained | 8.7%, 3.3% |
| The same, communities of at most 16 neurons, at least 1 layer or at least 8 layers | 6.7%, 2.5% |
| Best single resolution, γ = 256 | 5.74% |
| Shuffled dictionary, 1M-prompt scale | 2.91%, against 9.94% for activation × gradient |
| Gradient only, \|h\| only, as the attribution score, same scale | 6.31%, 2.72% |
| Threshold set chosen on training prompts only, then held out | 10.26% on training prompts, 10.28% held out |
| "an" community: six neurons, L2–L14, 8,000 prompts that end in " an" | Median KL 4.99 with the community ablated. Median KL 0.053 with only the community kept in its six layers, out of 86,016 neurons |
| "an" community, 100 prompts, every subset of its six members | Each single ablation leaves mean KL at 0.06–0.07. Keeping L14:11888 alone gives 0.68. |
| In-context copy community, 7 neurons, L23–L27 | Ablating L23:6134 alone raises mean KL from 0.05 to 7.37 |

The taxonomy labels communities at γ = 256 that explain at least 10 held-out prompts (5,281). By share of communities, the largest classes are common phrases (42.3%), token suppression (19.5%) and formatting (9.3%). Retrieval and computation is 3.7%.

## Where the claims go beyond the evidence

- **One model.** Every number is from Llama-3.1-8B. The Qwen replication is one sentence in the post's footnote, with no test.
- **The attribution score is stated two ways.** Eq. 1 is signed. Appendix B says that "all gradient-based scores use gradient magnitudes" and keeps |h|. A reader can't tell which score built the graph.
- **No null for sufficiency or for the graph.** The shuffled dictionary is a null for coverage only. No random set of matched layers and size is tested for sufficiency. No rewired graph tests if Leiden's groups are more than the z-score's edges. The random six-neuron baseline is a figure with no numbers.
- **The thresholds are hand-set, and the resolutions were chosen on the evaluation prompts.** The 0.7 and 0.2 lines have no stated reason beyond a mapping to |Δp| of 0.2. The authors re-chose the resolutions on training prompts only, and got the same set. That is a fair check.
- **Zero ablation, and sufficiency only within the span.** Zero is off the distribution for many neurons. The post says itself that the sufficiency claims "are limited to the layers which contain community neurons". Attention is never ablated.
- **No intervals, seeds or corrections.** Leiden's seed is not stated. Coverage numbers have no intervals.
- **Unchecked labels.** A language model writes the labels and the taxonomy classes, with no score. The authors say that the labels "may be inaccurate or overly broad".
- **The authors state other limits too.** The final position only. Disjoint communities at each resolution. A pipeline that finds frequent behaviours more easily. And no upper limit on what is left unfound.

## Use in this repo

- **The circuit unit already clusters a graph with Leiden, but a different graph.** `docs/circuits-and-hubs.md` clusters the registry's direct-effect wiring edges between *studied* units, with the Constant Potts Model at resolution 1. On 2026-11-16, the pilot found only 5 circuits of 3 or more units. Each had 3 to 7 members. The largest, GPT-2's C1, did not beat its null (necessity 0.0001 against a 95th percentile of 0.0033). This paper's graph covers every neuron and comes from attribution, not from what the registry has studied. So it does not have the pilot's limit, that clusters stay small until the registry covers each layer.
- **The causal tests differ.** Our circuit gates use mean ablation and a task with clean and corrupted pairs (`docs/PROTOCOL.md` §4, *Circuits*). Their null is 64 random sets with the members' layers and kinds. The answer experiment's `sufficiency` gate keeps only the route live and mean-ablates every other unit. It needs half the answer back. The paper keeps only the community *in its own layers*, with zero ablation and no random null. Our tests are stricter on the null and the ablation value. Theirs are broader in data: millions of prompts, not one task.
- **Communities are candidates, not verdicts.** A community comes with a set of prompts on which it passes, and a label from a model. In this repo, it would be a cluster that seeds a circuit hypothesis, as the pilot proposes for attribution-grown circuits. The circuit's task and probes would still go through the usual review. #13863 tests this on GPT-2 small, where the circuit pilot ran.
- **Redundant voting bears on sister neurons and on single-neuron necessity.** In the "an" community, no single member's ablation moves KL above 0.07, but the group's ablation gives 4.56. So a neuron pole that is audited alone can show little necessity, although its group is necessary. `docs/analyses/sister-neurons.md` matches poles *across* models. The paper's redundancy is *within* one model, across layers, so it is a different question.
- **Candidate selection.** `open-interpretability next` draws neurons at random, which keeps the false-discovery estimate fair. Community members are chosen, not drawn. So, like circuit members, they must not enter the random-pole statistics. They could feed a separate, labelled draw. Only the maintainer can decide this, so this page records it as a question. Should a community source add draws, and with what weight against the random draw?
- **The choice of unit.** The paper adds evidence that native MLP neurons carry sparse, causal groups, as `docs/literature/neuron-basis-circuits.md` (Arora et al.) does for task circuits. It runs no SAE or transcoder arm, so it does not test the comparison that the learned-basis baseline makes.
