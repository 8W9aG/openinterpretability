# NeuronScope

**Citation.** Weiqi Liu (Wuhan University), Yongliang Miao (Hong Kong Baptist University), Haiyan Zhao and Yanguang Liu (New Jersey Institute of Technology). Mengnan Du (The Chinese University of Hong Kong, Shenzhen) is the corresponding author. "NeuronScope: A Multi-Agent Framework for Explaining Polysemantic Neurons in Language Models". arXiv 2601.03671v1 [cs.CL, cs.LG], 7 January 2026, CC BY 4.0. [Paper](https://arxiv.org/abs/2601.03671). Preprint, no venue given. The text links no code or data, and it gives no funding statement. It names the models that run its agents (see *Method*).

**Status.** Not applicable. The registry's proposer already writes claims with several concepts, and rival readings already test other readings of a pole. The paper's gains come from one simulator score with no interval, no null and no causal test. The registry's own census found few failures that a split into concepts would fix.

**Read.** Read on 2026-12-03 from the abstract page and the v1 HTML, in two passes by offset. A model read the text and reported it to us, with short quotes. Sections 1 to 5, the limitations, Tables 1 to 3 and Appendices A to H came back as the paper's own text. We did not see Figures 1 to 3, so any number that only a figure gives is not here. We did not read the PDF.

## Summary

**Claim.** A neuron's single explanation hides its several meanings. Agents split the explanation into atomic conditions, cluster them, and refine each against a simulator. They explain polysemantic neurons better than the same pipeline without refinement.

**Method.**

- **Models and units.** MLP neurons of Llama-3.1-8B (layers 5, 10, 20 and 31). MLP neurons of Gemma-2-2B and Qwen3-4B (layers 5, 9, 18 and 25 each). In each layer, the 200 neurons "with the highest activation frequency across the corpus".
- **Data.** Text from LMSYS-Chat-1M and FineWeb that activates each neuron strongly.
- **Agents.** A Hypothesis Agent writes one broad raw explanation from the top exemplars, and keeps every plausible cue on purpose. A Decomposition Agent splits it into atomic, falsifiable conditions. A Clustering Agent embeds the conditions, clusters them with HDBSCAN, and keeps the condition nearest each centroid. A Refinement Agent rewrites the best explanation to raise its score. It runs up to 5 rounds with 8 candidates each, which the authors call "gradient ascent in natural language space".
- **Agent models.** GPT-4o writes, splits and refines. text-embedding-3-small embeds. The scorer is a simulator fine-tuned from Llama-3.1-8B-Instruct. The paper does not describe its training data or prompt.
- **Metrics.** *Score* is the Pearson correlation between simulated and true activations on a held-out split. *Number* is the count of clusters, the "distinct semantic concepts" of a neuron.
- **Baselines.** The main baseline is the same pipeline without the Refinement Agent, so it still splits and clusters. Appendix H compares five Llama neurons with Choi et al. (2024) in words only, with no scores.

**Findings, as the source reports them.** Table 1. The gains are our subtraction.

| Model | Layer | Score without refinement | Score with refinement | Number |
| --- | --- | --- | --- | --- |
| Llama-3.1-8B | 5 | 0.453 | 0.508 | 5.05 |
| Llama-3.1-8B | 10 | 0.334 | 0.390 | 5.53 |
| Llama-3.1-8B | 20 | 0.464 | 0.516 | 4.70 |
| Llama-3.1-8B | 31 | 0.364 | 0.411 | 4.48 |
| Gemma-2-2B | 5 | 0.600 | 0.663 | 2.48 |
| Gemma-2-2B | 9 | 0.539 | 0.620 | 2.49 |
| Gemma-2-2B | 18 | 0.517 | 0.619 | 2.22 |
| Gemma-2-2B | 25 | 0.452 | 0.550 | 2.32 |
| Qwen3-4B | 5 | 0.489 | 0.589 | 2.29 |
| Qwen3-4B | 9 | 0.469 | 0.567 | 2.37 |
| Qwen3-4B | 18 | 0.461 | 0.562 | 2.26 |
| Qwen3-4B | 25 | 0.475 | 0.574 | 2.42 |

- **Gains.** Refinement adds 0.047 to 0.056 on Llama, 0.063 to 0.102 on Gemma and 0.098 to 0.101 on Qwen. The authors write "approximately 0.05–0.10".
- **Number** is the same in both arms of each row, by design.
- **Convergence.** On 5 neurons per layer of Llama, the curves "largely saturate" after about five rounds. The values are only in a figure.
- **Polysemantic examples.** Three Llama layer-5 neurons are shown in words and plots only. Neuron 2941 splits into three clusters of odd spellings and character strings. Neuron 8893 gives six final explanations about code symbols.

## Where the claims go beyond the evidence

- **The score that refinement raises is the score it reports.** The Refinement Agent rewrites explanations to raise the simulator's correlation, and Table 1 reports that correlation. The paper does not say that the reported split was kept out of the refinement's feedback. Without that, part of the gain can be fitting to the scoring text.
- **No statistics.** No seeds, intervals, tests or variance across runs. The abstract says "significantly", and no test supports it. Table 1 does not say how many neurons each cell holds.
- **No null.** No random neuron, untrained model or shuffled explanation is scored. So a correlation of 0.5 has nothing to stand against.
- **The baseline is the method's own ablation.** The only baseline with numbers is the pipeline without its last stage. No single explanation in the style of Bills et al. (2023) is scored, and Choi et al. (2024) get a comparison in words on five neurons.
- **The concept count is not tested.** *Number* is the count of HDBSCAN clusters over the agent's own sentences. The paper does not show that each cluster is a separate concept of the neuron, rather than a rephrasing of one. Appendix D's title promises "semantic purity", but it reports no purity measure.
- **No causal test.** No ablation, patching or steering. The claims are about what makes a neuron fire, not about what it does.
- **The neurons are chosen by density.** The 200 most often active neurons of each layer are not a sample of the layer. Dense neurons are the ones most likely to read as several concepts.
- **One unpublished scorer.** Every number rests on one fine-tuned simulator whose training the paper does not describe. No code is released.
- **The authors' own limits.** They name the cost of the agent rounds, a dependence on the quality of the activation samples, and evaluation on general text only.

## Use in this repo

**The proposer already writes claims with several concepts.** The protocol does not limit a claim to one concept. The census for #3216 (`docs/analyses/two-concept-census.md`) found 63 claims that name two or more jobs. 32% of them got a VERIFIED verdict, against 28% for all records. Seven claims name two unrelated concepts and the context that selects each, and four of those got a VERIFIED verdict.

**A missed second concept seldom makes a claim fail.** The same census sampled 20 failed records in which the unit fired on two or more hard negatives at half its maximum or more. In none of the 20 did the misfires share a second, unrelated concept. Eleven fit one broader concept. So the paper's premise, that one explanation hides several concepts, explains few of the registry's failures. A Decomposition Agent would aim at a failure that the census found rare.

**Rival readings already test other readings.** The proposer writes two or three rival readings, and the reviewer writes probes where they disagree (`docs/PROTOCOL.md`, *Rival readings*, #3197). A rival beats the hypothesis on 504 of 1,941 records, 26.0% (`docs/analyses/rival-readings.md`). That is the registry's version of the paper's candidate explanations. But here each one is scored on probes that another agent wrote, not on a score that the proposer can climb.

**The refinement loop is the risk that the reviewer design removes.** The paper's refiner sees the score of each candidate and keeps the best. A proposer in this registry never sees the reviewer's probes before the verdict. Each reading of a hypothesis gets a probe set of its own. The proposer's own refinement call (`agents/proposer_refine.py`) uses measured counterfactuals that it wrote itself, not the gate's probes. The winner's-curse page (`winners-curse-self-improvement.md`) gives the size of the bias that keep-if-better adds when one set both selects and scores.

**A correlation score with no null is what our scoring pages warn about.** Huang et al. (`rigorously-assessing-neuron-explanations.md`) and Heap et al. (`random-transformers-autointerp.md`) show that such scores can rate weak or random-model explanations well. The registry's detection and fuzzing scores run against a null explanation, and its verdicts run against an untrained model (`docs/analyses/untrained-null.md`).

**No follow-up.** Nothing in the paper changes a gate or the proposer. The guidance that #3216 proposes covers the paper's case: claim two concepts when the context that selects each is stated, and probe each one. Its code is not released, so no baseline can run against it.
