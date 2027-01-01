# Circuit Insights: Towards Interpretability Beyond Activations

**Citation.** Elena Golimblevskaia, Aakriti Jain, Bruno Puri, Ammar Ibrahim, Wojciech Samek and Sebastian Lapuschkin. "Circuit Insights: Towards Interpretability Beyond Activations". [arXiv:2510.14936](https://arxiv.org/abs/2510.14936), version 1 of 16 October 2025, revised as version 2 on 4 March 2026. Preprint, no venue given. Most of the authors are at the Fraunhofer Heinrich Hertz Institute. Puri and Samek are also at Technische Universität Berlin, Samek is at BIFOLD, and Lapuschkin is also at Technological University Dublin. The code is at [github.com/egolimblevskaia/WeightLens](https://github.com/egolimblevskaia/WeightLens) and [github.com/egolimblevskaia/CircuitLens](https://github.com/egolimblevskaia/CircuitLens). The paper says that the analyses of every transcoder feature are in the repository. EU Horizon Europe (TEMA, grant 101093003) and the DFG research unit DeSBi fund the work. The text that we read gives no statement about the use of language models in the writing.

**Status.** Planned. The paper reads transcoder features from their weights and checks the tokens with a forward pass. The repo already runs that forward pass on the whole vocabulary for each pole, but keeps only a share. #13593 would report the top tokens as evidence.

**Read.** On 2026-12-16 a `web-fetch` subagent read the abstract page and the HTML of version 2 for this page's author, a model (Claude Opus 5.5). The HTML came back in three parts, fetched again by offset. Together they cover Sections 1 to 6, the limitations and Appendices A to G, in the source's own text. A small extraction model returned that text, so equations can differ from the PDF. We did not see the figures, the PDF, version 1 or the code.

## Summary

**Claim.** Descriptions of features from top activations miss what a feature does and how its input arrives. The authors propose two methods. WeightLens reads a transcoder feature from its weights. CircuitLens describes a feature from the circuit parts that drive it, and groups its inputs by those parts.

**Method.**

- **Units.** Transcoder features in GPT-2 small, Gemma-2-2B (Gemma Scope transcoders of 16k features, the main case) and Llama-3.2-1B.
- **WeightLens (Section 3.2).** Project the encoder through the embedding matrix and the decoder through the unembedding. Take the tokens whose z-score is an outlier: 4 for GPT-2, 4.5 for the other two models. Also read the weights from the features of earlier layers. Keep a candidate token only when a forward pass activates the feature on it. A language model (gpt-4o-mini) can tidy the token list as an optional last step.
- **CircuitLens (Section 3.3).** Sample 100 activations per feature across quantiles. Mask each input to the tokens that drive the feature through attention heads, and mask the output to the tokens the feature changes. Then cluster the inputs by the overlap of their circuit parts. Section 3.3 names DBSCAN and Appendix E.5 names HDBSCAN.
- **Data.** The uncopyrighted Pile: 24M tokens for the circuit descriptions and 2.3B tokens for the activation baseline.
- **Metric.** FADE (Puri et al., 2025), a language-model judge that scores clarity, responsiveness, purity and faithfulness.
- **Baselines.** The Neuronpedia descriptions, and MaxAct\*: 15 inputs sampled from the top 1,000 activations.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Features with token descriptions that the forward pass checks (Section 4) | "32.7% for Gemma, 58.8% for GPT-2, and 25.4% for Llama" |
| WeightLens against the baselines, about 250 features per layer | "WeightLens methods perform on par with or better than activation maximization methods" |
| Clarity, Gemma-2-2B layers 0, 21 and 25 (Table 2) | WeightLens 0.67, 0.71, 0.61. Neuronpedia 0.61, 0.50, 0.40. MaxAct\* 0.51, 0.53, 0.49 |
| Purity, the same layers (Table 2) | WeightLens 0.50, 0.65, 0.51. Neuronpedia 0.60, 0.73, 0.61. MaxAct\* 0.64, 0.74, 0.65 |
| Faithfulness, all methods (Table 2) | About 0.00 to 0.15. "faithfulness scores remain low across all experiments, including the baselines" |
| Clarity, Gemma-2-2B layer 0 (Table 3) | CircuitLens-Full (top) 0.82, Neuronpedia 0.57, MaxAct\* 0.49 |
| Clusters per feature (Section 5) | 1.05 at layer 0, 4.5 at layer 7, 2.8 at layer 12, 2.95 at layer 21 |
| Embedding projection alone (Appendix E) | "embedding projections alone are insufficient for identifying tokens that activate a feature" |

## Where the claims go beyond the evidence

- **The weight read covers a minority of features.** WeightLens matches or beats the baselines "on context-independent features". On Gemma and Llama, the forward pass checks tokens for only a quarter to a third of the features. So the comparison applies to those features only.
- **"Removing the need for explainer models or datasets" is too wide.** The abstract says this, but WeightLens needs a forward pass to check each token. The optional last step uses gpt-4o-mini, and every score comes from FADE's language-model judge.
- **WeightLens loses on purity.** Table 2 gives WeightLens lower purity than both baselines at all three Gemma layers. The text says "on par with or better".
- **One judge, no people.** All the scores come from FADE. The paper cites earlier work for agreement between the judge and people, but runs no study of its own.
- **No null.** No random feature, random direction or untrained model is scored. A reader can't tell how much of a 0.6 clarity any description would score.
- **No intervals or seeds.** Each number is one run, with no interval or test. The paper doesn't say how it chose the 250 features per layer.
- **Small inconsistencies.** The table captions say "mean across layers" over columns that show single layers. Two clustering methods have the same role.
- **The authors state limits.** They write that the method "is specific to the transcoder architecture and cannot be directly applied to SAEs". They also say that faithfulness is low for every method, and that single-feature steering rarely has a large effect.

## Use in this repo

- **The repo already has the checked-token half.** `openinterpretability/harness/scanning/first_position.py` gives a pole's activation on each one-token input of the vocabulary, at the first position. There attention sees only the token itself, so the values depend on the weights alone. This is WeightLens's forward-pass check, run on every token in place of the outlier candidates. The repo keeps only the share of active tokens, for the first-token floor (protocol 0.8). #13593 would show the top tokens to the proposer, with a random-pole baseline.
- **The paper agrees with the skill's warning about early-layer reads.** `.claude/skills/vocab-projection-lookahead` reads the input side through the embedding, and says that this "mostly helps in early layers". The paper's Gemma example shows the same fault. The skill reads the output side with the Jacobian lens, because the logit lens is unreliable outside the last few layers. WeightLens uses the raw unembedding at every layer. The authors write that those tokens can be noisy, and that they have no way to check them.
- **Units differ.** The paper reads transcoder encoder and decoder rows. The repo audits native neuron poles first. The same reads apply to an MLP neuron's input and output weights, as the skill does. The paper doesn't test neurons, so its coverage numbers don't carry over.
- **Low faithfulness matches the repo's causal results.** FADE's faithfulness is near zero for every method. The repo scores explanations on causal effects that measure the pole's effect on the output, not one steering judgement. The open review of FADE itself (#10186) is the place to compare the two scoring designs.
- **Circuit clustering is near the repo's co-activation work.** CircuitLens splits a polysemantic feature by the circuit parts behind each input. The repo's audits split a pole by its activating contexts instead. The paper gives no null for the number of clusters, so we open no issue for it.
- **The precomputed analyses could be a cross-check.** The authors' repository has WeightLens results for the Gemma Scope and Llama-3.2-1B transcoders. `docs/dictionaries.md` lists presets for both. We did not fetch them, and no work here needs them now.
- **No question for the maintainer.**
- **Related pages.** [`transcoders.md`](transcoders.md) reviews the GPT-2 transcoders, and [`transcoders-beat-saes.md`](transcoders-beat-saes.md) compares transcoders with SAEs.
