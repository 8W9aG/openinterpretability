# Characterizing Interference Weights in a Tiny Language Model (Turner, Wu and Batson, Anthropic, 2026)

**Citation.** Nicholas L. Turner, Jeffrey Wu and Joshua Batson (corresponding author), Anthropic. "Characterizing interference weights in a tiny language model". Transformer Circuits Thread, published 21 August 2026. [Post](https://transformer-circuits.pub/2026/interference_effectiveness_helpfulness/index.html). The post links no code, no weights and no data files. It gives no funding statement. The venue is the Transformer Circuits Thread, an Anthropic web publication without peer review. The training text is the openly licensed Common Corpus (PleIAs). One mismatch: the post's BibTeX entry gives the address `transformer-circuits.pub/2026/workspace/index.html`, which is not the post's address. The issue's title, "Interference weights", is a short form of the real title.

**Status.** Planned. The repo reads raw virtual weights in two places: the weights reading of a unit's wiring, and the logit lens of the vocabulary lens. The post shows that the largest raw weight can be interference. #8852 tested a co-activation weighting of the wiring ([analysis](../analyses/twera-wiring.md)). #8927 tested the post's own scores on the vocabulary lens ([analysis](../analyses/vocab-effectiveness.md)). Effectiveness ranks a pole's output tokens closer to what the pole changes in the whole model than the logit lens does. Helpfulness ranks them worse. #10623 holds the decision about the record's lens.

**Read.** On 2026-12-04, for this page's author, a model (Claude Opus 5.5). A `web-fetch` subagent read the start of the page and the end of the main text in the source's own words. It got the middle only as a summary. So we downloaded the HTML, removed the markup and read all of the post's prose in the source's own text. That is the introduction, all main sections, the discussion, the related work and the appendix text, with its formulas. We did not see the figures, which are images and interactive plots. We did not see the "Full helpfulness table", which the page draws with a script. We did not read the cited works, such as *A Toy Model of Interference Weights* and *Circuit Tracing*.

## Summary

**Claim.** Interference weights exist inside a trained transformer. They are virtual weights between interpretable units that are irrelevant or harmful to the model's behaviour. A weight's effect on the output (effectiveness) surfaces the helpful weights much better than the weight's size does. But after the ineffective weights are removed, the model is still dense in this basis.

**Method.**

- **Model.** A one-layer, decoder-only transformer with no normalization and no biases. It has residual width 256, 4 heads and a ReLU MLP of width 1,024. Its vocabulary has 4,096 tokens, and its context 1,024. It has about 2.9M parameters. It trained in one pass over about 9.8×10⁷ tokens of Common Corpus, English and code only. Training loss was "still decreasing when the step budget was exhausted".
- **Units.** Tokens, positions, the 4,096 features of a single-layer transcoder (JumpReLU) that replaces the MLP, the attention heads, and the 4,096 logits. The authors chose a transcoder because "MLP neurons tend to be polysemantic".
- **The virtual weight (VW) model.** Six families of virtual weights, each a product of matrices through the residual stream: Tokens→Logits, Features→Logits, Tokens→OV→Logits, Tokens→Features, Tokens→OV→Features and QK. With no normalization, each family is a fixed product. The VW model reproduces the forward pass, with the transcoder's error added to the logits unscored.
- **Effectiveness.** A second-order (Fisher) estimate of the KL divergence between the outputs with and without the weight: ½ E[aᵀFa], with F = diag(p) − ppᵀ. For a weight to one logit it is ½ w² E[s² p_j(1 − p_j)], where s is the source's activation. It is estimated over 2²⁹ (about 537M) training tokens. Weights into features use a counterfactual change through the JumpReLU, so that inhibition counts.
- **Helpfulness.** "the average change in loss when the weight is ablated from the forward pass". It has a closed form for weights to the logits. For other families it is expensive, so the authors measure it on random samples over 1B tokens, with 95% Gaussian intervals.
- **Baselines.** Raw virtual weight magnitude. ERA and TWERA, the co-activation weightings of *Circuit Tracing*, are called "proxies of effectiveness".

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| VW model size | "Materializing all six families inflates the parameter count from 2.9M to roughly 331M, about 100×" |
| " IN " → logits, largest raw weight | Points at " utions ". Its effectiveness is "around three orders of magnitude below" the most effective weights from " IN ". " utions " "never once follows" " IN " in the training set |
| " IN " → logits, sorted by effectiveness | " utions " drops, and " E " (the ACETYLCHOLINE continuation) rises to second place |
| Distributions, " IN " → logits | Median raw weight is about one third of the largest. Median effectiveness is "10,000× less than the maximum". Effectiveness spans 10 orders of magnitude |
| A Chinese feature → logits | The largest raw weights are helpful: "virtual weights are not inherently misleading, but they are not guaranteed to surface the most helpful connections" |
| A French word-end feature → logits | Raw weights lead with harmful Arabic-script tokens. Sorting by effectiveness moves them down, but harmful weights stay mixed with helpful ones |
| A newline feature, position inputs | The direct and attention position inputs cancel: OLS slope −0.993, r² = 0.912, over 271 stratified contexts |
| 1,111 sampled weights, all families | At the highest effectiveness only helpful weights remain. The most effective helpful weight exceeds any harmful one by "an order of magnitude or more" in each family |
| Pruning by effectiveness, held-out loss | About 0.01 nats at 70% sparsity and under 0.1 nats at 85%. It "performs far better than raw virtual weight magnitude" in every family but negative Features→Logits |
| 7,765 sampled weights, helpfulness | 47.6% have positive mean helpfulness, and 12.7% are dead |
| Helpfulness mass | 90% of it needs 2.43% density, and 99% needs 13.6% |
| Fisher mass, all 331,350,016 weights | 315,487,613 have nonzero effectiveness |

## Where the claims go beyond the evidence

**One small model.** All results come from one training run of one small model, with no normalization. The run was not finished. The authors chose it so that they could use their most expensive tools. They say that the scores "do not scale nicely to frontier models".

**The basis is part of the result.** The interference that the post finds is interference in its basis of tokens, transcoder features and heads. The authors say that the transcoder "contains several polysemantic features" and the heads are likely polysemantic too. So some harmful weights can come from the basis, not from the model. The Tokens→Logits examples avoid this, because tokens are a clean basis, and the authors make that point themselves.

**Significance without effect size in the main text.** Each sampled weight is "not significant" only when its interval includes zero. The authors note that this lets small effects count, and the appendix adds a region of practical equivalence. We could not see that appendix's results, which are in figures.

**No random null for the examples.** The worked examples are chosen features, not a random sample, and the post doesn't say how they were chosen. The aggregate results do use random samples of weights, which the authors deserve credit for.

**Ablating one virtual weight has no weight edit.** The authors say that ablating one virtual weight "has no counterpart as an edit to the original parameters". Helpfulness is a property of the expanded model, and removing many weights at once has "nonlinear effects" that the scores do not include.

**No code.** The post releases no code, model or transcoder, so a reader cannot repeat it.

## Use in this repo

**The vocabulary lens is a raw direct-path reading.** Each record lists a pole's top 10 tokens by the logit lens, `w_out · W_U` (`docs/PROTOCOL.md` §4, *Vocabulary lens*). That is the post's raw Features→Logits weight, with a neuron pole in place of a feature. The post's " utions " example shows that the top raw token can be one that the pole never helps to predict. The lens is reported, not gated, so no verdict rests on it. But the proposer reads lens tokens when it writes a mechanism claim (`format_lens` in `openinterpretability/agents/proposer.py`). #8927 ranked the promoted tokens of 120 VERIFIED poles by the post's two closed forms for weights to the logits ([analysis](../analyses/vocab-effectiveness.md)). It tested each ranking against the tokens that ablation and steering move. By the change in probability, effectiveness agrees better than the logit lens (Spearman 0.36 against 0.23), and helpfulness agrees worse. Of the lens's top 10 tokens, a mean of 7.6 have an effectiveness under 1/1000 of the pole's largest.

**The direct path is not the whole output in a deep model.** The post's model has one layer and no normalization, so its Tokens→Logits weights are exact. A registry pole in a deep model reaches the logits through later layers and a final norm. The protocol already notes that the logit lens and the Jacobian lens disagree up to the middle layers on Qwen2.5-0.5B. The post's scores apply only to the direct path, with the norm's scale frozen, and the analysis states that limit.

**The wiring's weights reading is raw virtual weights.** `openinterpretability/harness/readouts/wiring.py` ranks a unit's upstream and downstream units by virtual weights, with each norm's gain folded in. The post finds helpful and harmful weights "scattered across the entire range of virtual weight magnitudes". That supports #8852, which tests TWERA against the raw ranking with the activations reading as the reference. The post calls TWERA a proxy of its Fisher effectiveness, and "quite similar", so #8852 need not add a third score. We noted this on #8852.

**The activations reading is closer to helpfulness.** The second wiring reading is attribution patching at the unit's peak (`openinterpretability/core/wiring.py`). It measures an effect on the data, as effectiveness does, but on the review's few prompts, not on a corpus.

**Question 0 is a per-unit form of the post's density question.** Question 0 asks what share of each MLP layer's loss effect the VERIFIED poles keep. On 2026-11-13 it was 0.60% on GPT-2, 0.42% on Qwen2.5-0.5B and 0.01% on Qwen2.5-1.5B (`docs/analyses/registry-coverage.md`). The post measures the same kind of thing, loss under ablation, but per weight. It finds that helpful weights are "tens of percent" of a one-layer model. If interactions between native neurons are as dense, explaining units one at a time will not explain their connections. That is evidence for the obstacle that the [priorities update](lindsey-priorities-update.md) names, not a measure on our models.

**Interference here is a different word for a different thing.** In [Interference, weight-space programming and LoRA](interference-weight-programming-and-lora.md) and in `openinterpretability/interference/`, interference is what a weight change does to what the model already does. The post's interference weights are connections in a fixed model that do not help it. Both come from shared capacity, but no measure carries over. The repo's `fisher-keep` paper uses Fisher information of parameters, not of virtual weights.
