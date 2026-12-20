# Darkness Visible: Reading the Exception Handler of a Language Model

**Citation.** Peter Balogh, sole author. The paper gives no affiliation. "Darkness Visible: Reading the Exception Handler of a Language Model". [arXiv:2604.04756](https://arxiv.org/abs/2604.04756), cs.LG with cs.CL, CC BY 4.0. Version 1 is of 6 April 2026, and version 2 of 7 April 2026. Preprint, no venue given. Code and data are at [github.com/pbalogh/transparent-gpt2](https://github.com/pbalogh/transparent-gpt2), with no licence shown. The paper has no funding, acknowledgement or AI-use statement.

**Mismatch.** The paper builds on a companion paper by the same author, "The discrete charm of the MLP", cited as "arXiv preprint" with no ID. Its seven consensus neurons and the ablation of N2123 come from that paper. The two versions disagree on one control. In the null-model table, the trained model's Core Jaccard is 0.86 in version 1 and 0.998 in version 2.

**Status.** Used. The paper names 27 neurons in a model that the registry audits. [`darkness-visible-entropy.md`](../analyses/darkness-visible-entropy.md) tests whether they are entropy neurons (#13728). #13728 audited four of them. The review verified N2123+ and N737+, and N584+ and N2600+ need revision.

**Read.** On 2026-12-17 a subagent read the source for this page's author, a model (Claude Opus 5.5). It downloaded the arXiv HTML of both versions and parsed the text, with the maths. So it had the whole body in the source's own words: Sections 1–9, Appendices A–G, Tables 1–10 and the pseudocode of Figure 1. It took the metadata from the abstract page. It did not see the plots of Figures 2–4, only their captions. It did not read the PDF, the companion paper or the code.

## Summary

**Claim.** The final MLP of GPT-2 Small holds a legible "routing program" of 27 named neurons in three tiers, plus seven consensus neurons. The knowledge that it routes stays distributed across the other ~3,040 neurons.

**Method.**

- **Model and unit.** GPT-2 Small (124M), layer 11, the 3,072 GELU neurons of the last MLP. Section 7 repeats some statistics at all 12 layers.
- **Decomposition.** A wrapper masks the hidden activations by neuron set. So the MLP output is the exact sum of Core, Differentiator, Specialist and Residual parts, to a maximum difference below 6×10⁻⁵.
- **Data.** 512,000 tokens of WikiText-103, in 500 sequences of 1,024 tokens. Some analyses use 204,800 or 102,400 tokens.
- **Firing.** A neuron fires when |GELU| > 0.1. The "exception path" is GELU(N2123) > 1.0, which is 11.3% of tokens.
- **Measures.** Co-firing Jaccard, Fisher enrichment with a Bonferroni correction over 3,072 neurons, share of output norm, change in next-token probability (ΔP), and perplexity under zero-ablation.
- **Other tests.** Logit and tuned lens, and 160 factual cloze prompts. A replication of Dai et al.'s integrated-gradients "knowledge neurons" on 20 prompts. Five activation transplants and 15 garden-path pairs.
- **Baselines.** A randomly initialised GPT-2, the other layers, and uniform chance for the attribution overlap. Intervals come from a sequence-level bootstrap, 10,000 resamples, seed 42.

**The 27 neurons, as the source names them.** All are in layer 11.

| Tier | Neurons | Role in the source |
| --- | --- | --- |
| Core (5) | N2123, N2910, N740, N1611, N2044 | "Vocabulary reset" toward *the, in, and, a, ,*. N2123 is the "exception indicator" |
| Differentiators (10) | N2462, N2173, N1602, N1800, N2379, N1715, N611, N3066, N584, N2378 | "Candidate suppression, subword repair". N584 and N2378 are "a suppression pair" |
| Specialists (5) | N2921, N2709, N971, N2679, N737 | "Boundary detection". N737 is "a solo paragraph boundary detector" |
| Consensus (7) | N2, N2361, N2460, N2928, N1831, N1245, N2600 | Each "monitors a distinct linguistic dimension", for example N2 "clausal continuation" |

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| ΔP of the MLP by consensus level, 204,800 tokens | +0.187 at 0/7 to −0.020 at 7/7. The sign changes between 4/7 and 5/7, and every 95% interval excludes zero |
| Perplexity under zero-ablation, baseline 31.79 | Core +0.2%, Differentiators +1.3%, Specialists −0.3%, all 20 +2.1% |
| Share of output norm on the exception path | Core 54%, Differentiators 23%, Specialists 4% |
| Ablating N2123 alone (from the companion paper) | Perplexity changes by less than 0.1%: "a diagnostic readout, not a causal gate" |
| Highest Jaccard at another layer | 0.384 at layer 10, against 0.998 at layer 11 |
| Random-initialised GPT-2 | Exception fire rate ~64% (11.3% trained), Core maximum Jaccard 0.53, maximum enrichment 1.02× (2.0× trained) |
| Dai et al.'s top-20 neurons, knocked out, 20 prompts | Target probability rises by 8.0 points on average, and rises in 17 of 20 prompts |
| Activation transplant, 5 pairs | 0 of 5 facts move, and the probability changes by less than 0.02 points |
| Garden-path pairs, 15 | Higher surprisal in the transitive condition in 10 of 15 (Wilcoxon p = 0.018). N2123 shows no difference (p = 0.66) |

## Where the claims go beyond the evidence

- **One model, one corpus, one seed.** The authors say so: "Single model (GPT-2 Small), single domain (WikiText-103)". The claim that deeper models have the same structure at their last layer is "predicted but untested".
- **No random-neuron control for the ablations.** The null is a random-initialised model and the other layers. The paper reports no ablation of 20 random layer-11 neurons. So +2.1% perplexity has no reference for what any 20 neurons of that layer would do.
- **The tiers have a different source.** The consensus neurons and the causal result for N2123 come from a companion paper that has no arXiv ID. This paper does not say how the 27 were chosen from 3,072, so selection on the same data cannot be ruled out.
- **The neuron roles are token lists.** Each role rests on enriched and depleted tokens. The paper tests no role on held-out text or adversarial examples, and scores none by simulation.
- **Known neuron families are not considered.** The paper does not cite the entropy-neuron work. Stolfo et al. (2024) ablate N2378, one of the "suppression pair", and find that it "counter-balances overconfident predictions". *Use in this repo* shows that 12 of the 27 act mostly through the final LayerNorm, as entropy neurons do.
- **Counts that do not agree.** Table 1 gives Differentiator fire rates of 35–88%, and Table 10 gives 8.3% for N584 and 7.4% for N2378. The factual-recall median rank is 1,905 in the text and 1,858 in Table 6.
- **Small tests.** The authors call the five transplants "a consistency check only", and say the 15 garden-path pairs are few. They also say that an SAE "might resolve additional structure" in the residual neurons.

## Use in this repo

- **The registry had two of the 27.** Before #13728, of the 85 GPT-2 layer-11 units with records in `wiki/experiments/openai-community--gpt2/L11/`, only N611+ and N2378+ were on the paper's list. The review rejected both. The N611+ record reads it as a detector of formatting punctuation in templated text, such as the colon in an HH:MM time. The N2378+ record says it fires where the next token is a near-certain formatting or function token, such as a second newline. That reading fits a neuron that regulates confidence better than one that suppresses candidates.
- **The first screen read the wrong unembedding.** An earlier version of this page ran the `neuron-family-triage` screen on `lm_head.weight` as it is. That screen put N611, N2600, N2921, N2378 and N3066 in its top six. But GPT-2 multiplies by the final LayerNorm's gain before the unembedding reads the residual. With the gain folded in, as Stolfo et al. do, the top neurons are another set: N584 (0.99), N2123 (0.98), N2870, N1611, N2910 and N2378. Only 34 of the layer's 3,072 neurons have a folded share of 0.75 or more. 16 of the 27 are among them, against 0.3 by chance (hypergeometric p ≈ 9×10⁻²⁷). The skill now folds the gain in.
- **Most of the Core and the suppression pair are entropy neurons.** [`darkness-visible-entropy.md`](../analyses/darkness-visible-entropy.md) runs the causal test of Stolfo et al. It compares the total effect of a mean ablation with the direct effect, in which the final LayerNorm's divisor stays at its clean value. 12 of the 27 have more than half of their effect on entropy through the LayerNorm. These are N2123, N1611, N2910 and N2044 of the Core, N584 and N2378, N2173 and N2462, and four of the seven Consensus neurons. For 30 random neurons the largest share is 0.33. N584's share is 0.93. The five Specialists, N611 and N3066 act on the direct path. Over the 30 neurons measured, the folded share predicts the LayerNorm share (Spearman 0.82 on entropy), and the raw share does not (−0.20).
- **What this means for the paper.** For most of the Core and the suppression pair, "vocabulary reset" and "candidate suppression" are a change of confidence through the final LayerNorm. This explains two of the paper's results. The Core has a large share of the output norm and a small effect on perplexity. And the "suppression" names no suppressed tokens. The routing reading of the Specialists is not affected by this test.
- **"Legible but not causal" is a point the review already makes.** The paper finds that N2123 reads well and does little under ablation. The protocol scores retrospective claims on next-token KL, which sees effects on confidence. It does not accept a readable token list as an explanation without held-out probes.
- **The layer-11 claim is about this model only.** The paper says deeper models should have the structure at their last layer, not at layer 11. The registry's other models are deeper. Any check there must use each model's last layer.
- **Four audits (#13728).** We audited N2123+, N584+, N737+ and N2600+ as manual selections. Each scan read GPT-2's weekly corpus of 2026-W51 in 512-token windows. A Claude Opus 5.5 proposer wrote each claim, and a Claude Sonnet 5.5 reviewer wrote the probes. The registry now has six of the 27 neurons.
  - **N2123+, the "exception indicator": VERIFIED** (specificity 1.00, sensitivity 0.80). It fires where memorised text makes the next token nearly certain. Examples are pieces of rare names and foreign phrases ("lingua fr|anca", "nolo contend|ere") and licence boilerplate. Code, markup and byte pieces of CJK characters fire too. It stays quiet on common collocations that start with a frequent whole word, such as "United States" and "New York". The paper's label fits: the context overrides what the current token predicts. With its LayerNorm share of 0.57, this is a confidence signal, not a router.
  - **N737+, the "paragraph boundary detector": VERIFIED** (specificity 0.85, sensitivity 1.00). It fires on line breaks at the end of almost any line: code, lists, headings, label lines, verse and expository prose. A line break after a short narrative sentence stays mostly quiet. Single line breaks inside code and lists fire as strongly as paragraph breaks. So the paper's label is too narrow: the unit marks line ends, not paragraphs. The proposer tested the paper's reading as a draft, and its specificity was 0.46.
  - **N584+, half of the "suppression pair": NEEDS_REVISION.** The claim is that it fires on almost every single line break, and moderately on the stems of "n't" contractions and on URL openers. The probes agree with it (specificity 0.95, sensitivity 0.90), but token identity alone explains them better (0.97 against 0.93). So the claim does not yet say more than its trigger tokens. Its partner N2378+ co-fires with it (ρ = 0.84). With a LayerNorm share of 0.93, the pair's "suppression" is mostly a change of confidence at line ends.
  - **N2600+, a "Consensus" neuron: NEEDS_REVISION** (specificity 0.72). It is broad. It fires weakly on most Latin-script sentences and strongly on tokens that start a number, such as `$`, a decimal point or "about" before an amount. The proposer could not draw a clear line between the languages and the code that fire and those that do not.
  - The planner can draw the two revisions. The planner can also draw the paper's other 21 named neurons.
- **No question for the maintainer.**
- **Related pages.** [`confidence-regulation-neurons.md`](confidence-regulation-neurons.md) and [`universal-neurons.md`](universal-neurons.md) review the entropy-neuron family. [`tuned-lens.md`](tuned-lens.md) reviews the lens that the paper uses.
