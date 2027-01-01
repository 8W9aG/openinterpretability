# Downstream Connections Predict Which Features Will Steer Model Behavior (Circuits Updates, May 2026)

**Citation.** Purvi Goel, Isaac Kauvar and Nicholas L Turner, edited by Harish Kamath. "Downstream Connections Predict Which Features Will Steer Model Behavior". It is the only post in "Circuits Updates – May 2026", Transformer Circuits Thread, May 2026. [Post](https://transformer-circuits.pub/2026/may-update/index.html). The page gives no day. It names no affiliation for the authors, and says that the update comes from "the Anthropic interpretability team". It links no code, no data and no feature weights. It gives no funding statement. The venue is the Transformer Circuits Thread, an Anthropic web publication without peer review. The page asks readers to treat its results "like those of a colleague sharing some thoughts or preliminary experiments". The issue's title matches the post: the update has one post, and it ranks downstream features by TWERA.

**Status.** Tested. The repo's wiring ranks a unit's connections by raw virtual weights, the starting point of TWERA. #8852 ranked neuron poles' connections by TWERA, and compared both rankings with the activations reading ([analysis](../analyses/twera-wiring.md)). Upstream, TWERA's top 10 agrees better in all three models. Downstream, the gain is small, and pythia-70m goes the other way. #10438 holds the decision about a TWERA reading in the record schema.

**Read.** On 2026-12-03, for this page's author, a model (Claude Opus 5.5). A `web-fetch` subagent first got only the title block and the introduction, because inline image data fills most of the page. So we downloaded the HTML, removed the image data and the markup, and read all of the post's prose in the source's own text. That is the introduction, "A toy example", "Does this generalize?", "An alignment-relevant example" and the conclusion, with the footnote and the results table. We did not see the five figures, which are images. They show the features' descriptors and downstream lists. We did not read the bibliography, which the page loads from a separate file. The post defines TWERA only in a footnote, and cites Ameisen et al. (2025), *Circuit Tracing*, for it. We read that paper's TWERA paragraphs in its own text, from its HTML, and nothing else of it.

## Summary

**Claim.** Features with similar top activating examples and top unembeds can have different causal effects. A feature's downstream features, ranked by TWERA, help to tell such features apart. With them, a language model predicts better which candidate feature will steer a prompt.

**Method.**

- **Units.** Cross-layer transcoder (CLT) features. The post does not name the model for the grass and sapphire examples. The alignment example uses Claude Haiku 4.5.
- **TWERA.** The post's footnote: "virtual weights between features weighted by coactivation statistics so that their ranking reflects on-distribution effects". *Circuit Tracing* gives the formula, V_ij^TWERA = E[a_j a_i] / E[a_j] · V_ij, where a_i is the source feature's activation, a_j the target's, and V_ij their virtual weight. It names the value "target-weighted expected residual attribution".
- **Descriptors compared.** Top activating examples, and top unembeds by the logit lens.
- **Test.** 10 groups of 3–5 candidate features. In each group the features look alike, "but only one produces a steering effect on a given prompt under negative multiplicative steering". Opus 4.7 ranks each group's candidates, with four sets of information. Each correct feature sits in each position twice, so each group gives 2 × (number of features) rankings.
- **Metric.** Normalized rank of the correct feature, (predicted_rank − 1) / (num_candidates − 1). Lower is better, and 0 is perfect.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Grass prompt, two "green" CLT features | Inhibiting Feature B changes the answer from Green to Red. Inhibiting Feature A doesn't change it |
| Same features, by TWERA | Feature A's downstream is about hex colour codes. Feature B's downstream is about colour names, with a "say-the-word green" feature |
| "What is the hex value of green?" | Negative steering of Feature A changes the answer from 00FF00 to 0000FF |
| Sapphire prompt, three "blue" features | Only inhibiting Feature 1 changes the answer, from "blue" to "red". The authors call this analysis "qualitative" |
| Normalized rank, top activating examples | 0.457 |
| + top unembeds | 0.446 |
| + TWERA-ranked downstream features | 0.381 |
| + top unembeds + TWERA-ranked downstream | 0.355 |
| "Desperation" features, blackmail scenario, Haiku 4.5 | Positive additive steering of one feature makes the model blackmail. None of the other candidates had an effect |

*Circuit Tracing*, on TWERA itself: "TWERA is not a perfect solution for interference". Many "extremely small virtual weights have strong TWERA values", and TWERA "also does not handle inhibition well".

## Where the claims go beyond the evidence

**No chance level.** A random ranking gives an expected normalized rank of 0.5. Top activating examples alone reach 0.457, close to chance. The post doesn't state the chance level, so a reader must work it out.

**Ten groups, with no interval.** The gain from 0.457 to 0.381 comes from 10 groups. The repeated orderings average out position bias, but they don't add groups. The post gives no interval, no per-group result and no test. Its word "consistent" has no number behind it. The authors do call the gain modest, and say that "the problem is far from solved".

**Groups chosen with the answer known.** Each group has exactly one feature that steers. The authors chose the groups by steering, so the test covers only cases where one candidate wins. It doesn't show how often downstream features mislead when no candidate, or more than one, steers.

**One grader and one steering kind.** One model ranks the candidates. Steering is negative multiplicative in the test, and positive additive in the alignment example. The post doesn't say how strong the steering is, or whether a different dose changes which feature steers.

**Closed model and features.** The CLT, its features and the model are not public. A reader can't repeat the test.

**Interpretations stay labelled.** The authors mark each reading of a feature as "our interpretation", and they deserve credit for that.

## Use in this repo

**The weights reading is TWERA's starting point.** Each record's wiring has a weights reading: raw virtual weights, with each norm's gain folded in (`openinterpretability/harness/readouts/wiring.py`, `docs/PROTOCOL.md` §4, *Wiring*). *Circuit Tracing* says such weights carry much interference, and TWERA weights them by co-activation. A pole's activation is non-negative, so the formula applies to poles as it is. #8852 ranked upstream and downstream neurons by TWERA, and tested which ranking agrees better with the activations reading ([analysis](../analyses/twera-wiring.md)). Upstream, TWERA's top 10 shares 31% of the activations top 10, and raw weights' top 10 shares 13%.

**The activations reading is on-distribution, but on other prompts.** The second reading is attribution patching at the unit's peak, averaged over the review's prompts where the unit fired (`openinterpretability/core/wiring.py`). That is closer to TWERA's aim than raw weights are. But the review's prompts are adversarial and few, not a corpus. TWERA averages over the data, and weights by the target's activation, not the source's.

**The proposer never sees wiring.** The protocol reads the weights wiring "after the proposer has answered" and shows it to neither agent. The post's result is that downstream features help to predict a feature's causal effect. A proposer that saw a pole's downstream neurons could write a sharper mechanism claim. But it would also see more of the answer before the review. That changes what the proposer sees, so it is a question for the maintainer, and this page opens no issue for it.

**Top unembeds add little, in the post and perhaps here.** The proposer already gets lens tokens, a form of top unembeds (`format_lens` in `openinterpretability/agents/proposer.py`). In the post, unembeds moved the rank only from 0.457 to 0.446. Output-side evidence from an intervention is #7334, TokenChange. The post's gain from downstream features supports that kind of evidence, so we noted it on #7334.

**`explain` doesn't need the prediction.** The post predicts which feature steers a prompt without running it. `explain` measures each unit's attribution on the prompt itself, and its *Paths* step gives first-order edges (`openinterpretability/explain.py`). So `explain` already has the measured answer that the post's grader estimates.

**The repo's own tests would add a null.** The post's 10 groups have no chance level and no interval. Any test of TWERA here reports both, as #8852 asks.
