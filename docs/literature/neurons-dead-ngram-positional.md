# Neurons in Large Language Models: Dead, N-gram, Positional

**Citation.** Elena Voita (Meta AI), Javier Ferrando (TALP Research Center, Universitat Politècnica de Catalunya) and Christoforos Nalmpantis (Meta AI). A footnote marks work from an internship at Meta AI. "Neurons in Large Language Models: Dead, N-gram, Positional". arXiv 2309.04827, version 1 of 9 September 2023, the only version. [Paper](https://arxiv.org/abs/2309.04827). Preprint, no venue given on arXiv. The paper gives no code or data release. Its models are the public OPT checkpoints on the Hugging Face hub. The paper names no funding.

**Status.** Used. The `neuron-family-triage` skill cites it for the dead, token and positional families. The `vocab-projection-lookahead` skill tells the reader to check a pole's suppressed tokens, because this paper found that token detectors suppress their own trigger.

**Read.** On 2026-12-03, from the v1 HTML at `https://arxiv.org/html/2309.04827` and the abstract page. We downloaded the HTML and changed it to plain text with a script, so no model summarised it. We read all of it in the source's own text: the abstract, Sections 1–7, the acknowledgements and Appendices A and B. The formulas came through as their LaTeX source. We did not see Figures 1–16, so the per-layer values in them are not here. We did not read the PDF.

## Summary

**Claim.** In the OPT models, the first half of the network is sparse. Many of its FFN neurons never fire, and many live ones detect single tokens or n-grams. A token detector's update promotes next-token candidates and also removes its own trigger from the residual stream. Some neurons encode position whatever the text is, which the key-value view of FFN layers does not explain.

**Method.**

- **Models.** OPT from 125M to 66B parameters, with ReLU, so a neuron is "activated" when it is non-zero. The paper loads one layer at a time onto one GPU.
- **Data.** Validation and test parts of the Pile (Wikipedia, DM Mathematics, HackerNews), Reddit and Codeparrot code. Section 3 adds more domains and uses "over 20M tokens". The rest of the paper uses "over 5M tokens".
- **Dead neurons.** A neuron is dead if it never fires on the data.
- **N-gram coverage.** For each neuron, the number of n-grams that cover at least 95% of its activations.
- **Token detectors.** A neuron that only 1–5 tokens can trigger. Each covered token must fire it at least 95% of the time, and together they give at least 95% of its activations. The count leaves out the begin-of-sentence token.
- **Suppression.** The neuron's row of the second FFN matrix, projected onto the vocabulary. The paper reads the bottom of the projection as well as the top.
- **Positional neurons.** The mutual information between "fires or not" and position, on full 2,048-token texts. The threshold is I(act, pos) > 0.05. The paper sorts the selected neurons by the shape of their activation-frequency curve.
- **No positional encoding.** Two 125M models trained on OpenWebText (3B tokens), one without positional encoding.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Dead neurons, 66B model | "above 70%" in some layers |
| Dead neurons, by depth | The first half holds "a solid proportion" of them. The second half is "fully alive" |
| Size and sparsity | Larger models have more dead neurons, and their live ones fire less often |
| Token detectors, 66B model | "overall 5351 token detectors" |
| Detected tokens, 66B model | "no more than 1.5k tokens in each layer but over 10k tokens overall" |
| Token detectors that suppress their trigger | "over 80%" |
| Strong oscillatory neurons, 125M layer 2 | 10, whose position ranges together cover every position with none redundant |
| Oscillatory neurons, by size | The most frequent positional type below 6.7B. Larger models have none |
| 125M model without positional encoding | Many strong positional patterns, but no oscillatory neurons |
| Oscillatory neurons, by training length | Only the run of 300k batches has them, not those of 50k and 150k |
| OPT-350M | No dead neurons and no n-gram sparsity. It applies LayerNorm after its blocks, unlike the others |

The paper calls trigger removal "the first example of mechanisms specialized at removing (rather than adding) information from the residual stream", to the authors' knowledge.

## Where the claims go beyond the evidence

**"Dead" means not seen, not proven.** Section 3 says so itself: a dead neuron may only answer patterns too rare for the data. The paper does not check the weights, so "dead" is a corpus statement.

**One family, one activation.** Every model is OPT with ReLU, where "activated" is exact. The title speaks of large language models in general. With GELU or SwiGLU, a neuron is almost never exactly zero, so the counts need a threshold that the paper does not give.

**Thresholds chosen by hand, no null.** The 95% coverage rules, the 1–5 token limit and the 0.05 mutual-information cut have no stated reason. No shuffled-position or random-neuron baseline shows how many neurons pass by chance.

**Suppression without a baseline or an intervention.** "Over 80%" is a share of detectors whose update points away from the trigger. The paper gives no rate for random neurons. The update could point away from many tokens. No experiment removes the update and measures what the model then knows about the trigger.

**Results mostly in figures, with no intervals.** Most per-layer results are in figures only. No number has a seed, an interval or a test. Each size is one trained model, apart from the 125M training runs.

**The key-value doubt rests on a reading.** Section 5.5 says that positional values "do not seem to encode meaningful distributions over vocabulary". The paper shows no projection of those values to support it.

**A small inconsistency.** The first line of the derivation in Appendix B.1 weights by 1/p(pos). The next line uses p(pos) = 1/T, as the final formula needs.

The authors credit the post-LN design of OPT-350M for its odd results, and they say so plainly. They also state the alternative reading of dead neurons themselves.

## Use in this repo

**The repo proves deadness from the weights.** The paper leaves open whether a dead neuron can ever fire. `openinterpretability/harness/readouts/dead.py` answers that for a pole. It bounds the pre-activation over the ball that the norm allows. When the bound stays on one side of zero, no input can fire the pole, and the draw is `proven_dead` (`openinterpretability/core/analysis/draws.py`).

**Dead native poles are rare here, as the activation predicts.** The registry's models use GELU or SwiGLU, not ReLU. Among the random draws that the scan stopped on (`wiki/draws/`), 3 MLP poles are dead: GPT-2 L0/N1527+, L0/N2042+ and L1/N2367+. None is proven dead. In contrast, 943 negative poles of GPT-2 and pythia-70m are default-on. All three dead poles are in the first two layers, which agrees with the paper's "first half is sparse". Three poles cannot test the claim.

**The negative pole is the GELU form of the paper's question.** Under ReLU, a neuron's off state carries no output. Under GELU, the dip gives a small negative output, so the negative pole is often on. `papers/why-neurons-rest/` and `papers/default-on-poles/` study that state. The paper's dead/alive split has no slot for it.

**The skill's suppression check rests on an OPT result.** `vocab-projection-lookahead` asks the reader to look for the trigger in the suppressed list of `vocabulary_lens`. That list comes from the Jacobian lens, not the paper's logit-lens projection. The 80% figure is from token detectors in OPT, with no null. No one knows yet how often a VERIFIED token pole in GPT-2, pythia-70m or Qwen2.5-0.5B suppresses its trigger. Follow-up #8877 measures it against a random-pole null.

**Positional teams bear on #8536.** The paper finds 10 oscillatory neurons in OPT-125M layer 2 whose ranges tile every position. `papers/count-tiles/` finds one GPT-2 pole, L1/N2971+, that is a tile at positions 113–160. #8536 asks whether other layer-1 poles tile the rest. The paper is evidence that such teams exist in a small model with learned absolute positions, like GPT-2. A comment on #8536 records this.

**Positional neurons fit the triage table.** `neuron-family-triage` already lists a positional row and a test with shuffled content at a fixed position. The paper's mutual-information score is a cheap way to rank a layer before that test. `open-interpretability activations` already gives each token's position, so the score needs no new scan.
