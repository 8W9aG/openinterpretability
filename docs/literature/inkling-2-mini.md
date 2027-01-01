# Interpreting Inkling 2 Mini

**Citation.** Andrew Lee, Kamesh Krishnamurthy, Jack Merullo, Dan Balsam and Ekdeep Singh Lubana. "Interpreting Inkling 2 Mini". Goodfire research post, 20 November 2026. [Post](https://www.goodfire.com/research/interpreting-inkling-2-mini/). The post names no affiliation except its publisher, Goodfire, and gives no version. It links no code or data of its own. The model is from Thinking Machines ([announcement](https://thinkingmachines.ai/news/inkling-2-mini), weights `thinkingmachines/Inkling-2-Mini` on Hugging Face). Preprint, no venue given. The post says that Thinking Machines gave Goodfire early access to the weights. It has no other funding or conflict statement.

**Status.** Planned. No model is added now, because every configured model must first reach its coverage target. The post bears on the lens choice (#15577) and on what a looped model would need from the harness (see *Use in this repo*).

**Read.** On 2026-12-24, a model (Claude) read the post and the Thinking Machines announcement through a fetch tool. Both pages came back whole, as text, with no cut or summary. The tool's rendering of the maths was garbled, and chart labels ran together. So the post's equations and every number that only a figure holds, such as the lens curves (its Figure 9), are not here. The reader did not see the figures, the appendix tables beyond the text, or the weights. No paper or code exists to read.

## Summary

**Claim.** Inkling 2 Mini has no single residual stream, and its middle blocks run in a loop. Its structure can be read from the weights and a small activation sample, with no SAEs, transcoders or steering. The authors call the results early.

**Method.**

- **Model.** 24 layers, each with an attention sublayer and a mixture-of-experts (MoE) sublayer. Width is 2304. The layers form 4 blocks of 6. Blocks 2 and 3 (layers 7–18) run three times, so a token passes through 48 layer applications. Each block keeps its own running sum of layer outputs. Each sublayer reads a softmax mix of the earlier block sums, which the authors call depth-wise attention. In loops 2 and 3, a looped layer also reads a message from the previous loop. Thinking Machines gives 26.4B total and 3.4B active parameters. It also says experts were pruned from 384 to 128 per layer during training.
- **Information flow.** Each layer's input is split into shares from earlier layer outputs, over 13,233 tokens from 400 FineWeb documents.
- **Writers and readers.** Each MoE down-projection column (a writer) is compared with each reader vector by absolute cosine. The authors keep the top 0.001% of pairs, a threshold of 0.30.
- **Outlier coordinate.** Activations are RMS-normalised in every layer. The authors then trace which layer writes to coordinate 2027 and which readers it feeds.
- **Lenses.** The logit lens, a tuned lens (an affine map trained on 23,750 FineWeb documents), the Jacobian lens and a coda lens (apply block 4). They are scored on 1,250 documents by top-50 inclusion of the final token.

**Findings, as the post reports them.**

| Finding | Setting |
| --- | --- |
| The model has 56 depth-wise readers (31 attention, 24 MoE, 1 final) and 48 cross-loop readers (12 layers × 4) | The architecture |
| "Each MoE has 147,456 neurons", so 24 × 147,456 = 3,538,944 writers and about 368 million writer–reader pairs | Weight space |
| 3,490 pairs have absolute cosine of at least 0.30 | The top 0.001% of pairs |
| The last layer of each block seems to write tags that later readers read | The pairs above |
| Coordinate 2027 averages +32.4 after normalisation and holds about 46% of the squared norm. A typical coordinate holds about 0.043% | 13,233 tokens, 400 documents |
| At layer 13 in loop 2, coordinate 2027 supplies 17%, 19%, 11% and 6% of the gap for the uQ, uV, uK and uMoE readers | Same sample |
| The logit lens works only in the last layers of each pass. The tuned lens and the coda lens work "very well" | 1,250 documents. The text gives no numbers, only Figure 9 |

The authors state three limits. The results are early. The lens metrics are "likely not suitable" for the Jacobian lens, so it is not scored on the looped model. The removal of the outlier coordinate in loop 3 is speculation.

## Where the claims go beyond the evidence

- **No null for the weight-space match.** The cosine threshold is a percentile of the pairs, so some pairs always pass it. The post reports no random-pair or shuffled-weight baseline. In a width of 2304, a cosine of 0.30 is far above chance for random unit vectors, but the post does not show this. A weight-space match also says nothing about whether the reader uses the tag on real tokens.
- **One sample, no intervals.** All numbers come from 400 documents of one corpus. The post reports no seeds or intervals. The outlier coordinate's share (46%) is an average. Its spread over tokens is not given.
- **The tag reading is a reading of weights.** "Tags for later readers" follows from large cosines and has no ablation test. The post does not remove a tag and measure the effect.
- **An unexplained neuron count.** 147,456 equals 384 × 384, which matches the 384 experts before pruning. After pruning, the announcement gives 128 experts, or 49,152 neurons per layer. The post does not say which one it counts.
- **Lens claims have no numbers in the text.** The claim that the tuned lens "works very well" rests on a figure that was not read. The Jacobian lens is left out of the comparison.
- **Credit.** The authors say that the results are early, hedge their speculation and give the exact sample size.

## Use in this repo

- **The lenses assume one residual stream. The unit hooks do not.** The harness reads and edits a neuron at the input of its layer's `down_proj` (`openinterpretability/harness/hooks.py`). That hook needs no residual stream. The logit lens in `answer_lens.py` and the vocabulary lens in `core/analysis/vocabulary_lens.py` do need one. They read a direction through the final norm and the unembedding. On Inkling, later layers read a direction from one block through depth-wise attention and through loops. So a neuron's write has no single "later layers" path. The Jacobian lens of `harness/jlens.py` averages the Jacobian from a layer to the output. It would need a definition for the looped layers (loop 1, 2 or 3). The post leaves it unscored for the same reason.
- **MoE neurons.** `docs/moe.md` makes a routed expert neuron the unit. Its strength is the routing weight times the hidden activation, and 0 when the token is not routed. The post counts the neurons of all experts as one flat list (147,456 per layer) and does not use routing. Its count also shows the share of tokens a scan sees: 8 of 384 experts at training, or 8 of 128 after pruning. That is 2% or 6% of tokens per expert. Its 384 neurons per expert are fewer than in every row of the table in `docs/moe.md`.
- **Outlier coordinates and default-on poles.** The paper on default-on poles (`papers/default-on-poles/`) finds GPT-2 neurons that rest below GELU's dip, and cites Sun et al. (2024) for massive activations at the first token. The post's coordinate 2027 is a residual coordinate, not a neuron, and holds 46% of the squared norm. The two are different objects, so the post does not test the paper's claim. The link that could be tested is whether the neurons that write to coordinate 2027 are default-on. `papers/why-neurons-rest/` gives a training cause for the rest that is specific to GPT-2 with Adam, so it does not carry over without a test.
- **Lens choice.** `tuned-lens.md` rates the tuned lens "not applicable" because the repo reads a pole's output with the Jacobian lens, which needs no training. The post adds a case for the tuned lens: where the logit lens fails, as in a looped model. The repo's models are not looped, and `proposer_method.py` already prefers the Jacobian lens over the logit lens except in the last few layers. The post gives no number for either lens, so it does not change that rule. I opened #15577 to check the tuned lens against the logit lens on a model where both are cheap.
- **A possible future model.** Before a model like this, the harness would need five things. (1) A hook for each layer application, not each layer. A loop's three passes then give three scans of one neuron. (2) A definition of a unit's strength across passes. (3) A reading of the output direction that follows the depth-wise attention. (4) The pruned expert count, and the NVFP4 and MXFP8 weights, through the loader. `docs/moe.md` §8 handles FP8 only. (5) A new transformers model type, if there is none. No issue is open for these, because the coverage target blocks the model.
- **Related posts.** *Neurons as an Interpretable Basis* has the page [neurons-as-an-interpretable-basis.md](neurons-as-an-interpretable-basis.md). *Discovering Neuron Communities* has [neuron-communities.md](neuron-communities.md). A third Goodfire post, *Neuron-Based Attention Might Just Work* (23 December 2026), has [neuron-based-attention.md](neuron-based-attention.md).
