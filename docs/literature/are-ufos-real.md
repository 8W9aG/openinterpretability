# Are UFOs Real? Introducing Unified Factored Organizers

**Citation.** Thomas X. Sheppard, Alon Albalak, Joel Lehman and Kenneth O. Stanley (Lila Sciences). "Are UFOs Real? Introducing Unified Factored Organizers". [arXiv:2611.11862](https://arxiv.org/abs/2611.11862) [cs.LG], version 1 of 9 November 2026. Preprint, no venue given. The code is [fl97inc/are-ufos-real](https://github.com/fl97inc/are-ufos-real), under Apache-2.0, with parts adapted from `openai/grok` under MIT. The repository's `reference_results.csv` holds the 144 grokking runs behind the paper's tables. The repository's README gives the abstract but no link to the paper. We found no funding or tool disclosure in the text that we read. The paper builds on Kumar et al. (2025), reviewed in `fractured-entangled-representation.md`.

**Status.** Planned. #7340 found that layers with a higher pass rate do not keep more explanations under fine-tuning ([analysis](../analyses/layer-pass-keep.md)). #8985 asks whether a UFO loss gives more units that pass the audit. No code, skill or protocol here depends on the paper.

**Read.** On 2026-12-04 a `web-fetch` subagent read the paper for this page's author, a model (Claude Opus 5.5). It read the arXiv HTML of version 1 in four ranges, which covered all of the text except most of the reference list. It also read the repository's README and all 144 rows of `reference_results.csv`. The subagent reported the text mostly as paraphrase, with short quotes. So this page's numbers come from its reading of the tables and from the CSV. We checked each median in Tables 1 and 2 against the CSV, and they agree. We saw no figure images, so the activation maps of the image experiment are unknown to us. The HTML doubled some characters in its mathematics, so the evaluation interval of 1,000 steps is an inference.

## Summary

**Claim.** A *unified factored organizer* (UFO) is a small network that learns the regularities in another network's representations. A loss that rewards the main network for representations that the UFO can model pushes it toward unified factored representation (UFR). On one grokking task, this cuts the steps to grok by an order of magnitude or more.

**Method.**

- **The UFO.** A non-linear autoencoder with one hidden layer and a 2-dimensional bottleneck, trained with Adam at a learning rate of $10^{-3}$. Its input also has a one-hot layer index. The main loss is $L_\text{task} + \lambda(t) L_\text{aux}$, where $L_\text{aux}$ is the UFO's reconstruction error of the normalised activations or attention weights. $\lambda$ is 0 for 250 steps, then rises linearly to its set value by step 500.
- **Two kinds.** An *intracomponent* UFO models one hidden unit or one attention edge across a batch. An *intercomponent* UFO models a whole layer across its units, for one example.
- **Selectivity.** Only the examples with the lowest task error update the UFO, and the representations get a stop-gradient on that update. The selected share falls to 10% over training.
- **Controls.** A *fixed* UFO stays at its random start. A *non-selective* UFO learns from every example. The baselines are weight decay alone and no regularisation.
- **The grokking task.** Division modulo 97, 9,312 problems, half for training. The model is a 2-layer transformer: width 128, 4 heads and a ReLU MLP of 512 units. AdamW at $10^{-3}$, with weight decay 0.03 or 0. A run groks at the first step with at least 99% validation accuracy. The budget is 150,000 steps with weight decay, and 4,000,000 without.
- **Statistics.** 8 seeds for each of 18 treatments. The paper reports the median steps to grok, the share of seeds that grok and the speed-up of the median. It gives no intervals or tests.
- **The image task.** One Picbreeder butterfly, refit by a network with and without a UFO for 50,000 Adam steps. The evidence is the look of the hidden units' activation maps.

**Findings, as the source reports them.**

| Treatment | Setting | Median steps to grok | Seeds that grok | Speed-up of the median |
| --- | --- | --- | --- | --- |
| Weight decay alone | Weight decay 0.03 (Table 1) | 98,000 | 8 of 8 | 1× |
| Intracomponent, selective, attention | Same | 8,000 | 8 of 8 | 12.25× |
| Intercomponent, selective, attention | Same | 13,000 | 8 of 8 | 7.54× |
| Intercomponent, selective, MLP | Same | 31,000 | 8 of 8 | 3.16× |
| Intracomponent, selective, MLP | Same | 48,000 | 7 of 8 | 2.04× |
| No regularisation | No weight decay (Table 2) | 1,255,000 | 8 of 8 | 1× |
| Intracomponent, selective, attention | Same | 11,000 | 6 of 8 | 114.09× |
| Intercomponent, selective, attention | Same | 16,000 | 8 of 8 | 78.44× |
| Intercomponent, selective, MLP | Same | 66,000 | 8 of 8 | 19.02× |
| Intracomponent, selective, MLP | Same | none | 1 of 8 | none |

The text adds that weight decay with an intracomponent attention UFO is about 157× faster than no regularisation. On the butterfly, networks with a UFO draw a near-identical image with more regular hidden-unit maps. The authors say that the image results "are not always consistent" across seeds and hyperparameters.

## Where the claims go beyond the evidence

- **A random UFO already does much of the work.** We computed the controls from `reference_results.csv`. With weight decay, a fixed random intercomponent UFO groks at a median of 33,000 steps on attention and 41,000 on MLP. That is 3.0× and 2.4× faster than weight decay alone. So a learned organizer adds about 2.5× on attention and 1.3× on MLP over an auxiliary loss with no learning.
- **The largest speed-ups have no controls.** The runs without weight decay test only selective UFOs. No fixed or non-selective UFO runs there, so the 114× and 78× have no matched control.
- **The medians hide a wide spread.** The 12.25× arm groks between 3,000 and 81,000 steps across its 8 seeds, by our count from the CSV. One intracomponent arm with a fixed UFO grokked in only 1 of 8 seeds. With 8 seeds and no intervals, the order of the middle arms is not settled.
- **One task, one small model.** Every number is from modular division in a 2-layer transformer. The image result is one picture, judged by eye. The title's question is wider than this.
- **UFR is not measured.** The grokking experiment measures speed, not representation. That faster grokking comes from more unified, factored units is the paper's reading, not a measured result.
- **Forgetting is not tested.** The paper names catastrophic forgetting as a reason for UFR but runs no forgetting experiment.

The authors state some limits themselves. They name the compute cost of intracomponent UFOs and their need for fixed-length inputs. They say that intercomponent UFOs "are more reliable and scalable". They say that UFOs "may need to be adapted" for larger networks and more diverse data.

## Use in this repo

- **A training route to units that pass the audit.** `edit-ready-training.md` trains a model to accept edits. A UFO trains it toward regular units. If regular units are easier to explain, a UFO loss should raise the share of units that the review VERIFIES. That step is ours, not the paper's. #8985 tests it on a small model trained with and without an intercomponent MLP UFO. The paper finds intercomponent UFOs more reliable, and the repo's units are MLP neurons.
- **The paper's controls set the follow-up's design.** A fixed random UFO already speeds grokking 2–3×. So #8985 needs a fixed-UFO arm, or a gain in pass rate can't be credited to the organizer.
- **Link to the forgetting work.** `unified-factored-representations.md` says that UFR networks forget less, but it uses networks built by hand or evolved. A UFO is the first proposal in this line for a way to get UFR from gradient descent. #7340 found that layers with more passing units do not keep more explanations on Qwen2.5-0.5B ([`layer-pass-keep.md`](../analyses/layer-pass-keep.md)). So the registry gives no evidence yet that a UFO model would forget less. This bears on the #5220 fix campaign, which wants fixes with less interference.
- **Grokking.** `grokking-progress-measures.md` reverse-engineers a grokked modular-addition model, and `anti-grokking-weightwatcher.md` follows grokking far past its peak. Neither measures whether a regulariser changes which algorithm the model finds. A UFO model's Fourier structure could be compared with Nanda et al.'s. We don't open an issue for it, because the repo's audit targets language models.
- **No change to the decision rule.** Nothing here bears on the protocol.
