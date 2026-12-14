# HeadVis: An Interactive Tool for Investigating Attention Heads

**Citation.** R. Luger, Harish Kamath, Doug Finkbeiner, Purvi Goel, Adam Jermyn, Sam Zimmerman, Joshua Batson and Tom Conerly (Anthropic). "HeadVis: An Interactive Tool For Investigating Attention Heads". Transformer Circuits Thread, 4 May 2026. [Post](https://transformer-circuits.pub/2026/headvis/index.html). Luger, Kamath and Conerly are core research contributors, and Conerly is the contact. The frontend code is at [github.com/anthropics/headvis](https://github.com/anthropics/headvis), with a specification of its two backends. The post links a hosted demo on a subset of Claude Haiku 3.5 heads and a demo on all heads of Gemma 3 1B. It is a research post with no peer review and no version number. It states no funding.

**Status.** Planned. #8936 would add the post's PCA check to the head scan evidence. #3558 would measure induction on natural text, as the post's induction score does.

**Read.** We read the post on 2026-12-04. A web-fetch tool saw only the title, because a script draws the page. So we downloaded the HTML and took the text out of it. We have the full text in the source's own words: the introduction, the four case studies, *Open Source HeadVis*, *Related Work* and *Discussion*. We did not see the 20 figures, which are interactive. The citation keys came through, but not the reference list.

## Summary

**Claim.** HeadVis shows how one attention head behaves across a whole data distribution. A head's behaviour there "rarely matches what a narrow task suggests". Some heads are polysemantic, and a head can be polysemantic without superposition.

**Method.**

- **Model and units.** Attention heads of Claude Haiku 3.5. The demo also covers Gemma 3 1B.
- **Views.** A scatter plot of heads by per-head metrics, such as an induction score on a standard dataset. Top dataset examples, with tokens coloured by their maximum attention. Top query and key tokens by mean attention.
- **PCA.** The tool takes the (query, key) pairs with the highest attention output norm. It runs PCA on the head's Q, K and O activations at those pairs. The authors use it "as a hypothesis-generation tool rather than a test".
- **Attributions.** QK attribution splits the attention score into (query feature, key feature) terms. OV attribution splits the output into (value feature, output feature) terms. The features come from a 10M-feature weakly causal crosscoder.
- **Controlled inputs.** Typed sequences, sweeps of one token, and swaps of one entity, on a server that the open-source release leaves out.
- **Baselines.** None. The case studies are qualitative, except for the counts in the table below.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Fuzzy induction head, poetry example | QK matches an "ee" sound, not a token. OV copies as literal induction does. "The fuzziness lives entirely in QK" |
| Line width head, early layer | Three behaviours: years split into 1 + 3 digits, multi-token words, newline to newline. All three PCAs separate them |
| Line width head, year sweep in one prompt | Strong attention only for 1000–1986, which neither the patterns nor the attributions showed |
| Answer selection head, mid layer | One PCA cloud with no clusters. Its features project close together through W_K. "Our best guess is that this head is monosemantic, but we aren't fully convinced" |
| Same-set suppression head, 185 sentences "{five cities} are all cities in {country}" | The country attends most to the one foreign city 98% of the time |
| Same head, mean-subtracted country queries against city keys | Cosine −0.47 with its own cities, +0.01 with other cities. In the residual stream, a country and its cities have +0.17 |
| Same head, one dataset example | Attention from "Ivory" to "a" falls from 0.87 to 0.08 when Zambia replaces Ivory Coast, and to 0.10 with Lusaka. The other 51 African countries give a median of 0.27 |

The *Discussion* names four obstacles: attention biology, head polysemanticity, attention superposition, and high-rank attentional features.

## Where the claims go beyond the evidence

**One proprietary model, and a few heads.** The four case studies are in Claude Haiku 3.5, which no one outside can run. The demo on Gemma 3 1B makes the tool open, but not the case studies.

**Picked heads.** The authors say that the line width head was "picked because its behaviors separated cleanly". So the post shows that clean polysemantic heads exist, not how common they are.

**PCA clusters have no null.** The polysemantic claim rests on clusters in Q, K and O and on token rules. The post gives no cluster score and no comparison with a monosemantic head's PCA. The authors call PCA a hint, and they name a "more direct test": split the head into heads that reproduce it.

**No intervals.** The 98% and the cosines come from one head and one prompt template, with no intervals or seeds.

**The features are a model.** Attributions read a crosscoder, not the head. Where the crosscoder misses something, the attribution misses it too. The authors say that the faithfulness of such features is an assumption, and "sometimes not true".

The authors state most of these limits themselves. They say that the answer selection result covers "only a handful of examples".

## Use in this repo

**The registry already audits heads as native units.** The head scan (`openinterpretability/harness/heads.py`) records previous-token, duplicate-token and induction scores, the attended tokens and an OV vocabulary lens. The post's workflow also starts from a metric, reads top examples, and then tests a guess. Our review adds what the post has not got: adversarial probes and a decision rule.

**Its induction score is on natural text, and ours is not.** `HeadProfile` measures induction on repeated random tokens, as Olsson et al. did. The post measures it on a standard dataset, and finds fuzzier induction in later layers. #3558 P2 asks whether the two rank heads alike. This post is a reason to run it.

**A broad head may be several heads in one.** The `attention-head-audit` skill lists broad early heads in Pythia-70m (L1/H2, L1/H6, L2/H3). Each needed two or three rounds. The post's line width head is also an early head, with three unrelated behaviours. #8936 would add the post's PCA check to the head evidence, with a null that the post lacks.

**Sweeps find what top examples miss.** The year sweep showed a limit at 1986 that no top example showed. Our reviewers write controlled probes and counterfactual pairs for the same reason (`interpretability-illusions-review`). The post supports that rule. It does not change it.

**Head polysemanticity without superposition bears on question 0.** The post argues that a head writes a high-rank output, so it can keep unrelated behaviours apart by itself. An MLP neuron writes one direction, so it cannot. A head explanation that names several behaviours is therefore not, by itself, evidence of superposition.

**What the repo can't use.** The attributions need a crosscoder, and the registry explains native units without one. The open-source frontend needs two backends that someone must write. The hook-point registry (#8492) would give the Q, K and O hooks that such a backend needs.
