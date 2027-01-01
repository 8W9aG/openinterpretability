# When models manipulate manifolds: the geometry of a counting task

**Citation.** Wes Gurnee, Emmanuel Ameisen, Isaac Kauvar, Julius Tarng, Adam Pearce, Chris Olah and Joshua Batson (Anthropic). "When Models Manipulate Manifolds: The Geometry of a Counting Task". Gurnee and Ameisen contributed equally, and Batson is the corresponding author. First published on the [Transformer Circuits Thread](https://transformer-circuits.pub/2025/linebreaks/index.html) on 21 October 2025. Also [arXiv:2601.04480](https://arxiv.org/abs/2601.04480), version 1 of 8 January 2026, under CC BY 4.0. The venue is the Transformer Circuits Thread, which is not peer reviewed. The issue's "2025" is the date of the thread, and the arXiv copy is from 2026. The paper releases no code or data. It links to attribution graphs for Gemma 2 2B and Qwen 3 4B on Neuronpedia. It gives no funding statement. The authors work at Anthropic and study Anthropic's own model.

**Status.** Planned. #8516 would apply the paper's recipe to VERIFIED poles that track a count or a position. The repo's manifold check (`openinterpretability/harness/scoring/manifold.py`, #3819) tests a related question on weekdays, months and number words, but it doesn't use this paper.

**Read.** On 2026-12-03, a model (Claude) read the source for this page through a web-fetch subagent. The Transformer Circuits page was larger than the fetch limit, so the subagent read the arXiv HTML. It read the abstract, Sections 1 to 8 and Appendices A to E in the source's own text. It read Appendix F only up to a cut. Appendices G to O came back only as titles, and the last part of the HTML was not read. It saw no figures, only their captions. It didn't open the Neuronpedia graphs or the interactive simulation.

## Summary

**Claim.** Claude 3.5 Haiku breaks lines in fixed-width text with a counting mechanism. It adds token lengths into a curved, low-dimensional manifold of character counts. Attention heads then twist this manifold against the line width, to estimate the characters left. The model places these estimates so that a linear boundary decides the break. Discrete features and the manifold are two views of one object.

**Method.**

- **Model and task.** Claude 3.5 Haiku predicts a newline before the next word would pass the line width. The width is implicit: the model must infer it from earlier lines.
- **Data.** The authors took prose, removed its newlines, and wrapped it again at word boundaries every k characters, for k = 15, 20, …, 150. Appendix C tests 200 prose sequences at widths 20 to 140.
- **Units.** Features of a crosscoder with 10 million features, attribution graphs with QK attributions, attention heads, linear probes and PCA of residual-stream subspaces. The paper studies no single MLP neuron.
- **Measures.** Probe R², the variance in principal components, the newline probability and top-1 accuracy, and the AUC of the break decision.
- **Controls.** The authors ablate a random subspace of the same rank beside the character-count subspace. A random head's QK circuit is the null for the boundary heads' twist.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Linear probe for character count, residual after layer 1 (§2) | R² = 0.985 |
| Mean residual vector for each of 150 counts, layer 2, PCA (§2.2) | The top 6 components hold 95% of the variance |
| PCA of the probe weights (§2.4) | 6 components hold 82% of the variance |
| Crosscoder features for the line's character count (§2.1) | 10 features, with overlapping response curves |
| Rank-6 character-count subspace, intervention on one prompt (§2.3) | Enough to change the model's line breaks |
| Boundary head, counts against widths (Fig. 15) | Maximum cosine similarity about 0.25 in the residual stream, and about 1 in the head's QK space |
| Sum of several boundary heads (§3.2) | 92% of the variance in the first two components |
| Character count from Layer 0 heads (§5) | R² = 0.93 from 5 heads, 0.97 from 11 heads in two layers |
| Attention heads against MLPs, writes to the count (§5.2) | The heads change the count 4× more than the MLPs |
| Hyperplane for the break decision, real data (§4.1) | AUC = 0.91 |
| 180 inserted pairs of characters, one prompt (§6) | Most moved the newline a little. Code delimiters such as `}}` and `@@` moved it most. The baseline newline probability is 0.79. |

## Where the claims go beyond the evidence

**One model and one task.** Every causal result is from Claude 3.5 Haiku on line breaks. The Gemma and Qwen graphs are links, not a test of the same mechanism.

**Single prompts carry the causal claims.** The rank-6 intervention and the illusion test each use one prompt. The paper reports no seeds, intervals or corrections. Only Appendix C and the illusion set give a sample size.

**Weak nulls for some claims.** The ablation compares with a random subspace, and the twist compares with a random head. The text describes no such baseline for the rank-6 intervention or for the probe's R².

**The model and the dictionary are not public.** No one outside Anthropic can rerun the main results on Haiku or its crosscoder.

**The authors state many limits themselves.** The Discussion lists open questions: uncertainty in the count, how the model infers the width, variable widths and multi-token words. Section 5.3 says that the width's aggregation is not explained. Footnote 5 says that early probing and patching "did not make much progress".

## Use in this repo

**The repo already checks for manifolds, but on other families.** `openinterpretability/harness/scoring/manifold.py` takes the audited pole and its 5 top partner poles. It runs PCA on them over weekdays, months and number words, and scores a circle or a line against 999 shuffled orders. It is reported, not gated (`docs/PROTOCOL.md` §4). No family counts characters or positions, which is this paper's case.

**A neuron pole is at most one tile.** The paper's 10 count features have overlapping response curves that tile the manifold. A native neuron pole that tracks a count would be one such tile, or a mix of tiles. Its explanation can be right for its range and still miss the variable. #8516 tests this: centroids for each value, PCA, and an ablation of the plane. That recipe comes from [the review of Michaud et al.](character-counts-feature-manifold.md), who find the same curve in Gemma-2-9B, an open model.

**MLPs may only read the count.** In Haiku, attention heads write to the count 4× more than MLPs do. If small models share this, an MLP pole that tracks position reads the count rather than builds it. Then ablating the pole tests what the pole uses, not where the count lives. #8516 should compare each pole's plane with a random plane of the same rank, as the paper does.

**Ringing is a warning for the reviewer.** The paper's probes ring: away from its peak, a probe's response oscillates. The paper traces this to a curved manifold seen in few dimensions. A neuron that tracks a count can do the same. Hard negatives at distant counts may then look like false positives of a wrong claim, when they are part of the curve.

**Nothing changes in the decision rule.** The paper studies features, not neurons, and it has no verdict to compare with. No `PROTOCOL_VERSION` change follows from it.
