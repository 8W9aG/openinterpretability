# Delta Steering: Can RLVR Math Reasoning Transfer Across Models?

**Citation.** Subrahmanyam Arunachalam (Texas A&M University) and Karthik Ragunath Ananda Kumar (University of Texas at Dallas). "Delta Steering: Can RLVR Math Reasoning Transfer Across Models?". [arXiv:2612.29747](https://arxiv.org/abs/2612.29747), version 1 of 17 December 2026, the only version. Preprint, no venue given. The paper has 11 pages, and a CC BY 4.0 licence. It says item-level artifacts are "included in the repository", but the text has no repository link and the arXiv page lists no code. We found no funding, conflict or AI-tool disclosure. The only tools named are math-verify and LaTeXML.

**Status.** Not applicable. The result is mostly negative, it uses one pair of 1.5B models, and it audits no unit. The page records evidence on one question: is a fine-tune's change a single direction that moves to another model? That bears on the patch format (#4782) and on fixes as steering (#4784), both closed. It changes no code or protocol.

**Read.** On 2026-12-22, through WebFetch. A model read the abstract page and the full HTML for us, in two parts by offset. It returned Sections I to X, Tables I to IV, the references and Appendices A to D as the source's own text. We did not see the figures, the PDF, or the artifacts. Table III printed two lower interval bounds twice ("−1.50−1.50"). We read them as [−1.50, 6.00] and [−2.50, 5.50]. The subagent also said that one model-written summary in its first read was wrong about missing sections, and it did not use that summary.

## Summary

**Claim.** A rank-1 weight change can act as input-conditional activation steering. So the low-rank directions of an RLVR (reinforcement learning with verifiable rewards) update might carry math reasoning from one model to another. The authors report gains of 1.25 to 3.50 points on MATH500. None is statistically significant, and they call the result "directional, not confirmatory".

**Method.**

- **Models.** Source base: Qwen2.5-Math-1.5B. Source RLVR model: One-Shot-RLVR-Qwen2.5-Math-1.5B, trained on a single problem. Target: Qwen2.5-1.5B-Instruct. The paper uses only one RLVR checkpoint.
- **Units.** 198 weight-delta matrices for spectral analysis. 56 `o_proj` and `down_proj` matrices for gate analysis and steering.
- **Steering.** Take the left singular vectors of each delta, sign them with source-base calibration activations, and add weighted combinations to the target's residual stream. The authors call this "a heuristic motivated by" their Proposition 1, "not equivalent to it".
- **Data.** MATH500, split in three: test (problems 0 to 399, n=400), validation (400 to 449) and calibration (450 to 499). Validation picks the strength α and the count K of directions. The authors run the test set once per method.
- **Scoring.** Greedy decoding, 1024 new tokens, math-verify equivalence, exact two-sided McNemar tests and paired bootstrap intervals (10,000 resamples, seed 42).
- **Baselines.** The unchanged target, full weight transfer of the 56 matrices, and mean-difference steering from the residual-stream difference of the two source models.

**Findings, as the source reports them.** All accuracies are on the 400-item test set.

| Method | Accuracy | Change | Paired 95% interval | McNemar p |
| --- | --- | --- | --- | --- |
| Baseline | 46.25% | none | none | none |
| Weight transfer | 47.75% | +1.50 | [−2.50, 5.50] | 0.539 |
| SVD, all directions (α=1.5) | 47.50% | +1.25 | [−3.50, 5.75] | 0.672 |
| SVD, top 5 (α=1.5, K=5) | 48.50% | +2.25 | [−1.50, 6.00] | 0.298 |
| Mean difference (α=0.01) | 49.75% | +3.50 | [−0.75, 7.75] | 0.125 |

- **Spectrum.** The mean rank-1 fraction of the 198 deltas is 0.258. Shape-matched Gaussian matrices give 0.001 to 0.007. The largest value is 0.871, in `layers.27.self_attn.v_proj`.
- **Gates.** The target's gate magnitude is on average 0.456 of the source's, and mean sign agreement is 88.0%.
- **Gate test (n=400).** Natural gate 49.25%. A per-problem source oracle 47.00%. A shuffled source oracle 47.25%. The oracle against the shuffle gives McNemar p=1.0.
- **Earlier pilots.** On the same 50 items used for tuning and testing, the gains were +8 to +14 points. On disjoint splits they fell to +1.25 to +3.50.

## Where the claims go beyond the evidence

**The headline gain is not distinguishable from zero.** The 2.25 points are 9 of 400 items. The interval runs from −1.50 to 6.00, and p is 0.298. The authors say so: "the data are compatible with no effect".

**No random or shuffled-direction null in the tables.** Random-direction, random-sign and wrong-layer controls ran under an older 512-token protocol. The authors exclude them and say they "must be rerun". The only null that stays is a Gaussian reference for the spectrum. It shows concentration against isotropic noise, not that the top direction encodes reasoning. The authors say this too.

**K was chosen on a tie.** Top 5 and top 20 tied on the 50-item validation split. The first maximum won. So the SVD ranking is not shown to matter.

**The stronger baseline needs both source models.** Mean-difference steering beats every SVD variant, at +3.50 points. It is also not significant (p=0.125). The text names a possible reason, a residual direction that the leading singular vectors miss, and marks it as needing replication.

**One pair of models and one benchmark.** Both targets are 1.5B Qwen2.5 models, with one RLVR run and no training seeds. A gain might come from math formatting, not reasoning. The authors do not adjust for the eight or more comparisons.

**Credit.** The authors split the data before testing and report exact tests and intervals. They say the earlier +8 to +14 points came from reusing 50 items. They list the missing controls and the single source as limits.

## Use in this repo

**The repo already has the patch and `reproduce`.** A fix record stores a measured patch and `reproduce` measures it again. The paper runs the test that a patch moved to a new model needs, and the answer is "not shown". That matches the repo's rule: a transfer needs its own measured effect on the target.

**Its pilot warning applies to us.** Tuning and testing on the same 50 items gave +8 to +14 points, and disjoint splits gave +1 to +4. Our fix campaign keeps the shortlist prompts apart from the prompts that pick a patch, as [the steering-vector reliability page](steering-vector-reliability.md) advises. This paper is a small worked example of why.

**Null for the direction.** A steering fix built from a delta needs a random-direction control of the same norm, (see [Steering Language Models With Activation Engineering](activation-addition.md)). The paper lacks it. So it gives no evidence that the singular directions carry more than any push of that size.

**Not about units.** It tests no MLP neuron pole, and the registry cannot test its claim. No issue follows. Compare its rank-1 fraction (0.258 against 0.001 to 0.007 for Gaussians) with [Rank-1 LoRAs Encode Interpretable Reasoning Signals](rank-1-lora-reasoning-signals.md), which reads rank-1 adapters as units.
