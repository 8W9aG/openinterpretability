# Do Probing and Steering Favor the Same Directions Within and Across Language Models?

**Citation.** Afshin Sadeghi and Daniel Becker (AI Assurance and Assessments, Fraunhofer IAIS, Sankt Augustin, Germany). "Do Probing and Steering Favor the Same Directions Within and Across Language Models?". [arXiv:2611.19499](https://arxiv.org/abs/2611.19499), version 1 of 14 November 2026, the only version. The arXiv comment says that the UniReps workshop at NeurIPS 2026 accepted the paper. We did not check this elsewhere. A footnote links code and an interactive page at `afshn.com/research/probing-vs-steering`, which we did not open. The datasets are public: TruthfulQA, Yelp polarity, PopQA and WikiText-2. We found no funding statement and no disclosure of tool use.

**Status.** Planned. #15595 would steer the paper's family of directions in `probe-compare --intervene`, and place the pole's write on it. No verdict rests on a linear probe, so the decision rule does not change.

**Read.** On 2026-12-25 a `web-fetch` subagent read the abstract page and the HTML of version 1 for this page's author, a model (Claude Opus 5.5). It read Sections 1 to 6 and Appendices A to L in the source's own text, with most of Appendix M. The end of Appendix M, Table 16 and the tables of Appendix N came only as a summary. Nobody saw the figures, which are images. The subagent could quote only short passages, so the numbers below come from its report of the verbatim text, not from quotations.

## Summary

**Claim.** The direction that best detects a concept is not the one that best steers it. A probe filters out the variance within each class, and steering needs the direction in which the classes differ. Across models, a probe carries over better than a steering direction does.

**Method.**

- **Models.** LLaMA-3.1-8B-Instruct, Qwen3.5-9B and Gemma-3-12B-it, with raw prompts and no chat template.
- **Layer.** One layer per model at about 0.44 of the depth, chosen in advance: 14 of 32, 14 of 32 and 21 of 48. A sweep over layers is in an appendix.
- **Directions.** One closed-form family, w_λ ∝ (Σ_W + λI)⁻¹Δμ. Σ_W is the covariance within classes and Δμ is the difference of the class means. λ is in units of τ = tr(Σ_W)/d. A small λ gives a discriminant probe, and a large λ gives Δμ. The main runs use 13 values. The authors say that the results are about this family, not about trained logistic probes.
- **Concepts.** Truthfulness (TruthfulQA, 817 questions), sentiment (2,000 Yelp reviews) and "unknown" (4,000 PopQA questions, labelled by each model's own answers).
- **Probing.** Held-out AUROC of w·h at the last token.
- **Steering.** Add a‖h‖w at six strengths. The comparison of directions keeps one side effect the same: the KL on 200 neutral WikiText-2 sentences. The effect is a change in the answer margin or in a word's log-odds, not task accuracy.
- **Across models.** Affine ridge maps fitted on neutral text carry each direction to another model. Steering directions go by the forward map, and probes by the transpose of the reverse map. An orthogonal Procrustes map and a wrong law are the controls.
- **Controls.** Δμ is the main comparator. A random unit direction at the same KL is the null for the "unknown" steering. A label-permutation null is in an appendix. We saw no untrained-model baseline.
- **Statistics.** 95% paired bootstrap intervals, one seed (seed 0), and Holm's correction only in the pooling ablation.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Held-out probe AUROC, truthfulness and sentiment, at λ = τ / at Δμ | 0.96–0.98 / 0.60–0.89 |
| Where steering is best, all six model–concept cases | 10τ to 316τ, to the right of where probing is best |
| The same order over the layer sweep | 59 of 60 layer–model–concept cases (the exception is LLaMA layer 4, truthfulness) |
| Truthfulness, the best probe's steering effect as a share of Δμ's, same KL | 21–64% |
| Truthfulness, best intermediate λ over Δμ (picked on one split, tested on the other) | below the 10% bar in all three models, largest 9.6% (Qwen) |
| Sentiment, the same | 27–56% gain in all three models |
| Sentiment with identical probe and steering texts (Appendix F) | ratio 1.03 (LLaMA), 0.99 (Gemma), 1.31 (Qwen) |
| Cosine of the probe end to Δμ (Appendix E) | 0.25–0.46 |
| Probe carried to another model, share of the target's above-chance AUROC, 12 pairs | 81–91% |
| Δμ carried to another model, share of the target's steering effect | 44–93%, below the probe's share in 11 of 12 pairs |
| Fit of the maps, R² on concept text / on neutral text | 0.13–0.47 / 0.48–0.70 |
| "Unknown", Δμ steering, abstention gain on uncertain errors (LLaMA, Qwen, Gemma) | +44, +30, +18 points |
| The same, random direction at the same KL | +7, +9, +1 points |
| The same, Δμ on confident errors | +5, +4, +2 points |
| The same, Δμ cost on correct answers | +7, +3, +1 points |

**On single neurons.** The paper studies directions only. It says that it does not study subspaces, nonlinear probes, sparse-autoencoder features or learned steering operators. It tests no neuron.

## Where the claims go beyond the evidence

- **The intermediate gain mostly goes away on matched texts.** With different texts for probing and steering, an intermediate λ beat Δμ on sentiment in all three models. With the same texts, the ratios fall to 1.03, 0.99 and 1.31. So two of the three gains came from the change of text. The order of the two plateaus survives in 6 of 6 cases.
- **One dataset gives both the fit and the test for truthfulness.** The authors say that a gain from an intermediate direction can't be told apart from a fit to the test distribution.
- **One seed, and few multiple-comparison adjustments.** Every split uses seed 0. The authors say that they adjust for multiple comparisons only in the pooling ablation.
- **The 12 model pairs share models.** The authors say that the pairs are not twelve separate confirmations. Nine of the twelve are inconclusive by their own categories.
- **The maps fit concept text badly.** R² on concept text is 0.13–0.47. A carried steering direction can lose its effect because the map is poor, not because steering directions differ between models.
- **The random null is only in one part.** The paper reports the random direction at the same KL for "unknown" only. The plateau results for truthfulness and sentiment compare family members with each other, and not with a random direction.
- **The effect is a margin, not a behaviour.** The authors say that they measure a change in a margin or a log-odds, not accuracy.

## Use in this repo

- **Our probe comparison already shows the main result.** `docs/analyses/probe-comparison.md` steers two directions near the two ends of the family. The logistic probe, with a weak L2 penalty on standardised features, is near the discriminant end. The mass-mean probe is Δμ. On the Qwen rows both decode almost perfectly. Projecting the logistic direction out leaves 0.88–0.98 of the readout's gap. Projecting the mass-mean direction out leaves 0.08–0.72. The cosine of the logistic probe to the mass-mean direction there is 0.26–0.45, close to the paper's 0.25–0.46.
- **What is new for us is the family between the ends.** We steer two points, and the paper steers thirteen at a matched KL. #15595 adds the family and the matched KL to `probe-compare --intervene`. *Pretty Linear Liars* asks the same question about the probe penalty (`pretty-linear-liars.md`).
- **The argument applies to a neuron, in its own form.** The paper's point is that a read-side filter and a write-side direction are different objects. A neuron has both: it reads by `w_in` and writes by `w_out`. The protocol already keeps them apart. An explanation describes when the pole fires. The causal measures, such as sufficiency and necessity, test what it does. The paper has no data on neurons, so it gives no number for this gap.
- **Where the pole's write sits.** On Qwen the pole's write has a cosine of −0.00 to 0.36 to the mass-mean direction. It moves the readout no more than a random direction does. #15595 places it on the family, between the discriminant end and Δμ.
- **A probe that carries over is not a steering direction that carries over.** The paper's cross-model result bears on sister units (`circuit-sisters` in `docs/PROTOCOL.md`), which match units across models. Their match is by role on a task, not by a fitted linear map. So the paper does not test them.
- **The two skills need no change.** `sparse-probing-search` calls a probe's concept a prior and sends each neuron to a full audit. `neuron-steering-tests` says that a missing steering effect refutes only an "it causes X" claim, not a detection claim. The paper supports both rules.
- **No question for the maintainer.** The decision rule does not change.
- **Related pages.** [`predictiveness-steerability-gap.md`](predictiveness-steerability-gap.md) finds a larger gap with a gradient direction at attention heads. [`representation-engineering.md`](representation-engineering.md) has an earlier case where the best-correlating direction steered least. [`lrh-seven-claims.md`](lrh-seven-claims.md) separates decodability from causal sufficiency.
