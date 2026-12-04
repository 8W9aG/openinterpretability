# Linear? Representation? Hypothesis?

**Citation.** Benjamin Heinzerling and Kentaro Inui. The header lists RIKEN, MBZUAI and Tohoku University, but doesn't map each affiliation to an author. "Linear? Representation? Hypothesis?". [arXiv:2612.06321](https://arxiv.org/abs/2612.06321), version 1 of 3 December 2026, the only version. Preprint, no venue given. Code and data are at [github.com/bheinzerling/linear-representation-hypothesis](https://github.com/bheinzerling/linear-representation-hypothesis), with the code under MIT and the data and annotations under CC BY 4.0. We found no funding statement.

**Tool disclosure.** The authors say that LLMs drafted the first ratings and summaries of the surveyed studies. The authors then checked them against the source papers. Three Codex agents rated the 30 studies, and a coordinating agent settled their ratings. Two sessions of a GPT model coded the episodes of the wider corpus.

**Mismatch.** The paper calls its framework seven kinds of claim. Sufficiency has two assessments, causal and mechanistic, so the table has eight criteria. The paper reports three exact-sum rates for its joint predictor (77%, 61.9% and 318 of 400), and we didn't find text that relates them.

**Status.** Planned. Issue #9196 adds a table to the protocol docs: which of the seven claims a VERIFIED verdict makes, and the gate that tests each. No code depends on the paper.

**Read.** On 2026-12-04 a `web-fetch` subagent read the abstract page and the HTML of version 1 for this page's author, a model (Claude Opus 5.5). It read Sections 1 to 5, the Limitations and the references in the source's own text. It also read Appendices A, B (Table 3), C, F, G and H in full. Appendix D, the start of Appendix E, and the last rationale rows of Tables 5 and 6 came back only as a summary. We didn't see any figure as an image, or the PDF.

## Summary

**Claim.** Work that invokes the linear representation hypothesis (LRH) mixes different meanings of "linear" and "representation". Each mix is a different empirical claim with its own test. The evidence broadly supports linear decodability, and is more mixed for geometry, transfer and control of behaviour.

**Method.**

- **The framework.** Seven kinds of claim, each with a formal criterion (Appendix B, Table 3):

  | Claim | What it says | Criterion, in short |
  | --- | --- | --- |
  | Decodability | A linear probe predicts the target on held-out examples. | Probe loss at most ε. |
  | Efficiency | A linear probe does as well as a non-linear one at lower cost. | Loss within δ of the non-linear probe, with lower complexity. |
  | Robustness | Directions or subspaces agree across refits with other samples, choices or training runs. | The two fits are close, by angle or principal angles. |
  | Invariance | A probe transfers across inputs, domains or value ranges that keep the target. | A frozen probe's loss on the new data is at most ε, or near a reference. |
  | Structural correspondence | The map from representations to targets keeps a stated relation, such as distance or an operation. | Distances and operations commute with the map. |
  | Necessity | Removing the candidate information stops the behaviour. | Loss low with no edit, and above ε after removal. |
  | Sufficiency, causal | Setting the candidate content produces the predicted behaviour. | Loss after the edit at most ε, and above ε with no edit. |
  | Sufficiency, mechanistic | The representation and its transformations explain normal computation and intervention effects. | Every discrepancy, in internal states or outputs, at most its ε. |

- **The survey.** From 651 OpenAlex records, 206 PDFs and 376 coded episodes. Model agents rated 30 studies per claim on a three-step scale, with a sign for support, mixed or counter-evidence.
- **The case study.** Integers 0 to 999 in addition prompts ("92+n="), split by value 800/100/100. Most experiments read Llama-3.1-8B at layer 10, at the source-number token. A sweep covers six models (Llama 3.2 1B and 3B, Llama 3.1 8B, OLMo 3 7B, OLMo 2 13B, GPT-OSS 20B) at eleven relative depths. Probes are scalar ridge, scalar PLS, circular regression on sine–cosine codes, and a circular classifier.
- **Interventions.** Projection removal of a rank-41 property subspace. Probe-derived minimum-norm edits. Label-difference edits. Centroid shifts, and exact patches from a matched target activation.
- **Controls.** A training-mean baseline, a norm-matched random direction, control subspaces fitted to shuffled labels and random Gaussian subspaces. Intervals are 95% percentile bootstraps, mostly of 10,000 paired resamples.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Llama-3.1-8B L10, four number probes (Section 3.1) | All reach R² > .99. MAE 1.1–1.6 for circular probes and 9.0–9.9 for scalar probes |
| Five prompt variants, six models, eleven layers (Section 3.4) | Probe directions agree at cosine 0.53 to 0.78. MAE about four times as high on other variants |
| Remove the property subspace, addition (Section 4.1) | Accuracy falls from 100% to 1.4%, against 78% after removing the shuffled-label control |
| Parity edit, classification (Llama-3.1-8B) | Flips the answer in 93 of 100 cases, against 3 for a norm-matched random direction |
| Parity edit, list enumeration (Qwen3.6-27B) | 48 of 50 cases |
| Probe-derived edits, "92+9" (2,000 cases) | Both probes read the requested operand in all 2,000, and the model produces no correct sum |
| Centroid shift and matched replacement | Exact accuracy 99.75% (PCA-64 shift), 99.90% (full shift), 99.95% (matched replacement) |
| Joint ridge predictor (Appendix G.2) | Exact accuracy from 51.4% to 61.9%, +10.5 points (95% paired interval 7.2–13.8) |
| Each random Gaussian subspace (Appendix G.3) | One or two correct sums |
| Rating agreement, one author against the agents (Appendix C) | Evidence reported 26/32 (κ = 0.54). Direction κ = 0.46. Strength weighted κ = 0.16 |

## Where the claims go beyond the evidence

- **One concept carries the experiments.** Every intervention result is about integers 0 to 999. The authors state that no test covers the transfer and control patterns for other concepts. They also say that concepts less defined than numbers make the framework harder to apply.
- **The survey's ratings are weak.** Model agents made the ratings, and one author re-checked 32 pairs. Agreement on the strength of evidence was κ = 0.16. The authors say themselves that no two human coders rated the same studies. So the survey's verdict per claim is a coarse reading.
- **No untrained-model null.** The controls are strong for the interventions: random directions, shuffled labels and random subspaces. But decoding has no random-init model, so the R² > .99 has no floor. Random feature maps can decode labels too (Kutluozen, Internò and Klindt, [`linear-probe-evidence.md`](linear-probe-evidence.md)).
- **One split, and intervals within a fit.** The transfer results use one split of values. The bootstrap intervals leave out the variance across refits. The authors state both limits.
- **Different models for different results.** The parity list task uses Qwen3.6-27B, the prompt transfer test Llama 3 8B and the main study Llama-3.1-8B. The joint-predictor rates come from three settings that the text doesn't relate.
- **The count of seven is a choice.** The authors say themselves that the framework is likely incomplete.

## Use in this repo

- **The repo's own probe study shows the same gap.** In the [probe comparison](../analyses/probe-comparison.md), dense probes decode each concept at AUROC ≥ 0.99. But projecting out the logistic probe's direction leaves 0.88 to 0.98 of the readout's gap on the Qwen rows. The mass-mean direction leaves 0.08 to 0.72. That is the paper's result at a smaller size: decoding holds, and some decoding directions do little when removed. The random-direction control that the paper uses is still missing there (#8687).
- **A first map of the seven claims onto a VERIFIED neuron pole.** This is our reading of `docs/PROTOCOL.md` §4. Issue #9196 checks it against the code and puts it in the protocol docs.

  | Claim | For a VERIFIED neuron pole | Tested by |
  | --- | --- | --- |
  | Decodability | Made. The pole's strength, at 0.25 × scale, labels new text as the explanation predicts. | `specificity` and `sensitivity` gates on the reviewer's probes. Explanation scores on held-out windows, reported |
  | Efficiency | Made in a weak form: the explanation beats trivial readers. Not made against richer probes. | `beats_confound_baseline` (token identity, position, length). `probe-compare` k-sparse curves, reported |
  | Robustness | Mostly not applicable. A native pole is one basis direction, and no refit can move it. The repo tests that the verdict repeats instead. | Reproduction (§5) and reviewer agreement, reported |
  | Invariance | Made across contexts within one model. | Positive holdouts in new contexts (`sensitivity`). Sister studies across models, reported |
  | Structural correspondence | Not made. An explanation says when a pole fires, not how its values relate. | Not tested |
  | Necessity | Made only as the mechanism. | Ablation KL in `lookahead_consistent`. The record reports the other causal metrics |
  | Sufficiency, causal | Not gated. | The record reports the output effect, a clamp that a judge scores (#3211) |
  | Sufficiency, mechanistic | Not made for a pole. | An answer experiment's route claim comes nearest: its `necessity`, `sufficiency` and `patching` gates |

- **What the map says.** A VERIFIED pole is mainly a decodability and invariance claim about one unit. Causal claims enter through the answer experiments, not the pole verdict. The paper's point is that these are different claims. So a pole page must not read "VERIFIED" as "the model uses this to do X". Issue #9196 should say this in the protocol docs.
- **The argument fits a single unit in part only.** The paper fits its probes, so refit robustness and efficiency are real questions there. A native pole has no fitted direction, and its threshold is 0.25 of the scan's maximum. So robustness and efficiency mean less for a pole than for a probe. They come back for superpositions and dictionary features, whose directions come from a fit.
- **Numbers in this repo.** The paper reads the number line at Llama's number token. The repo holds VERIFIED poles for years and thousands separators on Qwen2.5-0.5B, in the probe comparison. No repo analysis tests a number's value or its structure. The atlas review (#8857) and the counting-manifold page ([`counting-task-manifolds.md`](counting-task-manifolds.md)) are where such a structural claim would come from.
- **Transfer across models.** The paper averages per-model fits and doesn't test transfer between models. The repo matches a pole with its sister in another model by activation ([`sister-neurons.md`](../analyses/sister-neurons.md)). A sister study then tests the pole's explanation on that sister. The rotation reviews (#8925, #9109) are about aligned spaces, not this paper's claims.
- **Question for the maintainer, recorded on this page only.** Should a VERIFIED pole page say in words which of these claims the verdict makes, for example "decodes and generalises, causal role untested"?
- **Related pages.** [`linear-probe-evidence.md`](linear-probe-evidence.md), [`pretty-linear-liars.md`](pretty-linear-liars.md), [`steering-vector-reliability.md`](steering-vector-reliability.md) and [`does-steering-break-your-model.md`](does-steering-break-your-model.md).
