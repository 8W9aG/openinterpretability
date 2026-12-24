# Counterfactual World Models

**Citation.** Randall Balestriero (Brown University and AMI Labs), Yann LeCun (New York University and AMI Labs) and Kerda Varaku. "Counterfactual World Models: JEPAs That Reason About \"What If\"". arXiv 2611.24778v1, 18 November 2026. [Paper](https://arxiv.org/abs/2611.24778). Preprint, no venue given. Code: [counterfactual-WM](https://github.com/galilai-group/counterfactual-WM), a [demo](https://huggingface.co/spaces/galilai-group/cwm_demo), and the [stable-pretraining](https://github.com/rbalestr-lab/stable-pretraining) library. The subagent saw no funding statement and no AI-writing disclosure. It could not see the footnote on the two senior authors, and Varaku's affiliation did not appear.

**Status.** Not applicable. The paper builds counterfactuals for a simulated world with a hidden disturbance. A network's forward pass has no hidden disturbance, so this repo can run its counterfactuals and has no need to infer them.

**Read.** On 2026-12-24, a `web-fetch` subagent (a model) read the arXiv abstract page and the HTML full text of v1. It read the text in chunks. It reported verbatim: the abstract, the introduction, Sections 2–5, the references, Appendices A–D and most of E. It did not read the proofs of Propositions E.3 onward, Appendices F–J, or any figure image. Numbers and quotes below come from its report, so wording may differ a little from the PDF.

## Summary

**Claim.** A world model trained only on factual transitions cannot answer a counterfactual question: what would have happened under another action, with the same hidden disturbance. The authors give a rule that needs no counterfactual data and no retraining. Take the observed next state and add the predictor's difference between the two actions. Under stated conditions the error is O(h²) in the step length h, with a matching lower bound.

**Method.**

- **Rule.** The corrected embedding is `z_{t+1} + μ(H_t, a') − μ(H_t, a_t)` (Eq. 6). Here μ is a factual predictor, `a_t` is the action taken and `a'` is the other action. A readout variant (Eq. 7) applies the same correction in physical coordinates. The paper calls this residual reuse.
- **Assumptions.** Action and disturbance enter through separate, force-like channels. The transition is short. Logged actions depend only on what the model sees and on independent randomness. The coordinates have no folds, contacts or multiplicative faults.
- **Models.** Frozen encoders: DINOv2-S, DINOv2-B and MAE-B in the main runs, and four more in a robustness table. The predictor has two attention blocks. The authors fit physical readouts on factual frames with physical-state labels.
- **Data.** Seven rendered 224×224 simulators. Five are the primary comparison. Racetrack and Push-T are diagnostics. Each has 8,192 episodes of three transitions, with three fitting seeds.
- **Metric and baselines.** Physical counterfactual R² on set coordinates, with bootstrap 95% intervals over source states and seeds. Baselines: the same predictor with no outcome, and an oracle with the full simulator state and no outcome. Two more are factual copying and a shuffle control, which takes the outcome of another disturbance draw.

**Findings, as the source reports them.** R² in percent. The table is MAE-B, one frame, three seeds (the paper's Table 5).

| Setting | Counterfactual readout | Trained predictor, no outcome | Oracle, no outcome |
| --- | --- | --- | --- |
| HandReach | 85.6 [83, 87] | 38.1 | 49.1 |
| Ball-in-Cup | 94.2 [93, 95] | 41.6 | 51.1 |
| FetchReach | 95.7 [94, 97] | 44.8 | 50.0 |
| Liquid transport | 94.8 [92, 96] | 42.1 | 50.6 |
| BlueROV2, 8k episodes | 73.6 [71, 77] | 31.1 | 51.8 |
| BlueROV2, 128k episodes | 93.5 [93, 94] | 47.4 | 51.8 |

| Other setting | Result |
| --- | --- |
| Factual copying | 6.7–43.5% |
| Shuffle control | −14.6 to 6.3% |
| Feature-space correction, no state labels | 73.4–94.1% on four environments |
| Hindsight planning, counterfactual model | Success in 35–69% of events |
| Hindsight planning, trained predictor | 9–25% |
| Hindsight planning, oracle with no outcome | 14–23% |
| Gain fault (MAE-B, λ = 1), readout correction | −11.8, against 41.4 for the trained predictor |
| Residual in pixels | Relative risk 5.86, worse than ignoring the outcome |

**Theory.** Proposition 2.1: two structural models can share every action-conditional outcome law and still disagree on the counterfactual of one observed transition. Theorem 2.2 extends this to every push-forward model. Proposition 3.2: in additive worlds, residual reuse is the only exact rule. Theorem 3.4 and Corollary 3.5 give the O(h⁴) squared error, and an O(h²) error relative to the disturbance variance. Theorem 3.6 gives a minimax lower bound of the same order within smooth autonomous ODE worlds. The proofs of Theorems 3.6 and 2.2 are in appendices that the subagent did not read.

## Where the claims go beyond the evidence

- **Simulation only.** All seven environments are simulators that render images, and the disturbances are actuator faults that the authors control. The authors say so.
- **The gap depends on a calibration the authors chose.** They set each environment so that the disturbance carries about half the counterfactual variance. The no-outcome oracle then sits near 50%, and the size of the headline gap follows from that choice.
- **Two of seven environments fail.** The paper reports Racetrack and Push-T as failures. It also reports failures for contacts, gain faults, damping faults and pixels. Extra history did not help consistently.
- **Thin statistics.** Three fitting seeds, which the authors say "do not characterize every source of pipeline variability". The PassWater confirmation has four draws for each of 128 parents, below the declared minimum of 64 draws. The subagent saw no hypothesis tests or multiplicity correction.
- **Inconsistent counts.** Section 4.2 says "88k factual episodes", while Appendix B.3 says 8,192 and Table 5 says "8k". The abstract's rounded ranges also differ a little from Table 5 (for example 85.6 for HandReach).
- **The minimax claim is narrow.** The matching lower bound holds inside smooth autonomous ODE worlds with separate channels. It says nothing about the failure cases.
- **Assumptions the data cannot check.** Additivity, exchangeability and a small interaction ratio can only be tested with the simulator's state. The authors give a gate for this, and the gate also fails in places (Propositions E.1–E.3).

The authors state most of these limits themselves in Section 5, and they report their failures. That is to their credit.

## Use in this repo

**The issue's hunch does not follow from the paper.** The issue asks whether the paper explains why observational scores cannot replace causal tests. Its result separates two causal quantities. One is an interventional law: what happens under action a'. The other is a counterfactual: what would have happened to this sample under a'. Proposition 2.1 shows that the first does not determine the second. It says nothing about observational against interventional. The classical reasons for that split are in `activation-patching-practice`, `docs/literature/rigorously-assessing-neuron-explanations.md` and `docs/PROTOCOL.md`.

**Our patches already run the counterfactual, so the paper's problem does not arise.** A forward pass has no hidden disturbance. The same input, with one site changed, gives the exact outcome for that input. The minimal-pair patch (sufficiency patches clean into corrupted, and necessity patches corrupted into clean) is a unit-level counterfactual of the model. The harness measures it and does not estimate it (`docs/PROTOCOL.md`, causal metrics). The paper needs residual reuse only because a simulator's noise is hidden. So its rule has no use for a patch.

**Where the concept still bites.** Mean ablation of a head (`docs/PROTOCOL.md`, step 6) replaces the head's output with its average, not with the value it would take on this input. It measures an effect averaged over a corruption, not the effect on this sample. The paper's point carries over in spirit: such an average need not equal the per-sample effect. The records name the ablation they use, and this is a reason to keep naming it. It adds no issue.

**The shuffle control matches ours.** The paper's shuffle control (an outcome from another draw) shows that the gain comes from event-specific information, and it lands near 0. Our null explanation and random-init arms play the same part. This agrees with `scoring-explanations-without-reading-them.md`, and it needs no change.

**What would change.** Nothing now, so this page opens no issue. Suppose the registry ever tests a mechanism through stochastic components, such as sampled decoding or dropout at inference. Then the paper's gauge result would say that the factual output laws cannot determine the per-sample counterfactual. Then the test would have to hold the noise (the seed) constant, not only the input. No protocol step does this today. This leaves no question for the maintainer.
