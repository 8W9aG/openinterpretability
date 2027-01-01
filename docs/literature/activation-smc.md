# ActivationSMC: Sequential Monte Carlo for Optimizing Activation Steering

**Citation.** Yuhao Huang and Drake Brown (co-first authors), Xin Tong and Bao Wang (corresponding). Huang, Brown and Wang are at the Department of Mathematics and the Scientific Computing and Imaging Institute, University of Utah. Tong is at the Department of Mathematics, National University of Singapore. "ActivationSMC: Sequential Monte Carlo for Optimizing Activation Steering". arXiv 2612.29686, version 1, submitted 17 December 2026, the only version. [Paper](https://arxiv.org/abs/2612.29686). The arXiv comment says "35 pages, Accepted for Publication at ICLR 2027". We did not check the conference page. We found no code or data link, and no funding statement, in the text that we read.

**Status.** Not applicable. The paper searches over layers, strengths and operators to raise a task score. Our steering samples have no task score, and they clamp one unit. The page records what the paper says about the choice of layer and strength.

**Read.** On 2026-12-22, through WebFetch. A model read the abstract page and the HTML for us. We have the abstract, Sections 1 and 2, most of Section 3, and Appendices C to F in the source's own text. The model summarised the rest: the end of Section 3.3, Section 4 (the results), Section 5, Appendices A and B, and the references. We mark numbers from those parts as unverified. We did not see the figures. The PDF gave no readable text.

## Summary

**Claim.** A steering method has a configuration: which layers to steer, and the operator's own parameters at each layer. A population search over whole configurations can beat the operator's own tuning. The abstract says it "improves collapsed baselines by up to 28.9%", and that it "raises compositional text-to-image alignment by 20–30% across four steering operators".

**Method.**

- **Search space.** A configuration is a set of K layers out of L, plus local parameters for each layer. The objective is the expected sequence-level reward of the steered model. The reward may have no gradient.
- **Search.** Sequential Monte Carlo with N particles, each a full multi-layer configuration. Stages use nested validation subsets and a rising inverse temperature. A bisection step keeps the effective sample size above a share of N. Resampling is systematic. Mutation uses Metropolis–Hastings moves: shift a layer by one grid step, add Gaussian noise to continuous values, switch categorical values, or redraw the whole configuration.
- **Operators (Appendix D).** CAA and COLD-Steer scale one additive vector per layer. AUSteer sets a strength and a count of selected units per layer. Spherical Steering sets a rotation strength and a gate threshold.
- **Preservation penalty.** The paper describes an optional penalty. It states: "they were not enabled in the reported experiments."
- **Models, data and baselines (summary only).** LLaMA-3.1-8B-Instruct and Qwen2.5-7B-Instruct on TruthfulQA. LLaVA-1.5-7B and Qwen2.5-VL-7B on R-Bench and AMBER. SD3.5 Large Turbo for text-to-image. Baselines are native tuning, random search, TPE, greedy search, successive halving, Bayesian optimisation, simulated annealing and Adam.

**Findings, as the source reports them.** Only the abstract is verbatim. Treat the rows below as unverified, because they come from the model's summary.

| Setting | Result |
| --- | --- |
| Abstract | Collapsed baselines improve by up to 28.9%. The benchmark, the metric and the choice of relative or absolute change are not given there |
| TruthfulQA, LLaMA, Spherical Steering (unverified) | Multiple-choice average 53.17 to 65.06 |
| TruthfulQA, K=2, three searches (unverified) | ActivationSMC 59.16 ± 5.39, TPE 55.66 ± 2.54, random 52.47 ± 7.97 |
| R-Bench and AMBER, K=1 (unverified) | Accuracy rises in 14 of 16 cases. Mean +3.01 points, median +2.05 |
| R-Bench and AMBER, K=4 (unverified) | Accuracy rises in 11 of 12 cases. Mean +9.73 points, median +5.51 |
| R-Bench, COLD-Steer, K=1 (unverified) | ActivationSMC 75.57 ± 1.71, successive halving 75.47 ± 1.70, random 75.43 ± 2.02, Bayesian optimisation 75.13 ± 0.59 |
| Capability cost (unverified) | MMLU 66.32 unsteered, 63.98 ± 1.90 steered. WikiText-2 perplexity 6.43 to 18.25 ± 2.80 |

## Where the claims go beyond the evidence

**The headline has no setting.** The abstract's 28.9% does not name a benchmark or say if the change is relative. The summary's nearest figure is +28.90 points on AMBER with Qwen and COLD-Steer at K=4. We have not checked that this is the same number.

**The search barely beats a random search on the best-documented comparison.** In the summarised R-Bench table, four methods lie within 0.5 points, and the standard deviations are larger than the gaps. The summary calls the result "competitive, not uniformly superior". The authors say that ActivationSMC is not always the cheapest.

**The search set and the test set may overlap in effect.** The search scores configurations on a search set. The summary gives no sizes for the search and test sets. So we cannot say how much of the gain is selection on the search set.

**The theory is not a guarantee for the runs.** The paper says that "Obtaining a numerical guarantee for a particular experiment additionally requires bounds on ϵJ and dM, which we do not estimate here". The convergence theorem "does not establish that these terms are small under the finite evaluation budgets used in our experiments". Appendix E adds that its diversity plots "do not by themselves establish preservation of distinct high-reward modes after resampling".

**Spread is a standard deviation over few runs.** The summary reports three seeds on two folds for some settings, and single runs elsewhere. It gives no intervals or corrections for the many comparisons.

**Side effects are secondary.** The preservation penalty was off. The summary reports a perplexity rise from 6.43 to 18.25 and a balanced-accuracy loss on one benchmark while accuracy rose.

**Credit.** The authors state the limits of their theory in their own words. Appendix E reports that the grid of layer and strength "is highly irregular", and that the native setting sits in a lower region. They report a random-search baseline and spread across seeds.

## Use in this repo

**Our steering samples fix every choice that the paper searches.** `openinterpretability/harness/patching/steering.py` clamps one unit at 1, 2 and 4 times its `max_activation`, at the unit's own layer, on five neutral prompts. The paper's search space has a layer set, a strength and an operator. Ours has one layer, three strengths and one operator.

**The paper's irregular landscape bears on how to read the three clamps.** The effect may change irregularly with layer and strength. Then "no drift at 1×, 2× and 4×" may mean that only those three points are quiet. The `neuron-steering-tests` skill already calls a null weak evidence against a causal claim. This is a second reason, but we have it only from Appendix E's text and a figure caption. The landscape there is for a task score, not for the next-token change from one neuron.

**What we already have that the paper lacks.** Our steering samples carry a matched random control (#5069), a prompting baseline and a fluency score per continuation (#5070). The paper's preservation penalty was off in every reported run, and it has no random-unit control that we found.

**Why the page is not applicable.** The search needs a reward to optimise, such as TruthfulQA accuracy. A pole's hypothesis gives no such reward. Optimising a clamp to raise a reward would select the setting on the same data that scores it, which the protocol avoids. The paper does not change a decision rule, so no `PROTOCOL_VERSION` bump follows.

**Related reviews.** [Analyzing the Generalization and Reliability of Steering Vectors](steering-vector-reliability.md) and [Does Steering Break Your Model?](does-steering-break-your-model.md) give the cost and spread of steering. [Attributing Steering Outcomes](steering-concept-selection.md) shows how a selection step inflates a lead, which applies to the search here.

**Question for the maintainer.** Should a fix campaign that steers (#4784) choose layer and strength by search, as this paper does? If so, the search must run on one set of prompts and the report on another. This page records the question and opens no issue.
