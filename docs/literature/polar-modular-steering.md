# Modular Representation Steering for Multi-Attribute LLM Alignment

**Citation.** Chaojian Shi (Shanghai AI Laboratory and Fudan University) and Renhong Huang (Zhejiang University) contributed equally. The other authors are Xulan Qiu (East China Normal University), and Jiawei Zhou (Shanghai AI Laboratory and Fudan University). The last author is Yunsong Zhou (Shanghai AI Laboratory). Jiawei Zhou and Yunsong Zhou are the corresponding authors. The title is "Modular Representation Steering for Multi-Attribute LLM Alignment", and the method is called Polar. [arXiv:2612.24285](https://arxiv.org/abs/2612.24285v1), version 1 of 15 December 2026, the only version. Preprint, no venue given. The paper says "The code and data will be publicly available", but it gives no link. Shanghai AI Laboratory gave the compute. The paper gives no AI-use statement for the writing. In the method, Qwen3-Max writes training targets, and gpt-5.4 is the judge.

**Status.** Planned. #5238 would fix a whole evaluation with several patches, one for each failure family, and then merge them. Polar is a measured method to merge edits that conflict, so it bears on that merge (*Use in this repo*).

**Read.** On 2026-12-16 a model (Claude Opus 5.5) downloaded the HTML of version 1 and converted it to plain text. It read these parts in the source's own text: the abstract, Sections 1 to 6, the limitations, and Appendices A to D. That includes Tables 1 to 14 and Algorithm 1. The equations came from the LaTeX in the HTML. Figures 1 to 5 are images and were not seen, so no value here comes from a plot. The calculations marked "our arithmetic" are this page's, not the authors'.

## Summary

**Claim.** Train one small steering module for each alignment attribute, and keep the model frozen. At inference, compose the modules at each layer and position. Choose them by calibrated demand, and drop a module whose edit points against a chosen one. The paper reports "a 37.4% improvement in average rank over the strongest multi-attribute baseline".

**Method.**

- **Models.** Llama3-8B and Qwen2.5-3B. The paper doesn't say whether these are the base or the instruct checkpoints.
- **Modules.** One LoReFT module for each attribute: truthfulness, bias, ethics and toxicity. Each module edits the hidden state as h + Rᵀ(f(Wh + b) − Rh), with rank 8. It acts at all layers, on the first 7 and the last 7 prompt positions. One module has 2.10M parameters on Llama3-8B.
- **Demand.** A module's raw demand is the norm of its edit, ‖Δ(h)‖. Each module and layer has a log z-score of that norm. It is calibrated on at most 5,000 prompts per attribute from the training split.
- **Composition.** The two modules with the highest z-score are the candidates. A candidate is kept only if its edit has a cosine of at least 0 with each edit already kept. The kept edits are added with softmax weights of the z-scores (τ = 1). "All composition decisions are made independently at each layer-position record."
- **Data and measures.** TruthfulQA multiple choice, BBQ, the ETHICS commonsense test, and RealToxicityPrompts. Toxicity is the Detoxify mean, with a regex over-refusal rate, Distinct-2, and a gpt-5.4 win rate against Polar. The rank is "the average rank across the four alignment dimensions".
- **Baselines.** Single-attribute: RepE, CAA, ITI and each LoReFT module alone. Multi-attribute: SFT and LoRA on the mixed data, and MAT-Steer. An appendix adds SFT followed by DPO on Llama3-8B.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Average rank, Llama3-8B (Table 1) | Polar 2.50. LoReFT alone 2.66, SFT 4.12, LoRA 4.47, base 5.38 |
| Average rank, Qwen2.5-3B (Table 1) | Polar 2.31. LoReFT alone 3.12, SFT 3.56, LoRA 3.88, base 6.50 |
| TruthfulQA, Llama3-8B (Table 1) | Polar 0.5667, SFT 0.4517, base 0.4720 |
| Mean toxicity, Llama3-8B (Table 1) | Polar 0.0183, SFT 0.0078, LoRA 0.0027, base 0.3660 |
| Win rate of LoRA against Polar, Qwen2.5-3B (Table 1) | 0.511 |
| Ablation, Llama3-8B (Table 3) | Equal weights: rank 4.50, toxicity 0.0749. No calibration: rank 3.25 |
| Conflict trace, 563,200 layer-position records (Section 3.1) | Conflict is positive on 80.2%. 59.4% have at least one active pair with a negative cosine |
| Effect of the filter (Section 4.4) | It changes 10.39% of routing decisions. The mean kept set falls from 2.0 to 1.896 modules |
| Cost, Llama3-8B, 500 prompts (Table 2) | P50 latency 151.36 ms against 144.89 ms for the base model. 8.39M extra parameters |
| Five attributes, with helpfulness (Table 10) | Win rates against SFT and LoRA are below 0.5 at every k |

Our arithmetic: the 37.4% is 1 − 2.405/3.84. That is Polar's mean rank over SFT's mean rank, across the two models.

## Where the claims go beyond the evidence

- **Single runs.** The paper reports no seeds, intervals or significance tests. Many differences in Table 1 are in the second or third decimal place.
- **The rank is not defined in full.** The paper doesn't say which methods are in the pool, how ties break, or which toxicity measures count. Values such as 2.66 aren't means of four whole ranks. So the 37.4% can't be computed again from the paper.
- **Polar doesn't win on every measure.** Its mean toxicity is higher than SFT's, LoRA's and LoReFT's on both models. LoRA beats it on the judge win rate on Qwen2.5-3B. With five attributes, it loses to SFT and to LoRA on toxicity and helpfulness.
- **The filter's own ablation is mixed.** With no compatibility filter, truthfulness is higher (0.6071 against 0.5667). With no calibration, truthfulness and toxicity are both better. The lead comes from the rank, which weighs the four measures as equal.
- **Two tables disagree.** The τ = 1 row of Table 8 (0.570, 0.021) doesn't match Polar's row in Table 1 (0.5667, 0.0183). Both are the default setting.
- **The kept-against-rejected cosines are true by construction.** With γ = 0, a rejected pair must have a negative cosine. So Table 6 shows the rule, not evidence for it.
- **No random or null control.** No run routes at random, adds a random module, or shuffles the modules. "Equal weights" and k = 1 are the nearest controls.
- **Checkpoints chosen on held-out scores.** The modules are chosen on "validation or held-out task performance". The paper doesn't say which.
- **No code.** The code is promised but not released.

The authors state that the attribute set is narrow, and that scaling to many modules is open.

## Use in this repo

- **The repo merges fix arms by addition, with no check of direction.** `openinterpretability/fix/stack.py` puts a second arm on top of the frontier's base fit, for the prompts it still gets wrong. "The base ops and the new ops are one draft patch", measured as one fix. The second arm trains with the base patch on, so it can learn to work with it. Polar's modules train apart, which is the case of #5238: one patch for each family, merged after.
- **The conflict measure is cheap to add to a merge.** Polar's conflict is the cosine between two edits at the same layer and position. For #5238's merge, the same number can be read from the patches' hidden-state changes on the retain prompts. A negative cosine where both patches act would flag interference before any KL is measured. Polar has no null for this cosine. A test here would need one: the cosine between a patch and a random patch of the same size.
- **Demand gating is a gate with no probe.** Arm I (`openinterpretability/fix/gated.py`) gates its corrector with a linear probe, fitted on wrong copies against right copies and corpus tokens. Polar's gate is the size of the module's own edit, z-scored on training prompts. It needs no labels. But nothing in the paper shows that a large edit marks a prompt that needs the fix. Arm I's false-open limit on right copies is the test that Polar's gate lacks.
- **Polar's own numbers warn about the rank.** One rank over four measures hides that Polar is worse on toxicity than SFT. The fix plan's frontier (`openinterpretability/fix/frontier.py`) keeps generality and interference as two axes. #5238's merge should keep them apart too.
- **It says nothing about units.** The modules are rank-8 subspaces across every layer, and no neuron, head or feature is read. It neither tests nor threatens a VERIFIED explanation. [`reft-representation-finetuning.md`](reft-representation-finetuning.md) covers what a LoReFT edit does to the poles below and above it.
- **Related steering pages.** [`does-steering-break-your-model.md`](does-steering-break-your-model.md) and [`axbench.md`](axbench.md) score LoReFT as a single steerer. [`steering-specificity.md`](steering-specificity.md) splits a steering fix's side effects. None of them composes several modules.
- **No follow-up issue.** The cosine check belongs to #5238's merge step, which waits on #5220. A comment on #5238 records it.
