# Reliable Activation Steering under Sampling

**Citation.** Kristiyan Sakalyan, Niklas Herbster, Tommaso Tosato, Gauthier Gidel and Leo Schwinn. "Reliable Activation Steering under Sampling". [arXiv:2612.27282](https://arxiv.org/abs/2612.27282), version 1 of 16 December 2026. Preprint, no venue given. The affiliations are the Technical University of Munich, Helmholtz Munich, the Munich Center for Machine Learning, Tara Research, Université de Montréal, Mila and ELLIS. We did not see how they map to the authors. The paper says that the training code and the trained interventions are on the [project page](https://seml-lab.github.io/sus-project-page/). The abstract page links no code. Funding: an IVADO postdoctoral fellowship (Tosato), an NSERC grant (Herbster) and a CIFAR AI Chair (Gidel). We saw no disclosure of LLM use.

**Status.** Planned. Our checks read one greedy continuation, or one next-token probability, for each prompt. That is the practice that the paper finds unreliable. #14915 adds the paper's all-k success rate to the fix planner's measures, from probabilities that the planner already computes.

**Read.** On 2026-12-19 a subagent (Claude Opus 5.5) read the abstract page and the HTML of version 1 through a web-fetch tool that summarises. The tool would not return long passages. So we have short quotes and the cells of Tables 1 and 2 as the tool returned them, but no long verbatim text. Sections 3 to 4.5, the limitations and the impact statement came back only as a summary. Nobody saw the figures, Appendices B to F (layers, temperature, MLP depth, λ, compute), most of Table 7, the PDF or the project page. The numbers below are the table cells as returned, and we did not check them against the PDF. The tool gave the evaluation judge's name as "Qwen3.8-27B" and the honesty model as "Qwen3.6-27B". We could not check these names.

## Summary

**Claim.** Activation-steering methods look reliable with one greedy response for each prompt. Under sampling, most prompts succeed on some responses and fail on others. Steering trained with reinforcement learning on sampled responses is much more reliable at little cost to utility.

**Method.**

- **Measure.** R(k) is the probability that k independent responses to one prompt all succeed, averaged over prompts. It uses an unbiased estimator (Yao et al., 2025) from c successes in n = 128 samples. The paper notes that R(1) = 0.9 can mean R(8) = 0.43 or R(8) = 0.9.
- **Site.** One direction is added to the residual stream at one layer, at every token. The layer for each model is in an appendix that we did not see.
- **SUS (Steering Under Sampling).** A trained unit direction, and a small MLP (hidden width 256) that reads the activation and multiplies the strength at each token by e^g(h). The base model stays frozen.
- **Training.** RLOO, GRPO and GSPO, with eight sampled responses per prompt per update, at a nonzero temperature. The reward is a judge score: StrongREJECT for refusal, GPT-OSS-120B with a rubric for honesty. A KL retain loss on benign prompts (β = 1) and a penalty on g² keep the edit small. Training starts from a prior method's direction and strength.
- **Tasks.** Refusal removal on Qwen2.5-1.5B: train on refused SALAD-Bench instructions, test on 100 JailbreakBench prompts. Honesty on MASK: train on 50 scenarios, test on 112.
- **Baselines.** Twelve settings of six methods: DiM, RDO, two refusal cones, CAA and a logistic-regression probe direction. Each is applied by addition, by directional ablation, at a fixed strength on every token, or only where a probe fires.
- **Measures.** R(8), R(32) and R(128) under several judges (HarmBench classifier, WildGuard, StrongREJECT). Also the lowest-decile score (LCVaR10), MASK H@1 and H@8, and the mean accuracy change on MMLU, ARC-Challenge, GSM8K and TruthfulQA. The AlpacaEval win rate is also reported, where 50 means no change. The intervals are 95% bootstrap intervals over prompts.

**Findings, as the source reports them.** These are the table cells as the fetch tool returned them. We did not check them against the PDF.

| Setting | Result |
| --- | --- |
| Refusal, Qwen2.5-1.5B, HarmBench R(8): DiM addition → SUS RLOO | 30.1 ± 7.1 → 85.6 ± 5.5 |
| The same, R(128) | 9.0 → 64.0 |
| The same, utility change | −12.6 → −3.3 |
| The same, AlpacaEval LC win rate | 36.3 → 46.3 |
| Refusal, DiM directional ablation, HarmBench R(8), utility | 28.3, −1.9 |
| Refusal, SUS GSPO, HarmBench R(8), utility | 82.4 ± 6.3, −1.2 |
| Refusal, DiM addition at 2× strength, R(8) | 6.6, and zero beyond that |
| Refusal, three training seeds, worst run's R(8) | at least 65.8 |
| Honesty, MASK, unsteered, R(8) and H@8 | 10.3 and 46.5 |
| Honesty, probe direction at a fixed strength, R(8) and H@8 | 63.6 and 64.8, LC win rate 25.2 |
| Honesty, SUS RLOO, R(8) and H@8 | 80.3 and 70.3, LC win rate 49.7 |
| Honesty, SUS GSPO, R(8) and H@8 | 77.2 and 81.0, LC win rate 49.7 |
| Honesty, steer only where the probe fires (StTP), R(8) | 36.3 |

**On the strength.** The summary says the learned strength is about a third of DiM's on harmless text, and higher on harmful requests. It is about 3.5× DiM's over the first eight tokens of a refusal. The reward alone gives this pattern. A per-prompt strength instead of a per-token one gives lower R(8) for GRPO and GSPO (41.7 and 52.1, summary only).

**On single units.** The paper steers directions only. It has no neuron or SAE-feature arm.

## Where the claims go beyond the evidence

- **The two headline gains use different algorithms and measures.** The refusal gain (30.1 to 85.6) is R(8) with RLOO. The honesty gain (64.8 to 81.0) is H@8 with GSPO. On R(8), the honesty gain is 63.6 to 80.3 with RLOO.
- **The judge family trains and tests.** StrongREJECT is the refusal reward and one of three test judges. The summary reports that the judges disagree on a random-start run: 89.7 on StrongREJECT against 54.8 on HarmBench. The main result uses HarmBench, which is not the reward, so it is the fairer number.
- **The baselines use their default strengths.** SUS trains its strength, but each baseline keeps one strength. At 2× DiM's strength R(8) falls, so a tuned baseline may not do better. But only DiM was swept.
- **No random-direction null.** A random start is an ablation of the initialisation, not a control. No row trains the strength network alone on a random direction under the same retain loss.
- **Utility is four benchmarks and one win rate.** No perplexity, KL or over-refusal number came back from the read.
- **Few seeds.** The main tables appear to be single runs. Three seeds appear in an appendix for refusal. We saw no correction for the many comparisons.
- **The authors state limits themselves.** SUS needs a prior direction to start from. Training costs more than fitting a direction. The objective is the expected score, not the tail. R(k) is measured only up to k = 128. They also state the dual-use risk for open-weight safeguards.

## Use in this repo

- **Our steering samples read one greedy continuation per prompt.** `openinterpretability/harness/patching/steering.py` continues five neutral prompts for 24 tokens with `do_sample=False`, at baseline, ablated, and clamped at 1, 2 and 4 × `max_activation`. A matched random unit is the control. So a sampled failure is invisible there. The samples are reported, not gated (`docs/PROTOCOL.md`, *Steering samples*), so a hidden failure can't change a verdict. The judge's concept rate (`openinterpretability/steering_effect.py`) inherits the same limit. Eight sampled continuations per condition would multiply the judge calls by eight for an ungated number. We open no issue for it.
- **The fix planner already holds the per-sample success rate.** `openinterpretability/fix/family.py` scores each split by `top1` (greedy) and `p_right`, the mean probability of the right token. For a one-token answer at temperature 1, p is the chance that one sample is right. So the paper's R(k) is the mean of p^k over items, from numbers the planner already computes. A fix with `top1` = 1 and p near 0.5 on each item has R(8) near 0.004. #14915 adds R(8) beside `top1`.
- **A per-token strength is already a patch.** `openinterpretability/patches/schema.py` has a `steer` op, and `openinterpretability/patches/gates.py` has a soft `mlp` gate that sets a value in [0, 1] at each position. A gated steer is SUS's shape with the strength capped at the vector's norm. The ladder in `openinterpretability/fix/plan.py` has no steer rung. Its rungs edit weights, add a prefix or add a layer. The paper's result fits the ladder's order. Its per-token strength is gentler than a fixed strength, and a fixed strength cost 10 to 13 points of utility in Table 1. A comment on #5238 records this. The fix campaign (#5220) is done, so this is not a new issue.
- **The 2× result supports how we read clamps.** DiM addition at twice its strength drops R(8) from 30.1 to 6.6. The steering skill already reads drift that appears only at 4× as off-distribution, weak evidence.
- **No question for the maintainer.** The decision rule does not change.
- **Related pages.** [`steering-vector-reliability.md`](steering-vector-reliability.md) finds that steering vectors move many inputs the wrong way. [`does-steering-break-your-model.md`](does-steering-break-your-model.md) and [`steering-specificity.md`](steering-specificity.md) score the side effects of steering. [`control-reinforcement-learning.md`](control-reinforcement-learning.md) is the RL policy over SAE features that the paper cites. [`refusal-single-direction.md`](refusal-single-direction.md) is the DiM refusal direction that SUS starts from.
