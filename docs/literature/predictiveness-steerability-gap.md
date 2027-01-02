# Bridging the Gap Between Predictiveness and Steerability on Verifiable Tasks

**Citation.** Ian Li, Loris D'Antoni and Rose Yu (Department of Computer Science and Engineering, University of California San Diego). "Bridging the Gap Between Predictiveness and Steerability on Verifiable Tasks". [arXiv:2612.06690](https://arxiv.org/abs/2612.06690), version 1 of 4 December 2026. Preprint, no venue given. We found no link to code or data. The acknowledgements name a Microsoft Faculty Fellowship, a UCSD scholarship, the Schmidt foundation and ARIA Safeguarded AI. They also name NSF, the US Army Research Office and other US agencies. They say that the work is not associated with Code Metal, where D'Antoni also has an appointment.

**Status.** Planned. #10008 would add the gradient direction to `probe-compare --intervene`, as the direction that the others are measured against.

**Read.** On 2026-12-08 a subagent read the HTML of version 1 and reported on it. This page's author, a model (Claude Opus 5.5), then extracted the text of the PDF. It read the main text, Sections 1 to 7, in the source's own words. It also read Appendix B.1, most of B.2 to B.4, the start of C, E, Table A5 and G. Every number in the table below comes from that text. Appendices A and D, B.5 and the rest of C came only through the subagent. Nobody read Tables A6 to A10 in full. The figures are images, and we saw only their captions and the labels in the PDF's text.

## Summary

**Claim.** A direction that predicts success is often not a direction that causes it. To first order, an edit changes the expected reward by its inner product with the reward's gradient. One backward pass over scored completions estimates that gradient, and it steers much better than directions from activation statistics.

**Method.**

- **Edit.** Add one fixed vector to the outputs of 32 attention heads, before the output projection. The edit acts from the last prompt token through every generated token. A linear gate, fitted without correctness labels, scales it towards zero on general text.
- **Gradient.** Sample 4 completions for each of 1,000 training prompts and score each as right or wrong. Weight the gradient of each completion's log-likelihood by its reward minus the prompt's mean reward, then average. The authors call the steering method RGS-1. RGS-RL then trains the same vector with 200 reinforcement-learning updates.
- **Size.** For every direction, each layer's edit has norm ρ times the median activation norm of that layer's selected heads. The value of ρ comes from a grid, by pass rate on 400 development problems.
- **Heads.** The 32 heads have the largest reward-weighted gradient of a linear edit, from a separate sample of 256 training prompts.
- **Theory.** The first-order gain splits into four factors. The *task* and *site* factors are the same for every direction. *Potency* is how far the edit moves the output distribution. *Fisher alignment* is how well that movement points at the reward.
- **Test of the theory.** 58 settings: 7 base models and 8 tasks, plus 2 runs without a fluency filter. The directions are the gradient, its reverse, the difference of two half-sample gradients ("noise"), an isotropic random direction and the activation statistics.
- **Main comparison.** 9 base models (Qwen3 0.6B to 14B, Llama-3.2-3B, Llama-3.1-8B, Gemma-3 4B and 12B) on JSON extraction, HumanEval+, MBPP+, GSM8K and IFEval. The baselines are ITI, CAA, RepE and angular steering, from the same completions. Rank-16 LoRA on the output projection of the same layers is the reference.
- **Statistics.** 95% paired bootstrap intervals over test problems. Most trained vectors have one training seed.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| RGS-1, 45 task–model pairs | accuracy up in all 45, by 13.9 points on average, with an interval above zero in 43 |
| Range of RGS-1's gain over the 45 pairs | 1.4 to 40.8 points |
| Median share of LoRA's gain: best of four statistics / RGS-1 / RGS-RL | 0.07 / 0.50 / 0.92 |
| Mean gain, best of four statistics (picked per pair afterwards) / RGS-RL | 2.4 / 26.3 points |
| Same 32 heads, same data, 14 cells: five statistic directions | at most 8.6 points in any cell, with an absolute cosine with the gradient at most 0.04 |
| The same cells, the gradient | 7.6 to 30.7 points |
| Predicted against measured initial slope, gradient, 58 settings | slope 0.86, r = 0.95 |
| The same, 407 pairs of a setting and a random or statistic direction | slope 0.84, r = 0.78 |
| Potency relative to the gradient, median: statistics / random | 0.32 / 0.35 |
| Absolute Fisher alignment relative to the gradient, median: statistics / random | 0.21 / 0.11 |
| IFEval, ρ = 0.4, development points, six models: gradient / reversed | +9.8 to +19.1 / −6.0 to −18.5 |
| The same, isotropic random direction | −1.8 to +2.1 |
| Qwen3-4B JSON, ρ = 0.2: the two signs of the noise direction / random | −36 and −49 / −1.8 |
| Best statistic's share of the gradient's gain: myopic reward / survival instinct / detoxification | 0.54 / 0.33 / 0.69 |
| The same: TruthfulQA / sentiment / JSON / GSM8K / IFEval | 0.07 / 0.03 / 0.02 / 0.08 / −0.02 |
| Qwen3-1.7B JSON, 448 heads: rank correlation of predictiveness and sensitivity | 0.18 (the two top-32 sets share 2 heads) |
| Qwen3-1.7B GSM8K, 16 heads, RGS-1: heads by gradient / by probe / random | +3.8 / +8.3 / +7.8 points |
| Qwen3-1.7B HumanEval+, the same | +17.0 / +9.4 / +10.9 points |
| IFEval vector on other tasks, Qwen3-1.7B, with the gate | −32 points on JSON, −50 on GSM8K |

**On single neurons.** The paper steers attention heads only. It tests no MLP neuron and no dictionary feature.

## Where the claims go beyond the evidence

- **The headline comparison changes more than the direction.** In the 45 pairs, CAA and RepE edit the residual stream, ITI picks its own heads, and each method tunes its own strength. So the 50% against 7% is a comparison of whole methods. The fair test of direction is the one at the same 32 heads, which covers 14 cells.
- **The random control is thin.** The theory's settings have an isotropic random direction, about one draw each. The comparison with LoRA has no random direction. The noise control also has one draw per cell.
- **The same norm is not the same push.** At one ρ, the noise directions did far more damage than the random ones. The authors say that directions of similar norm can differ much in potency. They match the norm, and no table matches the KL.
- **The intervals leave out the sample that gives the vector.** RGS-1's intervals resample test problems only. With a second sample of completions, the test gain on Llama-3.2-3B IFEval fell from +13.9 to +3.8 points.
- **The 45 pairs are not independent.** HumanEval+ and MBPP+ share their training data, KodCode, and the appendix counts 36 cells for training. In one appendix analysis, the authors give no p-value because cells cluster by task. The headline counts have the same problem.
- **Some gains are in format, not reasoning.** On Llama-3.2-3B and Gemma-3-4B, the GSM8K base accuracy is 5.5% and 6.6% with the plain prompt. The authors say that the large gains there are mostly in the output's format, and that changes in reasoning ability remain uncertain.
- **The gradient's geometry is measured on its own sample.** The Fisher quantities and the gradient come from the same completions. The authors say that this may favour the gradient.
- **The law is local.** The slopes agree as ρ goes to zero, pooled over tasks. Within IFEval, the predictions do not rank the seven models. The authors state both limits.
- **The gap is not universal.** On three of the five behavioural tasks, the best statistic recovers 0.33 to 0.69 of the gradient's gain. The authors leave the reason open.

## Use in this repo

- **Does the gap apply to single native neurons? The argument does, and the numbers do not.** The paper has a simple example in which every coordinate decodes the reward and only one affects the output. That is the risk of reading a neuron's role from when it fires. But a pole has no direction to choose. For a constant push on one neuron, the first-order effect is that neuron's component of the gradient. The size of the gap for neurons must be measured.
- **The repo has a first-order estimate for neurons already.** `openinterpretability/scans/pole_effects.py` estimates each pole's mean-ablation effect on the loss from one backward pass per batch. On 60 poles per model, its Spearman correlation with the exact effect is 0.97 on GPT-2 small and 0.85 on Qwen2.5-0.5B (`docs/analyses/pole-effects.md`). The edit and the outcome differ from the paper's, but the approximation is the same kind. #4015 asks when it fails.
- **Our own gap between reading and steering is in the probe comparison.** `docs/analyses/probe-comparison.md` steers along three directions at one norm, with three random directions as the control. On Qwen, the logistic and mass-mean probes both separate the concept almost perfectly. Projecting the logistic direction out leaves 0.88 to 0.98 of the downstream gap. On Qwen, the pole's write does little more than a random direction.
- **Our mass-mean direction does steer, unlike the paper's.** Projecting it out leaves 0.08 to 0.22 of the gap on three of the four Qwen rows. The two results do not conflict. Our outcome is a concept on the same token and the next token after it. The paper's is the success of a whole completion. So the paper is no reason to distrust every mean difference.
- **A gradient direction is missing from that table.** Without one, the table can't say how far each direction is from the best local edit of that size. It also can't predict an effect before it steers. #10008 adds it.
- **What the paper controls for at the same push size.** It has a random direction, the reversed gradient and the half-sample noise direction, all by one norm rule. Our steering samples have no such control (#5069). The noise result also says that an isotropic random direction is an easy control to beat. That supports the covariance-matched control (#9231) and a push at matched KL (#8840).
- **Evidence for the fix campaign (#5220), not a design.** Three results bear on it:
  - One vector, with no weight update, recovers half of a LoRA's gain on the paper's tasks. No model there is as small as Pythia-70m, and no test changes one fact.
  - For the one-step vector, random heads did as well as or better than the chosen heads on several cells. On the coding tasks, the chosen heads were better. So a gain at a site does not show that the site was the right one. A fix needs the random-site arm that #5220 plans.
  - The gate cut drift on general text, but the gated IFEval vector still cost 32 points on JSON and 50 on GSM8K. A fix must be tested on near tasks, not only on general text.
- **The two skills need no change.** `sparse-probing-search` finds neurons that predict a concept. It already calls the concept a prior and sends each neuron to a full audit. `neuron-steering-tests` already limits a missing steering effect to the causal claim. The paper supports both rules and adds none for a neuron.
- **No question for the maintainer.** The decision rule does not change.
- **Related pages.** [`representation-engineering.md`](representation-engineering.md) has an earlier case where the best-correlating direction steered least. [`inference-time-intervention.md`](inference-time-intervention.md) and [`contrastive-activation-addition.md`](contrastive-activation-addition.md) review two of the baselines. [`rl-post-training-is-steering.md`](rl-post-training-is-steering.md) also finds that a fixed vector recovers much of a fine-tune's gain. #5811 will review a paper that asks whether probing and steering favour the same directions.
