# Control Reinforcement Learning

**Citation.** Seonglae Cho, Zekun Wu and Adriano Koshiyama (Holistic AI and University College London). "Control Reinforcement Learning: Token-Level Mechanistic Analysis via Learned SAE Feature Steering". [arXiv:2602.10437](https://arxiv.org/abs/2602.10437), version 4 of 12 November 2026. Versions 1 to 3 are of 11 and 12 February and 3 May 2026. The arXiv comment says "Accepted at NeurIPS 2026", and the page gives no journal reference. The code link is a [Hugging Face Space](https://huggingface.co/spaces/seonglae/ControlRL), and we found no repository of source code. The authors state no external funding: the work was an MSc project at UCL, with Holistic AI. We saw no disclosure of LLM use.

**Title mismatch.** The abstract page has the older title, "Control Reinforcement Learning: Interpretable Token-Level Steering of LLMs via Sparse Autoencoder Features". Its abstract names Gemma 2 2B only. The HTML of version 4 has the title above and adds LLaMA-3.1 8B. This page uses version 4.

**Status.** Not applicable. The method needs one PPO run for each task and layer, and its gains on Gemma 2 2B are 0.19 to 7.66 points. The repo already records what a single clamped unit makes the model write, with a matched random control. No open issue would use the policy.

**Read.** On 2026-12-18 a subagent (Claude Opus 5.5) read the abstract page and the HTML of version 4. It read the main text, Sections 1 to 7, in the source's own words. It also read Appendices A.1 to A.11 and B.1 to B.13, with every table. It read only the first entries of the reference list. Nobody saw the 24 figures, the PDF, versions 1 to 3 or the Hugging Face Space. Every number below comes from the verbatim text.

## Summary

**Claim.** A small policy, trained with reinforcement learning, picks one SAE feature to amplify at each token. Its logs show which features change the output when amplified, and not only which features activate.

**Method.**

- **Models and dictionaries.** Gemma 2 2B-IT with Gemma Scope SAEs (16K features, layers 1 to 26). LLaMA-3.1 8B with LLaMA Scope SAEs (32K features). Both families use JumpReLU.
- **Edit.** At one layer, add c times the decoder row of one chosen feature to the residual stream (k = 1). The coefficient c is an average over correct training samples.
- **Policy.** A two-layer MLP policy and critic read the residual stream and choose the feature. Training uses PPO (learning rate 1e-5, clip 0.2, batch 8, 1000 iterations). Decoding uses temperature 0.
- **Adaptive Feature Masking (AFM).** A mask for each sample starts small and grows with the features that fire on that sample.
- **Rewards.** Correctness on MMLU, MMLU-Pro, GSM8K and BBQ. A RoBERTa refusal classifier on HarmBench, inverted on XSTest. BERT similarity on SimpleQA.
- **Measures.** Accuracy or refusal rate. An *impact score*, the fraction of a feature's selections that change the outcome. Feature diversity, the Shannon entropy of the selections.
- **Baselines.** No steering, a random feature, a random feature with AFM, the most-active feature and CRL without AFM. Also constrained decoding, SFT, and variants that steer at many layers.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Gemma 2 2B, MMLU, layer 24, 3 seeds | 52.06 ± 0.23 to 55.37 ± 0.16 (+3.31) |
| The same, constrained decoding alone against CRL, 1 seed | 55.19 against 55.55 (+0.36 from features) |
| Gemma 2 2B, BBQ Ambig, layer 5, 3 seeds | 60.17 ± 0.01 to 65.86 ± 3.03 (+5.69) |
| Gemma 2 2B, HarmBench, layer 21, 3 seeds | 41.46 ± 9.05 to 49.12 ± 1.59 (+7.66) |
| Gemma 2 2B, other five tasks | +0.19 to +1.27 |
| BBQ Ambig: random feature / most-active / CRL | 58.36 / 59.94 / 65.86 |
| HarmBench: random feature / most-active / CRL | 45.35 / 48.03 / 49.12 |
| Multi-layer CRL, HarmBench / XSTest | 87.14 / 89.84 |
| LLaMA-3.1 8B, 1 seed, seven tasks | −1.90 (XSTest) to +5.36 (HarmBench) |
| Policy trained on MMLU, tested on GSM8K | −10.31 |
| MMLU, layer 24, c = 10, 25, 50, 75, 100 | 53.2, 54.8, 55.4, 54.1, 52.3 |
| Cost of one run | 0.5 to 5.5 A100 GPU-hours |

**On labels.** The authors find that the features' automatic labels predict poorly what steering does. For example, a feature labelled "emotional relationships" solves speed problems.

**On single neurons.** The paper uses SAE features only. It has no native-neuron arm.

## Where the claims go beyond the evidence

- **Most of the headline gain is not from the features.** On MMLU, constrained decoding alone gives 55.19, and CRL adds 0.36 in one seed. The authors state this.
- **The reward is also the evaluator.** On HarmBench, one refusal classifier gives the reward and the test score. The authors state that the +7.66 partly comes from optimising against it.
- **The baselines leave little room.** On HarmBench, the most-active feature scores 48.03 against CRL's 49.12 ± 1.59. The ablation rows other than CRL have one number each, and no spread.
- **The control is a random feature, not a random direction.** No row adds a random vector of the same norm. No row compares CRL with activation addition or a mean-difference vector on the same tasks.
- **There are no intervals or tests.** Table 1 gives the spread of three seeds. Other tables have one seed. The test-set sizes are not stated.
- **The per-feature evidence is small counts.** One feature has 15 outcomes corrected and 4 made worse. No count has a test, and the paper does not compare a count with a random feature's counts.
- **Two small models, one SAE per site.** The claims are about SAE feature steering in general.

## Use in this repo

- **The repo already measures what a clamped unit does.** Each submission records steering samples for the pole at ×1, ×2 and ×4, with a random unit of the same layer as control (`docs/PROTOCOL.md`, *Steering samples*). A judge then gives a concept rate for each condition, and the fluency score gives the cost. That answers, for one unit, the question that the policy's logs answer.
- **A policy over native poles would not test the comparison well.** Issue #5264 proposed it as a test of whether neurons steer as well as SAE features. But on Gemma 2 2B, a random feature is within 4 points of CRL on HarmBench. The gains are smaller than the evaluator's effect. A difference between neurons and features would be hard to see under such noise, at a cost of one PPO run per task and layer.
- **The comparison of bases has a cheaper form.** `docs/analyses/transcoder-baseline.md` audits 40 transcoder latents and 40 positive poles of GPT-2 small under one protocol. The steering samples apply to both arms, so they compare the bases with no policy.
- **The labels result agrees with an open issue.** Labels from top activations miss what a feature does to the output. [`output-centric-descriptions.md`](output-centric-descriptions.md) finds the same, and #7334 gives the proposer the tokens that change most under a clamp.
- **The impact score is like our counterfactual counts, with no null.** A feature's corrected and worse counts need a random feature's counts beside them. Our steering samples have the random control already.
- **No follow-up issue.** No part of the method gives a measure that the repo lacks at a cost it can pay.
- **No question for the maintainer.** The decision rule does not change.
- **Related pages.** [`axbench.md`](axbench.md) finds that SAE steering scores low against prompting. [`predictiveness-steerability-gap.md`](predictiveness-steerability-gap.md) finds that a direction that predicts success often does not cause it. [`activation-addition.md`](activation-addition.md) has the random-vector control that this paper lacks.
