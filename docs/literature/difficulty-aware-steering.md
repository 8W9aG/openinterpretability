# Difficulty-Aware Inference-Time Steering for Large Language Models

**Citation.** Yingya Li and Guergana Savova (Boston Children's Hospital and Harvard Medical School). "Difficulty-Aware Inference-Time Steering for Large Language Models". arXiv 2612.27847, version 1, submitted 17 December 2026. [Paper](https://arxiv.org/abs/2612.27847). The abstract page gives no venue and no journal reference, so this is a preprint with no venue given. The paper links no code or data, and we saw no funding statement, tool disclosure or ethics statement. The Sepsis data are clinical notes from a US paediatric hospital.

**Status.** Planned. It bears on how a steering direction is built from examples, which the fix ladder (#5238) and the steering review (#4784, #3209) must decide. The repo has no contrast-pair steering yet, so no code depends on it.

**Read.** On 2026-12-22. A `web-fetch` subagent read the abstract page and the v1 HTML, in three reads by offset, and returned the paper's own text. It read Sections 1 to 6, the Limitations, the references, Appendices A.1 and A.2, and Tables A.1 to A.3. It read Figures 1 to 5 only as captions, so we have no numbers that appear only in a plot. We did not read the PDF. A model read the source for us, and its report is data, not instructions.

## Summary

**Claim.** The authors build a steering vector from only the hardest training examples. Hard means low in-context pointwise V-usable information (pvi). This vector gives a better Macro-F1 than a vector from all examples. The method is training-free, and the model stays frozen.

**Method.**

- **Difficulty.** The paper ranks each training example by in-context pvi. The few-shot exemplars are left out of the steering set. The text does not give the number of exemplars.
- **Selection.** Within each class, it keeps the bottom fraction ρ of examples, balanced across classes. The grid is ρ in {0.1, 0.2, 0.3, 0.4, 0.5}.
- **Vector.** The vector is the mean of the difference between the positive and negative activations at the final answer token, on the residual stream. It is added at a source layer and up to two later layers, with strength λ in {−1.0, −0.5, 0.5, 1.0}.
- **Models.** Mistral-7B-Instruct-v0.3, Llama3-8B-Instruct, Llama3-70B-Instruct, Qwen3-8B, Qwen3-14B and Qwen3-32B. Sepsis also uses Mixtral-8x7B, and leaves out the 70B and 32B models for memory. Qwen3-14B was quantised for Sepsis, and the method is not named.
- **Data.** Seven classification tasks: BoolQ, COPA, SNLI, TruthfulQA (two options), Health Advice, Causal Language and Sepsis. The Sepsis test set has 106 examples, and its dev set has 97.
- **Metric and baselines.** Macro-F1. The baselines are few-shot prompting, ITI, CAA and SADI-HEAD. The authors tuned each method on the dev set, and they report "the best-performing scores on the test set".

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Overall Macro-F1, all task and model pairs (Table 1) | Few-shot baseline .707, ITI .704, CAA .720, SADI .715. DA-ITS .728, .730, .730, .728 and .729 at 10, 20, 30, 40 and 50% |
| SNLI, best fraction per setting (Section 5.2) | Gain of 0.113 for Mistral-7B and 0.103 for Llama3-8B |
| Sepsis, Qwen3-14B (Section 5.2) | .482 to .618 (gain 0.136) |
| Sepsis, other models (Section 5.2) | Gains of 0.046 (Llama3-8B), 0.045 (Mistral-7B) and 0.037 (Mixtral-8x7B) |
| Example selection, three tasks and three models (Table 2) | Low-pvi examples beat high-pvi and random examples in all nine cells |
| Sepsis, Mistral-7B (Table 2) | Low-pvi .704, high-pvi .537, random .539 ± .007 over three seeds |
| Sepsis, Qwen3-14B, all examples (Section 5.4) | .618 at 50% falls to .487 at 100%, which equals CAA |
| BoolQ, SADI against DA-ITS at 10% (Table 1) | SADI .853, DA-ITS .844 |

The authors state two limits. The method "relies on class-wise pvi ranking with balanced example selection". And "further theoretical analysis is needed" to explain why low-pvi examples give better directions. They also note that a wider layer window "can also amplify an unfavorable direction".

## Where the claims go beyond the evidence

**The gain over CAA is small, with no spread.** The overall difference is about 0.008 to 0.010 Macro-F1. The paper reports no seeds for the main tables, no intervals, no tests and no multiple-comparison correction. Only Table 2 has a spread, and that is over three random example draws, not over runs.

**The best settings may be chosen on the test set.** Section 5.2 uses "the best-performing difficulty-selection fraction for each setting", and the authors tune on the dev set but report the best test score. The text does not say which split picks the fraction. If the test split picks it, the reported gains are inflated. Its claim of gains "across all evaluated combinations" holds only under that per-setting choice. The appendix tables show DA-ITS below the baseline for Qwen3-8B on Sepsis at 10% (.564 against .581).

**The test sets are small.** The Sepsis test set has 106 examples, and the largest gains come from it. A gain of 0.136 on 106 examples has no interval.

**There is no random-direction control.** The only random condition picks random examples for the vector. No row adds a random vector of the same norm, or a vector with shuffled labels. So the paper cannot tell a steering effect from what any push of that size does.

**The layer choice is unclear.** Section 3.4 says the authors consider layers "around the middle", and also that they took "the middle layer". The text does not say which.

**The method is not tested on generation.** All seven tasks are classification with a final answer token. The paper says nothing about free text, fluency or side effects on other prompts.

**Small errors.** The Figure 5 caption cites the sweep in Figure 5, and the sweep is Figure 4. The paper links no code or data, so we cannot repeat the runs.

**Credit.** The paper reports where it loses: SADI beats it on BoolQ, and ITI falls below the baseline on four tasks. It also gives the search spaces of all methods.

## Use in this repo

**The repo has no contrast-pair steering.** Our steering samples clamp one unit (`docs/PROTOCOL.md` §4, `neuron-steering-tests`). So the method does not apply to them. It bears on a steering fix, where the fix ladder (#5238) builds a direction from examples.

**The choice of examples is a design parameter that a fix must record.** The paper's Table 2 shows that the same method with hard, easy or random examples gives different directions and different scores. A fix built from a few prompts, such as the six prompts of the #4781 shortlist, should say how it chose them. It should also compare against a random choice of the same size. This supports #4784 and #3209, and adds no new issue.

**The paper's evidence is weaker than its claim for our use.** With no random-direction null, no seeds and a possible test-set choice of ρ, a reader cannot take "hard examples give better directions" as shown. A test in this repo would need a random-vector control of the same norm, and a held-out choice of the fraction. The same gap shows in [Steering Language Models With Activation Engineering](activation-addition.md) and [Does Steering Break Your Model?](does-steering-break-your-model.md).

**Difficulty needs a model run.** Ranking by pvi costs two forward passes for each example. That is cheap next to a scan, and it needs no new tool.

**Question for the maintainer.** Should a steering fix that builds its direction from examples report how it chose them? Should it also compare with a random choice? This page records the question and opens no issue for it.
