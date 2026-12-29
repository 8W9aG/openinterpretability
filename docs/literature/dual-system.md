# Decoupling Knowledge and Reasoning in LLMs

## Citation

Mutian Yang, Jiandong Gao and Ji Wu (Tsinghua University).
[Decoupling Knowledge and Reasoning in LLMs: An Exploration Using Cognitive Dual-System Theory](https://arxiv.org/abs/2507.18178v1), 24 July 2025.
Preprint, no venue given. The authors acknowledge the Noncommunicable Chronic Diseases National Science and Technology Major Project, grant 2023ZD0506501.
They provide [code](https://github.com/yangmutian/decoupling/tree/b43473cd98a25eb32941ac7681a0a15f285f6689) and [questions](https://github.com/yangmutian/decoupling/tree/main/data/input).

## Status

**Not applicable.** The comparison tells us which questions benefit from a longer answer. It cannot assign a neuron to a functional family.

## Read

On 28 December 2026 a model subagent read the abstract and [PDF](https://arxiv.org/pdf/2507.18178v1) text for sections 1–6 and appendices A–H.
It sampled the domain tables in F.1 and checked the inference and evaluation scripts. No section came from a summary.
We did not inspect the figure images or run the code.

## Summary

**Claim.** The authors attribute direct answers to knowledge retrieval and the change with step-by-step reasoning to an adjustment.
They place retrieval in lower layers and adjustment in higher layers.

**Method.** The authors test 15 models from 1B to 70B parameters across Qwen, QwQ, LLaMA, Gemma, GLM and Phi.
They compare two prompts at temperature zero on 14,042 MMLU questions, 2,985 MathQA questions and 1,273 MedQA questions.
They randomly remove one wrong option from each MathQA item.
They check direct answers against the key and use GLM-4-PLUS to judge longer answers.
A correction turns a wrong choice into a right one. Overthinking turns a right choice into a wrong one.
The difference between these counts divided by all questions gives the accuracy gain.

**Findings.** The authors report these results.

| Setting | Result |
| --- | --- |
| Qwen 1.5B, MMLU, Table 1 | Accuracy fell from 53.9% to 50.0%. Corrections covered 13.8% of questions and overthinking covered 17.7%. |
| Qwen 7B and 32B, MMLU, Table 1 | Direct accuracy rose from 67.8% to 79.5% with size. The reported gain from reasoning fell from 4.0 to 1.5 percentage points. |
| LLaMA 1B to 70B, MMLU, Table 1 | Among initially correct answers, 52.6% versus 7.2% became wrong. Among initial errors, 29.4% versus 38.1% became correct. |
| Across models, section 3.3 | Gains ranged from 20.9 to 40.2 points on MathQA and from −8.5 to 14.3 points on MedQA. |
| Qwen 7B and LLaMA 8B, Figure 4 | Centered kernel alignment between prompts stayed level early and fell later for both layer outputs and attention. |

## Where the claims go beyond the evidence

**The second prompt never sees the first answer.** Equation 2 conditions the slow answer on the fast one.
The [prompt builder](https://github.com/yangmutian/decoupling/blob/b43473cd98a25eb32941ac7681a0a15f285f6689/code/infer.py#L44-L60) starts each run from the question.
A model could solve a problem from scratch on its second run. The two scoring methods also give answer format a role in the comparison.

**The layer comparison precedes the explanation.** Appendix H measures question tokens only. Those tokens still follow different instructions.
A decline in similarity can reflect sensitivity to instructions. The paper gives no control with equivalent instructions in different words or random layer interventions.

**Two checks disagree.** Table 1 gives QwQ 32B a gain of 7.9 points. Its correction and overthinking shares both read 10.0%, which implies zero gain.
The abstract and section 3.4 give retrieval the larger benefit from scale. Section 5 gives reasoning the larger benefit.

**Scope and uncertainty.** The authors flag multiple choice, the lack of models above 100B and the simplified account of cognition.
I found no seed for option removal, uncertainty intervals or correction for multiple domain comparisons.

## Use in this repo

**Depth gives different clues across models.** Our [reasoning study](../../papers/reasoning-core/README.md) assigns families from explanations for 1,107 neuron poles.
In Pythia-70m, encyclopedic poles account for 103 of 120 early poles and 67 of 121 late poles. GPT-2 small shows little evidence of a depth difference (p = 0.40).
The paper compares whole layers in two other models. We keep the explanation as the basis for each label.

**A late change can involve many circuits.** Our study takes the 50 components with the largest absolute attribution per prompt.
Across 24 reasoning prompts, GPT-2 small recruited 444 distinct components, against 381 across 24 factual prompts.
Different problems can recruit different units at the same depth. As in the [Cale review](cale-reasoning-core.md), the layer result leaves the size of a shared core open.

**A change of answer cannot choose a intervention.** Our [Pythia copy study](../analyses/knowledge-reasoning-split.md) used direct recall and two internal tests to classify failures.
Choosing a intervention by class corrected 85.9% of held-out failures. Combining interventions without the class corrected 97.9%.
Even with internal evidence, those labels gave poor guidance on this task. We would need a direct intervention comparison before using prompt differences that way.
