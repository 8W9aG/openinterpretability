# Specific or Generic? Localising Order Effects in LLM Judgements

**Citation.** Sagar Uprety is at University College London, and Amit Kumar Jaiswal at the Indian Institute of Technology (BHU). Prayag Tiwari is at Halmstad University, Haiming Liu at the University of Southampton, and Dawei Song at The Open University. "Specific or Generic? Localising Order Effects in LLM Judgements Across Two Cognitive Paradigms". arXiv:2612.29082, v1 of 17 December 2026, cs.AI with cs.CL. [Paper](https://arxiv.org/abs/2612.29082), [code, stimuli and result files](https://github.com/sagaruprety/llm-order-effects-localisation). The arXiv comment says "Accepted at Findings of EACL", with no year. The paper states no funding. Its acknowledgements say that AI assistants helped to revise the text and to make the figures from the results.

**Status.** Done. #14907 measured a condition control on the answer experiments' route patching (`papers/patching-condition-null/`). No route reached half the corrupted change, but one route carries a kept prompt's own difference as fully as the corrupted one's. #14921 follows it up. The control is in the `interpretability-illusions-review` checklist.

**Read.** On 2026-12-19 a subagent (Claude) read the abstract page and the v1 HTML. It read the title through Section 8, the Limitations, Tables 1 to 7, the figure captions, Appendix A, Appendix B.1 and part of B.2 verbatim. The rest of B.2, Appendices B.3 to E and Tables 8 to 12 came back only as a summary. It saw no figure image, and it did not open the code repository. The reader of this page was a model (Claude Opus 5.5), through that subagent's report.

## Summary

**Claim.** An intervention that seems to localise an order effect can respond as strongly in a control condition, where theory predicts no effect. So a localisation needs a control in which the answer should be nothing. Without one, a generic effect of the order looks like a specific mechanism.

**Method.**

- **Models:** Llama-3.1-8B-Instruct, Gemma-3-4B-it, Qwen3-8B in bfloat16, and Gemma-3-12B-it in 4-bit.
- **Rating:** the expected rating E[r] over the next-token distribution after a JSON scaffold, with no sampling. A two-token rating gets one more forward pass.
- **Similarity paradigm:** 21 country pairs from Tversky and Gati (1978), in both orders, under two templates. The prominent country should be the referent. The control is 10 equal-prominence pairs that the authors added, such as Norway and Sweden, where the contrast model predicts no asymmetry.
- **Jury paradigm:** McKenzie et al. (2002), as Trueblood and Busemeyer (2011) re-analysed it, in six conditions. The control replaces the defence with a neutral fact that has no bearing on guilt.
- **Logit lens:** the final token's residual stream at each layer, through the model's own final norm and unembedding, restricted to the rating tokens.
- **Activation patching:** the residual stream at layer L of the order-1 run goes into the order-2 run. Recovery is a normalised L1 distance between rating distributions. Separation is the median recovery on prominence pairs minus that on control pairs, over 30–90% of the depth.
- **Steering (jury):** the difference of residual streams between strong and weak prosecution, scaled by α. The same vector goes into the neutral-item control, and a random direction of the same norm gives a floor.
- **Statistics:** two-sided Wilcoxon signed-rank tests across pairs, with no correction for multiple comparisons. The jury task has one point per condition, with no test, as in the human study.

**Findings, as the source reports them.**

| Result | Setting |
| --- | --- |
| Δ = −1.61, p = .006, and control Δc = +0.04, p = .77 | Qwen3-8B, similarity, 21 prominence and 10 control pairs (Table 1). The only significant asymmetry in the human direction |
| Δ = +0.66, p = .038 | Llama-3.1-8B, the same task. Significant, but against the human direction |
| No model shows a significant asymmetry on the controls | All four models, similarity |
| Recovery crosses 0.50 at L15 of 32 (47% depth), with control recovery 0.57 there | Llama-3.1-8B, similarity patching (Table 5). The authors call it "a single line drawn twice" |
| Recovery crosses 0.50 at 97% and 100% depth, with controls at 0.79 and 1.00 | Gemma-3-4B and Qwen3-8B, similarity patching. No mid-network localisation |
| One model of four shows the human jury reversal, and in the opposite direction | Qwen3-8B, Table 2 |
| The neutral item gives +2.23 of a +2.28 defence effect, about 98% | Gemma-3-4B, after strong prosecution (Table 3) |
| A neutral-item control and a measurement correction remove two of three apparent jury reversals | Discussion |
| Steering: defence arm 0.72, neutral control 0.87, "generic" | Llama-3.1-8B, jury (Table 7) |
| Steering: defence arm 0.94, neutral control 0.00, "specific" | Gemma-3-4B, jury |
| Steering: defence arm 0.49, matched by the random direction at α = 4, "noise" | Qwen3-8B, jury |
| Patching KL stays at floating-point noise, so the intervention "did nothing" | Gemma-3-12B, jury recency contrast (Table 6) |

## Where the claims go beyond the evidence

- **Small samples with no correction.** There are 21 test pairs and 10 control pairs, and many uncorrected tests. The authors say this themselves: the control "is not a sensitive instrument", so a null there is weak evidence of specificity.
- **A text that disagrees with its table.** Table 4 gives Llama a mean separation of +0.038 with p = .012. Section 6.1 says that no condition passes. The paper does not reconcile the two.
- **A reversal count that the tables don't show.** Section 5.2 says that three models seemed to show the jury reversal before the correction. Table 2 shows the numbers after it, so the "three" can't be checked from the tables.
- **A positive result in an appendix.** Appendix A.1 says that Gemma-3-4B on a difference task is the one condition where patching separates prominence from control pairs. The main text leads with the null.
- **One quantised model.** Gemma-3-12B runs in 4-bit. The authors say that they can't separate its null from the quantisation, and ask for a bf16 replication.
- **No random baseline for patching.** Only steering has a random-direction floor. The patching results rest on the condition control alone.
- **One jury case.** The jury task uses one fictional case and one defence item, and only two of its conditions can be patched.

## Use in this repo

- **The paper's point is a condition null, not a unit null.** The repo's nulls compare the claimed units with other units on the same inputs. The paper's control keeps the units and changes the inputs to a contrast where the effect should be absent. These are different tests, and the repo has the first kind only.
- **What the repo already has: unit nulls.** A neuron pole's causal metrics rank it against same-layer neurons whose strength changes as much between the pair (`activation-patching-practice` skill). An answer experiment gates on `beats_null` and `patching_null`, against 8 random unit sets (`docs/PROTOCOL.md`, *Answer experiments*). Llama's "line drawn twice" would pass a unit null if the random sets moved less, so a unit null doesn't catch it.
- **What the repo has that is close to a condition control.** The neuron reviewer writes hard negatives: inputs that should leave the pole inactive. An answer claim has `kept` counterfactuals, which should leave the answer as it is. Both are behavioural checks. Neither asks whether the *patching* effect is absent on a contrast where the claim predicts none.
- **Where the gap matters.** The answer gate `patching` patches the route from each corrupted prompt into the clean run. Suppose the route moves the answer as much when patched from a `kept` counterfactual. Then the route carries the difference between any two prompts, not the claimed source. #14907 measures this on the VERIFIED answer records, with no gate change.
- **Checklist change.** The `interpretability-illusions-review` skill's *Checklist when judging* should ask for a condition control on a patching result. #14907 holds the text of that item. `REVIEWER_METHOD` is for writing probes, so it needs no change.
- **#3575, agent-prompt order effects.** The paper pairs each test with a control in which theory predicts no order effect. The split-ballot tests in #3575 can do the same. They can shuffle a section whose order should not matter, and compare that with the shuffle of the top examples. A comment on #3575 says this.
- **Question for the maintainer.** If #14907 finds routes that move the answer as much from a `kept` prompt, should the answer rule gate on a condition null? That changes the decision rule, so it needs an `ANSWER_PROTOCOL_VERSION` bump (`docs/PROTOCOL.md` §6). This page records the question, and #14907 gives the data for it.
