# Did Your LLM Really Forget? Measuring Factual Recall During LLM Post-Training

**Citation.** Thomas De Min, Dawid J. Kopiczko, Stéphane Lathuilière, Elisa Ricci, Massimiliano Mancini and Yuki M. Asano. De Min, Ricci and Mancini work at the University of Trento. Ricci also lists Fondazione Bruno Kessler. Kopiczko and Asano list the University of Technology Nuremberg. Lathuilière lists Inria, Université Grenoble Alpes, CNRS and LJK.
[arXiv 2612.38888v1](https://arxiv.org/abs/2612.38888v1), 23 December 2026. The [PDF](https://arxiv.org/pdf/2612.38888v1) names ICLR 2027.
[Code](https://github.com/tdemin16/Measuring-Factual-Knowledge-Forgetting) and [data](https://github.com/tdemin16/Measuring-Factual-Knowledge-Forgetting/tree/main/data).
The authors acknowledge CINECA, NHR@FAU, ELIAS, ELLIOT and NextGeneration EU. They used vLLM for generation and GPT-5.6 Luna to check answer labels.

**Status.** Planned. [#15705](https://github.com/8W9aG/openinterpretability/issues/15705) asks which drops in explanation scores repeat on fresh prompts.

**Read.** On 2026-12-25 a model read the abstract and extracts from the PDF text of sections 1–6, the disclosures and appendices A–E.
No section came only as a summary. We did not inspect the figure images, every proof step or every example.

## Summary

**Claim.** Average accuracy can stay steady while the chance of recalling a particular fact changes. Even a constant chance can produce a run of failures between successes.

**Method.** The authors test 3,311 questions from EntityQuestions, SimpleQA Verified and Incompressible Knowledge Probes (IKP).
They follow Olmo-3-7B through 24 checkpoints, SmolLM3-3B through 15 and K2-Horizon-7B through 16. SmolLM3 includes long-context training.
They score exact matches among 128 answers per question and checkpoint. One answer uses greedy decoding. The rest use temperature 1 with fixed seeds.

They pool each question's answers across checkpoints to estimate one success probability.
They simulate 10,000 trajectories with independent binomial counts at that probability.
They compare two measures with this null. One measures the root mean square change between adjacent recall rates.
The other counts questions with a success, a stretch of zero successes and another success.
Appendix C.8 also finds events on half the answers and checks the drop against both neighbors on the other half across 20 splits.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Adjacent changes at 128 answers (Table 3) | All nine comparisons exceed the null. SmolLM3 on IKP gives 10.9% against 3.06%. K2 on SimpleQA Verified gives 1.72% against 1.36%. |
| Disappearance and return at the same budget (Table 4) | Only four comparisons show a significant excess. Olmo on IKP gives 46.3% against 41.4%. K2 on SimpleQA Verified gives 22.6% against 26.0%. |
| Individual drops against both neighbors (Table 8) | 43 of 6,633 events pass the Benjamini–Hochberg test at 5% within each model and dataset pair. |
| Increase only the final answer budget after an apparent loss (section 4.3) | Twice the budget reverses 27.3% of decisions on average. Four times reverses 47.7%. |
| At least one bit of loss with 1,024 answers per endpoint (section 5) | The lower bound clears this level for 182 facts on Olmo, 267 on SmolLM3 and 185 on Qwen3.5-35B-A3B. |

One bit means that the recall probability fell by at least half. The authors bound the base probability from below and the final probability from above.
They use one-sided Clopper–Pearson limits with 2.5% error each and take the base-two logarithm of the ratio.

## Where the claims go beyond the evidence

**Few discoveries leave many events unresolved.** Appendix C reports that 96.5% of events lack enough neighboring successes even before correction.
The other events that fail the test could also include real drops. The bit guarantee applies to one fact at a time.

**The prompt limits what recall measures.** Another answer format can hide a valid answer.
In appendix C.1 the judge disputes 3.4% of 1,000 random negatives. For losses of at least one bit at 128 draws, it disputes 13.1% of 1,000 final negatives.
The authors also flag the greedy answer in appendix A.3. It breaks the assumption that all draws follow the same distribution.

## Use in this repo

**One prompt can change a verdict.** The [neuron development study](../../papers/neuron-development/README.md) follows 86 explanations across 20 Pythia-70m checkpoints.
A pass needs 16 of 20 hard negatives and 6 of 10 positives. Of 23 failures among the 13 explanations that dip after step 16,000, 13 miss by one prompt.
A second set fails five explanations at the final step. Among the other eight, it repeats 11 of 16 intermediate failures (Table 4).

**Check the size of the drop separately from the verdict.** For #15705, use the original prompts to choose dips. Freeze each explanation and draw fresh sets with the same reviewer.
Score each set at the dip and both neighbors. For each set, subtract each neighboring score from the dip score, separately for specificity and sensitivity.
Report intervals across sets for each paired difference alongside the fraction of sets that cross the gate.
A consistent drop can stay above the gate. A small drop near the gate can flip the verdict.

**Keep the pairing.** A fixed prompt gives the same activation on a deterministic rerun. Fresh sets measure sensitivity to prompt choice.
Keep even sets that fail at the final checkpoint. Selecting them for a final pass would favor apparent recovery.
The paper samples new answers at each checkpoint. Its independent binomial counts and bit bound cannot establish that a neuron lost a function.
