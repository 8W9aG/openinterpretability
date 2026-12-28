# A Self-versus-Peer Test of Pre-generation Probes

**Citation.** Seungjae Ryan Lee (independent).
[A Self-versus-Peer Test of Pre-generation Probes in the AIMO Interpretability Challenge](https://arxiv.org/abs/2612.40550v1).
NeurIPS 2026 AIMO Interpretability Challenge workshop, version 1, 24 December 2026.
Table 2 pins the [DPO](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B-Completions-DPO),
[SFT](https://huggingface.co/datasets/allenai/Dolci-Think-RL-7B-Completions-SFT) and
[Skywork](https://huggingface.co/datasets/Skywork/Skywork-OR1-RL-Data) data.
Appendix C describes scripts in a supplement. I found no direct code link or funding statement.
Claude agents helped with research questions, literature, code, tests, experiments, writing, blind ratings and review.
Qwen3.5-4B wrote distractors and rephrasings.

**Status.** Not applicable. Our sparse probes predict properties of text. The peer control tests whether a model has an advantage in predicting its own answers.

**Read.** On 28 December 2026 a web agent retrieved the [PDF](https://arxiv.org/pdf/2612.40550v1).
We had the original text of all sections, appendices A–D, tables, captions and references. No section came only as a summary.
I checked the methods and tables. I did not read values from plots or run the supplement.

## Summary

**Claim.** Before generation, a peer model can predict much of what a model's own states tell us about success on maths problems.

**Method.** Lee matched 8,000 problems across two training sets. The outcomes come from Olmo-3-7B-Think-DPO and DeepSeek-R1-Distill-Qwen-7B.
Within each training fold, a regression predicts one parent's smoothed log odds of success from solve rates in the other family.
The target is the observed value minus that prediction.

Lee then fits two ridge probes to the same target. One reads Olmo-3-7B-Think and the other reads Skywork-OR1-Math-7B.
Each joins middle and final block states at the last prompt token. Text baselines use TF-IDF and a sentence encoder.
Five folds leave 6,400 training problems per fold. Lee subtracts the peer's Spearman correlation from the corresponding family's correlation on held-out predictions.
A paired bootstrap samples problems. The equivalence test requires the whole 95% interval to fall within ±0.03.

**Findings.** Tables 1, 3 and 4 give the correlations and gaps. Lee computes gaps before rounding.

| Setting | Result |
| --- | --- |
| Olmo target, own family vs peer | 0.352 vs 0.346, gap 0.006 [−0.009, 0.020] |
| R1 target, own family vs peer | 0.314 vs 0.302, gap 0.013 [−0.001, 0.027] |
| Parent states instead, Olmo and R1 | Gaps 0.002 and 0.009 |
| Ten training problems, mean gap across targets | 0.003 [0.0004, 0.007] |
| Signal in one direction, ten replicates | Mean gap 0.025 [0.011, 0.040] |
| Skywork robustness, 150 problems, first and second draws | Gaps 0.075 [−0.061, 0.214] and −0.217 [−0.339, −0.098] |

**Difficulty alone.** Appendix A simulates one common difficulty factor. Across three simulations the median probe correlations average 0.005 and 0.032.
The same features yield 0.295 and 0.255 on real targets.

**Sampling noise.** Appendix B keeps 139 problems where variants preserve the answer.
At the higher generation cap, 15 of 139 problems meet the criterion for a loss of robustness.
That share of 10.8% falls inside the noise model's 95% interval of 7.2% to 16.5%.

## Where the claims go beyond the evidence

**Shared information has several sources.** Lee acknowledges that one difficulty factor cannot capture every pattern common to both families.
Sampling settings differ across datasets. Four of seven reasoning models share Qwen ancestry. A small gap cannot identify which cues the probes use.

**Averages hide direction.** With 100 training problems, Table 4 gives a mean gap of 0.013.
Olmo gains 0.043 while R1 loses 0.017. The mean meets the equivalence rule even though the Olmo interval [0.035, 0.050] lies entirely above it.
Lee gives no numeric seeds or joint correction for these comparisons.

**Correctness and robustness differ.** Lee flags the small direct test. Neither robustness interval establishes equivalence.
The second favours the peer. Neither draw tests what the models know later in a solution.

## Use in this repo

**What a peer controls.** For a question about success, use peer solve rates on the same prompts to estimate shared difficulty within training folds.
Then compare both probes against the same residual on the same held-out problems.
A tie means the peer matches the prediction within the chosen tolerance. It cannot show that difficulty explains all the signal.

**Why keep the two sources.** Our [probe comparison](../analyses/probe-comparison.md) trains on 500 Pile documents and tests on 500 FineWeb-Edu documents.
For example, a comma in a numeral helps define the thousands label regardless of which model reads it.
A peer could recover that label just as well even if one neuron in each model encodes it perfectly.
The sparse-probing-search skill tests transfer across sources and varies the number of neurons. A peer comparison answers neither question.
Keep the current search and audit rules.
