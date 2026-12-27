# Self-Consolidating Language Models

**Citation.** Zekun Wang\*, Anant Gupta\*, Zihan Dong and Christopher J. MacLellan (\* equal contribution), Georgia Institute of Technology. "Self-Consolidating Language Models". [arXiv:2605.07076](https://arxiv.org/abs/2605.07076), v1 of 8 May 2026, v3 of 17 December 2026. CC BY 4.0. Preprint, no venue given. The paper links no code and names no funding. The authors used generative AI to organise code, track results, and write and proofread the paper. They say that it did not supply the core ideas.

**Status.** planned. #15127 tests whether Fisher information chooses better sites for a fix than chance. The paper suggests this and does not test it.

**Read.** 2026-12-20, by Claude, from the arXiv HTML. We read v3 in the source's own text: the abstract, sections 1 to 6 and appendices A to D. We viewed the two bitmap figures of appendix B, but not the vector figures or the PDF. We compared v1 with v3 for the abstract, the main results, the Fisher analysis and the table captions. v2 changes one email address only.

## Summary

**Claim.** A language model can learn to choose which of its own layers to update when it reads a new text. With a reward that penalises forgetting, its choices add new knowledge and keep more of the earlier knowledge than fixed or random layers do.

**Method.** The method is called SCoL.

- **The update.** The model reads a passage and writes a list of at most 10 layer indices. A LoRA of rank 32 trains on those layers for 5 epochs, and is then merged into the weights. The training text is the passage plus up to 30 implications of it, written by a frozen checkpoint of the earlier SEAL method. The next passage updates the merged model.
- **The training of the choice.** For each passage the model writes 10 candidate lists, and each one is tried. The reward is the accuracy on the passage's questions, minus λ = 2 times the mean loss of accuracy on past passages. Pairs of candidates train the model with IPO, a preference-learning method, for two rounds of 50 passages. At evaluation the model writes one list.
- **Models and data.** Qwen2.5-7B-Instruct is the main model. Llama-3.1-8B-Instruct and Qwen3.8-27B repeat the SQuAD test. The data are streams of 100 SQuAD passages, 100 New York Times paragraphs, and LongBench v2 passages of 16k to 64k tokens. MMLU measures general skill.
- **Metrics.** *Immediate* accuracy is measured just after a passage is learned. *Retention* is the accuracy on all passages after the last update. A Qwen2.5-7B-Instruct judge marks the answers.
- **Baselines.** Three use other methods: prompting with no update, test-time training on the whole batch, and SEAL in a stream. Three use the last 10, the middle 10 or 10 random layers. The last is SCoL with λ = 0. The paper says that all methods use the same inner LoRA update.

**Findings, as the source reports them.** Values are percentages. The ± is a standard error over three seeds.

| Setting | SCoL: immediate / retention | 10 random layers | SCoL, λ = 0 |
| --- | --- | --- | --- |
| SQuAD, Qwen2.5-7B | 40.66 ± 1.42 / 31.00 ± 1.64 | 37.83 ± 1.07 / 23.81 ± 0.79 | 39.53 ± 1.39 / 25.14 ± 1.46 |
| New York Times, Qwen2.5-7B | 29.65 ± 0.45 / 20.47 ± 0.50 | 25.75 ± 1.59 / 17.35 ± 1.16 | 25.17 / 17.83 |
| SQuAD, Llama-3.1-8B | 54.47 ± 0.78 / 34.57 ± 0.85 | 51.31 ± 1.99 / 23.65 ± 5.08 | 50.97 / 21.21 |
| SQuAD, Qwen3.8-27B | 50.16 ± 0.26 / 43.94 ± 0.45 | 47.38 / 40.28 | not run |

| Other results, Qwen2.5-7B | Value |
| --- | --- |
| SQuAD, prompting with no update | 28.17 |
| SQuAD, SCoL minus random layers, paired | +2.83 ± 1.70 immediate, +7.19 ± 2.02 retention |
| MMLU before the stream, after SCoL, after random layers | 74.19, 73.56 ± 0.11, 70.61 |
| LongBench, 16k to 32k tokens: SCoL, summarization, full context | 41.9 ± 1.5, 39.3 ± 0.1, 37.8 |
| LongBench, 32k to 64k tokens: SCoL, batch test-time training | 38.0 ± 2.4, 39.5 ± 3.5 |
| Choice of modules in place of layers: SCoL, λ = 0 (retention) | 24.16, 24.82 |
| Overlap with the layers of highest Fisher: SCoL, λ = 0, chance | 42.9 ± 1.5, 37.6 ± 1.1, 35.7 |

**The Fisher analysis.** For each of the 100 SQuAD passages, the authors sum the squared gradients of the loss on the implications over each layer. If the model chose k layers, they count how many are in the top k by this score. The model never sees the score. Both variants choose the last layer most often, and rarely choose layers 3, 8, 9 and 11. The authors suggest that SCoL "routes plasticity toward loss-sensitive regions", and that this alignment is learned from the forgetting term.

**Where the claims go beyond the evidence.**

- **The Fisher overlap is small and correlational.** It is 42.9% against 35.7% by chance, in one model on one dataset. No arm forces the model to write the high-Fisher or the low-Fisher layers. So the paper does not show that the overlap causes the retention.
- **A constant habit can give the same overlap.** The last layer is the most chosen, and it is the brightest in the three Fisher maps shown. A selector that ignores the passage can then beat chance. The analysis has no baseline with the same layer frequencies, and no value for the untrained selector.
- **The Fisher account changed between versions.** In v1 the overlaps were 45.1% and 41.0%, "both clearly above the random selection baseline". In v3 the λ = 0 overlap is 37.6%, "close to the random selection baseline", and the credit moves to the forgetting term. We found no note that explains the change.
- **The baselines moved too.** On SQuAD, SEAL went from 13.70 / 1.30 in v1 to 28.41 / 21.36 in v3. SCoL went from 35.40 / 20.46 to 40.66 / 31.00. We found no explanation, and no code is linked to check it.
- **The forgetting term helps for whole layers only.** At the three finer settings, SCoL keeps less than its λ = 0 variant. The authors state that finer choices do worse.
- **The gain in immediate accuracy over random layers is small.** It is 2.83 points with a standard error of 1.70. The gain in retention is clearer. The paper gives no test for either.
- **The long-context lead is weak.** On the shorter LongBench passages, SCoL leads summarization by 2.58 ± 2.11. On the longer ones, batch test-time training has the higher mean.
- **The frontier claim has an exception.** On Llama, batch test-time training scores 37.23, above SCoL's retention of 34.57. The authors say so in the text.
- **Choices were made on the evaluation passages.** The outer algorithm and the granularity were compared on the same 100 SQuAD passages that give the headline.
- **The number of chosen layers is not reported.** The paper says that the random baseline updates as many layers as SCoL. But SCoL can choose fewer than 10.
- **Some natural baselines are absent.** There is no Elastic Weight Consolidation (EWC), no choice by Fisher score, and no knowledge editor such as MEMIT.

The authors deserve credit for the fixed and random layer baselines in v3, which v1's main table did not have. They also report the settings where a baseline wins.

## Use in this repo

- **Nothing here chooses a fix's sites by a score.** Our fix ladder (`openinterpretability/fix/plan.py`) takes its sites from the explanation, from a fixed group such as the early MLPs, or at random. SCoL learns the choice. Its policy can't run on pythia-70m, which does not follow a prompt. A choice by Fisher score is the cheap version, and #15127 plans it.
- **Our own result agrees that the site matters less than the story suggests.** On pythia-70m's copy errors, the MLPs that the explanation names fix 0.878 of unseen failures at a token KL of 0.043. The early MLPs fix 0.923 at 0.033, and 13 random heads fix 0.840 at 0.038 (`papers/explanation-guided-fixes/`). So a new way to choose sites must beat random sites, not only no fix. SCoL's random-layer row makes the same comparison.
- **Its Fisher is not EWC's Fisher.** EWC ([our page](elastic-weight-consolidation.md)) measures which weights were important for old tasks, and protects them. SCoL's analysis measures where the new passage has large gradients, and finds the writes there. The two can both hold, because they score different data. The paper never measures the Fisher of past passages at the chosen layers. #15127 does: one of its arms uses the ratio of the two.
- **Our Fisher results give no strong reason to expect a gain.** In `papers/fisher-keep/`, Fisher did not predict which poles keep their explanation after a fine-tune (AUC 0.475, against 0.523 for the null). Units with a higher Fisher changed slightly more, with a partial ρ of 0.125 on Qwen2.5-1.5B. That fits "Fisher marks where learning goes", but the effect is small. #14724 follows it up.
- **Retention is not our interference.** SCoL measures answers about past passages, and MMLU. Our ladder measures token KL on ordinary text, the right copies that a fix keeps, and the explanations that it breaks. A kept answer does not show that the units kept their meaning. The paper reports nothing about units.
- **The forgetting term resembles our KL penalty.** Both trade the gain on new data against damage to old behaviour. SCoL uses the damage to choose sites, and our arms use it to limit the size of the edit at fixed sites. If #15127 finds that sites matter, a search over sites with our interference as the cost is the next step.
- **Compare it with a model that edits itself by code.** In [Language Models Can Rewrite Their Own Weights](models-rewrite-own-weights.md), an agent writes the weight change with no gradient, and has no random-direction control. In SCoL the model chooses only the place, and gradients make the change.
