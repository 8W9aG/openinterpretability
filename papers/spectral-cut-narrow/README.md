# Does a spectral cut recover the neuron explanations that a narrow fine-tune breaks?

Fine-tuning a language model on one task can make explanations of its single neurons fail. A spectral cut, which keeps only the largest singular directions of each weight change, is reported to undo much of the damage to benchmark scores. Whether it also recovers explanations is unknown. We fine-tuned Qwen2.5-0.5B on sentiment labels with three seeds, applied 20 edits to each weight change, and re-tested 475 explanations that pass on the base model. We found that the published cut, at the optimal hard threshold, recovers 5 of the 91 broken explanations on average and breaks 6 others, with no significant difference from the unedited fine-tune on any seed. Optimal smooth shrinkage of the singular values does no better. In these fine-tunes the threshold removes little: the cut keeps 96% of the change's norm. A threshold 16 times higher recovers 70 explanations and breaks 9 others, but it removes the whole change from about six in ten matrices. It also lowers the task accuracy from 86.4% to 83.7%. A quarter of the fine-tune's step recovers 68 explanations and raises the accuracy to 88.8%. In these fine-tunes, a spectral cut recovers many explanations only when it removes a large part of the change, and a smaller step does as well without a loss on the task.

**Status:** Published 2027-01-02. Changes since are in the addenda at the end.

## Introduction

A neuron explanation is a claim about one model. When that model is fine-tuned, the claim can fail without any sign in the model's benchmark scores. A narrow fine-tune of Qwen2.5-0.5B on sentiment labels breaks almost one in five of the explanations that hold on its base model (`papers/sequential-tuning/`). A method that removes this damage after training, and that keeps the task, would let explanations carry over from a base model to its fine-tunes.

Abro and Tahir (2026) propose such a method for benchmark scores. They treat the weight change of a fine-tune as a low-rank signal in noise, and they keep only the singular values above the threshold of Gavish and Donoho (2014). They call this cut *DG-Hard*. Over 14 single-task fine-tunes, they report that it heals 85.4% of the damage to held-out benchmarks and keeps 97.3% of the accuracy on the task.

An earlier study in this project applied DG-Hard to a broad change, the instruction tuning of Qwen2.5-1.5B (`papers/spectral-cut-keep/`). The cut recovered 3 of the 11 broken explanations, which was not significant. That study left two gaps. First, the method was proposed for narrow fine-tunes and not for instruction tuning. A narrow fine-tune could have a cleaner low-rank signal. Second, only 11 explanations were broken, so the study could miss a moderate effect. Gavish and Donoho (2014) also show that *smooth shrinkage*, which lowers each singular value by an amount that depends on its size, can have a lower worst-case error than any hard threshold. Abro and Tahir (2026) test such a shrinker on benchmarks, but we know of no test on units.

This paper closes both gaps. It asks these questions. Does DG-Hard recover broken explanations better than a *random cut*, which keeps as many directions at random and has the same norm? And does it do better than a smaller step along the same change? Does smooth shrinkage, or another threshold, recover more at the same task accuracy or the same change in the model's output?

Our contributions are these:

- A test of DG-Hard, smooth shrinkage, seven other thresholds and two fixed shares of the *energy*, the sum of the squared singular values. The test uses three narrow fine-tunes, with 81 to 105 broken explanations in each.
- Controls on the same fine-tunes: random cuts with the norm of DG-Hard, the directions that a cut drops, and four smaller steps along the full change.
- Comparisons at a matched task accuracy and at a matched change in the model's output, not only at one setting of each method.
- A measure of how far two training runs of one seed disagree, and a report of two training runs that failed without an error.

The study belongs to research question 4 of `docs/research-questions.md`, which asks when an explanation carries from one model to another.

## Related work

**Thresholds for singular values.** Gavish and Donoho (2014) study how to recover a matrix of fixed low rank from white noise. They derive the best hard threshold for the squared error, and they estimate an unknown noise level from the median singular value. For a square matrix of rank $r$, the worst-case error of the best hard threshold is $3r$, and that of the best smooth shrinker is $2r$. Gavish and Donoho (2017) derive that shrinker for a matrix of any shape. The theory needs white noise and a fixed rank. A fine-tune's weight change need not have either property, and the squared error of a weight is not the behaviour of a model.

**Edits of a weight change after training.** Abro and Tahir (2026) compare DG-Hard with WiSE-FT (Wortsman et al., 2022), which moves only part of the way from the original weights to the fine-tuned weights. In the second version of their paper, both heal a similar share of the damage (85.4% and 84.8%), and DG-Hard keeps more of the gains (78.5% and 59.4%). On average over the matrices, their cut keeps about 3% of the directions and 15.5% of the energy. They also test a smooth shrinker, fixed shares of the energy and the dropped directions alone. A cut that keeps 90% of the energy heals only 16.1%, and they conclude that healing follows from removing a large part of the update. Their cut at 15% of the energy scores about the same as DG-Hard. They use one step size for WiSE-FT, one seed per fine-tune and no random cut. Wortsman et al. (2022) find that a half step improves accuracy under distribution shift for image classifiers. Gargiulo et al. (2025) cut the change of each layer to its top singular vectors before they merge models. Kallel et al. (2026) apply the same noise estimator to trained weights and not to a change. They find that the directions outside the noise range hold what earlier tasks taught.

**The rank of fine-tuning.** Biderman et al. (2024) find that full fine-tuning gives changes of a much higher rank than usual LoRA adapters, and that it forgets more at the same point in training. Shuttleworth et al. (2025) also measure a high effective rank for the change of a full fine-tune. Both results question the idea that a full fine-tune is a low-rank signal plus noise. Our spectra agree with that doubt.

**Explanations under a change of weights.** None of the works above reads single units. In this project, `papers/random-change-keep/` shows that on Qwen2.5-0.5B, a random change of the same norm breaks about as many explanations as instruction tuning. `papers/weight-average-keep/` shows that explanations fail gradually along the line from a base model to its instruct model. On Qwen2.5-0.5B, half of that step brings back 41 of the 80 explanations that the full step breaks. In `papers/spectral-cut-keep/`, norm-matched random cuts also broke fewer explanations than DG-Hard (3 to 5 of 120 against 8), but the differences were not significant. This paper adds the spectral edits to the same test, on fine-tunes of one task.

## Method

**Model, task and training.** The base model is Qwen2.5-0.5B (Yang et al., 2024), in 32-bit floats. The task is SST-2, the sentiment of a movie-review sentence or phrase, answered "positive" or "negative" inside one instruction template (Socher et al., 2013). Training follows the first stage of `papers/sequential-tuning/`: 2,000 pairs, two epochs and eight pairs per step, which gives 500 steps. The optimiser is AdamW (Loshchilov & Hutter, 2019) at a constant learning rate of $2 \times 10^{-5}$ with no weight decay. All weights are trained. A *training seed* sets which pairs are drawn and their order. We use seeds 0, 1 and 2.

**The edits.** For a weight $W$, let $\Delta = W_{\mathrm{ft}} - W_{\mathrm{base}}$ be the fine-tune's change, with the singular value decomposition

$$
\Delta = \sum_i s_i \, u_i v_i^\top .
$$

Each edit replaces $\Delta$ with an edited change and adds it to the base weights. As in Abro and Tahir (2026), the spectral edits act on each matrix with at least 1,024 entries. There are 169 such matrices. The biases and normalisation weights keep their full change. The edits are these:

- *DG-Hard* keeps each $s_i$ above $\omega(\beta) \, \mathrm{median}(s)$ and sets the rest to 0. Here $\beta$ is the ratio of the matrix's shorter side to its longer side, and $\omega(\beta)$ is the factor of Gavish and Donoho (2014) for an unknown noise level.
- *Other thresholds* multiply the DG-Hard threshold by 0.5, 0.75, 1.5, 2, 4, 8 or 16.
- The *top 15%* and *top 25% of the energy* keep the fewest leading directions of each matrix that hold at least that share of its energy. The *other 85% of the energy* keeps only the directions that the top 15% leaves out.
- *Smooth shrinkage* replaces each singular value with the optimal shrinker for the squared error. With $y_i = s_i / \sigma$, where $\sigma = \mathrm{median}(s) / \sqrt{\mu_\beta}$ is the estimated noise level and $\mu_\beta$ is the median of the Marchenko–Pastur distribution, the new value is $\sigma \, \eta(y_i)$:

$$
\eta(y) = \frac{\sqrt{(y^2 - \beta - 1)^2 - 4\beta}}{y} \ \text{ for } y > 1 + \sqrt{\beta}, \quad \text{and } 0 \text{ otherwise.}
$$

- *Norm-matched random cuts* keep as many directions as DG-Hard, drawn at random in each matrix. Each matrix is then scaled to the Frobenius norm that DG-Hard leaves it. There are three draws for each fine-tune. The draws use the same three random numbers on every fine-tune, so the nine cuts are three random patterns and not nine independent ones.
- The *dropped bulk* is the part of the change that DG-Hard removes, applied alone. The directions that DG-Hard keeps are then left out.
- *WiSE-FT* applies $\alpha \Delta$ to every weight, with a step $\alpha$ of 0.25, 0.5, 0.75 or 0.9.

We chose five of these edits after the first results: the thresholds at 8 and 16 times DG-Hard's, and the three edits by share of the energy. The second version of Abro and Tahir (2026) appeared on 22 December 2026, while the study ran. It showed that their cuts keep far less of the change than ours did. We chose the five edits after we saw the results of the first 15 edits and that version of the paper, but before we ran any of the five.

**The keep test.** Following Cammarata (2026), a *pole* is one sign of a neuron's activation, positive or negative. Each pole in this study has an explanation in plain words that passed an adversarial review. In that review, a second model wrote hard negatives, which should not fire the pole, and positive test prompts, which should. A prompt fires the pole when its activation reaches a quarter of the pole's largest activation on a text corpus. The explanation passes when at least 80% of the hard negatives stay quiet and at least 60% of the positive test prompts fire. For an edited model, we rescale the largest activation by its ratio to the base model on 20,000 tokens of our corpus. An explanation *keeps* when it passes both limits again on the edited model. Of 477 poles, 475 pass on the base model here, and all counts are out of these 475. An explanation is *broken* when the unedited fine-tune fails it. An edit *recovers* a broken explanation that keeps after the edit, and it *newly breaks* an explanation that the fine-tune does not break.

**Measures of behaviour.** We measure SST-2 accuracy on the 872 held-out sentences. The answer is the label whose first token has the higher probability. We also measure accuracy on the 2,376 test questions of ARC-Easy (Clark et al., 2018), which the fine-tune never sees. The *output KL* is the mean Kullback–Leibler divergence of the next-token distribution from the base model to the edited model, in nats, on 2,048 tokens of the corpus.

**Comparisons.** Each comparison is paired by pole within one fine-tune, with a two-sided exact McNemar test. Nine tests compare DG-Hard with the random cuts, so we also read those against a Bonferroni limit of 0.05/9. The other tests have no such limit. To compare at matched output KL, we interpolate the number of explanations that WiSE-FT keeps between its measured steps, with the fine-tune as step 1. To compare at matched accuracy, we take the WiSE-FT steps that score at least as well on SST-2 as the edit, and use the one that keeps the most explanations.

**Checks of the training runs.** Training used the GPU of one Apple computer, which also ran other work. Each training seed was trained at least twice. Two of the ten runs went wrong without an error message (Appendix B). One gave a wrong loss from its first weight update. The other left two agreeing runs of its seed near step 205 and ended with a change about 60% larger than theirs. Its task accuracy gave no sign of this. We therefore fixed a rule that does not use the explanations. A run must match a CPU run over its first steps. When two runs of a seed differ by more than 15% in the norm of their change, a third is trained, and the run with the middle norm represents the seed. We had seen one count of explanations for the run that left its pair, and none for the run that replaced it.

**Animation.** Figure 1 shows the edits in three steps: WiSE-FT, then the spectral cuts, then the controls. At rest, it shows all of them.

## Does DG-Hard recover broken explanations?

DG-Hard does not recover explanations in a way that we can measure. The three fine-tunes break 81, 88 and 105 of the 475 explanations. After DG-Hard, 393, 388 and 367 keep, against 394, 387 and 370 for the fine-tunes themselves (Table 1). The cut recovers 5 or 6 broken explanations in each and newly breaks 4 to 8 others. None of the three paired tests separates it from the fine-tune ($p$ = 1.0, 1.0 and 0.58).

![Two scatter plots of the share of explanations that keep: against SST-2 accuracy, and against the output KL from the base model.](media/tradeoff.svg)

**Figure 1.** DG-Hard keeps no more explanations than the fine-tune. A far higher threshold does, but a smaller WiSE-FT step keeps as many and is more accurate. Large marks are means over the three fine-tunes, and small dots are single runs. The line of squares is WiSE-FT, which ends at the full fine-tune. The edits appear in three steps.

**Table 1.** Every edit of the three fine-tunes. Kept explanations are out of 475, by training seed. The other columns are means over the seeds, and for the random cuts also over three draws. The base model scores 50.9% on SST-2 and 57.9% on ARC-Easy.

| Edit | Kept, seeds 0 / 1 / 2 | Recovered | Newly broken | SST-2 (%) | ARC-Easy (%) | Output KL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fine-tune | 394 / 387 / 370 | – | – | 86.4 | 53.5 | 0.519 |
| DG-Hard | 393 / 388 / 367 | 5.3 | 6.3 | 86.4 | 53.6 | 0.500 |
| Smooth shrinkage | 395 / 388 / 371 | 6.0 | 5.0 | 86.8 | 54.0 | 0.485 |
| Threshold $\times$ 0.5 | 396 / 386 / 368 | 2.3 | 2.7 | 86.5 | 53.5 | 0.516 |
| Threshold $\times$ 0.75 | 395 / 390 / 366 | 3.3 | 3.3 | 86.5 | 53.6 | 0.509 |
| Threshold $\times$ 1.5 | 396 / 388 / 372 | 8.7 | 7.0 | 86.8 | 54.1 | 0.482 |
| Threshold $\times$ 2 | 399 / 389 / 378 | 14.7 | 9.7 | 87.1 | 54.3 | 0.464 |
| Threshold $\times$ 4 | 416 / 397 / 389 | 29.7 | 12.7 | 88.4 | 55.2 | 0.408 |
| Threshold $\times$ 8 | 429 / 426 / 415 | 49.7 | 10.0 | 84.4 | 55.1 | 0.308 |
| Threshold $\times$ 16 | 449 / 445 / 441 | 70.0 | 8.7 | 83.7 | 56.6 | 0.153 |
| Top 25% of the energy | 417 / 413 / 406 | 41.3 | 13.0 | 82.8 | 61.8 | 0.191 |
| Top 15% of the energy | 424 / 424 / 417 | 51.3 | 13.3 | 72.2 | 62.6 | 0.150 |
| Other 85% of the energy | 421 / 402 / 404 | 38.7 | 13.3 | 82.0 | 63.2 | 0.102 |
| Random cut, mean of 3 | 424.0 / 420.3 / 417.0 | 50.2 | 13.4 | 86.3 | 61.7 | 0.155 |
| Dropped bulk | 463 / 460 / 464 | 81.7 | 3.0 | 58.4 | 57.9 | 0.002 |
| WiSE-FT 0.9 | 398 / 393 / 379 | 7.7 | 1.3 | 87.5 | 56.3 | 0.353 |
| WiSE-FT 0.75 | 405 / 401 / 392 | 21.7 | 6.0 | 88.4 | 60.1 | 0.186 |
| WiSE-FT 0.5 | 424 / 415 / 417 | 41.7 | 6.7 | 89.5 | 64.1 | 0.058 |
| WiSE-FT 0.25 | 453 / 444 / 441 | 68.0 | 5.7 | 88.8 | 64.1 | 0.013 |

At the same norm, keeping the largest directions breaks more explanations than keeping random ones. A random cut has the same norm in each matrix and the same number of directions as DG-Hard. Yet each of the nine random cuts keeps more explanations than DG-Hard on the same fine-tune, by 24 to 53. All nine differences are significant, also against the Bonferroni limit (largest $p$ = 0.0037). On average, a random cut recovers 50 explanations, nine times as many as DG-Hard (Figure 2).

![Bars of the explanations that fourteen edits recover and newly break.](media/recovered.svg)

**Figure 2.** DG-Hard recovers 5 of the 91 broken explanations. A threshold 16 times higher recovers 70, and a quarter of the fine-tune's step 68. Filled bars to the right are broken explanations that the edit recovers. Outlined bars to the left are explanations that only the edit breaks. Each bar is a mean over the fine-tunes.

A random cut is a control here and not a method to use. Its mean SST-2 accuracy is close to that of the fine-tune, but the draws vary widely. Eight of the nine score between 85.3% and 90.8%, and one scores 71.4%. A random cut thus gambles with the task, whereas a smaller step does not. WiSE-FT at a step of 0.5 keeps 27 to 50 more explanations than DG-Hard ($p < 0.001$ on each seed) and scores higher on SST-2 on each seed. A step of 0.25 keeps 56 to 74 more.

DG-Hard also does not heal the damage to general accuracy. The fine-tune lowers ARC-Easy from 57.9% to a mean of 53.5%, and DG-Hard leaves it at 53.6%. WiSE-FT at 0.5 raises it to 64.1%, above the base model. A lower score after the fine-tune may reflect a shift in the answer format as well as lost knowledge. Zheng et al. (2025) find that much of the apparent forgetting in continual learning is of the first kind.

## Does smooth shrinkage or another threshold recover more?

Smooth shrinkage does no better than DG-Hard. It keeps 395, 388 and 371 explanations, and it does not differ from the fine-tune on any seed ($p$ = 1.0 for each). It keeps more directions than DG-Hard and shrinks the weakest of them most. The large directions, which hold most of the norm, stay almost the same under both edits.

A higher threshold does recover explanations, but only far above the optimal value. Between half and twice the DG-Hard threshold, the edits keep between 4 fewer and 8 more explanations than the fine-tune, and no test is significant. At four times the threshold, 22, 10 and 19 more explanations keep, which is significant on seeds 0 and 2 ($p$ = 0.0007 and 0.009) but not on seed 1 ($p$ = 0.14). At eight times, 35 to 45 more keep, and at 16 times, 55 to 71 more ($p < 10^{-5}$ on each seed for both). The highest threshold recovers 70 of the 91 broken explanations on average and newly breaks 9. It also keeps more than every random cut on each seed (largest $p$ = 0.008, and eight of the nine pass the Bonferroni limit). Its norm is also lower than theirs (5.0 against 6.8).

This cut is uneven. In 103 to 109 of the 169 matrices, no singular value reaches 16 times the threshold, so the cut returns the whole matrix to the base model. These matrices hold 37% to 45% of the energy of the change. In the rest, a few directions stay. The first direction of the token embedding alone holds 76% to 79% of the squared norm that is left. The recovery can therefore come from the choice of matrices as well as from the choice of directions, and this study does not separate the two.

Whether that gain is worth having depends on what is matched. At matched output KL, the high thresholds do better than WiSE-FT. At 16 times the threshold, 38 to 43 more explanations keep than on the interpolated WiSE-FT line, and at eight times, 29 to 34 more. Both also keep more than the nearest WiSE-FT step that we measured, on each seed ($p < 10^{-4}$). At four times, the gain over the line is 19, 5 and 14, and against the nearest step it is significant on seed 0 only ($p$ = 0.004, 0.62 and 0.17). The random cuts also lie above the line, by 9 to 25. The output KL is therefore not a full account of the damage to units. A spectral edit can change the output as much as a WiSE-FT step and break fewer explanations.

At matched task accuracy, we find no clear advantage for the spectral edits. WiSE-FT at 0.25 keeps 453, 444 and 441 explanations, and the highest threshold keeps 449, 445 and 441 ($p$ = 0.56, 1.0 and 1.0). But WiSE-FT at 0.25 gets 797, 762 and 763 of the 872 SST-2 sentences right, against 747, 733 and 710 for the highest threshold. That is also fewer than the unedited fine-tune on each seed (757, 752 and 752). At eight times the threshold, WiSE-FT at 0.25 keeps more explanations and is more accurate on each seed ($p$ < 0.004). At four times, the spectral edit gets one more sentence right on seed 2 than the best WiSE-FT step, and that step, 0.5, keeps 28 more explanations. The other 85% of the energy also beats every step on seed 1, by three sentences, and step 0.5 keeps 13 more explanations there ($p$ = 0.07). On this task, no spectral edit that we tested gives a clearly better exchange of task accuracy for explanations than one scalar does.

## Does it matter which directions are removed?

Explanations recover when either the large or the small directions go. The top 15% of the energy and the other 85% are the two parts of one split. Applied alone, each keeps more explanations than the fine-tune, by 30 to 47 for the top part and by 15 to 34 for the rest. The gain of the rest is not significant on seed 1 ($p$ = 0.058), and the other five are ($p < 0.001$). The top part keeps more than the rest on each seed, but this is significant on seed 1 only ($p$ = 0.79, 0.014 and 0.17). Abro and Tahir (2026) reach the same conclusion on benchmarks: healing follows from removing a large part of the update, whichever part. The choice of directions still matters at a fixed norm. Random directions with the norm of DG-Hard break fewer explanations than the largest ones. The dropped bulk also keeps 10 to 23 more explanations than WiSE-FT at 0.25, which has a similar norm ($p$ = 0.031, 0.003 and 0.0001), although it does little for the task.

Both parts are large changes. In more than half of the matrices, the first direction alone holds more than 15% of the energy, so the top part keeps 23% of the energy of the average matrix. Over all matrices together it keeps 48%, because the token embedding holds 41% to 51% of the squared norm and its first direction dominates it. The two parts therefore have similar norms (4.9 and 5.1 on average).

Both parts can cost the task. The top part scores below the fine-tune on SST-2 on each seed, and falls to 53% on seed 2. The rest scores above the fine-tune on seeds 0 and 1, but falls to 66% on seed 2.

## Why does DG-Hard change so little?

DG-Hard removes most of the directions and almost none of the change. Over the 169 matrices, it keeps 23% of the singular directions, and these hold 96% of the norm of the change. Smooth shrinkage leaves 93%. The embedding dominates these sums, but the other matrices alone give 93% to 94%. In energy, DG-Hard keeps 89% of the average matrix, against 15.5% in the fine-tunes of Abro and Tahir (2026). Table 2 gives the share for each cut. The cut model therefore gives almost the same output as the fine-tune. The KL divergence from the fine-tune to the cut model is 0.002 nats. The two agree on the most likely next token at 97% to 98% of positions.

**Table 2.** What each cut keeps of the change, as means over the three fine-tunes. The first two columns give each of the 169 matrices the same weight. The last column adds up the energy of all matrices first.

| Cut | Directions, mean (%) | Energy, mean (%) | Energy, all matrices (%) |
| --- | ---: | ---: | ---: |
| Threshold $\times$ 0.5 | 53.7 | 97.5 | 98.3 |
| Threshold $\times$ 0.75 | 34.1 | 93.4 | 95.5 |
| DG-Hard | 23.4 | 89.2 | 92.5 |
| Threshold $\times$ 1.5 | 13.0 | 81.2 | 87.2 |
| Threshold $\times$ 2 | 8.2 | 74.1 | 82.5 |
| Threshold $\times$ 4 | 2.4 | 53.8 | 69.8 |
| Threshold $\times$ 8 | 0.6 | 33.6 | 58.3 |
| Threshold $\times$ 16 | 0.1 | 16.0 | 49.0 |
| Top 25% of the energy | 0.7 | 30.2 | 52.7 |
| Top 15% of the energy | 0.4 | 22.9 | 48.2 |
| Other 85% of the energy | 99.6 | 77.1 | 51.8 |
| Dropped bulk | 76.6 | 10.8 | 7.5 |

The spectrum suggests why. The threshold assumes a few large singular values above a flat bulk of noise. In the matrix of Figure 3, the singular values instead fall smoothly over two orders of magnitude, and the threshold falls in the middle of this slope (Figure 3). In the median matrix, the largest singular value is about 13 times the threshold. A rule that estimates noise from the median then classifies a large part of the learned change as signal, and removes only its weak tail.

![The singular values of one matrix's change against their rank, with the DG-Hard threshold and the values after smooth shrinkage.](media/spectrum.svg)

**Figure 3.** The singular values of the change fall smoothly, with no gap at the threshold, and the largest are far above it. The solid line is the change of one middle-layer matrix on seed 0, and the dashed line is the same change after smooth shrinkage. DG-Hard keeps the shaded side. Both axes are on a log scale.

The dropped bulk is nearly harmless, and it does little. Applied alone, it keeps 460 to 464 explanations and lifts SST-2 accuracy from 50.9% to only 58.4%. Its norm, 1.94 on average, is close to that of WiSE-FT at 0.25, which is 1.78. At that similar norm, 22 to 34 explanations fail under WiSE-FT at 0.25 and 11 to 15 under the dropped bulk. But WiSE-FT at 0.25 reaches 88.8% on the task. The directions that DG-Hard keeps therefore carry most of the task gain and most of the damage. Of each fine-tune's broken explanations, 93% to 95% also fail after DG-Hard.

The size of the change is not the whole account, because the random cuts have the norm of DG-Hard and do less damage. One explanation is that a random cut drops most of the few dominant directions. It keeps each with a probability of about 23%, and it spreads the same norm over weaker directions that affect the output less. The lower output KL of the random cuts (0.155 against 0.500) agrees with this, but we did not test it directly.

## How stable are the results over training runs?

The number of kept explanations is stable over training runs, but the list of kept explanations is not. We read five more sound runs, which repeat a seed with the same data, order and starting weights. Only rounding on the GPU separates them from the run in the study. Within a seed, the counts differ by at most 8 of 475: 392 to 400 on seed 0, 382 and 387 on seed 1, and 370 and 372 on seed 2. Yet two runs of one seed disagree on 44 to 72 explanations (mean 62, eight pairs). Two runs of different seeds disagree on 71 to 92 (mean 81, 20 pairs). Most of the disagreement between seeds therefore does not need different data. Over all eight sound runs, 192 explanations fail at least once and 17 fail every time.

This has two consequences. First, the gains that we report are large next to this variation. The random cuts keep 24 to 53 more explanations than DG-Hard, and the threshold at 16 times keeps 55 to 71 more than the fine-tune. The difference between DG-Hard and the fine-tune, at most 3, is smaller than the difference between two runs of seed 0. Second, a list of broken explanations describes one training run and not the recipe. Each test here pairs the edits of one run, so this variation does not enter the tests. But we applied the edits to one run of each seed only, and we do not know how much their gains vary between runs.

The reading itself adds no such variation. We read the seed 2 fine-tune a second time, and all 477 results were the same. The run that left its pair shows what the checks prevent. It keeps 334 explanations, against 387 and 382 in the sound runs of seed 1, while its SST-2 accuracy is 89.0%, higher than the 86.2% of the run in the study.

## Discussion

The results do not support DG-Hard as a way to recover explanations after a narrow fine-tune like ours. We detect no effect on any seed, with about eight times as many broken explanations as in the earlier study of instruction tuning. That study's small recovery, 3 of 11, was compatible with both no effect and a useful one. Here, the cut recovers about 6% of the broken explanations and newly breaks as many others.

This does not contradict the recovery of benchmark scores that Abro and Tahir (2026) report. The same rule makes a strong cut of their fine-tunes and a weak cut of ours. Their cut keeps 15.5% of the energy of the average matrix, and ours keeps 89%. Their own control that keeps 90% of the energy heals only 16.1% of the damage, which fits our null result. When we cut more deeply, explanations recover. The cut that keeps at least 15% of the energy in every matrix recovers 51 of the 91. At 16 times the threshold, the average matrix keeps 16%, a mean close to theirs, and 70 recover, but most matrices lose their whole change. Why the rule acts so differently is open. They train models of 3 to 4 billion parameters for three epochs, with 64 examples per step and a peak learning rate half of ours. The practical point is that the threshold does not say how much it removes. A user should measure the share of the energy that remains before relying on the cut.

The comparison with WiSE-FT has a practical reading. On this task, half of the fine-tune's step gives a better task score, a better general score, and it recovers about 42 of the 91 broken explanations. A quarter of the step recovers 68, as many as the best spectral cut. One likely reason is that the full step goes too far: the training loss ends near zero on 2,000 short examples, and a smaller step undoes part of that fit. This fits the gain under distribution shift that Wortsman et al. (2022) report, because SST-2 trains on phrases and is tested on sentences. A fine-tune that was stopped earlier could leave less to gain. Abro and Tahir (2026) find that WiSE-FT keeps fewer of the task gains than DG-Hard, at one step size. Our results suggest that such a comparison needs several steps.

For the noise model behind the cut, the spectra matter more than the counts. A flat bulk with a clear edge would justify both the threshold and the shrinker. We see neither in the matrix of Figure 3, and the norm that the cut keeps suggests the same for the other matrices. In such a spectrum, a better estimator of a low-rank signal is not expected to help, and the smooth shrinker indeed does not.

## Limitations

- **One task and one small model.** All three fine-tunes learn SST-2 on Qwen2.5-0.5B. Another task, a longer training or a larger model could give a spectrum with a clear edge.
- **Seeds vary only the data.** The starting weights are the same, so the three fine-tunes are not three independent models.
- **The step and the thresholds are a grid.** The matched comparisons interpolate between four WiSE-FT steps, and neither the best step nor the best threshold was chosen on separate data.
- **Five edits were added later.** We chose the strong cuts after the first results, for the reason given in the Method. Their comparisons are a follow-up and not part of the first plan.
- **The explanations are a selected set.** They passed a review on the base model, so the study counts losses only. It cannot see new explanations that hold on the fine-tune.
- **Training failed without an error in two of ten runs.** The checks in the Method would catch both failures, but they cannot exclude a smaller error in the runs that we use.
- **Each edit acts on one run of each seed.** Two runs of a seed disagree on 44 to 72 explanations, and we did not repeat the edits on a second run. #16501 holds this work, a second task and a larger model.
- **The random cuts are three patterns.** Each fine-tune uses the same three, so the nine comparisons are not independent.
- **The highest threshold mixes two effects.** It removes the whole change from most matrices and keeps a few directions in the others. We did not test a cut that drops the same matrices and keeps the others in full.
- **The random cut's mechanism is not tested.** The study shows that random cuts break fewer explanations, not why.

## Conclusion

In three narrow fine-tunes of a small model, a spectral cut at the optimal hard threshold does not recover the explanations that the fine-tune breaks. Smooth shrinkage does not improve on it. Both leave almost all of the change in place. In the matrix that we examined, the spectrum has no edge at the threshold, which may be why. A threshold 16 times higher recovers about three quarters of the broken explanations, but it removes the whole change from about six in ten matrices. A quarter of the whole change recovers as many, and it raises the task accuracy where that cut lowers it. Anyone who wants to carry explanations over to a fine-tune should first try a smaller step, and should treat a spectral cut as a method whose strength must be measured.

## References

- Abro, A., & Tahir, M. (2026). *Spectral unforgetting: Post-hoc recovery of damaged capabilities without retraining*. Preprint. [arXiv:2605.20296](https://arxiv.org/abs/2605.20296).
- Biderman, D., Portes, J., Ortiz, J. J. G., Paul, M., Greengard, P., Jennings, C., King, D., Havens, S., Chiley, V., Frankle, J., Blakeney, C., & Cunningham, J. P. (2024). *LoRA learns less and forgets less*. Transactions on Machine Learning Research. [arXiv:2405.09673](https://arxiv.org/abs/2405.09673).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). *Think you have solved question answering? Try ARC, the AI2 reasoning challenge*. Preprint. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457).
- Gargiulo, A. A., Crisostomi, D., Bucarelli, M. S., Scardapane, S., Silvestri, F., & Rodolà, E. (2025). *Task singular vectors: Reducing task interference in model merging*. CVPR 2025. [arXiv:2412.00081](https://arxiv.org/abs/2412.00081).
- Gavish, M., & Donoho, D. L. (2014). *The optimal hard threshold for singular values is $4/\sqrt{3}$*. Preprint. [arXiv:1305.5870](https://arxiv.org/abs/1305.5870).
- Gavish, M., & Donoho, D. L. (2017). *Optimal shrinkage of singular values*. IEEE Transactions on Information Theory, 63(4), 2137–2152. [arXiv:1405.7511](https://arxiv.org/abs/1405.7511).
- Kallel, M., Jamoussi, N., Tölle, J., Kountouris, M., & D'Eramo, C. (2026). *A spectral perspective on catastrophic forgetting*. Preprint. [arXiv:2611.38717](https://arxiv.org/abs/2611.38717).
- Loshchilov, I., & Hutter, F. (2019). *Decoupled weight decay regularization*. ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101).
- Shuttleworth, R., Andreas, J., Torralba, A., & Sharma, P. (2025). *LoRA vs full fine-tuning: An illusion of equivalence*. NeurIPS 2025. [arXiv:2410.21228](https://arxiv.org/abs/2410.21228).
- Socher, R., Perelygin, A., Wu, J., Chuang, J., Manning, C. D., Ng, A., & Potts, C. (2013). *Recursive deep models for semantic compositionality over a sentiment treebank*. EMNLP 2013. [aclanthology.org/D13-1170](https://aclanthology.org/D13-1170/).
- Wortsman, M., Ilharco, G., Kim, J. W., Li, M., Kornblith, S., Roelofs, R., Gontijo-Lopes, R., Hajishirzi, H., Farhadi, A., Namkoong, H., & Schmidt, L. (2022). *Robust fine-tuning of zero-shot models*. CVPR 2022. [arXiv:2109.01903](https://arxiv.org/abs/2109.01903).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. Preprint. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).
- Zheng, J., Cai, X., Qiu, S., & Ma, Q. (2025). *Spurious forgetting in continual learning of language models*. ICLR 2025. [arXiv:2501.13453](https://arxiv.org/abs/2501.13453).

## Appendices

### A. Reproduce

The commands below train one seed, sweep its edits and read a second run of the seed. The training seeds are 0, 1 and 2, and the random cuts use draws 0, 1 and 2. Compare the two runs of a seed before the sweep (Appendix B).

```bash
uv run python scripts/spectral_cut_narrow.py --seed 0 --device mps --cache runs/a \
    --out seed0.jsonl
uv run python scripts/spectral_cut_narrow.py --seed 0 --device mps --cache runs/b \
    --only fine_tune --out again0.jsonl
uv run python scripts/spectral_cut_narrow_stats.py seed0.jsonl seed1.jsonl seed2.jsonl \
    --repeat again0.jsonl --out papers/spectral-cut-narrow/results.jsonl
uv run python scripts/spectral_cut_narrow_spectrum.py --cache runs/a \
    --out papers/spectral-cut-narrow/spectrum.jsonl
uv run python scripts/paper_figures.py
```

The matrix of Figure 3 is `model.layers.12.mlp.up_proj.weight`. Each edit is written from a saved copy of the base weights and is then read back from the device, so no error adds up over the edits. The 477 readings of the base model are the same in all three sweeps.

### B. Training runs

Table 3 lists all ten training runs. The norm is the Frobenius norm of the whole weight change. Runs of one seed that are sound agree in their step losses to 0.003 or better over the first 50 steps. They then drift apart through rounding, and they end with norms within 15% of each other.

**Table 3.** Every training run. The runs in the study are marked "Used".

| Seed | Run | Norm of the change | Kept, of 475 | SST-2 (%) | Outcome |
| ---: | ---: | ---: | ---: | ---: | --- |
| 0 | 1 | 7.72 | 392 | 86.4 | Sound |
| 0 | 2 | 7.22 | 394 | 86.8 | Used |
| 0 | 3 | 6.76 | 400 | 89.0 | Sound |
| 0 | 4 | 7.52 | 392 | 85.2 | Sound |
| 1 | 1 | 10.33 | 334 | 89.0 | Failed: left its pair near step 205 |
| 1 | 2 | 6.55 | 387 | 86.2 | Used |
| 1 | 3 | 6.32 | 382 | 88.0 | Sound |
| 1 | 4 | 4.27 | not read | not read | Failed: wrong loss from the first update |
| 2 | 1 | 7.58 | 370 | 86.2 | Used |
| 2 | 2 | 7.20 | 372 | 87.2 | Sound |

The run numbers are labels and do not give the order of training.

Before the first run, we had set a limit of 0.05 on the mean gap in step loss between two runs of a seed. Two of the sound pairs of seed 0 exceed it, at 0.057 and 0.053, because of the late drift. We then replaced that limit with the rule in the Method. For seed 0, the run in use was chosen before the rule existed. It is one of the two middle runs by norm.

### C. Who did the work

The maintainer proposed the question in #16312. Claude Opus 5.6, in Claude Code, wrote the scripts, ran the experiment, drew the figures and wrote this paper. Fresh agents of the same model reviewed its citations and its terms. The explanations and their test prompts come from earlier runs, and each experiment file names its models.
