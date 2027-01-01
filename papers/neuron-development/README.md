# When Pythia-70m's explained neurons form

Explanations of single neurons usually describe a finished model. How much of training do they describe? We followed 86 neurons of Pythia-70m through 20 public checkpoints and 10 of OLMo 2 1B through 14 checkpoints spanning 4.05 trillion tokens, each with a passing explanation. We found that Pythia-70m's loss reaches within 1% of its final value by step 16,000, yet the median correlation with the final form is only 0.62. Of 13 explanations that hold at step 16,000 and fail later, nine pass again before the end. On 12 fresh sets of test prompts per pole, ten of 23 failures repeat on every set, and none dips between passes on a majority. The local learning coefficient rises twelvefold after step 16,000, from 41.4 to 503.6, yet its late interval changes do not track pole movement ($\rho = -0.31$) or explanation failures ($\rho = -0.33$). Deeper layers lose effective rank without becoming dormant. At the final checkpoint, fine-tuning at $10^{-5}$ raises held-out loss on Pile text and lowers it on MATH. Pythia-70m's agreement circuit shrinks from 680 neurons to 2. In OLMo 2 1B, median correlation reaches 0.52 halfway through Stage 1 and 0.84 at its end, where three of ten explanations hold before Stage 2. Neuron explanations describe one checkpoint, and neither loss nor local learning coefficient pinpoints when single poles settle.

**Status:** Published 2027-01-01. Changes since are in the addenda at the end.

## Introduction

Interpretability research often explains a trained network one unit at a time (Bau et al., 2017). An explanation of this kind is written for the final weights. A network changes during training, though. If a unit's function forms early and then stays, one explanation describes most of the run. If it keeps changing, an explanation is true only of the checkpoint that it was written for.

Pythia (Biderman et al., 2023) makes this question testable, because its training runs are public at many steps. Earlier work on training dynamics has tracked circuits and global measures. Examples are the formation of induction heads (Olsson et al., 2022) and the stages of a whole model (Hoogland et al., 2025). Less is known about single neurons whose explanations have passed adversarial tests. This paper asks when such neurons form, and whether their explanations hold from then on. It also asks whether their formation lines up with the plateau of the training loss. It answers research question 7, *When do neurons form during training?* ([research questions](../../docs/research-questions.md)).

The first version of this paper, on 2026-11-16, studied the 9 neurons whose explanations had passed our review then. By 2026-11-19 there were 86. This version reports all 86, with the first 9 beside them, so that a reader can see which claims held.

The paper's contributions are these:

- A measurement of 86 reviewed neuron explanations in Pythia-70m, in all six layers, at 20 checkpoints from initialisation to the end of training. It uses the review's own tests.
- Evidence that the neurons keep changing long after the loss settles. Correlations between adjacent checkpoints show that this is movement, not only an effect of the measure. Checkpoints 8,000 steps apart show steady drift late in training, not jumps.
- Evidence that the shape of a neuron's activations and the success of its explanation are two weakly related views of its formation.
- A measurement of dormant poles and effective rank in every MLP layer at the same checkpoints. It tests whether pretraining shows the signs of lost plasticity that Dohare et al. (2024) report.
- A test of plasticity itself: four checkpoints fine-tuned on the same new text, at five learning rates and five seeds, with the speed of each beside its rank.
- A measurement of a subject–verb agreement circuit of MLP neurons across the same 20 checkpoints, tracking its minimal 50% size, its overlap with the final circuit and its comparison against 64 layer-matched random neuron sets.
- A replication at 1B scale on OLMo 2 1B: 10 passing positive poles tracked across 14 public checkpoints covering 4.0T tokens of Stage 1 pretraining and the Stage 2 mid-training anneal.
- A measurement of loss-landscape degeneracy across all 28 Pythia-70m checkpoints (main and 8,000-step late grids), testing whether its changes align with late changes in the poles or explanation failures.

## Related work

Network Dissection measured how well individual units of vision networks align with semantic concepts. It also followed that alignment across training iterations (Bau et al., 2017). We ask the same kind of question of language-model neurons, with explanations in place of fixed concept labels.

The Pythia suite was built to study how language models develop across training and scale (Biderman et al., 2023). It publishes checkpoints of each model through training. PolyPythias adds nine more training runs, with other seeds, at five of its sizes (van der Wal et al., 2025). One of those sizes is the model that we study. We use one of the smallest models, so that every checkpoint can be read on one machine. OLMo (Groeneveld et al., 2024) releases public checkpoints at 1B and 7B scale trained on at least 2T tokens with SwiGLU MLPs (Shazeer, 2020) and non-parametric layer normalisation. OLMo 2 (Walsh et al., 2025) extends those releases from 1B to 32B parameters over roughly 4T to 6T pretraining tokens, adopting post-sublayer RMSNorm and a curated Stage 2 mid-training anneal on higher-quality data. Larger OLMo 2 models average multiple Stage 2 runs through weight-averaged model souping (Wortsman et al., 2022). By contrast, OLMo 2 1B runs a single Stage 2 anneal without souping (Walsh et al., 2025), isolating late pretraining drift and mid-training shift in one trajectory.

Olsson et al. (2022) found that induction heads form in a phase change early in training, and that this change is visible as a bump in the training loss. Their result links a mechanism's formation to a feature of the loss curve. Our neurons behave differently. Their formation lines up with no feature of the loss that we measured, and much of it happens after the loss has flattened.

Hoogland et al. (2025) divide the training of a small attention-only language model, of about 3 million parameters, into approximate developmental stages. They find the stage boundaries with the local learning coefficient, a measure of the degeneracy of the loss landscape (Lau et al., 2023), not with the loss. Their approach suggests a measure that may show the late changes that we find. We test that hypothesis across Pythia-70m's 28 checkpoints below.

Yao et al. (2026) track a subject–verb agreement circuit across Pythia checkpoints. In Pythia-1b, agreement emerges by step 2,000. Yet the smallest set of subject-position neurons carrying at least 50% of the agreement effect on both removal and retention shrinks from 555 at step 2,000 to 21 at step 18,000, 41 at step 50,000 and 31 at step 143,000. The main attention head also moves from L15/H7 to L13/H7. Across ten seeds of Pythia-410m, the final 50% subject-position count ranges from 6 to 255 neurons. Their evaluation compares against whole-scope ceilings and donor swaps, but tests no random neuron sets of matched size. On Pythia-70m itself, Marks et al. (2025) and Solinsky and Pakhomov (2026) study subject–verb agreement through sparse autoencoders rather than single neurons. We apply the integrated-gradients MLP neuron method of Arora et al. (2026) across Pythia-70m's 20 checkpoints, and test each step against 64 layer-matched random neuron sets and five other tasks.

## Method

**Terms.** A neuron in a transformer's MLP layer can carry a different meaning when it is strongly positive and when it is strongly negative. Following Cammarata (2026), we study one side at a time, and call it a *pole*. Our set of tested explanations stores an explanation for each pole that we have audited. An explanation is *passing* when it survives an adversarial review. In that review, a second model writes test prompts meant to break the explanation. *Hard negatives* look relevant but should not activate the pole, and *positive test prompts* should activate it. A test prompt *activates* the pole when the pole's peak activation on it reaches 0.25 of the pole's maximum, which we call its *threshold*. The explanation passes when at least 80% of the hard negatives and 60% of the positive test prompts behave as expected. Specificity is the share of hard negatives that stay quiet. Sensitivity is the share of positive test prompts that activate the pole. We call these two pass rates the review's *tests*. We write L5/N655+ for the positive pole of neuron 655 in layer 5.

**Model and checkpoints.** We read Pythia-70m (Biderman et al., 2023) at 20 checkpoints, in float32. Eleven are early: steps 0, 1, 2, 4, 8, 16, 32, 64, 128, 256 and 512. Nine are later: steps 1,000, 2,000, 4,000, 8,000, 16,000, 32,000, 64,000, 128,000 and 143,000, the last of which is the end of training.

**Poles.** We take each Pythia-70m pole whose newest record has a passing explanation, on 2026-11-19. There are 86, in all six layers: 16 in layer 0, 18 in layer 1, 9 in layer 2, 15 in layer 3, 15 in layer 4 and 13 in layer 5. A pole whose newest record does not pass would be left out, even with an older passing record, but there were none. The *first 9* are the poles of this paper's first version, chosen on 2026-11-16 as the newest passing record of each pole.

**One negative pole.** One of the 86, L3/N866−, is a negative pole. Its peak is 0.170 at every checkpoint, which is the depth of GELU's dip. So its peaks on the windows are almost all tied, and its correlation with the final form is near 0 until the last step, where it is 1 by construction. We count it among the explanations that hold, and leave it out of every correlation. The correlation results are therefore over 85 positive poles.

**Windows.** The original corpus comes from [pile-10k](https://huggingface.co/datasets/NeelNanda/pile-10k/tree/127bfedcd5047750df5ccf3a12979a47bfa0bafa), a sample of The Pile. We use 300 windows of 64 tokens from the last 200 documents of the corpus that our audits scan, and the same windows at every step.

**Measures.** For each pole and step we measure four things.

- *The correlation with the final form*, written $r$, is the Pearson correlation between the pole's peak activations on the 300 windows at that step and at step 143,000:

  $$
  r_t = \mathrm{corr}(a_t, a_{143000})
  $$

  Here $a_t$ is the vector of the pole's peak activations on the 300 windows at step $t$.
- *The correlation with the checkpoint before* is the same correlation with the previous checkpoint in the list.
- *Whether the explanation holds*: the recorded test prompts are run again, and the explanation holds when both pass rates reach the tests' thresholds. The threshold at each step is 0.25 of a scaled maximum: the recorded maximum, times the step's largest window activation divided by the last step's.
- *The loss* is the mean next-token loss on the 300 windows.

**Reproduction of the first run.** We ran the first 9 poles again with the same code before the full run. No pass or fail, pass rate or formation step changed. The largest numeric change was $2.5 \times 10^{-4}$ in a step's maximum, which is float rounding.

## Does the loss settle before the poles?

The first question is whether the poles have taken their final form by the time the loss stops falling. On the 300 windows, the loss falls from 11.09 at step 0 to 3.62 at step 16,000. That is within 1% of its final 3.59, and the loss changes little after step 32,000 (Figure 1, right). At step 16,000, however, the median correlation of the 85 poles with their final activations is 0.62. The middle half of the poles lie between 0.48 and 0.73, and the range is 0.26 to 0.98. The median rises to 0.71 at step 32,000, 0.80 at step 64,000 and 0.94 at step 128,000 (Figure 1, left). The first 9 had a median of 0.48 at step 16,000.

![Training loss settles by step 16,000, but the passing poles keep changing](media/development.svg)

**Figure 1.** Training loss settles by step 16,000, but the passing poles keep changing. Left: the median correlation of the 85 positive poles with their final activations, by training step on a log scale. The band holds the middle half of the poles, and the dashed line is the median of the first 9. Right: the mean next-token loss on the same 300 windows. In each panel a moving dot steps through the 20 checkpoints, and a counter names the step. So the poles can be seen still moving after the loss has stopped. The vertical line marks step 16,000, by which the loss is within 1% of its final value.

A correlation with the final checkpoint must reach 1 at the end, so a pole that drifts steadily looks as if it forms late. Correlations between adjacent checkpoints test this (Figure 2, right). Between steps 8,000 and 16,000 the median is 0.79. It is 0.78 between steps 16,000 and 32,000, and again between 32,000 and 64,000. It is 0.82 between steps 64,000 and 128,000. Each doubling of steps after the loss settles thus moves the poles about as much as the doubling before it. The poles keep moving through the second half of training, so the late change is not only an effect of the measure.

## When does each explanation start to hold?

The second question is whether each pole's explanation holds from some step onwards. We record the first step after which the recorded test prompts pass the gates at every later checkpoint. For 38 of the 86 poles this step is 16,000 or earlier. For 10 it is step 32,000, and for 38 it is step 64,000 or later (Figure 2, left). The first 9 split in the same proportion, 4 and 5 (Table 1). 51 of the 86 explanations pass at step 16,000 itself, but 13 of those fail again at a later checkpoint.

![Half the explanations hold only after the loss settles, and the poles keep moving](media/holding.svg)

**Figure 2.** Half the explanations hold only after the loss settles, and the poles keep moving. Left: the share of the 86 explanations that hold without a break from each step on. The dashed line is the first 9. Right: each positive pole's correlation with the checkpoint before, as the median and a band for the middle half of the poles. The vertical line marks step 16,000.

| Pole | Holds without a break from | Correlation 0.5 first reached | Correlation at step 16,000 |
| --- | --- | --- | --- |
| L5/N655+ | 2,000 | 32,000 | 0.38 |
| L5/N674+ | 8,000 | 32,000 | 0.37 |
| L5/N1256+ | 16,000 | 8,000 | 0.63 |
| L1/N535+ | 16,000 | 32,000 | 0.45 |
| L4/N566+ | 64,000 | 4,000 | 0.73 |
| L2/N1181+ | 128,000 | 64,000 | 0.48 |
| L4/N751+ | 128,000 | 64,000 | 0.29 |
| L4/N216+ | 143,000 | 4,000 | 0.74 |
| L4/N812+ | 143,000 | 1,000 | 0.73 |

**Table 1.** The first 9 poles, as the first version reported them. The re-run gives the same values. The first column gives the first step from which the pole's recorded test prompts pass the review's tests at every later checkpoint. The second gives the first step at which its correlation with its final activations reaches 0.5. The third gives that correlation at step 16,000, where the loss has settled.

Explanations therefore settle at very different times. At the step where the loss has settled, fewer than half of them describe the model.

## Does formation line up with the loss plateau?

The third question is whether the poles form when the loss flattens. If they did, most poles would reach a high correlation with their final form near step 16,000. Of the 85 positive poles, 16 reach a correlation of 0.8 by step 16,000, 25 by step 32,000 and 43 by step 64,000. The median pole reaches it at step 64,000, four times as many steps as the loss needs to settle. Formation, measured this way, does not line up with the loss plateau. The first 9 gave the same answer: only two of them reached 0.8 before step 128,000, both at step 64,000.

## Formation by layer

The 86 poles cover all six layers, where the first 9 covered four. Table 2 gives each layer's poles. Layer 0's poles take their final shape earliest, with a median correlation of 0.90 at step 16,000. Its median pole reaches 0.8 at step 8,000. Layer 2's poles are the latest by both measures: one of its 9 explanations holds from step 16,000 or earlier. Layer 1 has the most explanations that hold early, 9 of 18, and layer 3 the highest share, 8 of 14. Yet both layers' shapes settle late.

| Layer | Positive poles | Median correlation at step 16,000 | Median first step with correlation 0.8 | Explanations that hold from step 16,000 or earlier | Median step from which the explanation holds |
| --- | --- | --- | --- | --- | --- |
| 0 | 16 | 0.90 | 8,000 | 8 | 40,000 |
| 1 | 18 | 0.60 | 64,000 | 9 | 24,000 |
| 2 | 9 | 0.46 | 128,000 | 1 | 128,000 |
| 3 | 14 | 0.61 | 128,000 | 8 | 10,000 |
| 4 | 15 | 0.72 | 128,000 | 6 | 64,000 |
| 5 | 13 | 0.53 | 128,000 | 6 | 32,000 |

**Table 2.** Formation by layer, over the 85 positive poles. A median of two middle values is their mean. Layer 3's negative pole, left out here, holds from step 128,000.

## Do explanations that fail come back?

51 of the 86 explanations hold at step 16,000, and 13 of those fail at one or more later checkpoints. Such a failure can mean two things. The explanation can be lost, so that the pole no longer does what it says. Or the pass rates can sit near a gate, so that one or two test prompts cross it by chance. French (1999) reviews a test from the study of forgetting: a network that seems to have forgotten a task can often relearn it quickly, which the literature calls savings. As an analogue, which is our own step, we ask whether a failed explanation passes again at a later checkpoint.

The last checkpoint cannot answer this question. Every explanation holds at step 143,000 by selection, because we wrote and reviewed each one for the final model. So only a pass at an intermediate checkpoint, 32,000, 64,000 or 128,000, counts as a return. For each failure, we also count the test prompts by which it fell short. That is the number of hard negatives that would have had to stay quiet, or of positive test prompts that would have had to fire, for both tests to hold. Each record has 20 hard negatives and 10 positive test prompts, so one test prompt moves specificity by 0.05 and sensitivity by 0.10.

Most of the 13 come back. 9 pass again at an intermediate checkpoint: six at step 64,000 and three at step 128,000 (Figure 3, Table 3). One of them, L1/N1124+, fails again at 128,000 by one test prompt. The other four fail at every intermediate checkpoint after their first failure, and hold again only at the final step. The 13 fail at 23 checkpoints in all. 13 of these failures are one test prompt short of a gate, 5 are two short, and 5 are three or more short. For comparison, 18 of the 130 passing checkpoints of the 51 explanations between steps 32,000 and 128,000 sit exactly at a gate, one test prompt from failing. So most failures are the same kind of event as those passes, seen from the other side of the gate.

Only two poles lose their explanation by a wide margin, and both move back towards it. L5/N659+ falls to a specificity of 0.10 at step 32,000, 14 test prompts short. It misses by one test prompt at 64,000 and holds from 128,000. L4/N216+ falls to 0.05 at steps 32,000 and 64,000, 15 test prompts short each time, and is one test prompt short at 128,000. Both lose specificity, not sensitivity. At those steps their poles fire on most of their hard negatives, so they respond to more than their explanations say. L3/N1795+, 4 test prompts short at 64,000, and L2/N184+, 3 short at 128,000, sit between the two kinds.

![A grid of the 13 poles against the checkpoints from step 16,000 to 143,000. Most failures are one or two test prompts short, and most poles pass again before the final step.](media/savings.svg)

**Figure 3.** Most explanations that fail after step 16,000 miss by a test prompt or two, then pass again. The 13 poles whose explanations hold at step 16,000 and fail at a later checkpoint. A circle holds, and a triangle fails, with the number of test prompts by which it fell short of the nearer gate. The rows above the line pass again at an intermediate checkpoint. The final checkpoint holds for every pole by selection.

| Pole | Short at 32,000 | Short at 64,000 | Short at 128,000 | First intermediate pass after a failure |
| --- | --- | --- | --- | --- |
| L1/N1124+ | 1 | holds | 1 | 64,000 |
| L1/N1770+ | 1 | holds | holds | 64,000 |
| L2/N78+ | 2 | holds | holds | 64,000 |
| L3/N1361+ | 1 | holds | holds | 64,000 |
| L4/N579+ | 1 | holds | holds | 64,000 |
| L4/N639+ | 2 | holds | holds | 64,000 |
| L1/N1480+ | 2 | 1 | holds | 128,000 |
| L2/N1181+ | holds | 1 | holds | 128,000 |
| L5/N659+ | 14 | 1 | holds | 128,000 |
| L2/N184+ | 1 | 1 | 3 | none |
| L3/N1795+ | 2 | 4 | 2 | none |
| L4/N1916+ | holds | 1 | 1 | none |
| L4/N216+ | 15 | 15 | 1 | none |

**Table 3.** The test prompts by which each of the 13 explanations fell short of the nearer gate at each checkpoint after step 16,000. "Holds" means that both gates hold. The last column gives the first intermediate checkpoint at which the explanation holds again after its first failure.

### A second set of test prompts

Each pass rate above comes from the record's one set of 20 hard negatives and 10 positive test prompts. So a failure that is one test prompt short can come from that set alone. To test this, a new draw of the model that wrote the first sets, Muse Spark 1.3, wrote a second set for each of the 13 explanations (#5556). It used the same review prompt, which does not show the first set. Each second set went through the review's token check, as the first set did. We measured the second sets at the same five checkpoints, with the same windows, scale and gates. A re-run of the first sets at these checkpoints gives the same pass rates as before.

| Pole | 16,000 | 32,000 | 64,000 | 128,000 | 143,000 |
| --- | --- | --- | --- | --- | --- |
| L1/N1124+ | holds / holds | 1 / holds | holds / holds | 1 / 2 | holds / 2 |
| L1/N1770+ | holds / 5 | 1 / 1 | holds / holds | holds / holds | holds / holds |
| L2/N78+ | holds / 7 | 2 / 7 | holds / 2 | holds / 7 | holds / 6 |
| L3/N1361+ | holds / 3 | 1 / 1 | holds / holds | holds / holds | holds / holds |
| L4/N579+ | holds / 2 | 1 / 1 | holds / 1 | holds / 5 | holds / 6 |
| L4/N639+ | holds / holds | 2 / 2 | holds / holds | holds / holds | holds / holds |
| L1/N1480+ | holds / holds | 2 / 4 | 1 / 6 | holds / 2 | holds / holds |
| L2/N1181+ | holds / holds | holds / 2 | 1 / 1 | holds / 1 | holds / 1 |
| L5/N659+ | holds / 1 | 14 / 12 | 1 / holds | holds / holds | holds / holds |
| L2/N184+ | holds / holds | 1 / 3 | 1 / 5 | 3 / 1 | holds / holds |
| L3/N1795+ | holds / 1 | 2 / holds | 4 / holds | 2 / holds | holds / holds |
| L4/N1916+ | holds / 7 | holds / 11 | 1 / 6 | 1 / 6 | holds / 9 |
| L4/N216+ | holds / holds | 15 / 15 | 15 / 14 | 1 / holds | holds / holds |

**Table 4.** The test prompts by which each of the 13 explanations fell short of the nearer gate, on the record's test prompts and then on the second set ("first / second"). "Holds" means that both gates hold. The first set holds at steps 16,000 and 143,000 by selection. The second set does not.

The second set was not chosen to pass at any checkpoint, and it is harder. It fails 7 of the 13 explanations at step 16,000. It also fails 5 at step 143,000, the model that the explanations were written for: L1/N1124+, L2/N78+, L4/N579+, L2/N1181+ and L4/N1916+. For these 5 poles the second set rejects the explanation itself, so its failures at the earlier checkpoints say little about those checkpoints.

The other 8 poles hold on both sets at step 143,000, and on them the two sets mostly agree. Of the first set's 16 failures at steps 32,000 to 128,000, 11 also fail on the second set. That includes 7 of the 11 failures that are one or two test prompts short. Of the first set's 8 passes at those steps, only one fails on the second set. Over all 13 poles, 17 of the 23 failures repeat. But 8 of the 16 passes also fail on the second set, 7 of them on the 5 poles that it rejects.

The deep failures repeat. On the second set, L4/N216+ is 15 and 14 test prompts short at steps 32,000 and 64,000, and L5/N659+ is 12 short at step 32,000. At step 32,000, 9 of the 11 explanations that fail there on the first set also fail there on the second.

So the 13 do not show that explanations are commonly lost once the loss settles. Most fail by one or two test prompts and pass again at the next checkpoint. But these failures are not only noise from one set of test prompts: where both sets hold at the final step, they fail at the same checkpoints in 11 of 16 cases. This agreement leaves open whether the adjacent checkpoints pass on fresh sets. We test that question below. The two deep failures show something else. L5/N659+ drifts from its explanation for a stretch of training and then passes again before the final step. L4/N216+ comes back to within one test prompt by step 128,000, but it passes only at the final step, which the selection guarantees. That return resembles savings more than forgetting, although training here never left the same data.

## Do the late changes come in jumps?

Between steps 64,000 and 143,000 the main run reads only one checkpoint. So it cannot tell steady drift from a few sudden jumps, and its adjacent correlations compare intervals that double in length. Elhage et al. (2022) see features "jump" between configurations in toy models during training, and suspect that smooth loss curves in larger models hide many small jumps (review in [`toy-models-of-superposition.md`](../../docs/literature/toy-models-of-superposition.md)). Jumps and drift give different trajectories for single poles. A jump gives one interval with a low correlation, and drift gives a steady one. We therefore read 11 checkpoints from step 64,000 to 143,000, one every 8,000 steps (7,000 for the last), with the same windows and test prompts (#4156).

This run measures 84 of the 86 poles. Since the main run, the newest records of L1/N1365+ and L5/N1603+ no longer pass the adversarial review, so the script leaves them out. L5/N674+ and L3/N1350+ have a newer record that passes it, with other test prompts. At the three shared steps their pass rates move by one test prompt and their verdicts stay the same. Every other row at steps 64,000, 128,000 and 143,000 is the same as in the main run. The loss on the windows stays between 3.57 and 3.60.

The poles drift (Figure 4, left). Over each 8,000 steps the median correlation with the checkpoint before is 0.92 at first and rises slowly to 0.95 from step 120,000 on. The median correlation with the final form rises steadily: 0.80 at step 64,000, 0.86 at 80,000, 0.91 at 96,000, 0.93 at 112,000 and 0.94 at 128,000. No single pole shows a jump. For each of the 83 positive poles, we compare its lowest 8,000-step correlation with its own median one. No pole's lowest is more than 0.2 below its median, and only one is more than 0.1 below: L2/N1624+, with 0.73 between steps 72,000 and 80,000 against its median of 0.84. At this resolution, the late change is steady drift, not jumps. Movement within an interval of 8,000 steps, or jumps too small for a correlation over 300 windows to show, are not excluded.

The verdicts do not drift as smoothly (Figure 4, right). 60 of the 84 explanations hold at steps 64,000, 128,000 and 143,000, the main run's late checkpoints. 14 of these 60 fail at one or more of the new checkpoints between them. Their 32 failures are mostly near a gate: 26 are one test prompt short, 4 are two short, and 2 are five short, both for L5/N767+. Six of the 14 are explanations that the main run counts as holding without a break from step 16,000 or earlier. So with more checkpoints, the step from which an explanation holds moves later, and 46 of the 84 hold without a break from step 64,000 on, not 60. The failures at each checkpoint fall from 23 at step 64,000 to about 10 from step 96,000 on, as the poles near their final form. These failures are the same kind of event as those after step 16,000 (Table 3): most sit one test prompt from a gate, and the explanation passes again at the next checkpoint or the one after it.

![Between the main run's late checkpoints, the poles drift smoothly, but explanations fail and come back](media/late.svg)

**Figure 4.** Between the main run's late checkpoints, the poles drift smoothly, but explanations fail and come back. Left: 83 positive poles, at one checkpoint every 8,000 steps from step 64,000 to 143,000. The solid line is the median correlation with the checkpoint before, and the band holds the middle half of the poles. The dashed line is the median correlation with the final form. Right: the number of the 84 explanations that fail at each checkpoint, by one test prompt (light) and by more (dark). Every explanation holds at step 143,000 by selection.

## Do the layers lose plasticity?

Dohare et al. (2024) find that networks that lose plasticity in continual learning also gain dormant units and lose effective rank. Pretraining on one data stream is not continual learning. Still, the late change above invites the question: do Pythia-70m's MLP layers show either sign? We measured all 4,096 poles of each layer at the same 20 checkpoints, on the same 300 windows, 18,782 tokens in all (#5134).

**Measures.** A positive pole is active on a token when its activation is above 0, and a negative pole when it is below 0. GELU keeps the sign of its input, so this rule matches Dohare et al.'s rule for ReLU units. A pole is *dormant* when it is active on under 1% of tokens, and *never-firing* when it is active on none. A second rule counts a pole as active at 0.25 times its own maximum at that step, which is the review's line. The *effective rank* of a layer is the exponential of the entropy of its activation matrix's normalised singular values (Roy & Vetterli, 2007). We compute it on a seeded sample of 2,000 tokens, the size that Dohare et al. use, and also on all tokens.

![Pythia-70m's deep MLP layers collapse early, recover, then slowly lose rank](media/dormant.svg)

**Figure 5.** Pythia-70m's deep MLP layers collapse early, recover, then slowly lose rank. Left: the share of each layer's 4,096 poles that are dormant by the sign rule, by training step on a log scale. Right: each layer's effective rank on 2,000 tokens. Step 0 is the random initialisation.

| Step | Dormant L3 / L4 / L5 (%) | Never-firing L5 (%) | Dormant at the line, L0–L5 (%) | Effective rank L0 / L1 / L2 / L3 / L4 / L5 |
| ---: | --- | ---: | --- | --- |
| 0 | 0 / 0 / 0 | 0 | 0.0–1.0 | 741 / 884 / 892 / 902 / 895 / 895 |
| 32 | 3.74 / 6.37 / 11.60 | 1.00 | 0.0–19.5 | 741 / 857 / 770 / 669 / 591 / 522 |
| 64 | 0.73 / 3.00 / 6.57 | 0.78 | 0.0–10.7 | 741 / 861 / 773 / 659 / 537 / 433 |
| 512 | 0 / 0 / 0 | 0 | 0.0–0.2 | 749 / 977 / 1,036 / 1,056 / 1,054 / 1,026 |
| 4,000 | 0 / 0 / 0.05 | 0 | 0.0–0.5 | 798 / 1,222 / 1,238 / 1,306 / 1,292 / 1,273 |
| 16,000 | 0 / 0 / 0.05 | 0 | 0.3–1.4 | 749 / 1,284 / 1,099 / 1,261 / 1,253 / 1,193 |
| 143,000 | 0.24 / 0.07 / 0.37 | 0 | 3.1–8.3 | 742 / 1,261 / 907 / 1,058 / 1,005 / 882 |

**Table 5.** Dormant poles and effective rank at seven of the 20 checkpoints. "Dormant at the line" gives the lowest and highest layer. Layers 0 to 2 never have more than 0.4% dormant poles by the sign rule. `results.dormant.jsonl` holds every step and layer.

Figure 5 and Table 5 give the answer, which has three parts.

- **An early collapse that recovers.** From step 16 to step 128, the deeper layers lose rank and gain dormant poles. Layer 5's rank falls from 895 to 433 by step 64. At step 32, 11.6% of its poles are dormant and 1.0% never fire. By step 512 no pole is dormant, and every layer from 1 to 5 has a higher rank than at initialisation.
- **A slow loss of rank late in training.** Layers 2 to 5 reach their highest rank near steps 2,000 to 4,000. They then lose rank until the end, after the loss has settled. Layer 5 falls from 1,281 at step 2,000 to 882, below its rank at initialisation. Layer 1 keeps its rank, and layer 0 barely moves.
- **Few dormant poles by the sign rule, more at the line.** Late in training, at most 0.37% of a layer's poles are dormant by the sign rule, and none never fires. At the review's line, the dormant share rises in every layer after step 4,000, to 3.1% to 8.3% at the end. So the poles do not stop firing. Instead, more of them reach a quarter of their maximum on very few tokens, which is sparser firing.

The rank on all 18,782 tokens shows the same shape at each step. So Pythia-70m shows the falling rank of Dohare et al., late and in its deeper layers. It does not show their dormant units, by their own rule. This does not show a loss of plasticity, which needs a test of how well the late checkpoints learn new data. It agrees with the late movement of the passing poles above. The next section runs that test.

## Do the late checkpoints learn new text more slowly?

A falling rank is a sign of lost plasticity, not a test of it. We tested it directly (#6524). We fine-tuned the checkpoints at steps 4,000, 16,000, 64,000 and 143,000 on the same new text, and compared how fast each one's loss fell. Step 4,000 is where layers 2 to 5 have their highest rank, and step 143,000 is where they have their lowest.

**Setup.** Here “new” means new to this fine-tune. We cannot rule out overlap with pretraining. The new text is 1,956 windows of 64 tokens, cut from the first 300 documents of the corpus. The held-out text is 300 windows from the last 200 documents, the documents that the rest of this paper reads. No window is in both. Each run trains every weight with AdamW for 120 updates of 16 windows, which is one pass over the new text. The *held-out loss* is the mean next-token cross-entropy on the 300 held-out windows. We measure it every 10 updates. Each checkpoint runs at five learning rates, from $10^{-6}$ to $10^{-4}$, and with five seeds. A seed fixes the order of the windows, and every checkpoint sees the same order. We did not tune a rate for any one checkpoint, because a rate that suits one may not suit another. We report the *fall*, the share by which the held-out loss drops from the checkpoint's own starting loss.

![At a rate of 1e-5, only the final checkpoint shows a rise in held-out loss on the original corpus](media/plasticity.svg)

**Figure 6.** At a rate of 1e-5, only the final checkpoint shows a rise in held-out loss on the original corpus. Left: the fall in held-out loss while each checkpoint trains on the new text at a rate of $10^{-5}$, as the mean of five seeds. Right: the fall after 120 updates at each rate up to $3 \times 10^{-5}$. One line for each checkpoint. A fall below zero is a rise in loss.

| Checkpoint | $10^{-6}$ | $3 \times 10^{-6}$ | $10^{-5}$ | $3 \times 10^{-5}$ | $10^{-4}$ | Effective rank L2 / L3 / L4 / L5 |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4,000 | 0.27 (0.00) | 0.45 (0.00) | 0.54 (0.01) | 0.02 (0.02) | −3.44 (0.11) | 1,238 / 1,306 / 1,292 / 1,273 |
| 16,000 | 0.29 (0.00) | 0.48 (0.01) | 0.57 (0.01) | 0.11 (0.02) | −3.01 (0.07) | 1,099 / 1,261 / 1,253 / 1,193 |
| 64,000 | 0.28 (0.00) | 0.48 (0.01) | 0.49 (0.03) | −0.47 (0.03) | −5.66 (0.30) | 832 / 1,200 / 1,197 / 1,085 |
| 143,000 | −0.00 (0.01) | −1.44 (0.03) | −6.55 (0.05) | −14.70 (0.20) | −40.60 (4.05) | 907 / 1,058 / 1,005 / 882 |

**Table 6.** The fall in held-out loss (%) after 120 updates, as the mean over five seeds, with the standard deviation in brackets, at each learning rate, beside each checkpoint's effective rank. A negative fall is a rise in loss. `results.plasticity.jsonl` holds every curve.

Figure 6 and Table 6 give the answer, which has three parts.

- **Steps 4,000, 16,000 and 64,000 learn at one speed.** At each of the first three rates, their falls differ by under 0.05 points, which is as much as the spread between seeds allows (Table 6). At $10^{-5}$, the best of the five rates for all three, the fall after 120 updates is 0.54%, 0.57% and 0.49%. The effective rank of layer 2 differs by a third between steps 4,000 and 64,000, so rank does not predict speed here.
- **The final checkpoint does not learn the text.** At the lowest rate it stays at its starting loss, with a fall of 0.00%. At every higher rate its loss rises, by 6.6% at $10^{-5}$, and it rises within the first 10 updates. At the same rates the other three checkpoints still fall, or rise by less.
- **The higher rates damage every checkpoint.** At $10^{-4}$ all four lose, and the final one loses most. A fine-tune at too high a rate undoes pretraining, so only the lower rates test plasticity.

On the original corpus the falls are small, at most 0.6%. Still, they are about 50 times the spread between seeds. So the checkpoints from step 4,000 to 64,000, whose rank falls by 33% in layer 2, learn equally fast. This agrees with the finding that the rank falls without the poles going dormant. It does not support a loss of plasticity before step 64,000. The final checkpoint differs, but one cause is that its weights are the end of a schedule that decays the learning rate to a small value. Adam, started from empty moment estimates and with no warmup, makes a larger step than the checkpoint was trained with.

**A warmup does not restore it.** We repeated the runs of steps 4,000, 64,000 and 143,000 with a linear warmup: the rate rises from 0 to its value over the first 30 of the 120 updates (#15377). The seeds, the text and the rates are the same.

| Checkpoint | Warmup | $10^{-6}$ | $3 \times 10^{-6}$ | $10^{-5}$ | $3 \times 10^{-5}$ |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,000 | none | 0.27 (0.00) | 0.45 (0.00) | 0.54 (0.01) | 0.02 (0.02) |
| 4,000 | 30 updates | 0.25 (0.00) | 0.44 (0.01) | 0.54 (0.02) | 0.11 (0.01) |
| 64,000 | none | 0.28 (0.00) | 0.48 (0.01) | 0.49 (0.03) | −0.47 (0.03) |
| 64,000 | 30 updates | 0.26 (0.00) | 0.46 (0.01) | 0.51 (0.02) | −0.32 (0.04) |
| 143,000 | none | −0.00 (0.01) | −1.44 (0.03) | −6.55 (0.05) | −14.70 (0.20) |
| 143,000 | 30 updates | 0.04 (0.02) | −1.19 (0.02) | −5.75 (0.11) | −13.39 (0.32) |

**Table 6a.** The fall in held-out loss (%) after 120 updates, as in Table 6, with and without a warmup. `results.warmup.jsonl` holds the warmup curves.

The warmup removes about 10% of the final checkpoint's rise in loss at $10^{-5}$ (from 6.55% to 5.75%) and 9% at $3 \times 10^{-5}$. It does not change the sign: the final checkpoint's loss still rises at every rate from $3 \times 10^{-6}$ up, and at $10^{-6}$ it gains 0.04%, against 0.27% to 0.28% for steps 4,000 and 64,000. The warmup lowers the early falls of the other two checkpoints a little too, because it spends the first updates at a smaller rate. So a start that is too abrupt explains little of the final checkpoint's behaviour. This test did not find the final checkpoint's weights able to learn the new text at these rates, which is what a lost capacity, or a minimum that is too sharp for any rate here, would look like. It cannot tell those two apart. We used one warmup length.

**The GPU's gradients do not change this.** The runs of Tables 6 and 6a used PyTorch's fused attention kernels on a CUDA GPU, which give wrong gradients for this model ([`docs/analyses/cuda-attention-gradients.md`](../../docs/analyses/cuda-attention-gradients.md)). So we repeated 55 of the 175 runs on the CPU (#15636). At steps 4,000, 16,000 and 64,000, each fall is within 0.02 points of the one in the tables' runs at the same seed, at every rate up to $3 \times 10^{-5}$. The final checkpoint does slightly better than the tables say. Over five seeds with no warmup, its fall is 0.03% at $10^{-6}$ (−0.00% in Table 6), −1.40% at $3 \times 10^{-6}$ (−1.44%) and −6.42% at $10^{-5}$ (−6.55%). It still loses at every rate from $3 \times 10^{-6}$ up. The tables keep the values from the GPU. `results.plasticity.exact.jsonl` holds the new curves.

**A second corpus (#15382).** We used the counting and probability subset of [MATH](https://huggingface.co/datasets/EleutherAI/hendrycks_math/tree/21a5633873b6a120296cce3e2df9d5550074f4a3/counting_and_probability). Each document pairs a problem with its worked solution. We cut each document separately and took the first 1,956 whole windows from the training split and 300 from the test split. No window occurs in both. At $10^{-5}$ we repeated the 120 updates from steps 64,000 and 143,000, with the same five window orders and both warmup schedules. We also repeated the final checkpoint on the original corpus with seed 0. All 22 runs used 32-bit floats on Apple’s MPS device.

| Corpus | Checkpoint | No warmup | 30 updates of warmup |
| --- | ---: | ---: | ---: |
| MATH | 64,000 | 19.12 (0.05) | 18.33 (0.05) |
| MATH | 143,000 | 19.69 (0.09) | 19.51 (0.12) |
| Original | 143,000 | −6.37 | −5.63 |

**Table 6b.** Fall in held-out loss (%) after 120 updates at $10^{-5}$. The MATH rows give the mean and sample standard deviation over five window orders. The original corpus row gives seed 0 alone. `results.math.jsonl` holds all 22 curves.

**The direction depends on the text.** With seed 0 and no warmup, the final checkpoint's held-out loss rose from 3.624 to 3.855 on the original corpus and fell from 3.176 to 2.553 on MATH. On MATH the final checkpoint improved more than step 64,000 for every paired order under both schedules. The rise on the original corpus therefore cannot establish a general loss of plasticity at this rate. The test measures next-token prediction on worked problems. It does not measure how often the model solves a problem correctly or how much it retains on other tasks.

## A second training run

### Seed 1 pilot

All the results above come from one training run. PolyPythias trained the same model nine more times, with other seeds (van der Wal et al., 2025). Seed 1 is the first of these. Its neurons are not the units of the original run, so we audited its own poles. We drew 18 positive poles at random, three in each layer, and gave each the same adversarial review as our set of tested explanations. 11 passed (Table 8). The other 7 need revision. The seed's records are in `seed1/`, apart from our set of tested explanations. Then we measured the 11 poles at the same 20 checkpoints, on the same 300 windows, with the same script.

The poles take shape on about the original schedule (Figure 7, left, and Table 7). At step 16,000, the median correlation of seed 1's poles with their final form is 0.55, against 0.62 for the original run. At step 64,000 it is 0.78, against 0.80. The correlations between adjacent checkpoints are also close. From step 16,000 to step 128,000 their medians are 0.75 to 0.81 in seed 1, and 0.78 to 0.82 in the original run.

The explanations hold later (Figure 7, right). Only 1 of seed 1's 11 explanations holds without a break from step 16,000 or earlier, against 38 of the original run's 86 (Fisher's exact test, two-sided p = 0.046). 9 of the 11 hold only from step 64,000 or later, and 5 only from step 128,000. 6 of the 11 pass at step 16,000 itself, but 5 of these fail again at a later checkpoint.

Seed 1's loss also settles later. On the same windows, its loss at step 16,000 is 3.63, 2.8% above its final 3.53. It comes within 1% of its final value only at step 64,000, where the original run's loss is within 1% from step 16,000. Measured from each run's own settled step, the two runs agree: 6 of seed 1's 11 explanations hold from step 64,000 or earlier, and 38 of the original run's 86 hold from step 16,000 or earlier. So the later explanations of seed 1 may follow its later loss, not a different order of formation. In both runs, many explanations hold only after the loss settles, and 5 of seed 1's hold only from step 128,000.

With 11 poles, the median first step with $r \geq 0.8$ is coarse. Seed 1's median correlation is 0.78 at step 64,000, just under the level. So its median first step is 128,000, against 64,000 for the original run (Table 7), although the two curves are close.

![In a second run of Pythia-70m, poles take shape on time but explanations hold later](media/seeds.svg)

**Figure 7.** In a second run of Pythia-70m, poles take shape on time but explanations hold later. Left: the median correlation of each run's positive poles with their final form, by training step on a log scale. The solid line and its band (the middle half of the poles) are the original run's 85 positive poles. The dashed line with a ring at each checkpoint shows the 11 pilot poles of PolyPythias seed 1. Right: the share of each run's explanations that hold without a break from each step on. The vertical line marks step 16,000.

| | Original run | Seed 1 |
| --- | ---: | ---: |
| Poles (positive) | 86 (85) | 11 (11) |
| Correlation with the final form at step 16,000: quartiles | 0.48 / 0.62 / 0.73 | 0.36 / 0.55 / 0.66 |
| Median first step with $r \geq 0.8$ | 64,000 | 128,000 |
| Hold from step 16,000 or earlier | 38 | 1 |
| Hold from step 32,000 | 10 | 1 |
| Hold from step 64,000 or later | 38 | 9 |
| Loss at step 16,000 / at the end | 3.62 / 3.59 | 3.63 / 3.53 |

**Table 7.** The original run and PolyPythias seed 1, measured the same way. `figures_development_seeds.py` prints these from `results.jsonl` and `results.seed1.jsonl`.

| Pole of seed 1 | What it detects | $r$ at step 16,000 | First step with $r \geq 0.8$ | Holds from step |
| --- | --- | ---: | ---: | ---: |
| L0/N889+ | The token of a fixed set of words such as *appropriate* and *corresponding* | 0.55 | 128,000 | 128,000 |
| L0/N182+ | The word-start pieces *Co* and *Ca* of split words | 0.57 | 128,000 | 64,000 |
| L0/N1075+ | The piece *ut* split out of a word | 0.36 | 128,000 | 8,000 |
| L1/N219+ | Short pieces of a word that the tokenizer splits | 0.22 | 128,000 | 128,000 |
| L1/N862+ | The prefix piece *re* or *rem* before a stem | 0.65 | 64,000 | 64,000 |
| L2/N586+ | Words about thinking, possibility and responsibility | 0.35 | 128,000 | 128,000 |
| L2/N491+ | A function word after a word that opens a time, place or condition | 0.36 | 128,000 | 128,000 |
| L3/N803+ | Words that place something in time relative to the present | 0.67 | 64,000 | 32,000 |
| L4/N1122+ | Friendly wording that looks forward or invites the reader | 0.66 | 64,000 | 64,000 |
| L4/N364+ | Split pieces of names, in formal or advisory writing | 0.68 | 64,000 | 64,000 |
| L5/N952+ | Two or more parties that act as a set | 0.51 | 128,000 | 128,000 |

**Table 8.** The 11 poles of seed 1 that passed the pilot review. The 7 that need revision are L1/N1169+, L2/N1651+, L3/N632+, L3/N1481+, L4/N1869+, L5/N681+ and L5/N762+.

### Does the pilot result repeat?

We drew another 72 positive poles of seed 1, 12 per layer. We planned 48 draws. After 20 of the first 43 reviews passed, we added a block of 24 draws to reach about 30 passes. We made this choice before we measured the new poles at earlier checkpoints. In all, 33 passed (Table 9). We measured them with the 11 pilot poles. All 220 rows for the pilot poles agree exactly with the first measurement.

| Sample | Reviewed | Passed | Hold from step 16,000 | Hold from step 32,000 | Hold from step 64,000 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seed 1 pilot | 18 | 11 | 1 | 2 | 6 |
| Seed 1 new draws | 72 | 33 | 11 | 17 | 22 |
| Seed 1 combined | 90 | 44 | 12 | 19 | 28 |
| Original run | — | 86 | 38 | 48 | 61 |

**Table 9.** Each step counts explanations that hold at that checkpoint and every later one. The combined row includes the pilot once. The original run includes targeted draws.

At step 16,000 the gap is smaller in the new sample than in the pilot. 11 of 33 explanations hold from that step, against 38 of 86 in the original run (two-sided Fisher's exact test, $p = 0.306$). The combined count is 12 of 44 ($p = 0.086$). The new sample gives little evidence for the large gap in the pilot.

When we compare each run at the step where its loss settles, the difference changes direction. In seed 1, 22 of the 33 new explanations hold from step 64,000. In the original run, 38 of 86 hold from step 16,000 ($p = 0.040$). The combined count for seed 1 is 28 of 44 ($p = 0.042$). These tests share the original sample. We give the unadjusted values to describe the comparisons. Poles from one model share a training history, and a later checkpoint gives an explanation fewer chances to fail.

### Does explanation timing follow loss across nine runs?

We drew 24 positive poles per run for seeds 2 to 9, four per layer. Of the 192 explanations, 101 passed review. We measured the passing poles at the same 20 checkpoints on the same 300 windows. Table 10 includes the combined seed 1 sample and shows the original run for reference.

We marked the first checkpoint where at least half the explanations hold from then on. For loss we marked two checkpoints. The first is when loss first comes within 1% of the final loss. The second is when it enters that range and stays there through the final checkpoint. We used the absolute difference from the final loss in both cases.

| Seed | Passed | First entry | Sustained entry | Half hold | Hold from 16,000 | Hold from first entry | Hold from sustained entry |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 86 | 16,000 | 16,000 | 32,000 | 38 | 38 | 38 |
| 1 | 44 | 64,000 | 64,000 | 64,000 | 12 | 28 | 28 |
| 2 | 10 | 32,000 | 32,000 | 32,000 | 3 | 5 | 5 |
| 3 | 10 | 32,000 | 32,000 | 64,000 | 1 | 4 | 4 |
| 4 | 14 | 16,000 | 128,000 | 128,000 | 4 | 4 | 10 |
| 5 | 16 | 16,000 | 16,000 | 32,000 | 6 | 6 | 6 |
| 6 | 9 | 16,000 | 143,000 | 64,000 | 2 | 2 | 9 |
| 7 | 18 | 16,000 | 16,000 | 32,000 | 7 | 7 | 7 |
| 8 | 11 | 32,000 | 32,000 | 64,000 | 2 | 5 | 5 |
| 9 | 13 | 32,000 | 32,000 | 64,000 | 5 | 6 | 6 |

**Table 10.** Training steps for the two loss measures and the halfway point for explanations. The last three columns count explanations that hold without a break from the stated step. Seed 0 is the original run. Each of the other runs has equal weight in the correlations.

Across seeds 1 to 9, the Spearman rank correlation between the halfway point and first entry is 0.13. With sustained entry it is 0.76. For seeds 2 to 9 alone the correlations are 0.06 and 0.76. We ranked the steps across runs and gave ties their average rank. These are descriptive comparisons on nine runs, with only a few distinct steps.

Two runs account for the difference between the measures. Seeds 4 and 6 both enter the range at step 16,000. Their losses later fall more than 1% below the final value. Seed 4 stays in range only from step 128,000. Seed 6 does so only at the final checkpoint, where all nine explanations already pass by the selection rule. A temporary improvement in loss can thus delay the sustained entry. In seed 4 only 4 of 14 explanations hold from first entry, but 10 hold from sustained entry.

## Which failures repeat across fresh sets of test prompts?

A failure at one checkpoint can recur even if the explanation fails throughout training. To distinguish these cases, we fixed the 23 failures of Table 3 before collecting new scores (#15705). Each candidate is a pair of a pole and a step at which it failed. For each candidate, we compared that step with both adjacent steps on the grid of Table 4. This includes a comparison with a step at which the original set also failed. An *isolated dip* is a failure with passes at both adjacent steps on the same set. An isolated dip at step 128,000 ends with the checkpoint for which the explanation was selected. We count passes at the final checkpoint separately.

We drew 12 new sets for each of the 13 poles. Each set contains 20 hard negatives and 10 positive test prompts. Muse Spark 1.3 received the same review instructions in independent calls with no previous sets or activation scores for the new prompts. It checked each set once against the tokenizer. We kept the same set across all five checkpoints and kept every set that failed at the final checkpoint. All 156 sets were distinct. The 4,680 entries contained 4,635 distinct texts and no duplicates within a set. Independent calls can produce the same wording. The two earlier sets in Table 4 do not enter these estimates.

For each set, we subtracted each neighbor's specificity and sensitivity from the corresponding rates at the candidate step. Negative values mean worse performance at that step. We report the means and pointwise 95% percentile intervals from 10,000 bootstrap samples of 12 whole sets. These intervals describe uncertainty across sets from this reviewer. A separate two-sided exact sign test asks whether one direction is more frequent among nonzero differences. We used Holm's correction at 5% across all 92 tests, counting a comparison with only ties as having a p-value of 1.

Ten of the 23 failures recurred on all 12 sets, but no isolated dip occurred on more than five sets (Figure 8). Across 276 pairs of a candidate and a set, 193 failed and only 21 failed between two passes. The same set can contribute to several candidates, so these counts describe the sample. The final checkpoint itself failed on 92 of the 156 sets.

![Counts of failures and dips for each candidate. L2/N184+ at 64,000 and L5/N659+ at 32,000 have five dips each.](media/paired.svg)

**Figure 8.** A repeated failure need not be an isolated dip. Each row shows one of the 23 original failures. Each dot counts one of 12 fresh sets. The left column counts failures and the right counts failures between two passes. Only the rows at step 128,000 use the final checkpoint as the next step.

The direction of each transition matters. Of 14 original transitions from a pass to a failure, the fresh sets repeated 32 of 168 opportunities. For the nine transitions back to a pass before the final step, the count was 25 of 108. For the five transitions back at the final step, it was 4 of 60. Table 15 and the [counts by pole and step](results.events.jsonl) include all sets in each denominator.

Two candidates had lower specificity than both neighbors after correction. For L5/N659+ at step 32,000, specificity fell by 72.9 percentage points relative to step 16,000 and by 70.4 relative to step 64,000. The respective 95% intervals for the differences were −77.1 to −68.3 and −75.0 to −65.8 points. For L2/N184+ at step 64,000, the corresponding differences were −16.25 points (−21.25 to −11.67) and −22.5 points (−28.8 to −17.1). Both candidates gave five isolated dips in 12 sets. Neither showed lower sensitivity than both neighbors after correction.

In all, 14 of 92 directional comparisons passed the correction (adjusted p = 0.0449 each). This count includes both directions when adjacent steps were candidates. Each of the 14 had the same sign on all 12 sets. With so few sets, one tie can prevent a difference from passing the correction. The [paired estimates](results.contrasts.jsonl) show the size and uncertainty of every difference.

## Does the agreement circuit sparsify after agreement is learned?

The results above follow single poles. Yao et al. (2026) report that Pythia-1b learns subject–verb agreement by step 2,000, yet its agreement circuit shrinks sharply afterwards. Their study tests no random neuron baseline. Here we ask whether Pythia-70m's agreement circuit sparsifies after Pythia-70m learns agreement, and whether each checkpoint's circuit beats matched random neuron sets (#7186).

**Setup and measures.** We adapt the MLP-neuron agreement circuit method of Arora et al. (2026) across all 20 checkpoints of Pythia-70m, on the four syntactic structures also used by Marks et al. (2025): simple (`The senator`), across a prepositional phrase (`The senator beside the manager`), across a relative clause (`The senator that the manager liked`) and within a relative clause (`The senator that the manager`). Each pair swaps only the agreeing noun's grammatical number across our own vocabulary of 33 nouns whose singular and plural forms are single tokens in Pythia-70m's tokenizer. Unlike Arora et al. (2026), we do not remove always-active neurons by hand. We draw 300 training pairs and 40 held-out pairs per template (1,200 training and 160 held-out pairs in total, seed 0). The *agreement gap* is the mean signed logit difference $\mathrm{logit}(\text{" is"}) - \mathrm{logit}(\text{" are"})$ at the final token on the held-out clean prompts, with sign $+1$ for singular and $-1$ for plural subjects. *Held-out accuracy* is the share of held-out clean prompts where this signed logit difference is positive.

At each checkpoint we rank all 12,288 MLP neurons (six layers of 2,048 neurons) by absolute integrated-gradients attribution over 10 interpolation steps from corrupted to clean activations on the training pairs. *Mean ablation* replaces a neuron's activation at each position with its mean over a template's training prompts, clean and corrupted. Let $m(\text{all})$ be the unablated agreement gap on a template, $m(\varnothing)$ the gap with all MLP neurons mean-ablated, $m(C)$ the gap with only circuit $C$ unablated and $m(\text{all} \setminus C)$ the gap with only $C$ mean-ablated. The *ablation span* of a template is $m(\text{all}) - m(\varnothing)$, the denominator of the normalised circuit scores. *Faithfulness* is the template average of the share of the ablation span retained by $C$ alone, which corresponds to Yao et al.'s (2026) sufficiency. *Necessity* is the template average of the share of the ablation span removed when $C$ is mean-ablated, equal to one minus completeness:

$$
F(C) = \frac{m(C) - m(\varnothing)}{m(\text{all}) - m(\varnothing)}, \qquad N(C) = 1 - \frac{m(\text{all} \setminus C) - m(\varnothing)}{m(\text{all}) - m(\varnothing)}
$$

We define the *minimal 50% circuit size*, written $k_{50}$, as the smallest top-$k$ set of neurons in the attribution ranking that reaches $F(C) \ge 0.50$ and $N(C) \ge 0.50$. We find $k_{50}$ by exact bisection on the ranking rather than interpolation between powers of two. Let $C_t$ be the $k_{50}$ neuron set at step $t$ and $C_{\text{final}}$ the $k_{50}$ set at step 143,000. We measure overlap with $C_{\text{final}}$ by *shared neurons* ($|C_t \cap C_{\text{final}}|$), *share of final circuit* ($|C_t \cap C_{\text{final}}| / |C_{\text{final}}|$) and *Jaccard overlap* ($|C_t \cap C_{\text{final}}| / |C_t \cup C_{\text{final}}|$).

Each checkpoint's $k_{50}$ circuit also faces three *circuit tests*. First, necessity must reach at least 0.02. Second, necessity must exceed the 95th percentile of the *layer-matched random null*, defined as 64 uniform random neuron sets sampled without replacement to match $C_t$'s neuron count in every layer. We report the *null ratio*, $N(C_t)$ divided by that 95th percentile. Third, *task selectivity* requires absolute necessity below 0.20 on at least four of five *unrelated tasks*: indirect-object name copying, two-token word completion, country-to-capital recall, pronoun gender agreement and adjective antonyms (80 pairs each). On each unrelated task, necessity uses the same mean-ablation formula with metric $\mathrm{logit}(\text{clean target}) - \mathrm{logit}(\text{corrupted target})$ at the final token.

![The agreement circuit shrinks from 680 neurons to 2 and beats its null](media/sva.svg)

**Figure 9.** The agreement circuit shrinks from 680 neurons to 2 and beats its null. Checkpoints from step 512 to step 143,000, where every template's ablation span is at least 0.20 nats. Left: minimal 50% circuit size ($k_{50}$) on a log scale, with a vertical line at step 16,000 where training loss settles. Right: necessity (solid) beside the 95th percentile of the layer-matched random null (64 sets, dashed, shaded down to the median).

**Agreement emerges early, and the circuit sparsifies long after.** Across steps 0 to 128, held-out accuracy stays at chance (0.49 to 0.52) and the agreement gap stays at or below 0.10 nats (Table 11). Local agreement (simple and within a relative clause) appears at step 256 (held-out accuracy 0.65). By step 512, every template has a sustained positive agreement gap (ablation span at least 0.20 nats, mean agreement gap 1.47 nats and held-out accuracy 0.78). By step 2,000, the agreement gap reaches 3.07 nats (88% of its final 3.49 nats) and held-out accuracy reaches 0.92, matching the timing that Yao et al. (2026) report in Pythia-1b. From step 512 through step 128,000, $k_{50}$ drops strictly at every checkpoint, shrinking 340-fold overall (Figure 9, left). It falls from 680 neurons at step 512 to 586 at step 1,000, 237 at step 2,000, 68 at step 4,000, 33 at step 8,000 and 21 at step 16,000. Even after training loss settles within 1% of its final value at step 16,000, $k_{50}$ shrinks another tenfold, to 5 neurons at step 32,000, 4 at step 64,000 and 2 at steps 128,000 and 143,000.

**The final two neurons are early plural detectors that consolidate late.** At steps 128,000 and 143,000, just two neurons — L0/N780 and L1/N419 — carry over half of the agreement gap across all four templates. Faithfulness is 0.536 at step 128,000 and 0.501 at step 143,000, and necessity is 0.563 at both steps. Both neurons already have passing explanations as plural detectors in our set of tested explanations. That matches Solinsky and Pakhomov's (2026) finding that Pythia-70m encodes grammatical number privatively through plural markers rather than singular ones, though our result holds in native neurons rather than sparse autoencoder features. It also contrasts with Marks et al. (2025), who rated neurons uninterpretable on Pythia-70m agreement circuits from top activating tokens alone. L0/N780+ is one of the 86 poles tracked in our main run, where its explanation first holds at step 2,000 and its activation correlation with step 143,000 crosses 0.8 at step 4,000. Both final neurons enter $C_t$ by step 1,000 and stay inside it at every later checkpoint (share of final circuit 1.00 from step 1,000 onward). Yet Jaccard overlap rises slowly as redundant neurons drop out: 0.003 at step 1,000, 0.008 at step 2,000, 0.095 at step 16,000, 0.400 at step 32,000, 0.500 at step 64,000 and 1.000 at step 128,000. The top ranks also move earlier in the network. From step 512 to step 2,000, middle-layer neurons (L4/N1051, L4/N163 and L4/N2002) lead the attribution ranking and $C_t$ includes neurons in all six layers (five layers at step 4,000, where layer 2 has none). L0/N780 takes rank 1 at step 8,000, and L0/N780 and L1/N419 occupy the top two ranks together only from step 64,000 onward.

**The layer-matched random null separates learned circuits from noise, with one caveat.** On eight of the ten pre-agreement checkpoints (steps 0 to 8 and 32 to 128), our search still returns sets of 225 to 3,926 neurons on noise, yet the layer-matched random null rejects every one of them (Table 11). For example, at step 0 the 241-neuron set has necessity 0.534 against a null 95th percentile of 0.935, and at step 128 the 3,266-neuron set has necessity 0.989 against 1.075. Two early checkpoints expose a denominator failure mode in ratio-based circuit scores. At step 16 (held-out accuracy 0.50, agreement gap 0.05 nats), the simple template has an ablation span of 0.0018 nats, inflating the four-template mean necessity of five neurons to 6.144 against a null 95th percentile of 1.403. At step 256 (held-out accuracy 0.65), the across-prepositional-phrase template has an ablation span of 0.0025 nats, inflating ten neurons to necessity 3.482 against 1.292. Both pass all three circuit tests only because a near-zero ablation span amplifies noise in one template.

From step 512 through step 143,000, where every template's ablation span is at least 0.20 nats, every $k_{50}$ circuit passes all three circuit tests. Its null ratio grows from 4.9× at step 512 (necessity 1.085 against 0.220) to 9.7× at step 2,000 (0.924 against 0.095). It then rises to 39.9× at step 16,000 (0.738 against 0.0185) and 296× at steps 128,000 and 143,000 (0.563 against 0.0019, Figure 9, right). Task selectivity tightens in parallel. The largest absolute necessity across the five unrelated tasks falls from 0.173 at step 512 to 0.044 at step 4,000 and 0.002 at step 143,000.

| Step | Agreement gap (nats) | Held-out accuracy | $k_{50}$ | Faithfulness | Necessity | Null 95th pct. | Shared / Jaccard | Max \|unrel. nec.\| | Circuit tests |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| 0 | 0.04 | 0.52 | 241 | 0.854 | 0.534 | 0.935 | 0 / 0.000 | 76.701 | fail (null, sel.) |
| 1 | 0.04 | 0.52 | 241 | 0.854 | 0.534 | 0.935 | 0 / 0.000 | 76.701 | fail (null, sel.) |
| 2 | 0.04 | 0.52 | 241 | 0.855 | 0.535 | 0.935 | 0 / 0.000 | 69.846 | fail (null, sel.) |
| 4 | 0.04 | 0.52 | 247 | 0.840 | 0.563 | 0.910 | 0 / 0.000 | 26.541 | fail (null, sel.) |
| 8 | 0.04 | 0.52 | 225 | 1.283 | 0.521 | 0.939 | 0 / 0.000 | 2.100 | fail (null, sel.) |
| 16 | 0.05 | 0.50 | 5 | 0.767 | 6.144 | 1.403 | 0 / 0.000 | 0.292 | pass (span artefact) |
| 32 | 0.03 | 0.50 | 3,926 | 0.504 | 1.786 | 2.386 | 2 / 0.001 | 1.026 | fail (null, sel.) |
| 64 | 0.04 | 0.49 | 2,926 | 0.501 | 0.899 | 0.964 | 2 / 0.001 | 0.707 | fail (null, sel.) |
| 128 | 0.10 | 0.51 | 3,266 | 0.500 | 0.989 | 1.075 | 2 / 0.001 | 4.153 | fail (null, sel.) |
| 256 | 0.58 | 0.65 | 10 | 0.538 | 3.482 | 1.292 | 0 / 0.000 | 0.398 | pass (span artefact) |
| 512 | 1.47 | 0.78 | 680 | 0.505 | 1.085 | 0.220 | 1 / 0.002 | 0.173 | pass |
| 1,000 | 2.10 | 0.86 | 586 | 0.500 | 1.094 | 0.209 | 2 / 0.003 | 0.136 | pass |
| 2,000 | 3.07 | 0.92 | 237 | 0.503 | 0.924 | 0.095 | 2 / 0.008 | 0.093 | pass |
| 4,000 | 3.28 | 0.93 | 68 | 0.508 | 0.744 | 0.041 | 2 / 0.029 | 0.044 | pass |
| 8,000 | 2.87 | 0.91 | 33 | 0.505 | 0.748 | 0.0100 | 2 / 0.061 | 0.007 | pass |
| 16,000 | 3.43 | 0.92 | 21 | 0.502 | 0.738 | 0.0185 | 2 / 0.095 | 0.012 | pass |
| 32,000 | 3.52 | 0.95 | 5 | 0.503 | 0.748 | 0.0034 | 2 / 0.400 | 0.004 | pass |
| 64,000 | 3.31 | 0.93 | 4 | 0.578 | 0.708 | 0.0045 | 2 / 0.500 | 0.005 | pass |
| 128,000 | 3.40 | 0.95 | 2 | 0.536 | 0.563 | 0.0019 | 2 / 1.000 | 0.003 | pass |
| 143,000 | 3.49 | 0.96 | 2 | 0.501 | 0.563 | 0.0019 | 2 / 1.000 | 0.002 | pass |

**Table 11.** Subject–verb agreement circuit across all 20 Pythia-70m checkpoints (`results.sva.jsonl`). Agreement gap and held-out accuracy are averaged across four templates (160 held-out pairs). Null 95th pct. gives the 95th percentile of necessity across the 64 layer-matched random neuron sets. Shared / Jaccard reports shared neurons and Jaccard overlap with step 143,000's circuit (`L0/N780`, `L1/N419`). Max |unrel. nec.| is the largest absolute necessity across the five unrelated tasks. Task selectivity (sel.) requires at least four below 0.20. Steps 16 and 256 pass despite incomplete agreement because one template has an ablation span below 0.003 nats.

## Do OLMo 2 1B's poles also keep changing after the loss settles?

Every single-neuron trajectory above comes from Pythia-70m, a 70M-parameter pre-norm GELU model trained for 300B tokens. To test whether late drift holds at larger scale with SwiGLU MLPs (Shazeer, 2020), post-sublayer RMSNorm and two-stage training, we repeated the measurement on OLMo 2 1B (`allenai/OLMo-2-0425-1B`, Walsh et al., 2025). This extends the public-checkpoint study design of Groeneveld et al. (2024) (#12508).

**Revision check and pilot sample.** Weight comparisons showed that the Hugging Face `main` branch (`a1847dff35`) does not descend from the published `stage1-*` and `stage2-*` branches. Parameter cosine similarity between `main` and the final Stage 1 checkpoint is 0.0002 to 0.0013 across MLP matrices (#16181, [`olmo-2.md`](../../docs/literature/olmo-2.md)). By contrast, the final Stage 2 branch (`stage2-ingredient3-step23852-tokens51B`, `f83cd641d4`) has cosine similarity 0.966 to 0.977 with the final Stage 1 checkpoint. For 1B, Stage 2 is a single anneal without weight-averaged model souping (Wortsman et al., 2022). Walsh et al. (2025) describe it as 50B tokens, and the Hugging Face checkpoint tags it at 51B tokens. We write 51B below to match the tag. Comparing those two checkpoints isolates mid-training alone. Because our main set of tested explanations audited `main`, we audited a fresh random pilot of 18 positive poles on `stage2-ingredient3-step23852-tokens51B` (three per layer across layers 0, 3, 6, 9, 12 and 15). Three passed on the first review, 13 passed some of the review's tests, not all, and two failed outright. One revision round on the 12 closest partially passing poles brought the passing sample to 10 poles across five layers (layers 0, 6, 9, 12 and 15). Zero passed in layer 3. The records live in `olmo2/`, apart from our main set of tested explanations.

**Checkpoints and windows.** We measured the 10 passing poles across 14 checkpoints in float32 (`results.olmo2.jsonl`). We used 300 windows of 64 tokens cut from the same last 200 corpus documents with OLMo 2 1B's tokenizer, held fixed across all 14 checkpoints. Thirteen are Stage 1 pretraining checkpoints from step 0 (0B tokens) to step 1,907,359 (4,001B tokens). The fourteenth is the final Stage 2 checkpoint at cumulative step 1,931,211 (4,052B tokens, 23,852 Stage 2 steps). Here the correlation with the final form, $r$, compares each checkpoint against OLMo 2 1B's final checkpoint (cumulative step 1,931,211).

![OLMo 2 1B's poles keep changing through Stage 1 and shift again in Stage 2](media/olmo2.svg)

**Figure 10.** OLMo 2 1B's poles keep changing through Stage 1 and shift again in Stage 2. Left: median correlation with the final form, with a shaded band for the middle half of OLMo 2 1B's 10 positive poles (solid, rings) beside Pythia-70m's 85 positive poles (dashed), aligned by fraction of training steps. Right: the share of explanations that hold without a break from each checkpoint on (10 OLMo 2 1B poles solid, 86 Pythia-70m poles dashed). The vertical line marks the end of OLMo 2 1B's Stage 1 (98.8% of steps).

| Step | Tokens (B) | Stage | Loss (nats) | Correlation with the final form: quartiles | Median correlation with the checkpoint before | Pass at step | Hold from here on |
| ---: | ---: | --- | ---: | --- | ---: | ---: | ---: |
| 0 | 0 | Stage 1 | 11.92 | −0.03 / 0.01 / 0.05 | — | 0 | 0 |
| 300 | 1 | Stage 1 | 7.44 | −0.02 / 0.01 / 0.07 | 0.30 | 0 | 0 |
| 10,000 | 21 | Stage 1 | 3.61 | 0.02 / 0.11 / 0.19 | 0.13 | 0 | 0 |
| 20,000 | 42 | Stage 1 | 3.51 | 0.05 / 0.07 / 0.30 | 0.68 | 1 | 0 |
| 40,000 | 84 | Stage 1 | 3.44 | 0.04 / 0.11 / 0.15 | 0.75 | 0 | 0 |
| 80,000 | 168 | Stage 1 | 3.39 | 0.07 / 0.12 / 0.23 | 0.65 | 0 | 0 |
| 160,000 | 336 | Stage 1 | 3.35 | 0.11 / 0.21 / 0.37 | 0.49 | 1 | 1 |
| 320,000 | 672 | Stage 1 | 3.34 | 0.19 / 0.23 / 0.38 | 0.39 | 1 | 1 |
| 640,000 | 1,343 | Stage 1 | 3.30 | 0.29 / 0.42 / 0.56 | 0.56 | 1 | 1 |
| 960,000 | 2,014 | Stage 1 | 3.29 | 0.35 / 0.52 / 0.66 | 0.66 | 2 | 1 |
| 1,280,000 | 2,685 | Stage 1 | 3.28 | 0.53 / 0.62 / 0.77 | 0.66 | 1 | 1 |
| 1,600,000 | 3,356 | Stage 1 | 3.26 | 0.65 / 0.75 / 0.82 | 0.74 | 5 | 3 |
| 1,907,359 | 4,001 | Stage 1 | 3.23 | 0.72 / 0.84 / 0.90 | 0.75 | 3 | 3 |
| 1,931,211 | 4,052 | Stage 2 | 3.15 | 1.00 / 1.00 / 1.00 | 0.84 | 10 | 10 |

**Table 12.** OLMo 2 1B across 14 checkpoints (`results.olmo2.jsonl`, 10 passing positive poles). Quartiles are lower quartile / median / upper quartile. The loss enters within 1% of Stage 1's end (3.23 nats) at step 1,600,000 (3.26 nats, +0.99%), then falls another 2.35% during the 51B-token Stage 2 anneal to 3.15 nats.

**Stage 1 drift is even larger than in Pythia-70m.** On the 300 windows, OLMo 2 1B's loss falls from 11.92 nats at initialisation to 3.61 at step 10,000 (21B tokens), 3.34 at step 320,000 (672B tokens) and 3.23 at the end of Stage 1 (Table 12). By step 320,000, OLMo 2 1B has seen over twice Pythia-70m's 300B-token run and sits within 3.4% of Stage 1's final loss. Yet its poles correlate with their final form at a median of only 0.23 (middle half 0.19 to 0.38). Halfway through training at step 960,000 (2,014B tokens, 49.7% of steps), the median correlation with the final form is 0.52 and one of 10 explanations holds without a break. At 44.8% of Pythia-70m's training, the median is 0.80 and 61 of 86 (71%) hold (Figure 10). At step 1,600,000 (3,356B tokens, 82.8% of steps), the loss first enters within 1% of Stage 1's final value and the median correlation with the final form is 0.75. Five explanations pass there, but two fail at the next checkpoint, leaving three that hold without a break. Across the four late Stage 1 intervals (320,000 steps or 671B tokens for the first three, and 307,359 steps or 645B tokens for the last), the median correlation with the checkpoint before stays at 0.66, 0.66, 0.74 and 0.75. This shows steady movement across the second half of pretraining rather than a correlation-to-final artefact.

**The 51B-token Stage 2 anneal shifts the poles rapidly and breaks seven of ten explanations backward.** Between Stage 1's end (step 1,907,359) and Stage 2's end (cumulative step 1,931,211, 1.26% of training tokens), the loss drops 2.35%, from 3.23 to 3.15 nats. Across that short anneal, the median correlation with the checkpoint before is 0.84 (middle half 0.72 to 0.90, range 0.70 to 0.94). Thus 51B tokens of mid-training move the poles almost as much as a 671B-token interval of late Stage 1. Only three of the 10 final explanations hold at Stage 1's end: both layer-0 subword detectors (L0/N3544+ and L0/N5351+, holding from step 1,600,000) and one layer-12 establishment detector (L12/N7051+, holding from step 160,000, Table 13). The other seven explanations hold only after Stage 2. In a separate setting, Ramasesh et al. (2020) found larger changes in deeper layers after a switch between classification tasks. Four of those seven fail sensitivity at Stage 1's end while keeping specificity at 0.90 to 1.00 (L6/N4917+ 0.30, L6/N6924+ 0.50, L12/N4992+ 0.40 and L15/N4652+ 0.40). Three fail specificity while keeping sensitivity at 0.70 to 0.90 (L9/N2517+ 0.60, L12/N6040+ 0.70 and L15/N6493+ 0.75). As in Pythia-70m, correlation with the final form and explanation success decouple: L12/N4992+ ($r = 0.90$), L12/N6040+ ($r = 0.87$) and L15/N4652+ ($r = 0.82$) already exceed $r = 0.8$ at Stage 1's end yet fail their test prompts there. Walsh et al. (2025, Table 9) also report changes in OLMo 2 1B during Stage 2. Its MMLU accuracy rises from 26.9% to 44.3% and its GSM8K accuracy from 3.3% to 43.8%.

| Pole of OLMo 2 1B | What it detects | $r$ at 960,000 | $r$ at Stage 1 end | First step with $r \geq 0.8$ | Holds from step |
| --- | --- | ---: | ---: | ---: | ---: |
| L0/N3544+ | Leading-zero two- or three-digit tokens and select code pieces | 0.27 | 0.86 | 1,907,359 | 1,600,000 |
| L0/N5351+ | Superposed code-import, directive and non-English tokens | 0.30 | 0.94 | 1,907,359 | 1,600,000 |
| L6/N4917+ | Surprise, distress, violent-crime and web-chrome contexts | 0.35 | 0.71 | 1,931,211 | 1,931,211 |
| L6/N6924+ | Negated or diminished burdens, harms and positive qualities | 0.53 | 0.72 | 1,931,211 | 1,931,211 |
| L9/N2517+ | Prohibition or negation clauses before conditional qualifiers | 0.35 | 0.70 | 1,931,211 | 1,931,211 |
| L12/N4992+ | Qualifying *as* clauses preparing relevance verbs | 0.79 | 0.90 | 1,280,000 | 1,931,211 |
| L12/N6040+ | Annual or multi-year rate, decay and persistence phrases | 0.66 | 0.87 | 1,600,000 | 1,931,211 |
| L12/N7051+ | Physical local customer-facing establishments | 0.93 | 0.93 | 320,000 | 160,000 |
| L15/N4652+ | Schooling, clinical and training transitions and credentials | 0.51 | 0.82 | 1,907,359 | 1,931,211 |
| L15/N6493+ | Low-level systems code identifiers and select formal frames | 0.53 | 0.79 | 1,931,211 | 1,931,211 |

**Table 13.** The 10 positive poles of OLMo 2 1B (`stage2-ingredient3-step23852-tokens51B`) that passed review. Five poles still passed only some tests after one revision round (L0/N6581+, L3/N3496+, L9/N1322+, L9/N4932+ and L15/N3099+), one was not revised (L6/N699+) and two failed on round one (L3/N4516+ and L3/N5874+).

## Does the local learning coefficient change where the poles do?

Training loss stops falling by step 16,000, yet the poles keep drifting and explanations keep failing and returning through step 143,000. Hoogland et al. (2025) detect developmental stages invisible in the loss using the local learning coefficient (Lau et al., 2023). Here we estimate the local learning coefficient across all 28 unique Pythia-70m checkpoints—the 20 main-grid checkpoints and the 8 intermediate checkpoints of the 8,000-step late grid—and test whether its changes line up with late pole changes (#12509).

**Estimator and calibration.** We estimate the local learning coefficient with `devinterp` 2.0.1 (`SGMCMC.sgld`) in float32 over all 3,177 non-overlapping 64-token windows of `corpus.jsonl` (203,328 tokens), with mini-batch size 16 windows (1,024 tokens). Starting from checkpoint weights $w^*$, each chain draws $T$ post-burn-in weight samples $w_t$ under stochastic-gradient Langevin dynamics (SGLD) with step size $\varepsilon$, localization strength $\gamma$ pulling weights toward $w^*$, and inverse temperature $n\beta$:

$$
\hat{\lambda}(w^*) = n\beta \left(\frac{1}{T}\sum_{t=1}^{T} L(w_t) - L(w^*)\right)
$$

Here $L(w^*)$, the *dataset loss*, is the exact mean cross-entropy loss over all 3,177 windows at the checkpoint, and $L(w_t)$ is the mini-batch loss at draw $t$. Let $r_{\text{prev}}$ denote a positive pole's correlation with the checkpoint before, and define *pole movement* on an interval as $1 - r_{\text{prev}}$. Let $\Delta \hat{\lambda}$ be the change in $\hat{\lambda}$ across an interval. Table 14 and Figure 11 normalize $\Delta \hat{\lambda}$ per 8,000 steps so the 7,000-step final interval sits on the same scale. Because local learning coefficient estimates depend on sampler settings (Lau et al., 2023), we calibrated hyperparameters on `step0`, `step16000`, `step64000` and `step143000` before the full run. Looser localization strength ($\gamma = 300$, $\varepsilon = 10^{-4}$, $n\beta = 30$) pushed chains outside the local basin (`step16000` mean loss 11.8 nats and `step143000` mean loss 36.3 nats). Tightening to $\gamma = 30{,}000$, $n\beta = 150$, $\varepsilon = 3 \times 10^{-6}$, 60 burn-in steps and 60 draw steps kept every chain local and stationary across both halves of its draws. Our primary run uses four independent seeds (0 to 3) at all 28 checkpoints (`results.llc.jsonl`). To test step-size sensitivity, a second sweep uses a threefold smaller step size ($\varepsilon = 10^{-6}$, three seeds 0 to 2) at step 16,000 and all 11 late-grid checkpoints.

![The local learning coefficient surges after the loss settles, but its late changes do not track the poles](media/llc.svg)

**Figure 11.** The local learning coefficient surges after the loss settles, but its late changes do not track the poles. Left: local learning coefficient (mean of four seeds, solid) across all 28 Pythia-70m checkpoints on a log step scale, beside the $\varepsilon = 10^{-6}$ sensitivity sweep (dashed) from step 16,000 onward. The vertical line marks step 16,000. Right: across the 10 late intervals (steps 64,000 to 143,000), $\Delta \hat{\lambda}$ per 8,000 steps against median pole movement ($1 - r_{\text{prev}}$ over 83 positive poles).

**The local learning coefficient passes through early stages and surges twelvefold after the loss settles.** All 148 chains across both sweeps stayed finite without diverging (Table 14, where prose values give mean $\pm$ seed-to-seed SD). At random initialisation (step 0: $-6.24 \pm 3.58$, remaining negative through step 8 at $-0.85 \pm 3.73$), estimates are negative because SGLD descends the loss away from non-minimum weights. As Lau et al. (2023) and Hoogland et al. (2025) note, the local learning coefficient is defined at local minima, so applying it to training checkpoints goes beyond its theory. From step 16 onward, the trajectory shows distinct phases invisible in the smooth loss curve (Figure 11, left). It dips from $13.32 \pm 2.64$ at step 32 to $10.37 \pm 2.59$ at step 64, coinciding with the deep-layer rank collapse and early dormancy peak (Figure 5). It then climbs to an early peak of $69.75 \pm 3.41$ at step 512, the step at which subject–verb agreement emerges across all four templates. Between steps 512 and 4,000, the local learning coefficient falls almost in half to $38.01 \pm 1.12$, then stays nearly flat through step 8,000 ($38.42 \pm 1.77$) and step 16,000 ($41.43 \pm 1.95$) while the loss finishes settling. After step 16,000, dataset loss stays between 3.675 and 3.733 nats, yet the local learning coefficient rises more than twelvefold. It climbs to $52.03 \pm 1.71$ at step 32,000, $105.05 \pm 1.49$ at step 64,000, $427.76 \pm 4.23$ at step 128,000 and $503.61 \pm 3.25$ at step 143,000. Across the five post-plateau main-grid checkpoints (steps 16,000 to 143,000), it moves monotonically with median correlation with the final form ($\rho = +1.00$) and with falling explanation failures ($\rho = -1.00$).

**Seed-to-seed variation is small and step-size scaling is uniform.** Across all 28 primary checkpoints, seed-to-seed standard deviation ranges from 1.12 to 4.23 (median 3.04), small relative to the 462-point rise after step 16,000. Across the 92 primary chains from step 16 onward, the median difference between the second and first halves of the 60 post-burn-in draws is +2.10 (interquartile range −5.60 to +13.67), showing stationarity. Under the threefold smaller step size ($\varepsilon = 10^{-6}$, seed-to-seed standard deviation 0.83 to 7.22, median 2.58), every checkpoint from step 16,000 to step 143,000 sits at 0.926 to 0.936 times its primary value (Pearson $r = 1.000$, Spearman $\rho = 1.000$). The late twelvefold surge is therefore not a discretization artefact.

**Late interval changes in the local learning coefficient do not align with pole movement or explanation failures.** Across the 10 intervals of the 8,000-step late grid (steps 64,000 to 143,000), the local learning coefficient increases on every interval (Table 14). The rise grows from +20.9 between steps 64,000 and 72,000 to its fastest pace of +60.9 at steps 96,000 to 104,000 and +63.4 at steps 104,000 to 112,000, before slowing to +27.7 at steps 120,000 to 128,000. Pole movement ($1 - \text{median } r_{\text{prev}}$) follows the opposite timing: it is largest early in the late grid (0.083 at steps 72,000 to 80,000) and declines smoothly to 0.047–0.050 from step 120,000 onward. Explanation failures peak at steps 64,000 (23), 72,000 (20) and 88,000 (20), then drop to 10–12 during the fastest local learning coefficient surge at steps 96,000 to 112,000. Across the 10 late intervals, $\Delta \hat{\lambda}$ shows no positive association with pole movement (Figure 11, right). Spearman $\rho$ is $-0.31$ ($p = 0.38$) for raw $\Delta \hat{\lambda}$, $-0.28$ ($p = 0.43$) for the per-8,000-step rate, and $-0.38$ ($p = 0.31$) when step 143,000 is excluded. It likewise shows no positive association with explanation failures at the end of the interval ($\rho = -0.33$, $p = 0.35$, or $\rho = -0.36$, $p = 0.34$ excluding step 143,000). Correlations are also near zero or negative for pass-to-fail transitions ($\rho = -0.01$, $p = 0.97$), total verdict flips ($\rho = -0.10$, $p = 0.77$) and the 14 late-breaking explanations' failures across the nine intermediate steps ($\rho = -0.27$, $p = 0.48$). Tested per pole across the 83 positive poles, the median Spearman correlation between $\Delta \hat{\lambda}$ and $1 - r_{\text{prev}}$ is −0.27 (interquartile range −0.37 to +0.03, with 21 of 83 positive). The $\varepsilon = 10^{-6}$ sensitivity sweep gives the same negative, non-significant correlations ($\rho = -0.39$, $p = 0.26$ with pole movement, and $\rho = -0.43$, $p = 0.22$ with failures).

| Step | Dataset loss | Primary $\hat{\lambda}$ (SD) | Sensitivity $\hat{\lambda}$ ($\varepsilon = 10^{-6}$) | $\Delta \hat{\lambda}$ per 8k | Late median $r_{\text{prev}}$ | Late failures |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 11.090 | −6.24 (3.58) | — | — | — | — |
| 64 | 9.045 | 10.37 (2.59) | — | — | — | — |
| 512 | 5.319 | 69.75 (3.41) | — | — | — | — |
| 4,000 | 3.896 | 38.01 (1.12) | — | — | — | — |
| 16,000 | 3.733 | 41.43 (1.95) | 38.43 (2.32) | — | — | — |
| 32,000 | 3.696 | 52.03 (1.71) | — | — | — | — |
| 64,000 | 3.680 | 105.05 (1.49) | 98.31 (2.84) | — | — | 23 |
| 72,000 | 3.675 | 125.97 (1.67) | 117.55 (1.87) | +20.9 | 0.922 | 20 |
| 80,000 | 3.697 | 153.68 (2.46) | 143.78 (1.47) | +27.7 | 0.917 | 15 |
| 88,000 | 3.704 | 183.45 (3.81) | 170.36 (0.83) | +29.8 | 0.924 | 20 |
| 96,000 | 3.712 | 230.98 (2.99) | 214.38 (2.01) | +47.5 | 0.928 | 10 |
| 104,000 | 3.703 | 291.85 (2.53) | 270.16 (0.94) | +60.9 | 0.934 | 10 |
| 112,000 | 3.687 | 355.28 (2.43) | 329.08 (4.50) | +63.4 | 0.943 | 12 |
| 120,000 | 3.689 | 400.05 (2.07) | 370.36 (6.25) | +44.8 | 0.952 | 10 |
| 128,000 | 3.685 | 427.76 (4.23) | 397.55 (5.85) | +27.7 | 0.953 | 9 |
| 136,000 | 3.691 | 463.04 (4.18) | 429.93 (7.22) | +35.3 | 0.950 | 10 |
| 143,000 | 3.699 | 503.61 (3.25) | 467.40 (3.83) | +46.4 | 0.950 | 0 |

**Table 14.** Local learning coefficient estimates across key main-grid checkpoints and the full 11-checkpoint late grid (`results.llc.jsonl`). Primary estimates average four SGLD seeds ($\varepsilon = 3 \times 10^{-6}$, $\gamma = 30{,}000$, $n\beta = 150$), and sensitivity estimates average three seeds at $\varepsilon = 10^{-6}$. Dataset loss is the exact mean over all 3,177 windows. Late median $r_{\text{prev}}$ and failures come from `results.late.jsonl` (83 positive poles and 84 explanations, with a 7,000-step final interval).

## Discussion

The fresh sets qualify the inference from Table 4. An explanation can fail on many sets at a particular checkpoint because those sets also reject it at the adjacent checkpoints. Only two candidates showed a consistent local fall in specificity against both neighbors. Even there, a change in one rate need not move both neighbors through both gates.

Across the nine additional runs, later sustained entry into the loss range tends to go with later explanations. The first time loss reaches the range gives little indication of when half the explanations will hold. The association depends on how we treat later changes in loss, so the data do not establish that the loss causes the change in the neurons.

The first version found that the two measures of formation order its 9 poles in reverse (Table 1). The poles whose activations take their final shape early, L4/N812+, L4/N216+ and L4/N566+, were the ones whose explanations settled last. The poles whose explanations held early, L5/N655+ and L5/N674+, took their final shape late. Over the 9, the Spearman correlation between the step from which an explanation holds and the first step with $r \geq 0.8$ is −0.73.

That reversal does not hold for the 85 positive poles. There, the same correlation is 0.24, and with the first step with $r \geq 0.5$ it is 0.25. The two measures are thus weakly related, not opposed, and the 9 were an unusual sample. The weaker claim still stands. Passing the test prompts and matching the final activations measure different things. A pole can do what its explanation says while much of the rest of its activation still changes. Equally, it can keep its overall shape while the detail that the test prompts test still moves. Table 2 shows the same at the level of layers. Layer 0's poles take their shape earliest, but layer 3's explanations hold earliest.

This result differs from the induction heads of Olsson et al. (2022), whose formation is visible as a bump in the loss. The poles studied here change without any matching feature in the loss. This suggests that the loss curve is a poor guide to when single neurons form. Measuring the local learning coefficient (Lau et al., 2023, and Hoogland et al., 2025) sharpens this picture in two directions. Globally, the local learning coefficient detects ongoing late-training reorganisation invisible in the loss, surging twelvefold after step 16,000 while dataset loss stays flat. The rise in local loss sensitivity at step 143,000 is consistent with a sharp minimum on the original corpus. It cannot establish a general loss of plasticity. There, mean sampled loss rises $+3.36$ nats above dataset loss, against $+0.28$ at step 16,000 and $+0.70$ at step 64,000. Locally across the 8,000-step late grid, however, its interval changes do not line up with dips in adjacent-checkpoint pole correlation or with explanation failures. That mismatch matches Hoogland et al.'s (2025) caveat that the local learning coefficient reflects macroscopic landscape changes rather than individual-unit fluctuations.

For a set of tested explanations, the result means that an explanation describes the checkpoint that it was written for. An explanation of the final Pythia-70m is not, in general, an explanation of the model at step 16,000, although the two models have almost the same loss.

The subject–verb agreement circuit points in the same direction at the level of a multi-neuron mechanism. Like Pythia-1b in Yao et al. (2026), Pythia-70m learns agreement early and then compresses the circuit that carries it. The late trajectories also differ in degree. Pythia-1b's subject-position $k_{50}$ reaches its minimum of 21 at step 18,000 and rises slightly to 41 at step 50,000 and 31 at step 143,000. By contrast, Pythia-70m's $k_{50}$ shrinks another tenfold after step 16,000, from 21 neurons to 2. Testing against the layer-matched random null shows that this sparsification is not an artefact of omitting a random control. Once every template's ablation span exceeds 0.20 nats at step 512, every checkpoint's circuit beats the layer-matched random null and its null ratio widens to 296×, whereas eight of ten pre-agreement checkpoints fail the null. The two false passes at steps 16 and 256 also show that ratio-based circuit tests require a minimum task-performance floor before interpreting necessity.

The OLMo 2 1B trajectory shows that late neuron drift is not specific to Pythia-70m's size, architecture or 300B-token schedule. In a 1B SwiGLU model trained for 4.05T tokens, poles keep moving through Stage 1 across the four late intervals (671B tokens for the first three and 645B for the last). Across those intervals, the median correlation with the checkpoint before stays at 0.66 to 0.75, and the median correlation with the final form is only 0.52 halfway through training. Moreover, the 51B-token Stage 2 mid-training anneal shifts single-neuron activations at six to eight times the per-token pace of late Stage 1 by $1 - r$, without model souping. Seven of 10 final explanations fail at Stage 1's end. Curated mid-training therefore reshapes single-neuron behaviour enough that explanations written after Stage 2 do not transfer back even 1.26% of training tokens to the end of Stage 1.

## Limitations

- **Small samples within each run and one seed per architecture.** Each of PolyPythias seeds 2 to 9 has 9 to 18 passing explanations, and OLMo 2 1B has 10 across five of six sampled layers (zero passed in layer 3), all positive poles. One explanation can move the halfway point by a checkpoint. We drew each run's poles independently. We did not match neurons across runs. The comparison concerns when explanations hold in each sample. It cannot show whether the same feature appears at the same step. On OLMo 2 1B, we measured 14 checkpoints with no intermediate Stage 2 checkpoints between Stage 1's end and Stage 2 step 23,852 (cumulative step 1,931,211), and we audited `stage2-ingredient3-step23852-tokens51B` rather than `main` because `main` comes from a separate run (#16181).
- **Not a random sample.** The 86 poles are the ones whose explanations passed our review, and many were drawn by follow-ups and targeted draws. Layers 2 and 5 have fewer poles than the others.
- **One negative pole, and it saturates.** The only negative pole sits at GELU's dip at every checkpoint, so it gives no correlation. The result says nothing about negative poles in general.
- **Noise from few test prompts.** Each explanation is tested with 30 test prompts. So a pass rate near a gate can change from one checkpoint to the next by chance alone (see the review of Yan, Oikarinen and Weng in [`faithful-stable-explanations.md`](../../docs/literature/faithful-stable-explanations.md)). A single failed checkpoint therefore resets the step from which an explanation holds. A second set of test prompts repeats most failures where it holds at the final step (Table 4). But it rejects 5 of the 13 explanations on the final model, which the first set passes by selection. So the choice of test prompts can change a verdict as much as a checkpoint can. We estimated paired differences for these 13 explanations only. The intervals cover variation across sets from one reviewer. Changes in the service or its reasoning settings could also affect comparisons with Table 4. Of 40 random explanations across the four models that passed the adversarial review, a new set from the same reviewer passes only 21 (52%, 95% CI 37%–67%, [`reprobe-verdicts.md`](../../docs/analyses/reprobe-verdicts.md), #10661).
- **The explanations were written for the last checkpoint.** An earlier form of a pole may have a different good explanation. So the failure of the recorded one does not mean that the pole had no clean function.
- **The scale is borrowed.** The threshold at each step scales the recorded maximum by the change in the window maximum. A pole whose top activations lie outside the 300 windows gets a less exact line.
- **Dormancy is measured on one corpus sample.** The 18,782 tokens come from 200 documents. A pole that fires on under 1% of these tokens may fire more on other text. The effective rank is not centred, so a shift in a layer's mean activation also changes it.
- **A common set of learning rates and one warmup length.** The plasticity test gives every checkpoint the same five rates and the same optimiser. A warmup of 30 updates does not remove the final checkpoint's rise in loss, but a longer one, or a smaller Adam step size, may. On MATH we tested only two checkpoints at one rate. The training and held-out texts change together, so we cannot separate their effects. The five seeds change only the order of the windows, so they do not measure the spread between pretraining runs.
- **Unequal intervals.** In the main run, the adjacent correlations double their gap at each step, so they compare unequal intervals. Only the late run, from step 64,000 on, has equal intervals. Before step 64,000, and within each interval of 8,000 steps, the timing of changes is coarse.
- **One seed and MLP neurons only for the agreement circuit.** The agreement circuit tracks one Pythia-70m run, ablates MLP neurons without attention heads, ranks by integrated gradients rather than RelP (Arora et al., 2026, and Yao et al., 2026) and uses one verb pair (` is` against ` are`). Yao et al. (2026) find a 40-fold spread in final $k_{50}$ (6 to 255 subject-position neurons) across ten Pythia-410m seeds, so one Pythia-70m run cannot measure seed-to-seed variance in $k_{50}$. Averaging per-template ratios also produces unstable scores when any template has a near-zero ablation span, as at steps 16 and 256.
- **Local learning coefficient estimator choices and non-minimum checkpoints.** As Lau et al. (2023) and Hoogland et al. (2025) note, the local learning coefficient is defined at local minima, so applying it across training checkpoints goes beyond its theory, producing negative values at random initialisation. Absolute values depend on localization strength $\gamma$, inverse temperature $n\beta$ and step size $\varepsilon$, so only relative trajectories under fixed settings are interpreted. Our sweep covers one Pythia-70m training run and one corpus sample (`corpus.jsonl`).

## Conclusion

Across nine further runs, the timing of explanations tracks sustained entry into the final loss range more closely than first entry. The 86 reviewed neurons of Pythia-70m keep changing for most of training, long after the loss has settled. Adjacent checkpoints show that they keep moving, and late in training they drift steadily rather than jump. Fewer than half of their explanations hold at the step where the loss stops improving. The same pattern holds at 1B scale in OLMo 2 1B: poles continue to drift across 4T tokens of Stage 1 pretraining (median correlation with the final form 0.52 at the midpoint and 0.84 at Stage 1's end). Only three of 10 final explanations hold before the 51B-token Stage 2 anneal. At the circuit level, Pythia-70m's subject–verb agreement circuit shows the same late reorganisation. Its minimal 50% circuit size shrinks from 680 neurons at step 512 to 21 at step 16,000 and 2 at step 128,000, while beating the layer-matched random null at every learned step. The local learning coefficient captures macroscopic late change invisible in the loss—surging twelvefold from 41.4 at step 16,000 to 503.6 at step 143,000—yet its interval changes on the late grid do not line up with pole movement or explanation failures. Neuron explanations and circuit boundaries should therefore be read as descriptions of one checkpoint. These tests would sharpen this result:

- The same paired comparison on poles selected without reference to failures during training.
- A repeat of the plasticity test on both corpora with the late checkpoints of PolyPythias runs, to test how often the pattern recurs.

## References

- Arora, A., Wu, Z., Steinhardt, J., & Schwettmann, S. (2026). *Language model circuits are sparse in the neuron basis*. ICML 2026. [arXiv:2601.22594](https://arxiv.org/abs/2601.22594).
- Bau, D., Zhou, B., Khosla, A., Oliva, A., & Torralba, A. (2017). *Network dissection: Quantifying interpretability of deep visual representations*. CVPR 2017. [arXiv:1704.05796](https://arxiv.org/abs/1704.05796).
- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. In Proceedings of the 40th International Conference on Machine Learning (PMLR 202, pp. 2397–2430). [PMLR](https://proceedings.mlr.press/v202/biderman23a.html).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Dohare, S., Hernandez-Garcia, J. F., Lan, Q., Rahman, P., Mahmood, A. R., & Sutton, R. S. (2024). *Loss of plasticity in deep continual learning*. Nature, 632, 768–774. [doi:10.1038/s41586-024-07711-7](https://doi.org/10.1038/s41586-024-07711-7).
- French, R. M. (1999). *Catastrophic forgetting in connectionist networks*. Trends in Cognitive Sciences, 3(4), 128–135. [doi:10.1016/S1364-6613(99)01294-2](https://doi.org/10.1016/S1364-6613(99)01294-2).
- Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., Kravec, S., Hatfield-Dodds, Z., Lasenby, R., Drain, D., Chen, C., Grosse, R., McCandlish, S., Kaplan, J., Amodei, D., Wattenberg, M., & Olah, C. (2022). *Toy models of superposition*. Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2022/toy_model/index.html).
- Groeneveld, D., Beltagy, I., Walsh, P., Bhagia, A., Kinney, R., Tafjord, O., Jha, A. H., Ivison, H., Magnusson, I., Wang, Y., Arora, S., Atkinson, D., Authur, R., Chandu, K. R., Cohan, A., Dumas, J., Elazar, Y., Gu, Y., Hessel, J., . . . Hajishirzi, H. (2024). *OLMo: Accelerating the science of language models*. ACL 2024. [ACL Anthology](https://aclanthology.org/2024.acl-long.841/).
- Hoogland, J., Wang, G., Farrugia-Roberts, M., Carroll, L., Wei, S., & Murfet, D. (2025). *Loss landscape degeneracy and stagewise development in transformers*. Transactions on Machine Learning Research. [OpenReview](https://openreview.net/forum?id=45qJyBG8Oj).
- Lau, E., Furman, Z., Wang, G., Murfet, D., & Wei, S. (2023). *The local learning coefficient: A singularity-aware complexity measure*. Preprint. [arXiv:2308.12108](https://arxiv.org/abs/2308.12108).
- Marks, S., Rager, C., Michaud, E. J., Belinkov, Y., Bau, D., & Mueller, A. (2025). *Sparse feature circuits: Discovering and editing interpretable causal graphs in language models*. ICLR 2025. [arXiv:2403.19647](https://arxiv.org/abs/2403.19647).
- Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., Drain, D., Ganguli, D., Hatfield-Dodds, Z., Hernandez, D., Johnston, S., Jones, A., Kernion, J., Lovitt, L., . . . Olah, C. (2022). *In-context learning and induction heads*. Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html).
- Ramasesh, V. V., Dyer, E., & Raghu, M. (2020). *Anatomy of catastrophic forgetting: Hidden representations and task semantics*. Preprint. [arXiv:2007.07400](https://arxiv.org/abs/2007.07400).
- Roy, O., & Vetterli, M. (2007). *The effective rank: A measure of effective dimensionality*. 15th European Signal Processing Conference (EUSIPCO 2007), Poznań, 606–610. [EURASIP](https://www.eurasip.org/Proceedings/Eusipco/Eusipco2007/Papers/a5p-h05.pdf).
- Shazeer, N. (2020). *GLU variants improve transformer*. Preprint. [arXiv:2002.05202](https://arxiv.org/abs/2002.05202).
- Solinsky, J., & Pakhomov, S. (2026). *Encoding and propagation of grammatical number in large language models*. Preprint. [arXiv:2611.07283](https://arxiv.org/abs/2611.07283).
- van der Wal, O., Lesci, P., Müller-Eberstein, M., Saphra, N., Schoelkopf, H., Zuidema, W., & Biderman, S. (2025). *PolyPythias: Stability and outliers across fifty language model pre-training runs*. ICLR 2025. [arXiv:2503.09543](https://arxiv.org/abs/2503.09543).
- Walsh, P., Soldaini, L., Groeneveld, D., Lo, K., Arora, S., Bhagia, A., Gu, Y., Huang, S., Jordan, M., Lambert, N., Schwenk, D., Tafjord, O., Anderson, T., Atkinson, D., Brahman, F., Clark, C., Dasigi, P., Dziri, N., Ettinger, A., . . . Hajishirzi, H. (2025). *2 OLMo 2 Furious*. Preprint (v3; shorter version at COLM 2025). [arXiv:2501.00656](https://arxiv.org/abs/2501.00656).
- Wortsman, M., Ilharco, G., Gadre, S. Y., Roelofs, R., Gontijo-Lopes, R., Morcos, A. S., Namkoong, H., Farhadi, A., Carmon, Y., Kornblith, S., & Schmidt, L. (2022). *Model soups: Averaging weights of multiple fine-tuned models improves accuracy without increasing inference time*. ICML 2022 (PMLR 162). [arXiv:2203.05482](https://arxiv.org/abs/2203.05482).
- Yao, Q., Boguraev, S., Pimentel, T., & Mahowald, K. (2026). *The emergence and sparsification of a syntactic circuit*. [arXiv:2610.33299](https://arxiv.org/abs/2610.33299).

## Appendices

### Reproduce

The script downloads the 20 checkpoints from Hugging Face. It ran on an M1 Max in 57 minutes. It measures each pole with the review's own code (`submission_unit` and `peak_strength`). It reads the newest record of each pole from `wiki/`, and keeps the poles where that record is VERIFIED. It cuts the windows from the last 200 documents of `corpus.jsonl`. With `--pole`, it measures only the poles named, as the check of the first 9 did.

```bash
uv run python scripts/neuron_development.py --out papers/neuron-development/results.jsonl
uv run python scripts/dormant_rank.py --out papers/neuron-development/results.dormant.jsonl
uv run python scripts/late_plasticity.py --device cuda --out papers/neuron-development/results.plasticity.jsonl
uv run python scripts/late_plasticity.py --device cuda --warmup 30 --step 4000 --step 64000 --step 143000 --out papers/neuron-development/results.warmup.jsonl
# One checkpoint, rate, warmup and seed again on the CPU (#15636), one of the 55 runs in results.plasticity.exact.jsonl
uv run python scripts/late_plasticity.py --device cpu --step 143000 --lr 1e-5 --seed 0 --warmup 0 --out run.jsonl
uv run python scripts/development_sva_circuit.py --device mps --out papers/neuron-development/results.sva.jsonl
uv run python scripts/paper_figures.py
```

The second sets of test prompts for the 13 explanations are in `probes/`, one ProbeSet file for each pole. `--probe-set` measures them in place of the records' test prompts, and only for the poles with a file. Then `development_reprobe.py` prints Table 4 and its counts:

```bash
uv run python scripts/neuron_development.py --probe-set papers/neuron-development/probes \
  --step 16000 --step 32000 --step 64000 --step 128000 --step 143000 \
  --out papers/neuron-development/results.reprobe.jsonl
uv run python scripts/development_reprobe.py
```

The late run reads one checkpoint every 8,000 steps from step 64,000, for the poles of the main run whose newest record still passes the adversarial review. It took 19 minutes on an RTX 4070 Ti, with most of the time spent on the download:

```bash
uv run python scripts/neuron_development.py --device cuda \
  $(for s in 64000 72000 80000 88000 96000 104000 112000 120000 128000 136000 143000; do echo --step $s; done) \
  $(python3 -c 'import json; print(" ".join(sorted({"--pole " + r["slug"].split("/", 1)[1] for r in map(json.loads, open("papers/neuron-development/results.jsonl")) if r["table"] == "pole"})))') \
  --out papers/neuron-development/results.late.jsonl
```

Each second set came from `open-interpretability review --audit-file <record> --emit-prompt`, answered by `open-interpretability ask --provider muse --agent neuron-reviewer`, then one round of `review --check-probes`.

For the seed 1 pilot, use only the original 18 records in `seed1/`. The records are separate from our set of tested explanations. Each of its 18 poles was drawn with `open-interpretability audit --model EleutherAI/pythia-70m-seed1 --layer <layer> --random --seed <seed> --pole positive`, with the seeds 5713001 to 5713018. Then it went through `review` with `--wiki-dir ''` and `--out` under `seed1/`. Run the command below on the pilot records only. The pilot measurement took about 40 minutes on the M1 Max's GPU:

```bash
uv run python scripts/neuron_development.py --device mps --model EleutherAI/pythia-70m-seed1 \
  --wiki-dir papers/neuron-development/seed1 --out papers/neuron-development/results.seed1.jsonl
uv run python scripts/figures_development_seeds.py
```

For the full seed 1 sample, use all 90 records and change the output name to `results.seed1.expanded.jsonl`. To repeat only the pilot, select the 11 poles of Table 8 with one `--pole L<layer>/N<index>-positive` option per pole. The figure script reads the pilot file.

For the new draws, use audit seeds 14878001 to 14878072 for seed 1. For each training seed $s$ from 2 to 9, start at $14878001 + 100(s - 1)$ and take 24 consecutive audit seeds. Cycle through layers 0 to 5 in order for each run. Replace `seed1` in the model, input directory and output file with the run's seed. Claude Opus 5.5 proposed explanations, Claude Sonnet 5.5 wrote the probes and separate Claude Haiku 5.5 sessions scored detection and fuzzing. We used no mock review. Codex ran the study and wrote the update.

For Table 10, read the rows with table name `pole` in each results file. For each slug, find the earliest step where `holds` is true at that step and all later steps. Count these starts through each checkpoint. The first count at least half the number of poles gives the halfway point. Apply the same rule to the loss band for sustained entry. Use the first qualifying step alone for first entry. For the Fisher tests in Table 9, compare each sample's counts of explanations that hold and those that do not with 38 and 48 for the original run.

`dormant_rank.py` reads every neuron of each layer, so it needs no registry. It took 15 minutes on the M1 Max's CPU, with the checkpoints already downloaded. The token sample for the effective rank uses seed 0.

`late_plasticity.py` fine-tunes 4 checkpoints at 5 rates with 5 seeds, 100 runs in all. It took about 17 minutes on an RTX 4070 Ti, with the checkpoints already downloaded. The seeds are 0 to 4. The warmup run is 3 checkpoints at 5 rates with 5 seeds, 75 runs, and took 7 minutes.

The poles that a run selects depend on the registry on the day it runs. The `selection` row of `results.jsonl` gives the date and the count.

`development_sva_circuit.py` tracks the subject–verb agreement circuit across all 20 checkpoints using 300 training and 40 held-out pairs per template (seed 0, 10 integrated-gradient steps), exact bisection for $k_{50}$, 64 layer-matched random neuron sets and five 80-pair unrelated tasks. It ran on an M1 Max GPU in 71 minutes with the checkpoints cached locally.

For the local learning coefficient sweep (#12509), `scripts/development_llc.py` uses `devinterp` 2.0.1 (`SGMCMC.sgld`) in float32 across all 3,177 non-overlapping 64-token windows of `corpus.jsonl` (`batch_size=16`, `nbeta=150`, `localization=30000`, `burnin=60`, `draws=60`). The primary 28-checkpoint run (4 seeds, `lr=3e-6`) and 12-checkpoint sensitivity sweep (3 seeds, `lr=1e-6`) ran on MPS in 133 minutes total:

```bash
uv run --with devinterp python scripts/development_llc.py --device mps \
  --out papers/neuron-development/results.llc.jsonl
uv run --with devinterp python scripts/development_llc.py --device mps \
  --out papers/neuron-development/results.llc.jsonl \
  --tag sensitivity --lr 1e-6 --seed 0 --seed 1 --seed 2 \
  --step 16000 --step 64000 --step 72000 --step 80000 --step 88000 --step 96000 \
  --step 104000 --step 112000 --step 120000 --step 128000 --step 136000 --step 143000 --resume
uv run python scripts/paper_figures.py
```

For the OLMo 2 1B pilot (#12508), we drew 18 random positive poles on `allenai/OLMo-2-0425-1B` at revision `stage2-ingredient3-step23852-tokens51B` (`f83cd641d4`), three per layer across layers 0, 3, 6, 9, 12 and 15 in round-robin layer order with audit seeds `12508001` to `12508018` (`window_tokens=1024`, `max_tokens=200000`). Gemini proposed the explanations and wrote the adversarial probe sets through the `neuron-proposer` and `neuron-reviewer` subagents, and `typesafe/jev-latest` scored detection and fuzzing. Twelve `NEEDS_REVISION` poles went through one revision round with `--supersedes`, producing 10 `VERIFIED` records stored under `papers/neuron-development/olmo2/`. With all 14 checkpoints cached locally, the measurement ran on an M1 Max GPU in 13 minutes:

```bash
uv run python scripts/neuron_development.py --device mps \
  --model allenai/OLMo-2-0425-1B --wiki-dir papers/neuron-development/olmo2 \
  --revision 0=stage1-step0-tokens0B --revision 300=stage1-step300-tokens1B \
  --revision 10000=stage1-step10000-tokens21B --revision 20000=stage1-step20000-tokens42B \
  --revision 40000=stage1-step40000-tokens84B --revision 80000=stage1-step80000-tokens168B \
  --revision 160000=stage1-step160000-tokens336B --revision 320000=stage1-step320000-tokens672B \
  --revision 640000=stage1-step640000-tokens1343B --revision 960000=stage1-step960000-tokens2014B \
  --revision 1280000=stage1-step1280000-tokens2685B --revision 1600000=stage1-step1600000-tokens3356B \
  --revision 1907359=stage1-step1907359-tokens4001B \
  --revision 1931211=stage2-ingredient3-step23852-tokens51B \
  --out papers/neuron-development/results.olmo2.jsonl
uv run python scripts/figures_development_olmo.py
```

### Repeat the second corpus test

Run this from the repository root with `uv run python` on a Mac with MPS. It reads the two Parquet files from the pinned dataset and the same local `corpus.jsonl` as Table 6. The output includes the seed 0 control on the original corpus.

```python
import io
import json
from pathlib import Path
from urllib.request import urlopen

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer
from scripts import late_plasticity as p

tokenizer = AutoTokenizer.from_pretrained(p.MODEL)
revision = "21a5633873b6a120296cce3e2df9d5550074f4a3"
base = f"https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/{revision}"


def windows(texts, n):
    ids = [w for text in texts for w in p.cut(tokenizer.encode(text))]
    assert len(ids) >= n
    return torch.tensor(ids[:n], device="mps")


def maths(split, n):
    url = f"{base}/counting_and_probability/{split}-00000-of-00001.parquet"
    with urlopen(url) as response:
        rows = pq.read_table(io.BytesIO(response.read())).to_pylist()
    return windows((r["problem"] + "\n" + r["solution"] for r in rows), n)


def run(name, train, held, steps, seeds):
    for step in steps:
        for seed in seeds:
            for warmup in (0, 30):
                torch.manual_seed(seed)
                rows = p.fine_tune(step, seed, 1e-5, train, held, "mps", warmup)
                for row in rows:
                    print(json.dumps(dict(corpus=name, **row)))


run("math", maths("train", 1956), maths("test", 300), [143000, 64000], range(5))
docs = [json.loads(line)["text"] for line in Path("corpus.jsonl").read_text().splitlines()]
run("control", windows(docs[:300], 1956), windows(docs[-200:], 300), [143000], [0])
```

### Counts for each candidate

| Pole | Step | Fails | Pass to fail | Fail to pass | Isolated dip | Final failure |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| L1/N1124+ | 32,000 | 5 | 5 | 3 | 3 | 2 |
| L1/N1124+ | 128,000 | 4 | 2 | 2 | 1 | 2 |
| L1/N1480+ | 32,000 | 12 | 3 | — | 0 | 7 |
| L1/N1480+ | 64,000 | 12 | — | 2 | 0 | 7 |
| L1/N1770+ | 32,000 | 12 | 0 | 2 | 0 | 11 |
| L2/N1181+ | 64,000 | 8 | 0 | 2 | 0 | 6 |
| L2/N184+ | 32,000 | 5 | 3 | — | 0 | 3 |
| L2/N184+ | 64,000 | 11 | — | — | 5 | 3 |
| L2/N184+ | 128,000 | 2 | — | 1 | 0 | 3 |
| L2/N78+ | 32,000 | 12 | 1 | 4 | 1 | 10 |
| L3/N1361+ | 32,000 | 9 | 0 | 1 | 0 | 7 |
| L3/N1795+ | 32,000 | 4 | 1 | — | 0 | 0 |
| L3/N1795+ | 64,000 | 4 | — | — | 1 | 0 |
| L3/N1795+ | 128,000 | 1 | — | 1 | 0 | 0 |
| L4/N1916+ | 64,000 | 12 | 0 | — | 0 | 12 |
| L4/N1916+ | 128,000 | 12 | — | 0 | 0 | 12 |
| L4/N216+ | 32,000 | 12 | 2 | — | 0 | 8 |
| L4/N216+ | 64,000 | 12 | — | — | 0 | 8 |
| L4/N216+ | 128,000 | 8 | — | 0 | 0 | 8 |
| L4/N579+ | 32,000 | 6 | 4 | 4 | 4 | 11 |
| L4/N639+ | 32,000 | 12 | 1 | 4 | 1 | 12 |
| L5/N659+ | 32,000 | 12 | 10 | — | 5 | 3 |
| L5/N659+ | 64,000 | 6 | — | 3 | 0 | 3 |

**Table 15.** Each count is out of 12 fresh sets. The two transition columns count repeats of an original transition from the preceding step or to the next step. A dash means the original set failed at both steps. An isolated dip requires both adjacent steps to pass on the same set, regardless of the original result. Only the rows at 128,000 can end a dip at the final step. The final failure count refers to the same 12 sets in every row for a pole.

### Paired sets of test prompts

The design and changes during collection are recorded in [issue 15705](https://github.com/8W9aG/openinterpretability/issues/15705). We used the review prompt from each audit record, with the full token check and no label filter. We used the Standard endpoint of Muse Spark 1.3 at minimal reasoning effort through Chat Completions. The Contributor endpoint of the first study had closed. We specified the output order (20 negatives, then 10 positives) and requested numbered rationales on retries. We set the pilot aside before scoring. A malformed answer or a wrong count led to a retry. No score entered that decision.

The file `results.paired.jsonl` gives the text and expected label of every test prompt. Each score lists step, specificity and sensitivity in that order. The following code runs from the repository root with `PYTHONPATH=scripts`. It uses the same 300 windows as the first study. We evaluated 24 right-padded texts at a time on CPU and excluded padding from each maximum. On the original prompts this reproduced all 65 pairs of pass rates and all verdicts.

```python
import neuron_development as nd
import json
from pathlib import Path
from openinterpretability.cli import _load_runner
from openinterpretability.harness.explanation_scores import cut_windows

paper = Path("papers/neuron-development")
records = nd.verified_records(Path("wiki"))
steps = (16000, 32000, 64000, 128000, 143000)
docs = [json.loads(x)["text"] for x in Path("corpus.jsonl").read_text().splitlines()[-200:]]
windows = cut_windows(_load_runner(nd.MODEL, "cpu", "float32", "step143000"), docs, 64)[:300]
import torch
from openinterpretability.core.schemas import AuditRecord
from openinterpretability.harness.units import submission_unit

torch.set_num_threads(1)


@torch.no_grad()
def measure(step, group, windows):
    runner = _load_runner(nd.MODEL, "cpu", "float32", f"step{step}")
    runner.tokenizer.padding_side = "right"
    if runner.tokenizer.pad_token_id is None:
        runner.tokenizer.pad_token = runner.tokenizer.eos_token
    out = {}
    for r in group:
        unit = submission_unit(
            AuditRecord.model_validate_json(
                json.dumps({k: v for k, v in r.items() if not k.startswith("_")})
            ).submission
        )
        texts = windows + [t for t, _ in nd.probes_of(r)]
        values = []
        for i in range(0, len(texts), 24):
            enc = runner.tokenizer(texts[i : i + 24], padding=True, return_tensors="pt")
            strengths = unit.strengths(runner, dict(enc))
            values.extend(
                float(v[int(unit.skip_first) : n].max())
                for v, n in zip(strengths, enc.attention_mask.sum(1))
            )
        out[r["_slug"]] = values
        print(step, r["_slug"], flush=True)
    return out


data = [json.loads(x) for x in (paper / "results.paired.jsonl").read_text().splitlines()]
records = {r["_slug"]: r for r in records}
groups = [
    [{**records[x["slug"]], "_probes": x["probes"]} for x in data if x["draw"] == i]
    for i in range(1, 13)
]
assert all(len(g) == 13 for g in groups)
combined = []
for group in zip(*groups, strict=True):
    assert len({r["_slug"] for r in group}) == 1
    combined.append({**group[0], "_probes": [p for r in group for p in r["_probes"]]})
by = {}
for step in steps:
    by[step] = measure(step, combined, windows)
    assert all(len(a) == 660 and None not in a for a in by[step].values())
    print(step, flush=True)
with open("replay.jsonl", "w") as out:
    for i, g in enumerate(groups):
        for r in g:
            slug = r["_slug"]
            b = {
                s: {slug: a[:300] + a[300 + i * 30 : 330 + i * 30]}
                for s in steps
                for a in [by[s][slug]]
            }
            rows = nd.measure_pole(r, b, steps, 300)
            print(
                json.dumps(
                    dict(
                        slug=slug,
                        draw=i + 1,
                        probes=r["_probes"],
                        scores=[[x["step"], x["specificity"], x["sensitivity"]] for x in rows],
                    ),
                    ensure_ascii=False,
                ),
                file=out,
            )
```

Compare `replay.jsonl` with `papers/neuron-development/results.paired.jsonl`. The next block computes the paired differences and event counts. In [the event data](results.events.jsonl), `left` and `right` count sets that repeat an original transition with that neighbor. A null means the original set failed at both steps. The denominator is always 12. The [contrasts](results.contrasts.jsonl) give the means, interval limits and raw and adjusted p-values.

```python
import json, numpy as np
from pathlib import Path
from math import comb

paper = Path("papers/neuron-development")


def read(name):
    return [json.loads(x) for x in (paper / name).read_text().splitlines()]


data = read("results.paired.jsonl")
steps = [16000, 32000, 64000, 128000, 143000]
original = {
    (r["slug"], r["step"]): r["holds"] for r in read("results.jsonl") if r["table"] == "pole"
}
rng = np.random.default_rng(2043)
tests = []
events = []
for slug in sorted({x["slug"] for x in data}):
    group = sorted([x for x in data if x["slug"] == slug], key=lambda x: x["draw"])
    assert [x["draw"] for x in group] == list(range(1, 13))
    assert all(len(x["probes"]) == 30 and sum(y[1] for y in x["probes"]) == 10 for x in group)
    assert len({json.dumps(x["probes"]) for x in group}) == 12
    a = np.array([x["scores"] for x in group])
    assert (a[:, :, 0] == steps).all()
    counts = np.rint(a[:, :, 1:] * [20, 10]).astype(int)
    assert np.allclose(counts / [20, 10], a[:, :, 1:])
    ok = (counts >= [16, 6]).all(axis=2)
    old = np.array([original[slug, s] for s in steps])
    for i in np.flatnonzero(~old):
        event = dict(
            slug=slug,
            step=steps[i],
            fail=int(sum(~ok[:, i])),
            dip=int(sum(ok[:, i - 1] & ~ok[:, i] & ok[:, i + 1])),
            final_fail=int(sum(~ok[:, -1])),
        )
        for j, side in [(i - 1, "left"), (i + 1, "right")]:
            event[side] = int(sum(~ok[:, i] & ok[:, j])) if old[j] else None
            for k, metric in enumerate(["specificity", "sensitivity"]):
                d = counts[:, i, k] - counts[:, j, k]
                n = int(sum(d != 0))
                m = min(sum(d > 0), sum(d < 0))
                p = min(1.0, 2 * sum(comb(n, j) for j in range(m + 1)) / 2**n)
                v = d / [20, 10][k]
                lo, hi = np.quantile(rng.choice(v, (10000, 12)).mean(axis=1), [0.025, 0.975])
                tests.append(
                    dict(
                        slug=slug,
                        step=steps[i],
                        neighbor=steps[j],
                        metric=metric,
                        mean=v.mean(),
                        low=lo,
                        high=hi,
                        p=p,
                    )
                )
        events.append(event)
assert len(tests) == 92 and len(events) == 23
adj = 0
for n, t in enumerate(sorted(tests, key=lambda x: x["p"])):
    adj = max(adj, min(1.0, (92 - n) * t["p"]))
    t["holm"] = adj
for name, rows in [("events", events), ("contrasts", tests)]:
    (paper / f"results.{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
```
