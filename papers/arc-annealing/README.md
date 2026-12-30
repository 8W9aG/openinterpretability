# Each of 708 added neurons matters for at least two of 2,376 fitted ARC-Easy answers

Can a language model store thousands of answers while preserving its other predictions? We found that 708 extra neurons in Pythia-70m raised the score on fitted ARC-Easy questions from 890 to 2,376 out of 2,376 with a newline after each option. The first three fits exceeded the limit on ordinary text divergence. After we gave ordinary text more weight, no added neuron opened on 71,680 ordinary positions. Each revised fit kept at least 520 of 524 nearby successes and all 1,171 LAMBADA successes. Removing any one neuron cost at least two fitted answers. Sharing neurons can preserve other answers on these samples even when the change stores the entire test set.

**Status:** Published 2026-12-30. Changes since are in the addenda at the end.

## Introduction

How much can a language model change its answers to specific questions while keeping its other predictions? We call the questions whose answers we optimised the fitted questions. We began with 100 and later extended the same sample to 500 and then all 2,376. Each question comes from ARC-Easy, the easier split of the AI2 Reasoning Challenge (Clark et al., 2018). We gave the model access to their correct answers during fitting. A perfect score here measures how well the model stores those answers. To test whether the change extends beyond the exact text, we also rewrote each question and kept the options.

A gate is a threshold that determines when a neuron can contribute. A high threshold can protect unrelated text while admitting close matches. For example, a request to typeset a question contains many of the same words as a request to answer it. We therefore tested both ordinary text and similar science questions. We call the 1,411 science questions reserved for the final interference test nearby questions. Interference means a change to behaviour outside the fitted questions, especially the loss of a previously correct answer.

We asked whether several questions could share a neuron. The firing test counts how many questions make a neuron with nonzero output weights fire. The removal test removes the neuron and counts how many correct answers disappear. The two tests give different answers even when all three fits achieve the same accuracy.

Our contribution to the [question of how reliable one verdict is](../../docs/research-questions.md#2-how-reliable-is-one-verdict-3187) is a comparison of unchanged neuron responses with actual answer losses. We also provide the three fitted changes, their full scoring records and a test of whether individual answers depend on each neuron.

## Related work

Clark et al. (2018) introduced ARC as a multiple-choice science task. We deliberately fit every question in the ARC-Easy test split. Paperno et al. (2016) introduced LAMBADA to test prediction of a passage's final word from context. Here that task checks whether fitting science questions damages a different ability. We use a single small model from the Pythia suite (Biderman et al., 2023).

Mass-Editing Memory in a Transformer (MEMIT) writes associations by changing existing weights (Meng et al., 2023). We use its matrix update at one site with outputs supplied by our fitted neurons. This isolates the effect of changing how the model delivers the correction. We do not reproduce the full multi-layer procedure. Our [earlier study of written neurons](../explanation-guided-fixes/README.md) describes a correction to scoring whole options. Our [copy study](../copy-bonus/README.md) also found that checking existing neurons alone could miss damage to final predictions. We therefore measure both.

## Method

### Questions and scores

We sampled 100 distinct test indices with seed 16262 and sorted them. We froze the indices, new wordings, two prompt templates and source partitions [before fitting](https://github.com/8W9aG/openinterpretability/commit/e1312e0eb). From shuffled train and validation examples we used 1,128 to fit thresholds, 282 for development and the remaining 1,411 as nearby questions. One template asked for proofreading during fitting. The other asked for typesetting during evaluation. We count each typesetting prompt once if any gate opens at a scored prefix.

The stop score sums the log probabilities of every token of an option, including the initial space, and a final newline. The standard score omits the newline. We choose the highest sum, breaking ties in option order. Without a stop, extending a token sequence cannot raise its score, so a longer correct answer can lose to its own prefix. The newline gives the model a way to prefer continuing. We report numbers correct under both rules. Single ARC counts use the stop. On LAMBADA we require every token of the final word to be the most probable given the preceding text and correct earlier tokens.

### How a neuron changes a prediction

A decision prefix is a context along the correct answer where two options can continue with different tokens. There were 124 decision prefixes. We initially assigned one neuron to each. In block six, the last block, let x be the 512 numbers entering its feed-forward network and z the residual vector leaving the block. A neuron reads a weighted sum of x plus a bias. It fires when that sum is positive. The rectified linear unit (ReLU) returns the positive part of the sum. We multiply this value by a learned vector and add the result to z before the model's final normalisation. We freeze all existing weights.

We undo the input normalisation's learned scale and offset during fitting and fold them back into the weights and bias. For each decision prefix we start with its normalised vector plus independent Gaussian noise of standard deviation 0.001, divided by 512. We use seeds 16262, 16263 and 16264 on the same examples. We sum the vectors assigned to each neuron and adjust the result to give every assigned input a response of one. Other scored inputs, ordinary text, training questions and proofreading prompts supply negative examples. We correct the strongest negative response above 0.999 towards 0.998 for up to 24 passes, changing only directions orthogonal to assigned inputs. We place the threshold 85% of the way from the strongest negative to one and divide the excess by the remaining gap.

We use PyTorch Adam with learning rate 0.45 for up to 55 steps to fit the output vectors. The training objective sums the positive part of two plus the strongest wrong stop score minus the correct stop score. We keep the most correct answers, breaking ties by the smaller training objective. Since no subsequent block mixes tokens, we can cache x and z at each distinct prefix, recompute the final vocabulary distribution for changed states and reuse all unchanged terms. We also ran the three final fits through the full model on all fitted questions.

### Which changes did we keep?

Width is the number of added neurons. Retention is the fraction of originally correct answers that remain correct. Gains and losses count changes from wrong to right and right to wrong respectively. We call the initial separate neurons the teacher. We started with 124 at the first sample size. We reduce the number of neurons in steps, a process we call annealing. We favour pairs with fewer combined prefixes and more similar input directions, penalising pairs that share a question. We sum their output vectors, refit the thresholds and briefly smooth the response on active inputs with softplus at temperatures 0.4 and 0.1 before returning to ReLU. We require all fitted answers correct and at least 99% retention among 93 correct development answers. Even one loss fails. On 4,096 development tokens we require at most 0.1% with a firing neuron, exactly zero contribution elsewhere and mean Kullback–Leibler divergence (KL) at most 0.001 nats. We average forward KL from the original distribution to the modified distribution over tokens.

After a failure we restore the previous fit and try a width halfway back, rounding up, until no smaller step remains. We also restart from the teacher, discard neurons assigned to questions already correct, then try 35 and 25 neurons, stopping at the first failure. We keep the smaller successful fit. We developed this second schedule after the first stalled. We froze the [final weights](https://github.com/8W9aG/openinterpretability/commit/265d169db) before scoring the reserved examples. We measured all saved attempts on those examples afterwards. Those measurements could not decide which steps to keep.

The final checks repeat the text limits on 32,768 separate tokens and require retention of 99% of correct nearby answers and 99.9% of correct LAMBADA answers with no net LAMBADA loss. At most 0.5% of existing verified neuron explanations may change their activation verdict. All 1,035 verified positive or negative responses in our snapshot occur upstream of every write, including the edit to the last output matrix. Their activations on identical inputs are identical by construction. We infer zero flips for every comparison. This does not independently test the explanations.

For the original 100 questions we require at most 50 added neurons, ordinary model operations and no external lookup. We count a neuron as shared if it fires for at least two fitted questions and has a nonzero output vector. We separately count answers lost on removing each neuron without refitting. The [larger study](https://github.com/8W9aG/openinterpretability/issues/16263) also requires perfect accuracy across all 2,376 questions and slower growth in neurons than questions from 500 to 2,376. Neither condition can be established by fitting 100 questions.

## How far could we reduce the width?

![Neuron counts, fitted answers and nearby losses for every guarded attempt](media/trajectory.svg)

**Figure 1.** Pruning before merging kept 100 answers with 35 neurons. Each column shows a trial for seed 16262. Crosses mark rejected trials. The bottom panel shows nearby losses measured after selection. The last column repeats the restored fit.

Figure 1 shows where each attempted reduction failed or succeeded. In each fit, the teacher and the first schedule ended with 100 correct under both scores. The first schedule stopped at 53 neurons. Removing the decision prefixes for the 43 already correct questions left 71 neurons. Merging these into 35 kept all 100 answers under the stop score. Trying 25 cost one correct development answer. The 25-neuron fits actually lost only four or five of 524 correct nearby answers, within the final limit. Choosing them on that evidence would use the reserved questions for selection.

**Table 1.** All three frozen fits kept every correct LAMBADA answer and lost at most one correct nearby answer. Each score pair gives counts with and without the stop. The full test includes the fitted questions.

| Seed | Fitted /100 | Full /2,376 | Nearby kept /524 | Nearby gains | LAMBADA kept /1,171 | New wordings /100 | Typesetting prompts with an open gate /100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 43/42 | 890/893 | 524 | 0 | 1,171 | 35 | 0 |
| 16262 | 100/97 | 947/948 | 523 | 0 | 1,171 | 35 | 3 |
| 16263 | 100/97 | 947/948 | 523 | 0 | 1,171 | 35 | 3 |
| 16264 | 100/97 | 946/947 | 524 | 0 | 1,171 | 35 | 4 |

Table 1 separates the fitted questions from the full test. Each fit added 35 gates, no layers and 35,875 scalar parameters. No gate opened on ordinary text. Of 24,347 nearby prefix states, one triggered a gate in each of the first two fits and none did in the third. In that third fit the full test count with the stop rose by 56 despite 57 fitted gains. A change outside the fitted questions offset one gain.

## Which comparisons preserved other answers?

We fitted a dense map by joint ridge regression on teacher outputs at decision prefixes. We also estimated a MEMIT update from teacher outputs using the second moment of existing neuron activities and weight 10,000. For the ungated comparison we kept 35 input directions and fitted linear outputs by least squares. For the random comparison we drew Gaussian output weights with the same overall norm as the 35-neuron fit from zero initial outputs. That fit from zero used the final grouping directly. The unchecked schedule kept steps on fitted accuracy alone.

**Table 2.** Dropping development checks lost 25 or 26 nearby answers even though no neuron fired on ordinary text. Ranges span three fits. Losses and gains count different questions. Text counts positions with an open gate or all positions for an unrestricted map. KL is in nats per token. The last column counts correct answers on new wordings.

| Fit | Units | Fitted stop/standard | Nearby lost/gained | LAMBADA lost/gained | Text | KL | New |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Base | 0 | 43/42 | 0/0 | 0/0 | 0 | 0 | 35 |
| Teacher | 124 | 100/100 | 0/0 | 0/0 | 0 | 0 | 36 |
| Joint | 512 | 83/85 | 260/173 | 1,129/14 | 32,768 | 6.074–6.075 | 60 |
| MEMIT | 0 | 80/79 | 47/41 | 38/26 | 32,768 | 0.0066 | 58 |
| First schedule | 53 | 100/100 | 1/0 | 0/0 | 0 | 0 | 37 |
| After removal | 71 | 100/97 | 0/0 | 0/0 | 0 | 0 | 35 |
| Final | 35 | 100/97 | 0–1/0 | 0/0 | 0 | 0 | 35 |
| Rejected | 25 | 100/97 | 4–5/0–1 | 0/0 | 0 | 0 | 36–37 |
| From zero | 35 | 100/97 | 0–1/0 | 0/0 | 0 | 0 | 35 |
| Random | 35 | 48–51/46–50 | 0–1/0 | 0/0 | 0 | 0 | 35 |
| Unchecked | 16 | 100/100 | 25–26/7 | 0/0 | 0 | 0 | 37–38 |
| Ungated | 35 | 63–65/62–63 | 25–26/19–23 | 34–45/31–33 | 32,768 | 0.0061 | 49–51 |

Table 2 compares changes in existing weights with new neurons. The joint map has 512 linear features. MEMIT edits existing weights. Neither has a threshold. Both and the ungated fit exceeded the text, LAMBADA and nearby limits. Their better scores on new wordings show the cost of enforcing narrow responses. The most informative comparison for annealing itself is the fit from zero. It matches the final scores given the same groups. We have no evidence that inheriting output weights helped.

## Does a new layer change the result?

We placed 35 neurons after the last block, reading its normalised output, and reused the same groups. All seven functions used the same thresholds within each fit. No positive response occurred on the negative calibration inputs or on nearby questions. This matches the opening rate across functions. The width comparison had one nearby opening in two fits, so the match applies only within the new layer.

The binary jump returns one above threshold. JumpReLU returns one plus the excess above threshold when open and zero otherwise. We added this comparison after reviewing the binary jump, using the same frozen input directions and thresholds. The linear factor uses the same direction without bias. Selecting the largest positive response retains ties and requires an extra comparison across neurons. The Gaussian error linear unit (GELU) multiplies its input by a normal cumulative probability (Hendrycks & Gimpel, 2016). We apply it to three times the threshold excess and divide by three. It can contribute below threshold. On our ordinary text no state changed and measured KL was zero.

**Table 3.** No activation improved accuracy on new wordings. All rows kept all 524 nearby and 1,171 LAMBADA successes with zero gains, zero ordinary openings and zero measured KL. Each adds one layer. The full scores span three fits.

| Function | Fitted stop/standard | Full stop | Full standard | New /100 | Failed check |
| --- | --- | --- | --- | --- | --- |
| ReLU | 100/97 | 945–947 | 946–948 | 35 | None at this size |
| JumpReLU | 100/97 | 945–947 | 946–948 | 35 | None at this size |
| Binary jump | 100/97 | 946–947 | 947–948 | 35 | None at this size |
| Squared ReLU | 100/97 | 945–947 | 946–948 | 35 | None at this size |
| ReLU times linear input | 98/95 | 943–945 | 944–946 | 35 | Accuracy |
| Largest positive only | 100/97 | 945–947 | 946–948 | 35 | Form |
| Smooth GELU | 100/97 | 945–947 | 946–948 | 35 | Exact zero |

Given the tie on new wordings in Table 3, we nominate ReLU and JumpReLU for 500 questions to compare continuous and discontinuous responses. The binary jump and squared ReLU tied them on the primary measures.

## How many answers needed each neuron?

**Table 4.** Twelve neurons in each fit were necessary for just one answer. Each cell counts neurons by the number of correct fitted answers lost when we removed that neuron alone.

| Seed | None | One | Two | Three |
| --- | --- | --- | --- | --- |
| 16262 | 3 | 12 | 20 | 0 |
| 16263 | 3 | 12 | 20 | 0 |
| 16264 | 3 | 12 | 19 | 1 |

Table 4 gives the removal test results. In each fit 34 neurons fired for two questions and one fired for three. Every neuron therefore passed the firing test. The removal test tells us that some responses were redundant for the winning option. A neuron can still affect the margin of victory even when its removal leaves the answer unchanged. Removing three individually redundant neurons together could change the result.

## Does each neuron matter for two answers at 500 questions?

### A stricter test of sharing

At 500 questions we allowed at most 250 added neurons. We required 99% retention separately for each of the two nearby prompts. We removed each added neuron alone without refitting. To pass the removal test, each removal had to turn at least two previously correct fitted answers into wrong answers. We counted each distinct question once and did not subtract gains. For example, losing one answer and gaining another counts as one loss. We also counted the distinct questions on which each neuron made a nonzero contribution.

We first revisited the 100 fitted questions. In index order we removed a neuron if doing so cost no currently correct answer. Each subsequent decision used the smaller model. We then tested every surviving neuron independently. All three fits kept 100 answers with 32 neurons. The number of neurons failing the removal test fell from 15 to eight, eight and seven. Removing a redundant neuron can make another one necessary.

### A nested sample and separate controls

We retained the original 100 questions and sampled 400 more without replacement from the remaining 2,276 using seed 16274. We [recorded the inputs before fitting](https://github.com/8W9aG/openinterpretability/commit/8b664b0e0). We reused the original training and development split. We divided the 1,411 nearby questions by alternating positions in their stored order. The first subset of 706 tested the 100-question changes. The other 705 tested the 500-question changes. We evaluated each subset twice, once with the original prompt and once with a new instruction before the question. The earlier study already scored the original questions and all 5,153 LAMBADA passages. The instructions were new, as were two disjoint sets of 32,768 ordinary text tokens starting at windows 96 and 160, counting from zero.

The first 100 new wordings stayed the same. For the next 400 we used mostly small lexical substitutions, such as changing “Which of the following” to “Which of these”. We did not independently establish that every variation preserved the question's meaning. For the 500-question fits we used a copyediting instruction during training and a request to reproduce the question in an appendix during evaluation. These prompts test accidental openings. They do not ask the model to solve the question.

### How we formed the groups

We ran seeds 16274, 16275 and 16276. Pythia answered 188 of the 500 questions correctly with the stop. We omitted these from the initial assignment. The remaining 312 questions supplied 386 decision prefixes. Sequential removal left 326. Our first schedule merged by the number of prefixes, keeping the prefixes of each question together. It aimed for 156 or 104 neurons. At 156, fourteen questions with two prefixes still had their own neuron each. Seven neurons each served four questions.

We revised the grouping after seeing these fitted results. Of the 312 questions, 298 had a single remaining prefix. We paired each in order with the available question whose output vector had the greatest cosine similarity. This gave 149 pairs. We distributed the remaining 28 prefixes across different pairs by the sum of similarities to their two output vectors. For each grouping we compared ReLU with JumpReLU using identical input weights and thresholds. We either inherited the sum of the original output vectors and cooled the activation as before, or fitted the output vectors directly from zero. Both versions used the same groups. The direct fit therefore tests the value of inheriting the output vectors. The teacher still informed grouping and removal.

The balanced groups met the removal test but lost one or two of 93 correct development answers. Narrowing the margin above threshold from 15% to 1% of the gap did not solve this. We next changed the directions that the neurons read. We required a response of one on each assigned input. We minimised mean squared response on the training negatives plus 0.1 times the squared length of the direction. We then applied the original negative correction and threshold procedure. This ridge penalty discourages large weights. We reused the output vectors of each balanced fit in both variants.

We preferred the fewest failed development requirements, then the most fitted answers correct. Next we preferred fewer neurons failing the removal test and then smaller width. We broke remaining ties in favour of ReLU and inherited output vectors. The [frozen choices and tensors](https://github.com/8W9aG/openinterpretability/commit/1156ab664) precede evaluation of the reserved controls. Neither the grouping revisions nor the threshold experiments were planned before development. We report them all.

### Did one change meet every requirement at 500?

Yes, in each of the three fits. Table 5 shows the measurements for the selected ReLU neurons with ridge regularisation and inherited outputs. The model had 149 extra neurons in its last block, with 152,725 added parameters and no additional layer, external gate or table. We ran the full model with the stored weights on every fitted option under both rules.

**Table 5.** Removing any of the 149 neurons cost at least two answers in every fit. The results below were identical for seeds 16274, 16275 and 16276. The full test includes the 500 fitted questions.

| Measure | Original model | Each selected fit |
| --- | --- | --- |
| Fitted with stop /500 | 188 | 500 |
| Fitted standard /500 | 190 | 485 |
| Full test with stop /2,376 | 890 | 1,205 |
| Full test standard /2,376 | 893 | 1,190 |
| Other test questions with stop /1,876 | 702 | 705 |
| Nearby /705 | 246 | 248 (244 kept, four gained, two lost) |
| New instruction /705 | 239 | 239 (all kept) |
| LAMBADA /5,153 | 1,171 | 1,171 (all kept) |
| Mean ordinary text KL in nats | 0 | 0 |
| Ordinary openings and changed tokens /32,768 | 0 and 0 | 0 and 0 |
| Upstream activation verdicts changed /1,035 | 0 | 0 by construction |
| New wordings /500 | 186 | 260 (74 gained, none lost) |
| Requests to reproduce text with an opening /500 | 0 | 3 |
| Neurons necessary for exactly two answers | — | 121 |
| Neurons necessary for exactly three answers | — | 28 |

On nearby questions the model kept 99.19% of the original successes. Losing one more would have breached the 99% requirement. Eight of 12,366 scored prefix states opened a gate. With the new instruction none did. On the other 1,876 test questions the change gained three answers and lost none. We used the same original snapshot of 1,035 upstream responses as before.

The 500-question fit used 4.66 times the 32 neurons that remained after pruning at 100 questions. The sample grew fivefold. The smaller fit failed the removal test, and the grouping and input directions changed between sizes. We cannot infer a growth law from this comparison.

### Which design choices mattered?

Table 6 separates the effect of grouping from that of changing the input directions. The first balanced fit met the removal test but lost too many nearby answers. Raising the threshold alone still left at least four losses. Changing the directions reduced losses to two. All four ridge variants met the requirements at this size. In the ridge fits the two activations had the same opening rate on training negatives (zero) and on nearby prefix states (eight openings each). JumpReLU gained three more answers on new wordings than the selected ReLU fit. We retained the selection made before seeing these scores.

**Table 6.** Only the ridge variants met all the requirements at 500 questions. Ranges cover the three fits. Counts in the two score columns refer to fitted questions. The removal column counts neurons that failed the removal test. The new instruction uses the same nearby questions. The separate and pruned fits used 386 and 326 neurons respectively. Balanced, narrow and ridge fits used 149 each.

| Group | Function | Outputs | Stop | Standard | Fail removal | Nearby lost/gained | New instruction lost/gained | New wordings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Separate | ReLU | Separate | 500 | 487 | 386 | 0/2 | 0/0 | 244 |
| Pruned | ReLU | Separate | 500 | 485 | 326 | 0/2 | 0/0 | 242 |
| 156 neurons | JumpReLU | Inherited | 499 | 484 | 15 | 0/3 | 0/0 | 254–256 |
| 156 neurons | JumpReLU | Zero | 499 | 484 | 15 | 0/3 | 0/0 | 255–256 |
| 156 neurons | ReLU | Inherited | 499 | 484 | 15 | 0/2 | 0/0 | 250–252 |
| 156 neurons | ReLU | Zero | 499 | 484 | 15 | 0/2 | 0/0 | 250–252 |
| 104 neurons | JumpReLU | Inherited | 498 | 482–483 | 12 | 3–4/3 | 0/2 | 254–255 |
| 104 neurons | JumpReLU | Zero | 498 | 482–483 | 12 | 3/3 | 0/2 | 256–257 |
| 104 neurons | ReLU | Inherited | 498 | 482 | 12 | 3–4/3 | 0/2 | 251–253 |
| 104 neurons | ReLU | Zero | 498 | 482 | 12 | 2/5 | 0/2 | 254–256 |
| Balanced | JumpReLU | Inherited | 500 | 485 | 0 | 5/7 | 1–2/3–4 | 248–250 |
| Balanced | JumpReLU | Zero | 500 | 485 | 0 | 5–6/6 | 1–2/2 | 249–250 |
| Balanced | ReLU | Inherited | 500 | 485 | 0 | 5/7 | 1/2 | 247–248 |
| Balanced | ReLU | Zero | 500 | 485 | 0 | 4–5/6 | 1/2 | 249 |
| Narrow | JumpReLU | Inherited | 500 | 485 | 0 | 5/7 | 2/2–3 | 239–240 |
| Narrow | JumpReLU | Zero | 500 | 485 | 0 | 5–6/5 | 1/2 | 239 |
| Narrow | ReLU | Inherited | 500 | 485 | 0 | 5/7 | 2/2 | 239–240 |
| Narrow | ReLU | Zero | 500 | 485 | 0 | 4–5/5 | 1/2 | 239 |
| Ridge | JumpReLU | Inherited | 500 | 485 | 0 | 2/4 | 0/0 | 263 |
| Ridge | JumpReLU | Zero | 500 | 485 | 0 | 2/4 | 0/0 | 263 |
| Ridge | ReLU | Inherited | 500 | 485 | 0 | 2/4 | 0/0 | 260 |
| Ridge | ReLU | Zero | 500 | 485 | 0 | 2/4 | 0/0 | 261 |

Across all these comparisons the ordinary text KL, ordinary openings, changes below threshold and LAMBADA gains and losses were zero. All used added width only. The [complete results](scale-results.jsonl) include every unit's contributions and lost answers as indices in the fitted sample, together with the full scores under both rules.

### What transferred to new wordings?

In a breakdown after selection, the same 100 new wordings used in the original study stayed at 35 correct. Of the additional 400 variations, 240 differed by one word when split on whitespace. These rose from 95 to 137 correct. The remaining 160 rose from 56 to 88. Some changes only changed a short phrase, and some substitutions made the wording awkward. The gain of 74 therefore measures transfer to mostly close variants. It gives limited evidence about substantially different phrasing or science knowledge.

## Can 708 neurons store all 2,376 answers?

### From individual corrections to shared neurons

We kept the first 500 fitted questions and added the other 1,876 in source order. The [plan](full-plan.json) specifies this order, the prompts and the three seeds. The model had 890 correct answers with the stop and 893 without it. A proportional increase from 149 neurons would give 708.048 neurons. We therefore tried 708, the largest integer below that limit. Each neuron adds 512 input weights, one threshold and 512 output weights. The change adds 725,700 parameters and no layers. The growth margin amounts to less than a single neuron.

We kept one state for each distinct token prefix across the options. This gave 40,728 states. At each point where the correct option diverged from a competitor on a missed question, we allowed a separate output vector. We optimised the whole option scores, including the stop. We then tried restoring the original scores at each of the 1,833 selected states. We kept the restoration if it cost no correct answers. This left 1,549 states. Of these, 1,421 could anchor a group because a question depended on a single correction.

Each seed changes the order in which we group the states. We paired anchors by similarity of both their transformed input states and their output vectors. We distributed the remaining states across the pairs. Each group received one neuron. We calculated its input weights in coordinates that account for the scale and correlations of the inputs. We removed the learned layer normalisation scale and used the inverse Cholesky factor of the regularised second moment about the mean. The first fit used a ridge of 0.01. It used the fitted states, 12,288 ordinary training tokens, 1,128 training questions and requests to copyedit the fitted questions.

We solved for a direction with response one on each assigned state. We then reduced large responses on other training states while preserving the assigned responses. We set the threshold just below the assigned responses and rescaled the weights. We added the output vectors within each group and adjusted the sums where the model still made mistakes. We tried a score margin of 2 and then 0.01. With the smaller margin the three fits got 2,374, 2,376 and 2,374 answers right. For each incomplete fit we exchanged assignments with other groups and adjusted the affected outputs again. We also tested JumpReLU with the same thresholds. The [records](full-results.jsonl) include the comparisons. Only the selected fits and specified controls underwent the removal test. An empty list means we did not test removal.

### What did compression cost?

Figure 2 shows why counting openings alone can miss interference. In the first fit predictions changed at just three of 32,768 ordinary positions. Yet the average KL exceeded the limit by a factor of six. All three fits failed this requirement (Table 7). Every closed neuron contributed exactly zero. The addition follows the last native neuron activation. On identical inputs it therefore leaves every native neuron response unchanged by construction. This argument covers all 1,035 verified neuron explanations for Pythia-70m at revision `5651b5070`. It does not predict the effect on subsequent generated tokens.

![Compression raised ordinary text KL above the limit](media/full.svg)

**Figure 2.** Compression raised ordinary text KL above the limit. Each column shows one stage for seed 162630. The second panel counts errors on fitted questions. The third uses the same 32,768 ordinary tokens throughout.

**Table 7.** All three first fits reached 2,376 with the stop and exceeded 0.001 nats. Nearby losses and gains refer to the original 1,411 nearby questions. The last column counts neurons by the number of correct answers lost after individual removal.

| Seed | Standard | Nearby lost / gained | Ordinary openings | KL (nats) | Two / three / four |
| --- | ---: | ---: | ---: | ---: | ---: |
| 162630 | 2,294 | 1 / 7 | 3 | 0.006497 | 574 / 134 / 0 |
| 162631 | 2,289 | 3 / 6 | 3 | 0.002720 | 575 / 132 / 1 |
| 162632 | 2,291 | 0 / 5 | 1 | 0.002488 | 574 / 134 / 0 |

All three kept all 1,171 previously correct LAMBADA answers and all 502 nearby successes under a second instruction. Each opened on 17 nearby states under the original instruction and one under the second. A request to print each question without solving it triggered one opening per fit and changed no answers. We retained the original 500 new wordings. For the rest we used a single substitution where possible and otherwise added an instruction. The 2,376 resulting questions had 2,373 distinct wordings. We added the fallback instruction to 726 questions. The first fits gained 177, 174 and 163 answers over 899 on these new wordings and lost none. A change of instruction can leave the question intact, so these gains provide weak evidence of transfer.

Table 8 compares alternatives for the first seed. Training output weights from zero still uses the final input weights and their groups. It tests the value of inheriting output weights, not the cost of discovering those groups. The unchecked fit used a smaller budget and skipped development checks. Both changes could affect its result.

**Table 8.** Separate corrections preserved ordinary text better than the first grouped fit. The two linear comparisons changed all 32,768 ordinary tokens. For the dense map we count 512 input coordinates. For the other rows we count the added neurons.

| Change | Coordinates | Fitted | Standard | Nearby losses | LAMBADA losses | Ordinary positions changed | KL (nats) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Separate | 1,833 | 2,376 | 2,297 | 0 | 0 | 1 | 0.000004 |
| After pruning | 1,549 | 2,376 | 2,294 | 0 | 0 | 1 | 0.000004 |
| Random outputs | 708 | 1,080 | 1,014 | 2 | 0 | 3 | 0.002192 |
| Outputs from zero | 708 | 2,376 | 2,292 | 1 | 0 | 3 | 0.006575 |
| Unchecked | 520 | 2,373 | 2,286 | 2 | 0 | 7 | 0.014111 |
| Dense map | 512 | 1,056 | 1,165 | 301 | 1,167 | 32,768 | 17.336419 |
| Linear branch | 708 | 1,055 | 1,159 | 302 | 1,167 | 32,768 | 17.278500 |

### Did additional ordinary training text help?

After seeing the first failures we changed the input weights and thresholds. We kept the groups and output weights unchanged. We added 32,768 ordinary training tokens and gave ordinary text 80% of the weight in the mean and second moment. The remaining training states received 20%. A ridge of 0.001 cost one of 93 development successes in the second fit. We rejected it before external scoring and tried 0.005. This also cost one development success. For each neuron that newly opened on a development state we restored its original input weights and threshold. This affected one, four and zero neurons respectively. All three fits then kept all 93 development successes. We reused the first evaluation sets and reserved another 38,912 ordinary tokens. We required both ordinary samples to pass separately. The first sample informed the decision to try again, so only the second sample gives a fresh test of that decision.

Table 9 shows the revised results. Across both samples no added neuron opened on any of the 71,680 ordinary positions in any fit. This gives exactly zero KL on these samples. It gives no upper bound on damage from a rare opening elsewhere. Every fit retained all 1,171 LAMBADA successes. The removal counts were identical to Table 7. The worst fit could lose only one more nearby success before reaching the maximum of five losses.

**Table 9.** All three revised ReLU fits met the numerical requirements. Nearby openings count positions. The retention columns count previously correct answers. New wordings use the same 2,376 sets of options as the fitted questions.

| Seed | Fitted | Standard | Nearby openings | Nearby kept /524 | Nearby gains | Second instruction kept /502 | New wordings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 162630 | 2,376 | 2,294 | 15 | 523 | 6 | 502 | 1,100 |
| 162631 | 2,376 | 2,289 | 24 | 520 | 8 | 502 | 1,091 |
| 162632 | 2,376 | 2,291 | 12 | 523 | 3 | 502 | 1,080 |

Under the second instruction the neurons opened on one, two and one positions respectively. No answer changed. On the requests to print a quiz, the neurons opened on one, zero and one positions. The first fit gained one answer. None lost any. The new wordings gained 201, 192 and 181 answers without losses. The improvement over the first fits came from changing the input weights and thresholds while keeping the output weights unchanged.

JumpReLU uses the same thresholds. It adds one to each positive response and halves the output weights. This leaves the contribution at a response of one unchanged. At the same opening counts it met the same requirements in all three fits. It gained 206, 198 and 189 answers on new wordings without losses. Nearby gains were six, nine and three. All other counts in Table 9 stayed the same. We prefer JumpReLU because it gained more answers on new wordings in each fit. We made that comparison after freezing both alternatives. The wording scores therefore describe a selection criterion. A separate process loaded each revised model from its exported weights and reproduced all six sets of measurements, including each removal. This check reused the original cached input states. Scoring the original questions from the exported models also reproduced all 18 totals across nine models and both scoring rules.

## Discussion

The same accuracy hides different patterns of interference. Reducing width to 16 preserved all fitted answers and left ordinary text untouched. Yet each fit lost at least 25 nearby answers. A check confined to ordinary text or existing neurons would miss that damage. The small difference between the final width and the new layer on nearby questions also deserves caution. One opening separates the two in two fits.

The 35-neuron change meets the numerical limits on this sample if sharing means firing for more than one question. If each neuron must be necessary for several answers, it fails in every fit. The 500-question experiment required each neuron to matter for two answers. Assigning two distinct questions to each neuron and suppressing responses on unrelated inputs met that stronger test while retaining nearby answers.

## Limitations

At each size the three fits reuse the same questions. At full size we varied the order of grouping. At 500 questions the three selected fits had identical input directions and thresholds but different output weights. The ridge calculation depends on the assigned inputs. Once the grouping agreed, the initial random noise no longer affected that calculation. The identical opening counts therefore do not provide three independent tests of the detectors. The ranges describe those runs. They cannot quantify uncertainty across samples of questions. The first 500 new wordings came from one model. We did not check all new wordings for changes of meaning. The templates cover few ways to trigger the change accidentally. The ordinary text comes from a single corpus. Five question texts repeat within the fitted questions. Separately, four test question texts occur among the other ARC splits. We kept the overlaps when counting answers.

## Conclusion

At 100 questions every added neuron fired for several questions, yet some mattered for only one answer. At 500 questions each of 149 neurons mattered for at least two answers. The model kept all 1,171 LAMBADA successes but came within one loss of failing the nearby retention requirement. At 2,376 questions each of 708 neurons mattered for multiple fitted answers. The first complete fits failed on ordinary text despite opening on fewer than one token in a thousand. The revised fits kept every fitted answer and met the interference limits on both ordinary samples and the nearby questions. The fitted score measures storage of the supplied answers. It gives no evidence of learning science.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. In Proceedings of the 40th International Conference on Machine Learning (PMLR 202, pp. 2397–2430). [PMLR](https://proceedings.mlr.press/v202/biderman23a.html).
- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). *Think you have solved question answering? Try ARC, the AI2 Reasoning Challenge*. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457).
- Paperno, D., Kruszewski, G., Lazaridou, A., Pham, Q. N., Bernardi, R., Pezzelle, S., Baroni, M., Boleda, G., & Fernández, R. (2016). *The LAMBADA dataset: Word prediction requiring a broad discourse context*. In Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (pp. 1525–1534). [arXiv:1606.06031](https://arxiv.org/abs/1606.06031).
- Hendrycks, D., & Gimpel, K. (2016). *Gaussian error linear units (GELUs)*. [arXiv:1606.08415](https://arxiv.org/abs/1606.08415).
- Meng, K., Sharma, A. S., Andonian, A., Belinkov, Y., & Bau, D. (2023). *Mass-editing memory in a transformer*. International Conference on Learning Representations. [arXiv:2210.07229](https://arxiv.org/abs/2210.07229).

## Appendices

### Reproduce

The new wordings adapt ARC-Easy stems from Allen Institute for AI (Clark et al., 2018) and retain the original answer choices at evaluation. From the repository root use the corpus matching the SHA-256 in [inputs.json](inputs.json). We used Apple MPS, float32, PyTorch 2.15 and Transformers 5.27.1. The [scripts](../../scripts/arc_anneal/) use Pythia-70m revision `a39f36b100fe8a5377810d56c3f4789b9c53ac42`, [ARC](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453) and [LAMBADA](https://huggingface.co/datasets/EleutherAI/lambada_openai/tree/900124bf3b8235c6daf21033af9948b3f07346c4). Of 96 consecutive 512-token windows, the first 24 supply training negatives, eight supply development tokens and 64 supply the final test.

```sh
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
uv run python -m scripts.arc_anneal.run prepare /tmp/fresh
uv run python -m scripts.arc_anneal.run fit /tmp/fresh
uv run python -m scripts.arc_anneal.run report /tmp/fresh > /tmp/rows.jsonl
uv run python -m scripts.arc_anneal.replay /tmp/fresh
```

Add `--patch /tmp/fresh/16262/final.pt` to report just one fit. [Results](results.jsonl) contain all attempts, including rejected steps, full scores under both rules, development decisions and individual checks. The verified count follows the local registry snapshot and can grow. The field `passed` uses firing for sharing and covers only the 100-question experiment. The growth field is unset. [Replay](replay.jsonl) uses the [frozen tensors](final.safetensors) and records the full-model scores and single removals. Before merging neurons we compared the separate writes with the packed matrix on the first fitted question per seed. The maximum absolute difference was below 0.000081 for writes and 0.00037 for model logits against the packed hook.

### Reproduce the 500-question extension

Start with a fresh scratch directory. Run the original preparation only, then use the following commands. The fit writes each candidate to a separate seed directory. The freeze command writes the selected tensors into the paper directory, so use a separate checkout to preserve the recorded files. The replay and wording commands can use the recorded tensors directly after preparation.

```sh
uv run python -m scripts.arc_anneal.run prepare /tmp/scale
uv run python -m scripts.arc_anneal.scale prepare /tmp/scale
uv run python -m scripts.arc_anneal.scale fit /tmp/scale
uv run python -m scripts.arc_anneal.scale freeze /tmp/scale
uv run python -m scripts.arc_anneal.scale report /tmp/scale > /tmp/scale-results.jsonl
uv run python -m scripts.arc_anneal.scale replay /tmp/scale
uv run python -m scripts.arc_anneal.wording /tmp/scale
```

The [sample](scale-inputs.json), [choices](scale-choices.json), [weights](scale.safetensors), [full-model replay](scale-replay.jsonl) and [wording breakdown](scale-wording.jsonl) accompany the measurements. The field `passed` in the extension uses the removal test at the current sample size. The growth test is still unset.

### Reproduce the full experiment

Start with a new directory. Use the same environment and corpus as above. To score the saved fits, omit both fit commands, the freeze command and the comparisons command. The comparisons and intermediate trials require the training files, so use the complete sequence for those records.

```sh
d=$(mktemp -d)
uv run python -m scripts.arc_anneal.run prepare "$d"
for phase in prepare fit freeze export replay report comparisons
do
    uv run python -m scripts.arc_anneal.full "$phase" "$d"
done
for phase in prepare fit export replay report
do
    uv run python -m scripts.arc_anneal.text_guard "$phase" "$d"
done
uv run python -m scripts.arc_anneal.verify_export "$d"
uv run python -m scripts.arc_anneal.text_guard export "$d" --jump
uv run python -m scripts.arc_anneal.text_guard replay "$d" --jump
uv run python -m scripts.arc_anneal.verify_export "$d" --jump
```

The first freeze saves [the first weights](full.safetensors). The second fit saves [the revised weights](guard.safetensors). The export command writes all model weights, configuration and tokenizer locally. The loader in [full_export.py](../../scripts/arc_anneal/full_export.py) constructs a wider last block with a parallel ReLU or JumpReLU branch. It needs no hooks, prompt lookup or teacher. The [replay](full-replay.jsonl) starts a new process and scores the exported models with both scoring rules. The verification command loads the widened model from disk and repeats all interference and removal checks using the cached original states. It shares scoring code with the first evaluation. It does not repeat training.


### Tools

OpenAI GPT-6 in Codex designed and ran the experiment, wrote the new wordings and drafted the paper. Separate Codex agents reviewed terminology and citation coverage. No model judged the answers.
