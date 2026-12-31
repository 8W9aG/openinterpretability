# Are rank-1 LoRA directions as explainable as native neurons?

Ward et al. (2025) report that a model rates rank-1 LoRA directions about as often monosemantic as native neurons from their top examples. Does that comparison hold when explanations must also predict silence? We audited 20 signed `down_proj` directions of a rank-1 adapter on Qwen2.5-0.5B and 20 native poles twice. We found that 1 of 20 directions passed each time, but a different direction passed. Native poles fell from 12 to 5 passes. Under the later audit the difference between arms was uncertain ($p$ = 0.18), although 18 directions and just one native pole failed the test of silence. Two more training runs passed 5 and 9 of 20 under that audit. Across runs the directions were active on about 6% of tokens, against 0.39% for native poles. The pass count depends on which explanations and tests the models write. The difference in how often the units fire survives both the change of audit and the change of training seed.

**Status:** Published 2026-12-29. Changes since are in the addenda at the end.

## Introduction

Low-rank adaptation fine-tunes a model by adding a product of two thin matrices to each adapted weight (Hu et al., 2022). At rank 1, each added matrix is an outer product $b a^\top$, so it reads its input along one direction $a$ and writes along one direction $b$. Ward et al. (2025) train such a LoRA on reasoning traces and treat the scalar $a \cdot x$ of each adapted matrix as a unit. They find that the units often look monosemantic and that they fire more on text that is specific to reasoning. Their judgement rests on a model that reads each unit's top 64 contexts and rates how consistent they are.

A rating of top examples is a weak test of an explanation. It sees only the strongest activations, and it does not ask whether the unit stays silent on text that resembles the explanation but should not trigger it. Oikarinen et al. (2025) find that several common metrics of neuron explanations barely change their score when an explanation's concept labels change a lot, and Heap et al. (2026) find similar scores in many settings for sparse autoencoder features of trained and random transformers. Our own answer is to test each explanation with prompts that a second model writes to break it. A rank-1 direction can therefore look clean in its top examples and still fail such an audit.

Native neurons offer a direct baseline, because the same agents can audit them with the same review on the same model. A rank-1 adapter direction is a learned unit in the space of the MLP's hidden neurons, so the comparison asks whether fine-tuning finds directions that are easier or harder to explain than the basis that the model already has. Our contributions are these:

- A rank-1 LoRA on every MLP projection of Qwen2.5-0.5B, trained on the same data as Ward et al. (2025), with a held-out loss and a check that its directions moved from their random start.
- Two audits of the same 20 signed `down_proj` directions and 20 random native poles, with a fresh explanation and independent tests for each unit each time.
- A breakdown of which tests of the review each arm failed, and of how many tokens each unit is active on.
- An audit of the same layers and signs with each direction cut to its 32 largest entries, for the `down_proj` adapters and for the `gate_proj` and `up_proj` adapters, which read the MLP's input.
- An audit of the `down_proj` directions of two more training runs, and a measure of how far the three runs agree on the same text.
- A measure of how often single coordinates of the two spaces are active, which offers a reason for the difference between them.
- A test of whether each adapter direction puts more of its weight on the neurons whose explanations passed the review in earlier work.

The question belongs to research question 3 of `docs/research-questions.md`, which asks whether native neurons explain a model as well as learned dictionaries do. A rank-1 adapter is a learned unit but not a dictionary, so this paper extends that question.

## Related work

**Rank-1 adapters as units.** Ward et al. (2025) adapt every projection of Qwen-2.5-32B-Instruct at rank 1 and train on the s1K-1.1 reasoning traces. They recover 73 to 90% of the benchmark gain of a full fine-tune, and they rate the monosemanticity of 448 adapter units with gpt-5-mini, against the first 60 neurons, by index, of each MLP as a baseline. Their rating reads the top 64 contexts of each unit and does not test the unit on new text (`docs/literature/rank-1-lora-reasoning-signals.md`). We keep their unit and their data, but we use a model 64 times smaller and an adversarial audit in place of the rating.

**Evaluating explanations.** Oikarinen et al. (2025) set out sanity checks for metrics of neuron explanations, and find that several common metrics fail them. Heap et al. (2026) find that in many settings sparse autoencoders on randomly initialised transformers earn similar scores to those on trained transformers. Our review scores each explanation on new text: hard negatives that look like the explanation, and held-out positives that it predicts. An explanation that only describes the top examples tends to fail the hard negatives.

**Native and learned bases.** Elhage et al. (2022) call a basis privileged when the activation function breaks the rotation symmetry of a layer, and they note that a privileged basis does not guarantee that features align with it. Shabalin and Piotrowski (2026) study transcoders, dictionaries trained to stand in for the MLP (Dunefsky et al., 2024). They find that many transcoder features have encoder and decoder weights that both align with one MLP neuron, and they conclude that neurons are a stronger basis than commonly assumed. On the same model as ours, our earlier paper found that the explanations of 18 of 30 native positive poles passed the review, against 1 of 30 units of a random rotation of the same layers (`papers/native-vs-learned/`). Our own earlier audits of seven directions over a few neurons of this model, found by two other methods between 15 and 25 November 2026, passed two, sent four back for revision and rejected one (their records are under `wiki/experiments/`). A rank-1 adapter direction is neither a neuron nor a random rotation: it is learned, but by a loss that has no reason to align it with an explainable feature. Shuttleworth et al. (2025) find that LoRA adds new high-ranking singular directions to the weights, unlike those of the pre-trained model, which suggests the same.

**Units across training seeds.** Gurnee et al. (2024) correlate the activations of neurons across GPT-2 models trained from five random seeds, and find that 1–5% of neurons are universal. Hu et al. (2022) compare the subspaces of two LoRA runs with different seeds, and find common directions beside others that differ. Shabalin and Piotrowski (2026) find that transcoder features that do not align with a neuron vary more between training runs. None of these works tests whether the explanations of learned directions pass as often in another run, which we do for two more runs.

## Method

**Terms.** Following Cammarata (2026), we study one sign of a neuron or of a direction at a time and call it a *pole*: the positive part of its activation, or the positive part of its negation. A *unit* is one audited pole, and an *arm* is a set of 20 units that had the same kind of audit. The *scan* is the part of the corpus on which we measure every pole. An explanation is a claim about when the pole fires. It *passes the review* when it passes every test of the adversarial review of our protocol (`docs/PROTOCOL.md`), version 0.10 for the two main arms. A token is *active* when the pole's strength is at least a quarter of its maximum on the scan, and we call that level the threshold. The *active share* of a pole is the share of the scan's tokens on which it is active. We call a direction *dense* when most of its entries are not zero, whatever its active share. It is *whole* when it keeps every entry, and *cut* when we keep only its 32 largest entries. The tests that matter here are these:

- **Specificity.** The share of hard negatives on which the pole stays below the threshold must be at least 0.80. A pole *fires* on a prompt when it is active on at least one of the prompt's tokens. A hard negative is a test prompt that a second model wrote to look like the explanation without meeting it.
- **Sensitivity.** The share of held-out positives on which the pole fires must be at least 0.60. A held-out positive is a test prompt that the explanation predicts will fire the pole.
- **Confound baseline.** The explanation must classify the test prompts better than the best trivial rule, such as one that uses only the prompt's length.
- **Lookahead consistency.** A claim that the pole predicts the next token must agree with a measure of its effect on the next token.

The review also checks that the pole's counterfactual pairs reproduce, that an independent model wrote the tests, and that the pole is not active on half of the scan's tokens or more. An explanation that fails some tests but not all is sent back for revision, and one that fails badly is rejected, which the tables call *failed*.

**The adapter.** We wrapped each of the three MLP projections of every layer of Qwen2.5-0.5B (Yang et al., 2024) in a rank-1 LoRA:

$$
W x \quad \to \quad W x + \alpha \, (a \cdot x) \, b ,
$$

where $W$ is the frozen weight, $a$ is the adapter's input direction (`lora_A`), $b$ is its output direction (`lora_B`) and $\alpha = 1$. The base model has 24 layers with 4,864 hidden neurons in each MLP, so one training run gives 72 adapters. Each $a$ started as a random normal vector scaled by $0.01 / \sqrt{d}$, where $d$ is the input width, and each $b$ started at zero, so the adapted model began equal to the base. A small start lets the learned part of $a$ dominate its final value.

**Training.** The data was [`simplescaling/s1K-1.1`](https://huggingface.co/datasets/simplescaling/s1K-1.1) at revision `96c411f1`, whose card gives the MIT licence. Each row became one text of question, thinking trajectory and answer. We held out 50 rows, the same for every training run, and trained on 950 rows, cut to 1,024 tokens each. We trained for 2 epochs with AdamW (Loshchilov & Hutter, 2019) at a learning rate of $10^{-3}$, 8 texts per step, 236 steps in all. The held-out loss fell from 1.385 to 1.130 nats per token. The median cosine of each `down_proj` direction with its random start was 0.014, so the directions we audit are learned and not their random start. The *training seed* of a run sets the random start of its adapters and the order of its texts. The first run has training seed 5166, and we name each run by its training seed. The draws of units below use random seeds of their own.

**Units.** A `down_proj` adapter reads the MLP's hidden activations $h$, the same space as the native neurons. Its direction $a$ therefore defines two poles over the hidden neurons:

$$
s_{+}(h) = \max(0,\, \hat a \cdot h), \qquad s_{-}(h) = \max(0,\, -\hat a \cdot h),
$$

with $\hat a = a / \lVert a \rVert$. Our audit tool reads such a direction as a *superposition* unit, a weighted set of neurons. We drew 20 of the 48 poles without replacement. They come from 17 directions, because both signs of three layers were drawn, so the 20 units are not fully independent. The native arm drew 20 random neuron poles, each a random layer, neuron and sign. Appendix B lists every unit.

**Audit.** We first audited the 20 signed directions of run 5166 and the 20 native poles under protocol 0.10. The scan sampled 477 of the first 500 documents of `NeelNanda/pile-10k`, a sample of the Pile (Gao et al., 2020). Claude Opus 5.5, the explaining model, read the scan and wrote an explanation with counterfactual pairs. Claude Sonnet 5.5, the testing model, wrote 30 test prompts, 20 hard negatives and 10 held-out positives, and then checked its labels against the prompts' real tokens. Claude Haiku 5.5 read each explanation and judged which windows of unseen corpus text the pole is active on, where half of the windows are active. The *detection score* is the balanced accuracy of these judgements, so chance is 0.50. It does not enter the verdict. The review then ran the test prompts through the model and applied the tests. The agents knew which kind of unit they audited.

**Agreement between training runs.** The sign of a trained direction is arbitrary, because $(a, b)$ and $(-a, -b)$ give the same adapter. For each layer and projection, we read the scalar $a \cdot x$ of two runs' adapters on the same tokens of the base model, the first 100 documents of the scan's corpus cut to 256 tokens each. We report the size of their Pearson correlation without its sign, unless we say otherwise. After matching the signs, we also report the share of the strongest 1% of tokens that the two scalars have in common, as the mean of the two ends of the scalar. As a baseline, we shuffle the entries of the second direction.

**Loadings.** For each layer, we ranked the 4,864 hidden neurons by $\lvert a_i \rvert$ and read the rank of every *explained neuron*, as a percentile from 0 to 1. An explained neuron is one with a pole whose explanation passed the review in our earlier work, in the dataset of tested explanations under `wiki/`. A random set of neurons has a median percentile of about 0.5. We also compared the share of $\lVert a \rVert^2$ on the explained neurons with their share of the layer's neurons.

**Tests.** We compare the two arms' shares that passed with Fisher's exact test, and give each share's 95% Wilson interval. We compare mean specificity and mean active share with a two-sided permutation test of 20,000 relabellings, seeded. For the loadings we use an exact sign test of the layers whose median percentile is above 0.5. Figure 1 is animated so that the units appear one at a time, in layer order.

## Do adapter directions pass the review as often as native neurons?

The first question is the headline comparison: in the first audit, what share of each arm passes the review? Table 1 gives the counts, and Figure 1 shows each unit.

![The same audit verifies far fewer LoRA directions than native neurons](media/verdicts.svg)

**Figure 1.** The same audit verifies far fewer LoRA directions than native neurons. Each square is one audited unit, ordered by layer, with its layer under it. The upper row holds the 20 rank-1 LoRA `down_proj` poles, and the lower row the 20 random native poles. A filled square passed the review, a grey square passed some tests but not all, and a pale square failed. The squares appear one by one.

**Table 1.** The verdicts of each arm, with the share that passed and its 95% Wilson interval.

| Arm | Units | Passed | Passed some tests | Failed | Share passed |
| --- | ---: | ---: | ---: | ---: | --- |
| Rank-1 LoRA `down_proj` poles | 20 | 1 | 14 | 5 | 0.05 (0.01–0.24) |
| Random native poles | 20 | 12 | 7 | 1 | 0.60 (0.39–0.78) |

The explanations of 1 of 20 adapter poles passed, against 12 of 20 native poles, and Fisher's exact test gives $p$ = $4.3 \times 10^{-4}$. The intervals do not overlap. The native share equals the 0.60 that the earlier rotation test found for native positive poles of this model, whereas the adapter share is close to the 1 in 30 of a random rotation (`papers/native-vs-learned/`). That test differed from ours in several ways: its agents did not know the arm, it used protocol 0.8 with 20 test prompts and another scan, and its native arm held positive poles only. A rotated unit is also a dense direction over the hidden neurons, which makes the comparison apt, but the match in numbers is only suggestive. Most adapter poles did not fail outright: 14 of 20 passed some tests but not all, so a narrower explanation might fix them. The one adapter pole that passed is the positive side of layer 8.

## Which tests do the adapter directions fail?

A verdict summarises several tests, and the arms could fail for different reasons. Figure 2 places each unit by its specificity and sensitivity, and Table 2 counts the failed tests.

![The LoRA directions fail on the hard negatives, not on the held-out positives](media/gates.svg)

**Figure 2.** The LoRA directions fail on the hard negatives, not on the held-out positives. Each mark is one unit: its specificity, the share of hard negatives on which it stayed below the threshold, against its sensitivity, the share of held-out positives on which it fired. Triangles are adapter poles and circles are native poles. The grey lines are the two tests' limits, 0.80 and 0.60, and a unit must be on or to the right of the first and on or above the second to pass both.

**Table 2.** The number of units in each arm that failed each test. A unit can fail more than one test.

| Test | Adapter poles | Native poles |
| --- | ---: | ---: |
| Beats the confound baseline | 17 | 5 |
| Specificity | 18 | 2 |
| Sensitivity | 0 | 4 |
| Lookahead consistency | 1 | 1 |

The adapter poles fail on the hard negatives. Their mean specificity is 0.43, against 0.93 for the natives, lower by 0.51, with a permutation $p$ below $10^{-4}$. Their mean sensitivity is 0.95, higher than the natives' 0.70. The two failures go together: 17 adapter poles also failed to beat the confound baseline, because a pole that fires on most test prompts classifies them no better than a rule that ignores the explanation. The adapter explanations therefore predict the held-out positives well but do not say when the unit stays silent. The native failures are mixed. 4 natives fell short on sensitivity, which suggests an explanation that is too narrow, and 2 fell short on specificity.

## Are the adapter directions active on more of the text?

A pole that fails its hard negatives may simply be active on much of the text. The review records each unit's active share, the share of the scan's tokens at or above its threshold, and Figure 3 compares the arms.

![The LoRA directions are active on about 17 times as many tokens](media/density.svg)

**Figure 3.** The LoRA directions are active on about 17 times as many tokens. Each mark is one unit's active share of the scan's tokens, on a log scale. The vertical bar is each arm's mean. Triangles are adapter poles and circles are native poles.

The adapter poles are active on a mean of 6.4% of the scan's tokens, against 0.39% for the native poles, about 17 times as many. The permutation test of the difference gives $p$ below $10^{-4}$. The ranges barely overlap: the least active adapter pole is active on 2.3% of tokens, and only 1 of the 20 native poles is active on more. No adapter pole reached the limit of half the tokens, so the review tested all of them. A unit that is active on several percent of all text is hard to explain with one short rule, which fits the specificity failures above.

The high active share follows from the direction itself. The direction weights all 4,864 hidden neurons, so its projection mixes the contributions of many neurons, and it crosses a quarter of its maximum on more tokens than a single neuron does. Nothing requires a rank-1 adapter to be dense, and the next section audits the same directions with all but their largest weights set to zero.

## Do the directions pass when they have few weights?

To test whether the many weights cause the failures, we kept the 20 audited units and set all but the 32 largest entries of $\lvert a \rvert$ to zero, keeping the signs. We rescaled nothing, since the unit's threshold is set on its own scan. Each cut unit is then a weighted set of 32 neurons, and the audit tool reads it as a superposition unit, as before. The corpus was the same, and each unit had one scan, one explanation and one review. This is the *cut `down_proj` arm*. We compare it with the two earlier arms with the same tests as above (Table 3).

The cut arm was audited later than the other two. We call the audit of the first two arms the *earlier audit*, and the *later audit* differs from it in three ways:

- **The explaining model.** Claude Opus 5.6 wrote 19 of its 20 explanations. Claude Opus 5.5 wrote the other one, and all those of the earlier arms.
- **A self-check.** The explaining model now compares several drafts, 3 or 4 for each of these units, and measures about 30 texts of its own on the unit before it submits one. The earlier arms had no such step. It can remove an explanation whose near misses, texts that resemble it but should stay inactive, fire the unit. That raises specificity directly.
- **The protocol.** The review ran under version 0.13 and not 0.10. The limits of the tests are the same. Since version 0.11, however, the testing model is told that a prompt is scored on all of its tokens, so a hard negative must hold no word that the explanation calls active. Version 0.13 also changes the lookahead measure. Under 0.10, an explanation that claimed no prediction passed that test whatever the unit did, and now it can fail.

None of these changes affects the active share, which the scan measures before any model writes an explanation.

**Table 3.** The verdicts and mean metrics of the three arms. The cut arm holds the adapter arm's 20 units, with their directions cut to their 32 largest entries.

| Arm | Units | Passed | Passed some tests | Failed | Share passed | Specificity | Active share |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Rank-1 LoRA `down_proj` poles | 20 | 1 | 14 | 5 | 0.05 (0.01–0.24) | 0.43 | 6.4% |
| Cut `down_proj` poles | 20 | 16 | 4 | 0 | 0.80 (0.58–0.92) | 0.86 | 0.80% |
| Random native poles | 20 | 12 | 7 | 1 | 0.60 (0.39–0.78) | 0.93 | 0.39% |

The explanations of 16 of 20 cut units passed, against 1 of 20 whole ones (Fisher's exact test, $p$ = $2 \times 10^{-6}$). Mean specificity rose from 0.43 to 0.86 and the active share fell from 6.4% to 0.80%, both with a permutation $p$ below $10^{-4}$. No cut unit failed the test against the confound baseline, which 17 whole ones failed. The cut arm is not clearly different from the native arm in its share that passed ($p$ = 0.30). Its mean specificity is lower by 0.07 ($p$ = 0.04) and its active share is higher by 0.4 points ($p$ = 0.08). 4 cut units failed the specificity test, against 2 natives, and 1 failed lookahead consistency.

Cutting each direction to 32 of 4,864 weights raised the count from 1 to 16 passes. Three cautions apply. First, the newer model, the self-check and the clearer instruction may account for part of the gain in specificity, although the active share fell by a factor of eight without them. Two more training runs had a higher specificity in the later audit without a cut, which is consistent with such an effect (Table 5). Second, the cut units are not the adapter's own directions. The cut direction is no longer the one that training found, and we did not measure how much of the adapter's effect it keeps. The result says that a direction of this kind with few weights is explainable, not that the adapter is. Third, a pass is a weak statement in every arm. It rests on one set of model-written test prompts, and a second set can reverse it. The median detection score is also near chance in every arm: 0.52 for the whole `down_proj` units, 0.53 for the cut ones and 0.53 for the native poles.

## Do the adapters that read the MLP's input fare as well?

The `down_proj` adapters read the MLP's hidden activations. The `gate_proj` and `up_proj` adapters read its input instead: the normalised residual stream, with 896 coordinates. For each of these two adapters, we took the same 20 poles, by layer and sign, and cut each direction to its 32 largest entries. The norm before the MLP scales each coordinate by a learned gain $g$, so we first multiplied $a$ by that gain, entry by entry. The product $g \odot a$ gives the adapter's own scalar over the normalised input. The corpus, the explaining model, the self-check and the protocol were those of the cut `down_proj` arm. One model was newer: Claude Sonnet 5.6 wrote the test prompts, where Claude Sonnet 5.5 wrote those of the cut `down_proj` arm. We audited only the cut directions, not the whole ones. Table 4 gives the verdicts, and Figure 4 shows each unit's active share.

**Table 4.** The verdicts and mean metrics of the cut arms, by projection. A unit in the *not reviewed* column was active on half of the tokens or more, so its audit stopped after the scan. It counts as not passed. The mean specificity leaves these units out, and the mean active share includes them.

| Arm | Units | Passed | Passed some tests | Failed | Not reviewed | Share passed | Specificity | Active share |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Cut `down_proj`, 32 of 4,864 entries | 20 | 16 | 4 | 0 | 0 | 0.80 (0.58–0.92) | 0.86 | 0.80% |
| Cut `gate_proj`, 32 of 896 entries | 20 | 5 | 9 | 2 | 4 | 0.25 (0.11–0.47) | 0.67 | 22.7% |
| Cut `up_proj`, 32 of 896 entries | 20 | 5 | 14 | 1 | 0 | 0.25 (0.11–0.47) | 0.70 | 7.9% |

![The same cut leaves the directions over the MLP's input active on far more tokens](media/sides.svg)

**Figure 4.** The same cut leaves the directions over the MLP's input active on far more tokens. Each mark is one unit's active share of the scan's tokens, on a log scale. A filled circle passed the review, and an open circle did not. An open square was active on half of the tokens or more, so it was not reviewed. The vertical bar is each arm's mean. The top row shows the native poles, which are not cut, for reference.

The explanations of 5 of 20 units passed for each of the two adapters, against 16 of 20 for the `down_proj` adapter under the same cut (Fisher's exact test, $p$ = 0.0012 for each). Both arms also passed less often than the native poles, 12 of 20, although 20 units per arm do not settle that difference ($p$ = 0.054 for each). The changed lookahead test decided one verdict in each of the two arms, which would have passed under the rule that scored the native poles. With those two counted as passes, each arm has 6 of 20, and the values of $p$ are 0.0036 against the cut `down_proj` arm and 0.11 against the native poles. The units again failed on the hard negatives: 10 of the 16 reviewed `gate_proj` units and 14 of the 20 `up_proj` units fell short on specificity, and none fell short on sensitivity.

These units are active often. The cut `up_proj` units have a mean active share of 7.9%, about ten times that of the cut `down_proj` units, and close to the 6.4% of the whole `down_proj` directions. The mean of the cut `gate_proj` units is 22.7%. Four units above 60% raise it, and the median is 8.3%. In the `gate_proj` arm, the verdict follows the active share closely. Of the 6 units with an active share below 3%, 5 passed and the sixth failed only the lookahead test. None of the other 14 passed. The `up_proj` arm shows no such split: its lowest active share is 2.8%, and the 5 units that passed range from 5.6% to 14.4%. Four of these 5 passed with exactly 16 of 20 hard negatives, the fewest that the test allows, so this arm's share could easily have been lower.

The two spaces themselves offer an explanation. We measured the active share of single coordinates, on the first 100 documents of the corpus at the audited layers, with the same threshold of a quarter of the maximum. A pole of one hidden neuron is active on a mean of 1.1% of tokens. A pole of one input coordinate is active on 12.5%, about 11 times as many. A sum of 32 rarely active terms can stay rarely active, whereas a sum of 32 terms that are each active on an eighth of all tokens is unlikely to. This fits the active shares in Table 4, but we did not test it by an intervention.

Two limits apply to the comparison. The cut is not equally severe: 32 entries keep a median of 6.6% of $\lVert a \rVert^2$ for `down_proj`, but 22% of $\lVert g \odot a \rVert^2$ for `gate_proj` and 25% for `up_proj`. In addition, we did not audit the whole `gate_proj` and `up_proj` directions, so these results do not show how much the cut helped them, or whether it helped at all.

## Do other training runs give the same result?

One training run gives one sample of the directions that training can find. We therefore trained two more sets of rank-1 adapters on the same data and settings, with training seeds 5167 and 5168. All three runs reach nearly the same loss on the held-out rows, between 1.130 and 1.132 nats per token. We audited the whole `down_proj` directions of the two new runs at the 20 layers and signs of the first arm (Table 5). Because the sign of a direction is arbitrary, one sign in two runs need not be the same pole. At 6 to 10 of the 17 audited layers, depending on the pair of runs, the two audited poles correlate negatively.

The new arms had the later audit, on the same corpus: Claude Opus 5.6 explained the units and tested its own drafts, and the protocol was version 0.13. Claude Haiku 5.5 again gave the detection scores. The cut `down_proj` arm is the closest match, and differs mainly in its testing model, which was Claude Sonnet 5.5 there and Claude Sonnet 5.6 here.

**Table 5.** The whole `down_proj` directions of three training runs, with two arms from Table 3 for reference. Specificity, sensitivity and active share are means, and the detection score is a median, with chance at 0.50. The later audit had a newer testing model for runs 5167 and 5168 than for the cut arm.

| Arm | Audit | Passed | Share passed | Specificity | Sensitivity | Active share | Detection score |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| Run 5166, whole | earlier | 1 of 20 | 0.05 (0.01–0.24) | 0.43 | 0.95 | 6.4% | 0.52 |
| Run 5167, whole | later | 5 of 20 | 0.25 (0.11–0.47) | 0.67 | 0.88 | 5.9% | 0.52 |
| Run 5168, whole | later | 9 of 20 | 0.45 (0.26–0.66) | 0.79 | 0.84 | 5.7% | 0.54 |
| Run 5166, cut | later | 16 of 20 | 0.80 (0.58–0.92) | 0.86 | 0.86 | 0.80% | 0.53 |
| Native poles | earlier | 12 of 20 | 0.60 (0.39–0.78) | 0.93 | 0.70 | 0.39% | 0.53 |

The very low share of the first arm did not recur. In the new arms, 5 and 9 of 20 units passed, and none was rejected (Table 7). The share of run 5168 is higher than that of the first arm ($p$ = 0.008), and that of run 5167 is not clearly so ($p$ = 0.18). The mean active share, in contrast, was similar in all three runs, at 5.7% to 6.4%, although single units differ.

Table 5 changes the training run and the audit together. The active share, which the scan measures before any model writes an explanation, barely moved. Mean specificity, in contrast, rose from 0.43 to 0.67 and 0.79, while mean sensitivity fell. Better explanations of equally active units could produce this pattern, but so could a difference between the runs. The two new arms had the same audit, and their shares that passed do not differ clearly ($p$ = 0.32), yet the mean specificity of run 5168 is higher by 0.13 ($p$ = 0.014, one of several uncorrected tests). The run may therefore matter too. We return to the first arm below.

Against the native poles, neither new arm is clearly different in its share that passed ($p$ = 0.054 and 0.53), but both have a lower specificity, by 0.26 and 0.14 ($p$ of 0.001 or less). The native poles had the earlier audit, so these comparisons also mix two audits. Against the cut directions, which had nearly the same audit but came from another run, both new arms passed less often ($p$ = 0.0012 and 0.048) and are active on about seven times as many tokens. The cut arm's advantage in specificity is 0.20 over run 5167 and 0.07 over run 5168, where it is not clear ($p$ = 0.075), whereas it was 0.44 over the first arm. The many weights still appear to matter, but part of the gain in Table 3 may come from the audit or from the run.

A pass also says little about ordinary text. The units that passed have a median detection score of 0.52 in both new arms, and those that did not have 0.52 and 0.54. By our reading, 4 of the 14 explanations that passed call nearly all prose active and name only a narrow class of inactive texts. One of them predicts silence only for a few stock formulas, such as "Happy birthday", and scores 0.50. Hard negatives for such an explanation can come only from that class, so passing them does not show that the unit is selective. Others are narrow, and probably miss much of the text on which the unit is active: the two that describe a repeated passage also score 0.50.

**Do the runs find the same directions?** At the median layer, the three runs agree far above chance (Figure 5). Over 24 layers, the median correlation of two runs' scalars is 0.86 to 0.87 for `gate_proj`, 0.71 to 0.76 for `up_proj` and 0.53 to 0.59 for `down_proj`, and at most 0.07 with shuffled entries. The directions themselves also agree: their median cosine, without its sign, is 0.82 to 0.84, 0.76, and 0.59 to 0.60. Two runs' `down_proj` scalars have a median of 20% to 26% of their strongest 1% of tokens in common, against 2% or less with shuffled entries. Training therefore partly returns to the same directions, and least on the projection that we audited. The agreement also varies by layer: at layer 20, the scalars of runs 5166 and 5168 correlate at 0.81, whereas run 5167 is close to unrelated to both (0.03 and 0.09).

![At the median layer, adapters agree across seeds, and least on down_proj](media/seeds.svg)

**Figure 5.** At the median layer, adapters agree across seeds, and least on down_proj. Each mark is one layer and one pair of training runs, so each row has 72 marks. Its position is the correlation of the two adapters' scalars over the same 22,001 tokens, without its sign. Filled marks compare two trained directions. Open marks compare the first with the second after a shuffle of the second's entries. The vertical bars are medians.

Where two scalars agree strongly, separate audits can reach the same explanation. At layer 2, the audited poles of runs 5167 and 5168 correlate at 0.81. Both explanations name the pronoun after "let", as in "Let me", and the period of "No." before a number, although neither explaining model saw the other's work. Their verdicts still differ: the first also called most long passages active and stayed below the threshold on only 9 of 20 hard negatives, against 18 of 20 for the second. Similar wording alone is weak evidence, however. At layer 23, all three explanations name the first piece of a split word, yet with the sign kept, the audited pole of run 5168 correlates negatively with those of runs 5166 and 5167 (-0.53 and -0.35). We chose these examples after reading the explanations, so they are not a test.

## Do the adapters favour the explained neurons?

If fine-tuning built its directions from the model's explainable neurons, the explained neurons would carry more of each $\lvert a \rvert$ than other neurons. Figure 6 shows, for each layer, the median rank of the layer's explained neurons in $\lvert a \rvert$.

![The adapters put no extra weight on the explained neurons](media/loading.svg)

**Figure 6.** The adapters put no extra weight on the explained neurons. For each layer, the median percentile of the layer's explained neurons in the `down_proj` adapter's $\lvert a \rvert$, from 0 for the smallest weight to 1 for the largest. A random set of neurons gives 0.5, the grey line. The mark's area grows with the number of explained neurons in the layer.

Across 24 layers and 346 explained neurons, the median of the layer medians is 0.56. 14 of 24 layers lie above 0.5, which a sign test does not separate from chance ($p$ = 0.54). The explained neurons hold 1.04 times their expected share of $\lVert a \rVert^2$. We found no clear evidence that the adapters favour explained neurons.

## Does the same unit pass a second audit?

We repeated the audit of the 20 signed directions of run 5166 and the 20 native poles. We used the models and protocol of runs 5167 and 5168. We kept the trained weights, layer, sign, model revision and corpus fixed. Each Claude Opus 5.6 session saw the scan with no history of the unit. It considered three drafts and submitted a fresh explanation. Claude Sonnet 5.6 wrote the test prompts separately. Figure 7 and Table 8 show the two first-review verdicts for each unit. We used a two-sided exact sign test on the units that switched between passing and not passing. We report the tests without adjustment for multiple comparisons.

![Fewer native poles pass the second time](media/repeat.svg)

**Figure 7.** Fewer native poles pass the second time. Each pair of squares in a column shows one unit before and after the change of audit. The arms have separate columns in the order of Table 6. A filled square passed, a grey square passed some tests and a pale square failed.

For run 5166 the count stayed at 1 of 20 (5%, 95% Wilson interval 0.9% to 24%). The positive direction at layer 8 lost its pass and the positive direction at layer 21 gained one ($p$ = 1). We count gains minus losses as *net passes*. Thus the change of audit on this fixed run accounts for **zero net passes** of the increases of 4 and 8 in Table 5. With the later audit alone the three runs passed 1, 5 and 9 of 20. We cannot assign the remaining differences to training alone because each run also drew fresh explanations and test prompts.

Of the 12 native poles that passed before, 4 passed again. One of the other 8 gained a pass. The count fell by 7 to 5 of 20 (25%, 95% Wilson interval 11% to 47%, paired $p$ = 0.039). The lead over whole directions fell from 11 passes to 4. Fisher's exact test for the two arms in the later audit gives $p$ = 0.18. This leaves a wide range of possible differences between the arms.

The failures differed. Mean specificity was 0.57 for directions and 0.92 for native poles (permutation $p$ < 0.001). Eighteen directions and one native pole missed the specificity limit. Mean sensitivity was 0.75 and 0.55 respectively. Three directions and nine native poles missed the sensitivity limit. Four native poles also failed lookahead consistency. A unit can fail several tests.

## Discussion

The results fit one picture. A rank-1 adapter direction in the MLP's hidden space is learned, but it is dense: it weights all 4,864 neurons, and it puts no extra weight on the neurons that have clean explanations. Its activation is therefore a mixture, and it is above its threshold on several percent of all text. An agent that reads its top examples can still write an explanation that covers them, which is why sensitivity stays high. The testing model, however, writes hard negatives that resemble the explanation, and the dense direction fires on many of them.

This picture qualifies the finding of Ward et al. (2025). We did not repeat their rating on our units. Our explaining model, however, wrote explanations that covered the held-out positives, as the high sensitivity shows, which suggests that a rating of the top examples would also look favourable. Top examples can share a theme even when the unit fires broadly. The audit adds the question that a rating does not ask: where the unit stays silent. On that question the directions of the first run behaved much like the random rotation of the earlier paper (`papers/native-vs-learned/`), another kind of dense direction, and much worse than the native basis. The two later runs did better in the later audit, though their units were as active. Learning a direction for a loss does not make it a direction for a feature.

The cut directions sharpen this picture. On the first audit of each arm, the two arms with a mean active share below 1%, the native poles and the cut `down_proj` units, passed most often. On the repeat, the native poles passed less often than the whole directions of run 5168. The five arms above 5% passed at most 9 of 20. The active share is not the whole account, however: in the cut `up_proj` arm, the units that passed were not the least active ones. Few weights gave a low active share only over the hidden neurons, which are rarely active one by one. Over the MLP's input, 32 coordinates gave units about as active as a whole direction over the hidden neurons, or more. So the advantage of the cut `down_proj` units may come from the neurons that they are written in, rather than from the small number of weights as such. That reading supports the case for native neurons as a basis.

The training runs add a second lesson. The three runs fit the held-out rows equally well and read partly the same directions, yet the audits of their units passed 1, 5 and 9 of 20. A study that audits one run once can therefore land far from the share that another run and another audit would give. The mean active share was much steadier than the pass rate. It needs no model-written explanation, so a change of explaining model cannot affect it.

Other explanations remain. Our model is 64 times smaller than theirs, and a larger model might learn adapters with fewer large weights. We trained for 2 epochs and not 5, and the directions might sharpen with longer training. The cosine with the random start was low, so the directions are not their initial noise, but they may still be far from a converged solution. The explaining model also knew that each adapter unit was a learned direction, which might change how it wrote. Finally, the native arm shares the agents' known effects: the earlier rotation test found a native share well above the overall share of our earlier random draws (`papers/native-vs-learned/`), which suggests that the agents can be generous in both arms alike.

The result bears on how learned units should be judged. Ward et al. (2025) compare their units with the first 60 neurons of each MLP, rated the same way, and report similar shares, with no interval or test. Under an audit that tests silence as well as firing, the same comparison favoured the neurons by a wide margin for our first run. With the later audit, the native count of 5 matches run 5167 and falls below the 9 of run 5168. A rating of top examples is a useful first look, but it should not stand in for a test on new text.

## Limitations

- **A cut unit is a different unit.** The cut keeps 32 entries of the learned direction and drops the rest, so it changes the direction. The test shows what the number of weights does to explainability, not what the adapter computes.
- **One repeat per unit.** We changed the models, the instructions and the protocol together. The repeat measures their combined change with new drafts and test prompts. It cannot identify the effect of each change or how often another audit would reverse a verdict.
- **Each pass rests on one set of test prompts.** Since version 0.12, our protocol calls a pass from one set unconfirmed, because a second set of prompts kept only 21 of 40 such passes. The repeat tested new explanations. Each pass remains unconfirmed because the repeat used new explanations.
- **Three training runs, one recipe.** All three ran for 2 epochs at one learning rate. Longer training or another learning rate could give directions with fewer large weights. The arms of the three runs are not independent, because they share the layers, and their directions are correlated, in about half of the units with the opposite sign.
- **Drafts chosen to pass.** In the later audit, the explaining model often set aside the draft that best ranked real text, because that draft failed its own check on near misses. This favours broad explanations. One of these self-checks also left out some near misses that had fired. The review does not use the self-check, so the verdicts do not depend on it.
- **Token checks.** In the repeat, the testing model checked its labels against the tokens and could revise the prompts up to three times. In the repeat, the positive direction at layer 22 had 19 hard negatives and 11 held-out positives. Native draw 5179 had 19 and 10. The other 38 had 20 and 10.
- **Self-checks and scores.** The explaining model returned drafts as text when it could not save them. The harness measured each submitted self-check. For the negative direction at layer 1, the drafts and submission used different examples. The self-check specificity on its own texts was 0.67. The independent review used its own prompts. The judge declined the fuzzing task for the positive direction at layer 4 and the negative direction at layer 5. We left their auxiliary scores missing and applied the same verdict tests to both. Neither passed specificity.
- **One small model.** Qwen2.5-0.5B is far smaller than the 32B model of Ward et al. (2025). The finding may not hold at their scale.
- **The input adapters were audited only as cut directions.** We did not audit the whole `gate_proj` and `up_proj` directions. So the study cannot say what the cut changed for them.
- **A newer testing model for the input adapters.** Claude Sonnet 5.6 wrote their test prompts, and Claude Sonnet 5.5 wrote those of the cut `down_proj` arm. A stricter testing model could account for part of the difference in verdicts. It cannot account for the difference in active share, which the scan measures before any model writes a test.
- **Small samples.** Each arm has 20 units. The clear difference in the first audit did not recur in the second. The intervals also allow a substantial advantage for native poles.
- **Unit type visible.** The agents in the repeat had no prior explanations. The explaining and testing models could see that an adapter unit was a learned direction. The same agents audited the first two arms, so that comparison holds within this agent set.
- **A dense unit under a rule for few neurons.** The protocol defines a superposition as a small set of neurons, but `lora_A` is dense. Whether a dense direction needs a unit kind of its own is a question for the maintainer, since it would change the protocol.

## Conclusion

On Qwen2.5-0.5B run 5166 passed 1 of 20 twice, with a different direction each time. The other training runs passed 5 and 9 under the same later audit. The gap between the first adapter and native poles narrowed because the native count fell from 12 to 5. A more consistent difference concerns silence. The whole directions were active on about 6% of tokens across training runs, against 0.39% for native poles. In the repeat, explanations of 18 of 20 directions failed to predict where the unit would stay silent.

## References

- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Dunefsky, J., Chlenski, P., & Nanda, N. (2024). *Transcoders find interpretable LLM feature circuits*. NeurIPS 2024. [arXiv:2406.11944](https://arxiv.org/abs/2406.11944).
- Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., Kravec, S., Hatfield-Dodds, Z., Lasenby, R., Drain, D., Chen, C., Grosse, R., McCandlish, S., Kaplan, J., Amodei, D., Wattenberg, M., & Olah, C. (2022). *Toy models of superposition*. Transformer Circuits Thread. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652).
- Gao, L., Biderman, S., Black, S., Golding, L., Hoppe, T., Foster, C., Phang, J., He, H., Thite, A., Nabeshima, N., Presser, S., & Leahy, C. (2020). *The Pile: An 800GB dataset of diverse text for language modeling*. [arXiv:2101.00027](https://arxiv.org/abs/2101.00027).
- Gurnee, W., Horsley, T., Guo, Z. C., Kheirkhah, T. R., Sun, Q., Hathaway, W., Nanda, N., & Bertsimas, D. (2024). *Universal neurons in GPT2 language models*. Transactions on Machine Learning Research. [OpenReview](https://openreview.net/forum?id=ZeI104QZ8I). [arXiv:2401.12181](https://arxiv.org/abs/2401.12181).
- Heap, T., Lawson, T., Farnik, L., & Aitchison, L. (2026). *Automated interpretability metrics do not distinguish trained and random transformers*. Preprint. [arXiv:2501.17727](https://arxiv.org/abs/2501.17727v2).
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-rank adaptation of large language models*. ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
- Loshchilov, I., & Hutter, F. (2019). *Decoupled weight decay regularization*. ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101).
- Oikarinen, T., Yan, G., & Weng, T.-W. (2025). *Evaluating neuron explanations: A unified framework with sanity checks*. ICML 2025. [arXiv:2506.05774](https://arxiv.org/abs/2506.05774).
- Shabalin, S., & Piotrowski, M. (2026). *Comparing sparsified MLPs and transcoders: Many transcoder features are neurons in disguise*. NeurIPS 2026 workshop on interpretability as a science. [arXiv:2610.24521](https://arxiv.org/abs/2610.24521).
- Shuttleworth, R., Andreas, J., Torralba, A., & Sharma, P. (2025). *LoRA vs full fine-tuning: An illusion of equivalence*. NeurIPS 2025. [arXiv:2410.21228](https://arxiv.org/abs/2410.21228).
- Ward, J., Riechers, P., & Shai, A. (2025). *Rank-1 LoRAs encode interpretable reasoning signals*. NeurIPS 2025 Mechanistic Interpretability Workshop. [arXiv:2511.06739](https://arxiv.org/abs/2511.06739).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. Preprint. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### A. Reproduce

Train the adapter on one GPU, write its units and loadings, audit each unit, then write the tables and figures:

```bash
uv run python scripts/lora_units.py train --device cuda
uv run python scripts/lora_units.py units
uv run python scripts/lora_units.py sparse --k 32
uv run python scripts/lora_units.py inputs --k 32
uv run python scripts/lora_units.py train --device cuda --seed 5167
uv run python scripts/lora_units.py seed-units --seed 5167
uv run python scripts/lora_units.py train --device cuda --seed 5168
uv run python scripts/lora_units.py seed-units --seed 5168
uv run open-interpretability audit --superposition papers/lora-units/units/L8-pos.json \
    --evidence-out lora-L8-pos/ev.json
uv run open-interpretability audit --model Qwen/Qwen2.5-0.5B --random --seed 5166 \
    --evidence-out native-5166/ev.json
uv run python scripts/lora_units_stats.py
uv run open-interpretability corpus --dataset pile-10k --first --ascii --out corpus.jsonl
uv run python scripts/lora_units_basis.py --corpus corpus.jsonl
uv run python scripts/lora_units_seeds.py --corpus corpus.jsonl
uv run python scripts/paper_figures.py
```

Each audit then runs the two-step agent pipeline of `docs/experiments.md`: the proposer's hypothesis, the reviewer's probes and token check, the two judges, and `open-interpretability review`. The proposer is the explaining model, the reviewer is the testing model, and the probes are the test prompts. The first run's training seed, the split of the held-out rows, the draw of its units, the shuffle of entries and the permutation tests all use seed 5166, and the native draws use seeds 5166 to 5185. The adapter's weights are in `adapters.safetensors`, its training record in `training.json`, and the drawn units in `units/`. The cut `down_proj` units are in `units-sparse/`. The units of the `gate_proj` and `up_proj` adapters are in `units-input/`, and we audited the two folders whose names end in `-sparse`. Table 6 lists the whole `down_proj` units and the native ones. The rows of the cut units are in `results.jsonl`, with `arm` set to `sparse`, `gate-sparse` or `up-sparse`. The active shares of single coordinates are in `results.basis.jsonl`. The adapters and units of the two later runs are in `seeds/5167/` and `seeds/5168/`, and the agreement of the three runs is in `results.seeds.jsonl`. Table 7 lists their units.

For the repeat, use an empty registry for each unit with `--wiki-dir` and a fresh session for each model. Give the native pole's layer, neuron and sign from Table 6 in place of the random draw. Use float32 on MPS. Each scan sampled the same 477 documents as before. The positive direction at layer 21 and the negative direction at layer 5 omit the first token of each document, leaving 199,419 tokens. The other scans count 199,896. Use protocol 0.13 and the models of run 5167. For the two missing score bundles we called `ReviewerAgent.review` with the saved probes and default policy directly. The records are in `repeat/`. Run `uv run python scripts/lora_units_repeat.py` before generating the figures to write `results.repeat.jsonl`. It pairs the records by layer and signed unit and includes the original record paths.

### B. Every unit

**Table 6.** Every whole `down_proj` unit and native pole, with its verdict, specificity, sensitivity, active share and failed tests, by the names that the review records. An adapter unit is named by its superposition id, and a native unit by its neuron and sign.

| Arm | Layer | Unit | Verdict | Specificity | Sensitivity | Active share | Failed tests |
| --- | ---: | --- | --- | ---: | ---: | ---: | --- |
| adapter | 1 | d102dab2b6e2 | failed | 0.15 | 1.00 | 5.0% | beats_confound_baseline, specificity |
| adapter | 2 | 8bd6a9b2db55 | passed some tests | 0.40 | 0.90 | 3.5% | beats_confound_baseline, specificity |
| adapter | 3 | 0e6f14a93f7d | passed some tests | 0.25 | 1.00 | 8.9% | beats_confound_baseline, specificity |
| adapter | 4 | 7a29b9302a9e | passed some tests | 0.40 | 1.00 | 9.0% | beats_confound_baseline, specificity |
| adapter | 5 | a9267eada553 | passed some tests | 0.50 | 1.00 | 9.2% | beats_confound_baseline, specificity |
| adapter | 6 | fadfaac306fe | passed some tests | 0.45 | 1.00 | 8.9% | beats_confound_baseline, specificity |
| adapter | 8 | d9c7800a5fee | passed | 0.85 | 1.00 | 5.8% | – |
| adapter | 10 | 21e866e62a9d | failed | 0.26 | 0.90 | 6.1% | beats_confound_baseline, specificity |
| adapter | 10 | 8878175dffc9 | passed some tests | 0.30 | 1.00 | 6.8% | beats_confound_baseline, specificity |
| adapter | 12 | 03b21f4c4900 | failed | 0.15 | 1.00 | 17.1% | beats_confound_baseline, specificity |
| adapter | 14 | 7e96b9d59115 | passed some tests | 0.30 | 1.00 | 5.8% | beats_confound_baseline, specificity |
| adapter | 15 | 58cea883788b | passed some tests | 0.90 | 0.80 | 2.9% | beats_confound_baseline |
| adapter | 15 | ccc4b3cc6dc7 | failed | 0.15 | 1.00 | 9.4% | beats_confound_baseline, specificity |
| adapter | 16 | e59a75646633 | passed some tests | 0.25 | 1.00 | 2.5% | beats_confound_baseline, specificity |
| adapter | 19 | f5f2782d37c7 | passed some tests | 0.60 | 0.90 | 4.2% | specificity |
| adapter | 20 | 40b72d7be3ec | passed some tests | 0.40 | 0.90 | 6.3% | beats_confound_baseline, specificity |
| adapter | 21 | 8691fa3a4a5c | failed | 0.35 | 0.80 | 5.9% | beats_confound_baseline, specificity |
| adapter | 21 | ce50b4aead65 | passed some tests | 0.65 | 1.00 | 2.3% | lookahead_consistent, specificity |
| adapter | 22 | 5b727827e901 | passed some tests | 0.45 | 1.00 | 5.7% | beats_confound_baseline, specificity |
| adapter | 23 | 76c308921c9b | passed some tests | 0.75 | 0.90 | 3.4% | beats_confound_baseline, specificity |
| native | 1 | N3869-negative | passed | 1.00 | 0.70 | 0.04% | – |
| native | 3 | N209-positive | passed | 0.85 | 0.90 | 0.19% | – |
| native | 4 | N1529-positive | passed some tests | 0.70 | 0.80 | 1.3% | specificity |
| native | 4 | N3954-positive | passed | 0.95 | 0.90 | 0.28% | – |
| native | 5 | N1494-negative | passed some tests | 1.00 | 0.30 | 0.07% | beats_confound_baseline, sensitivity |
| native | 7 | N2545-positive | passed some tests | 1.00 | 0.90 | 0.03% | lookahead_consistent |
| native | 9 | N1546-positive | passed | 1.00 | 0.80 | 0.02% | – |
| native | 9 | N2225-negative | passed some tests | 0.65 | 1.00 | 3.6% | specificity |
| native | 10 | N532-negative | passed some tests | 1.00 | 0.50 | 0.06% | beats_confound_baseline, sensitivity |
| native | 11 | N4684-positive | failed | 0.95 | 0.10 | 0.23% | beats_confound_baseline, sensitivity |
| native | 12 | N3339-negative | passed | 0.95 | 0.60 | 0.09% | – |
| native | 13 | N568-positive | passed some tests | 0.95 | 0.60 | 0.08% | beats_confound_baseline |
| native | 15 | N1011-negative | passed some tests | 0.90 | 0.40 | 0.60% | beats_confound_baseline, sensitivity |
| native | 15 | N2583-positive | passed | 0.87 | 0.80 | 0.14% | – |
| native | 16 | N1676-positive | passed | 1.00 | 0.60 | 0.03% | – |
| native | 16 | N2227-positive | passed | 0.95 | 0.90 | 0.05% | – |
| native | 18 | N1133-negative | passed | 1.00 | 0.60 | 0.09% | – |
| native | 21 | N289-negative | passed | 1.00 | 0.80 | 0.07% | – |
| native | 21 | N4807-negative | passed | 1.00 | 0.80 | 0.32% | – |
| native | 22 | N981-positive | passed | 0.90 | 1.00 | 0.47% | – |

**Table 7.** Every whole `down_proj` unit of training runs 5167 and 5168, with its verdict, specificity, sensitivity, active share, detection score and failed tests, by the names that the review records.

| Run | Layer | Unit | Verdict | Specificity | Sensitivity | Active share | Detection score | Failed tests |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| 5167 | 1 | 40ddd1badb9d | passed | 0.80 | 0.80 | 3.8% | 0.64 | – |
| 5167 | 2 | e9c344ad3ad5 | passed some tests | 0.45 | 1.00 | 3.6% | 0.60 | beats_confound_baseline, specificity |
| 5167 | 3 | d3ffa441d016 | passed some tests | 0.47 | 0.80 | 3.9% | 0.52 | beats_confound_baseline, lookahead_consistent, specificity |
| 5167 | 4 | a97a2d38cb32 | passed some tests | 0.45 | 0.90 | 6.1% | 0.50 | beats_confound_baseline, specificity |
| 5167 | 5 | c517b9c94b8d | passed some tests | 0.60 | 0.70 | 6.0% | 0.52 | beats_confound_baseline, specificity |
| 5167 | 6 | 78d94573fdb4 | passed some tests | 0.75 | 0.70 | 2.1% | 0.62 | specificity |
| 5167 | 8 | f08211f8f5f9 | passed some tests | 0.50 | 1.00 | 3.0% | 0.54 | specificity |
| 5167 | 10 | 44930b5857a2 | passed some tests | 0.65 | 0.90 | 11.8% | 0.58 | specificity |
| 5167 | 10 | accda885bd76 | passed | 0.95 | 0.90 | 3.2% | 0.52 | – |
| 5167 | 12 | b5f7c0c54948 | passed some tests | 0.55 | 1.00 | 6.8% | 0.48 | specificity |
| 5167 | 14 | 8cae0dc19f70 | passed some tests | 0.72 | 0.90 | 9.4% | 0.50 | specificity |
| 5167 | 15 | c10dd555348e | passed | 0.85 | 0.90 | 2.6% | 0.50 | – |
| 5167 | 15 | ec04055fc846 | passed some tests | 0.75 | 0.90 | 8.1% | 0.52 | specificity |
| 5167 | 16 | 05628999838a | passed | 0.80 | 0.80 | 5.1% | 0.52 | – |
| 5167 | 19 | da44287001e2 | passed | 0.90 | 0.80 | 10.5% | 0.62 | – |
| 5167 | 20 | cc9527394b8e | passed some tests | 0.60 | 0.90 | 10.1% | 0.78 | specificity |
| 5167 | 21 | 435bfe705e49 | passed some tests | 0.40 | 1.00 | 9.8% | 0.52 | beats_confound_baseline, lookahead_consistent, specificity |
| 5167 | 21 | bc7196e4ae73 | passed some tests | 0.90 | 0.90 | 3.3% | 0.48 | beats_confound_baseline |
| 5167 | 22 | 0a92e2dedb4a | passed some tests | 0.60 | 0.90 | 5.4% | 0.64 | beats_confound_baseline, specificity |
| 5167 | 23 | 2512588db2e7 | passed some tests | 0.65 | 0.80 | 3.8% | 0.54 | beats_confound_baseline, specificity |
| 5168 | 1 | 0cccbe8d86e5 | passed | 0.90 | 0.80 | 7.0% | 0.50 | – |
| 5168 | 2 | 2141309e01a2 | passed | 0.90 | 0.90 | 0.6% | 0.52 | – |
| 5168 | 3 | d52c815a8f5c | passed | 0.85 | 1.00 | 2.5% | 0.50 | – |
| 5168 | 4 | 35e0c2bacc32 | passed some tests | 0.70 | 0.80 | 7.5% | 0.50 | specificity |
| 5168 | 5 | cedb61e55f9b | passed some tests | 0.75 | 0.90 | 4.8% | 0.50 | specificity |
| 5168 | 6 | 099b3a503e5a | passed | 0.90 | 0.90 | 3.2% | 0.54 | – |
| 5168 | 8 | c1d9644881e2 | passed some tests | 0.65 | 0.90 | 2.6% | 0.62 | specificity |
| 5168 | 10 | 51d955768164 | passed some tests | 0.75 | 0.90 | 4.8% | 0.54 | specificity |
| 5168 | 10 | 75502cd2a533 | passed | 1.00 | 1.00 | 6.5% | 0.66 | – |
| 5168 | 12 | 3d747b723270 | passed some tests | 0.60 | 0.80 | 5.9% | 0.54 | specificity |
| 5168 | 14 | 8ae23d9c912b | passed | 0.95 | 0.90 | 12.1% | 0.50 | – |
| 5168 | 15 | 7335506ea076 | passed some tests | 0.75 | 0.80 | 5.5% | 0.50 | specificity |
| 5168 | 15 | dc9c96c0e78e | passed | 0.95 | 0.80 | 1.5% | 0.50 | – |
| 5168 | 16 | b89ebe8211d7 | passed | 0.85 | 0.90 | 8.2% | 0.62 | – |
| 5168 | 19 | 4005cb2f6356 | passed some tests | 0.65 | 0.80 | 8.4% | 0.72 | specificity |
| 5168 | 20 | 341dfc2c347b | passed some tests | 0.65 | 0.80 | 14.9% | 0.74 | specificity |
| 5168 | 21 | 97da3e74fd32 | passed some tests | 0.54 | 0.67 | 6.9% | 0.56 | beats_confound_baseline, specificity |
| 5168 | 21 | 9dac1d2d8b92 | passed some tests | 0.75 | 0.80 | 6.4% | 0.50 | specificity |
| 5168 | 22 | bec7182f5f8e | passed some tests | 0.95 | 0.70 | 2.6% | 0.58 | beats_confound_baseline |
| 5168 | 23 | 188a770f3e40 | passed | 0.85 | 0.70 | 2.8% | 0.58 | – |

**Table 8.** Each unit of Table 6 under both audits. Specificity and sensitivity are from the later audit. The draw seed identifies the native pole.

| Arm | Layer | Unit | Draw seed | Earlier verdict | Later verdict | Specificity | Sensitivity |
| --- | ---: | --- | ---: | --- | --- | ---: | ---: |
| adapter | 1 | d102dab2b6e2 | – | failed | passed some tests | 0.60 | 0.80 |
| adapter | 2 | 8bd6a9b2db55 | – | passed some tests | failed | 0.65 | 0.50 |
| adapter | 3 | 0e6f14a93f7d | – | passed some tests | passed some tests | 0.65 | 0.60 |
| adapter | 4 | 7a29b9302a9e | – | passed some tests | passed some tests | 0.70 | 0.70 |
| adapter | 5 | a9267eada553 | – | passed some tests | passed some tests | 0.60 | 0.80 |
| adapter | 6 | fadfaac306fe | – | passed some tests | passed some tests | 0.50 | 0.70 |
| adapter | 8 | d9c7800a5fee | – | passed | passed some tests | 0.60 | 1.00 |
| adapter | 10 | 21e866e62a9d | – | failed | passed some tests | 0.45 | 0.90 |
| adapter | 10 | 8878175dffc9 | – | passed some tests | passed some tests | 0.70 | 0.70 |
| adapter | 12 | 03b21f4c4900 | – | failed | passed some tests | 0.50 | 1.00 |
| adapter | 14 | 7e96b9d59115 | – | passed some tests | failed | 0.10 | 0.80 |
| adapter | 15 | 58cea883788b | – | passed some tests | passed some tests | 0.85 | 0.50 |
| adapter | 15 | ccc4b3cc6dc7 | – | failed | passed some tests | 0.40 | 1.00 |
| adapter | 16 | e59a75646633 | – | passed some tests | failed | 0.20 | 0.80 |
| adapter | 19 | f5f2782d37c7 | – | passed some tests | passed some tests | 0.65 | 0.70 |
| adapter | 20 | 40b72d7be3ec | – | passed some tests | passed some tests | 0.75 | 0.70 |
| adapter | 21 | 8691fa3a4a5c | – | failed | passed some tests | 0.60 | 0.90 |
| adapter | 21 | ce50b4aead65 | – | passed some tests | passed | 0.85 | 0.60 |
| adapter | 22 | 5b727827e901 | – | passed some tests | passed some tests | 0.37 | 0.91 |
| adapter | 23 | 76c308921c9b | – | passed some tests | failed | 0.74 | 0.30 |
| native | 1 | N3869-negative | 5182 | passed | passed some tests | 0.95 | 0.40 |
| native | 3 | N209-positive | 5184 | passed | passed | 0.90 | 0.70 |
| native | 4 | N1529-positive | 5176 | passed some tests | passed some tests | 0.75 | 0.90 |
| native | 4 | N3954-positive | 5175 | passed | passed some tests | 0.80 | 0.80 |
| native | 5 | N1494-negative | 5181 | passed some tests | passed some tests | 1.00 | 0.20 |
| native | 7 | N2545-positive | 5168 | passed some tests | passed some tests | 1.00 | 0.80 |
| native | 9 | N1546-positive | 5177 | passed | passed | 0.85 | 0.70 |
| native | 9 | N2225-negative | 5171 | passed some tests | passed some tests | 0.85 | 0.40 |
| native | 10 | N532-negative | 5185 | passed some tests | failed | 0.90 | 0.10 |
| native | 11 | N4684-positive | 5169 | failed | passed some tests | 1.00 | 0.30 |
| native | 12 | N3339-negative | 5178 | passed | passed some tests | 0.95 | 0.30 |
| native | 13 | N568-positive | 5179 | passed some tests | passed | 0.89 | 0.70 |
| native | 15 | N1011-negative | 5166 | passed some tests | passed some tests | 0.90 | 0.40 |
| native | 15 | N2583-positive | 5174 | passed | failed | 0.95 | 0.20 |
| native | 16 | N1676-positive | 5167 | passed | passed some tests | 1.00 | 0.60 |
| native | 16 | N2227-positive | 5170 | passed | passed some tests | 1.00 | 0.70 |
| native | 18 | N1133-negative | 5173 | passed | passed | 1.00 | 0.70 |
| native | 21 | N289-negative | 5180 | passed | passed some tests | 0.90 | 0.40 |
| native | 21 | N4807-negative | 5172 | passed | passed some tests | 0.95 | 0.60 |
| native | 22 | N981-positive | 5183 | passed | passed | 0.80 | 1.00 |

### C. Who did the work

Claude Opus 5.5 trained the adapter, ran the audits and wrote this paper, and it proposed each explanation. Claude Sonnet 5.5 reviewed each explanation, and Claude Haiku 5.5 judged its scores. Claude Opus 5.6 proposed 19 of the 20 explanations of the cut `down_proj` arm and all those of the `gate_proj` and `up_proj` arms. It also ran the audits of the `gate_proj` and `up_proj` adapters and revised this paper, and Claude Sonnet 5.6 reviewed those two arms. Claude Opus 5.6 also trained the two later runs, proposed all 40 of their explanations and wrote the section on them, and Claude Sonnet 5.6 reviewed them. The maintainer set the question in #5166.

Codex ran the repeat audits, compared the paired records and revised the paper (#16196). Claude Opus 5.6 proposed the explanations, Claude Sonnet 5.6 tested them and Claude Haiku 5.5 judged the auxiliary tasks.

## Addenda

### 2026-12-31: the first adapter trained without the fused CUDA kernels (#15636)

The first adapter (seed 5166) trained on a CUDA GPU, before we found that PyTorch's fused attention kernels there give wrong gradients for pythia-70m and small errors for Qwen2.5-0.5B ([`docs/analyses/cuda-attention-gradients.md`](../../docs/analyses/cuda-attention-gradients.md)). `scripts/lora_units.py` now runs its gradient pass inside `exact_attention_grads`. We trained seed 5166 again on an Apple M1 Max GPU (MPS) with the same script and data.

**No claim changes.** The new adapter is the same adapter. Over all 144 tensors (72 `lora_A` and 72 `lora_B`), the cosine with the stored adapter has a median of 0.998 and a minimum of 0.990. For the 20 drawn `down_proj` directions, the median is 0.998 and the minimum is 0.990.

**Table A1.** The retrained seed-5166 adapter against the stored CUDA adapter.

| Projection | Tensors | Median cosine, `lora_A` / `lora_B` | Minimum cosine, `lora_A` / `lora_B` |
| --- | ---: | ---: | ---: |
| `down_proj` | 24 each | 0.9976 / 0.9979 | 0.9899 / 0.9920 |
| `gate_proj` | 24 each | 0.9988 / 0.9990 | 0.9954 / 0.9967 |
| `up_proj` | 24 each | 0.9983 / 0.9986 | 0.9951 / 0.9946 |

The held-out loss before training is 1.38520 against 1.38529, and after training 1.13020 against 1.13049. The medians of the cosine to the random start are 0.048, 0.0415 and 0.0145 for `gate_proj`, `up_proj` and `down_proj`, against 0.047, 0.0431 and 0.0144. `addendum-exact-seed-5166/` holds the new `adapters.safetensors` and `training.json`.
