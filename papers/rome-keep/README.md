# Which neuron explanations survive a ROME edit?

Model editors such as ROME insert a new fact into a language model with one rank-one change to one MLP output matrix. Little is known about which single-neuron explanations survive such an edit across edit layers, stacked edits and neuron write claims. We edited 10 unrelated facts in pythia-70m, first at layer 2 across 176 passing explanations, then at layers 1 to 4 and stacked sequentially at layer 2 across 1,034 reproducing explanations, beside random rank-one edits of the same norm. We also tested whether each edit's loading $|u_j|$ predicts changes in lookahead and output-effect claims across 114 layer-2 poles. We found that no explanation at or below the edited layer changes across 54,422 readings. Above the edit, ROME keeps more explanations than a matched random edit at every layer: 95.7% against 94.4% at layer 1, widening to 91.2% against 83.1% at layer 4. After 10 stacked layer-2 edits, ROME keeps 77.3% against 61.3% ($p = 2.0 \times 10^{-9}$). Flips concentrate near a review threshold and align with the edit's write vector, while $|u_j|$ strongly predicts write overlap (Spearman $\rho = -0.73$). For model editing and interpretability, alignment and margin can screen at-risk downstream explanations before an edit runs, whereas activation-only audits miss write-side rewrites at high-$|u_j|$ neurons.

**Status:** Published 2026-12-26. Changes since are in the addenda at the end.

## Introduction

Model editing changes a language model's behaviour on one fact without retraining it. ROME does this with one rank-one change to the output matrix of one MLP (Meng et al., 2022). If edits are to fix models, it matters whether they preserve what the model's units already do, because an explanation of a neuron is a claim that an edit could silently break. Our set of tested explanations holds explanations of single neuron poles that passed an adversarial review, each with test prompts written to break it. It therefore lets us measure, pole by pole, what an edit costs.

A ROME edit is a clean test for two reasons. It changes the write of every neuron at one layer by an amount that the method gives in closed form, and it changes no neuron's input weights. Every pole at or below the edit layer must therefore fire exactly as before, because the edit leaves its input weights alone and nothing before the edited MLP's output reads that output. That gives the test a built-in check. In pythia-70m, attention and the MLP read the same input in parallel (Biderman et al., 2023), so the edit reaches the next layer only through the residual stream. Above the edit layer, a pole changes only through what the edit adds to the residual stream.

Earlier work on ROME measures whole-model behaviour on facts, leaving open how single-unit explanations respond across edit layers, under stacked edits and on write claims. This paper tests all three on pythia-70m. Its contributions are these:

- A ROME implementation for pythia-70m, with 10 edits of unrelated facts at layers 1 to 4 and a 10-edit sequential stack at layer 2, each paired with a random rank-one edit of the same norm.
- A keep test of every passing pole after each edit, with a built-in check showing zero changes across 54,422 readings at or below the edit layer.
- Evidence that ROME keeps more explanations above the edit than matched random edits at every layer and under sequential stacking, with the gap widening as edits grow larger.
- Two predictors of downstream flips—how close base scores sit to passing and how strongly input weights face the edit's write vector—and a test of the edit's loading on edit-layer write claims.

The paper bears on research question 4, how far an explanation carries to a changed model ([research questions](../../docs/research-questions.md)).

## Related work

**ROME, localization and sequential editing.** Meng et al. (2022) treat an MLP's output matrix $W$ as a linear memory and insert a fact with a rank-one update. The update makes the matrix map a key $k^*$, the hidden activation at the subject's last token, to a value $v^*$ that makes the model predict the new object. On GPT-2 XL, ROME reaches 100.0% CounterFact efficacy and 96.4% paraphrase success, while lowering the neighbourhood score from 78.1 to 75.4. Hase et al. (2023) show that causal tracing adds little beyond edit layer for predicting whether an edit succeeds, and that early-to-mid MLPs remain the most reliable edit sites. Under sequential editing, Gupta et al. (2024) observe gradual and then catastrophic forgetting in ROME that tracks the edited layer's L2 weight drift from its base weights, though without a matched-norm random baseline. Yang et al. (2025) show that under live decoding, ROME's reliability falls to near zero after 1,000 sequential edits. Hu et al. (2025) analyse interference between sequential rank-one edits through the normalized overlap of whitened MLP keys, $(C^{-1}k_i)^\top k_j / (C^{-1}k_i)^\top k_i$, where $C$ is the uncentred second moment of the layer's hidden activations and $k_i, k_j$ are subject keys. Fang et al. (2025) propose AlphaEdit to project updates into the null space of preserved keys. These studies measure whole-model behaviour on facts and do not test single units. Our review of Meng et al. (2022) proposed the present single-neuron test ([`docs/literature/locating-editing-factual-associations.md`](../../docs/literature/locating-editing-factual-associations.md)).

**Weight changes in this repo.** Three companion papers run the same keep test on other weight changes. A random change of the instruct change's size breaks as many explanations of Qwen2.5-0.5B as instruction tuning ([`papers/random-change-keep/`](../random-change-keep/README.md)). Rounding the weights to NF4 breaks about as many as instruction tuning ([`papers/nf4-keep/`](../nf4-keep/README.md)). Both find that the poles that flip sit close to passing on the base model. A sequence paper tests 100 sequential ROME and single-layer AlphaEdit (Fang et al., 2025) edits of city facts on pythia-70m and finds that explanations above the edit fade smoothly with weight distance, more slowly than under matched random edits ([`papers/rome-sequence/`](../rome-sequence/README.md)). An earlier analysis asked whether the size of the instruct change in a pole's own weights predicts its flip and found that it does not, beyond depth ([`docs/analyses/base-instruct.md`](../../docs/analyses/base-instruct.md)). A ROME edit is the clean case of that question, since its change at each pole has a closed form.

## Method

**Model and units.** The model is pythia-70m (Biderman et al., 2023), with 6 layers, a parallel residual and 2,048 MLP neurons per layer. Following Cammarata (2026), a *pole* is one sign of an MLP neuron's activation, positive or negative. A pole is *passing* when its explanation, a sentence stating when the pole fires, passed our adversarial review. In that review, a second model wrote test prompts to break the explanation. Hard negatives are near-miss texts that the explanation says should not fire, and positive test prompts are new texts that it says should fire. A pole fires on a prompt when its peak strength reaches its *activation threshold*, a quarter of the largest activation recorded on its scan. The explanation passed when its specificity on hard negatives reached 0.80 and its sensitivity on positive test prompts reached 0.60. We call 0.80 and 0.60 the *review thresholds*. A pole *reproduces* when it still passes both review thresholds when re-tested on the base model.

We use two snapshots of pythia-70m's passing explanations. The initial layer-2 study tested 176 passing poles: 32, 36 and 21 at layers 0 to 2, and 28, 35 and 24 at layers 3 to 5, all 176 of which reproduce on the base model. The multi-layer, sequential and write-claim studies ran later on an expanded set of 1,035 passing poles: 288, 169, 114, 128, 149 and 187 at layers 0 to 5. Of these 1,035 poles, 1,034 reproduce on the base model (one layer-3 pole fails its base check, leaving 127 reproducing poles at layer 3). Running layer 2 again on the 1,035-pole set places layers 1 to 4 and the sequential stack on the same poles.

**The edit.** At an edit layer $\ell \in \{1, 2, 3, 4\}$, we edit the MLP output matrix $W$ of shape $512 \times 2{,}048$, with bias $b$. Let $C$ be the uncentred second moment of layer $\ell$'s hidden activations over about 100,000 tokens of our scan corpus (a fixed sample of web text). We sum $C$ in float64 and add a ridge of $10^{-4}$ of its mean diagonal for a stable solve. The key $k^*$ is the mean hidden activation at the subject's last token after 10 fixed corpus prefixes of 5 or 10 tokens (Meng et al., 2022, use 20 random prefixes). The value $v^*$ is the MLP's mean output there plus a vector $\delta$. Adam fits $\delta$ over 40 steps at a learning rate of 0.5 so that the model predicts the new object after each prefix and relation. A KL term on "{subject} is a" preserves the model's view of the subject, as in Meng et al. (2022). We set its weight to 0.0625 and clamp $\delta$ to 4 times the base output's norm. The edit is

$$
\hat{W} = W + \Lambda u^\top, \qquad u = C^{-1} k^*, \qquad \Lambda = \frac{v^* - W k^* - b}{u^\top k^*}.
$$

Column $j$ of $\hat{W}$, neuron $j$'s write, becomes $w_j + u_j \Lambda$. No input weight changes. We omit layer 5 because no passing pole sits above it.

**Facts and sequential stacking.** We chose 10 unrelated counterfactual facts with one-token objects, such as "The Eiffel Tower is located in the city of" with the new object " Rome" (Appendix B). In single-edit runs, we apply each edit alone and restore the weights afterwards. We measure each edit's post-edit probability for the new object after "{subject}{relation}" with no prefix, rather than CounterFact's comparison against the true object. We define *edit success* as the count of facts whose post-edit probability exceeds 0.5. In the sequential run at layer 2, we apply all 10 edits one after another. We fit each edit on the model with the earlier edits in place, using the base model's $C$, and run the keep test once after all 10 edits.

**The random edit.** For each fact, a random rank-one edit $\Lambda' u'^\top$ draws Gaussian $\Lambda'$ and $u'$ scaled to the norms of $\Lambda$ and $u$, matching the ROME edit's Frobenius norm at the same layer. In the sequential run, we sum the 10 random rank-one edits matched to each sequential step at layer 2.

**The keep test.** Each pole's test prompts run on the base model and on the edited model. On the edited model, we multiply the pole's activation threshold by its *scale ratio*, the ratio of its maximum activation after the edit to its maximum before over 20,000 corpus tokens. We also compute the Pearson correlation of each pole's activations with its base activations over the same 20,000 corpus tokens. An explanation *keeps* when it passes both review thresholds on both models, and a pole *flips* when it passes on the base model and fails on the edited model. Each pole-edit pair is one reading.

**Predictors.** For the passing neurons of the edit layer, $|u_j|$ is the edit's *loading* on neuron $j$'s write, reported by its percentile among the layer's 2,048 neurons. For a pole above the edit layer, its *alignment* is the absolute cosine of its input weights with $\gamma \odot \Lambda$, where $\gamma$ is the gain of the layer norm that feeds its MLP. A large alignment means that what the edit adds to the residual stream projects strongly onto the pole's input. We evaluate alignment with an AUROC for flipping against keeping, tested against 10,000 shuffles of flip outcomes within each fact and layer so that depth and edit size get no credit. A pole's *margin* is the smaller of its base specificity minus 0.80 and its base sensitivity minus 0.60, measuring how far its base scores sit above the nearer review threshold.

**Write claims.** A layer-2 edit leaves layer-2 input weights untouched while shifting neuron $j$'s write by $u_j \Lambda$. We test two write claims across all 114 passing layer-2 poles under each of the 10 single layer-2 ROME edits and their random edits. First, every record carries a *lookahead claim* stating whether zero-ablating the pole flags it as a lookahead pole. On the explanation's counterfactual base prompts, the *lookahead test* flags a pole when two conditions hold over non-padding positions. Mean $\mathrm{KL}(\text{clean} \parallel \text{ablated})$ must reach at least $10^{-3}$ nats, and the top 10 tokens losing probability must account for at least 0.50 of the total probability lost. We rerun this test on the base model and after each edit. We record whether the verdict changes in either direction, whether a base-consistent claim breaks, and the *ablation KL change*, $|\log(\mathrm{KL}_{\text{after}} / \mathrm{KL}_{\text{base}})|$. Second, 70 of the 114 poles carry an *output-effect claim* describing what the pole promotes when steered. Rather than re-judging steered generations with a judge model across 1,400 pole-edit pairs, we project the pole's signed write directly through the unembedding matrix, skipping the final layer norm (a logit-lens approximation). We define *write overlap* as the share of the base write's top 10 promoted tokens that remain in the top 10 after the edit. This projection measures the exact linear write shift, used as a proxy for the output-effect claim.

**Motion.** Figure 2 steps through the 10 facts, one frame each, marking the poles that flip under each fact's ROME edit and its random edit. The frames show no state between two facts.

## Do the edits work, and do the poles below them stay as they were?

At layer 2 on the initial 176-pole run, nine of the ten edits insert their fact. The new object's probability rises from at most 0.24 to between 0.71 and 0.9998 (Table 3 in Appendix B). The edit of "Toyota is a company based in the country of Canada" fails, rising only from 0.0013 to 0.0039. The fitted contexts read the subject as one token, " Toyota", whereas the test prompt begins with "Toyota" without a leading space, which the tokenizer splits into "T", "oy" and "ota". So the edit's key never matches the prompt. For the other nine subjects, the last token matches either way. We retain the Toyota edit in every count because it is still a rank-one change of ROME's form. The random edits leave the new object's probability near its base value, from 0.0003 to 0.13.

No pole at or below the edit layer changed in any run. In the initial 176-pole run at layer 2, the 89 poles at layers 0 to 2 give 1,780 readings across all 20 edits. In every reading, the scale ratio is 1, the correlation with base activations is 1, and the pass or fail matches the base model. The same check holds across all five expanded runs on the 1,035-pole set. Layers 1 to 4 give 9,140, 11,420, 13,980 and 16,960 readings at or below the edit layer, and the sequential run adds 1,142. That gives 54,422 readings in total with zero changes. Because a ROME edit changes no input weights, this shows that the keep test reads only genuine downstream changes.

## Does a ROME edit break more explanations than a random edit of its size?

On the initial 176-pole run at layer 2, ROME breaks fewer explanations in total, although the per-fact difference is not significant at that sample size. Above layer 2, each edit reads 87 poles, giving 870 readings of each kind over 10 facts. ROME flips 25 readings (2.9%, 12 distinct poles), whereas the random edits flip 40 (4.6%, 21 distinct poles, Figure 1). ROME flips fewer than its matched random edit in 7 of the 10 facts, more in 2 and the same number in 1 (two-sided sign test $p = 0.18$). Because we test the same 87 poles under every fact, pooled readings across facts are not independent, so we rely on the per-fact sign test rather than a pooled test.

![A ROME edit at layer 2 leaves every pole below it intact, and breaks fewer above it than a random edit of its size.](media/keep.svg)

**Figure 1.** A ROME edit at layer 2 leaves every pole below it intact, and breaks fewer above it than a random edit of its size. The share of pythia-70m's 176 passing explanations at each layer that still pass their test prompts, over 10 ROME edits at layer 2 and 10 random rank-one edits of the same norm. Circles are ROME and triangles are the random edits. Every pole at layers 0 to 2 keeps under every edit.

ROME also perturbs downstream activations less than the matched random edits. The median Pearson correlation of a pole's activations with its base activations is 0.9988 under ROME, against 0.9962 under the random edits. By layer, ROME keeps 97.1%, 96.0% and 98.8% at layers 3 to 5, against 96.8%, 93.1% and 97.1% for the random edits. A ROME edit disturbs another input in proportion to $(C^{-1}k^*)^\top k$ (Hu et al., 2025). Weighting by $C^{-1}$ makes that inner product small on most corpus tokens, whereas a random vector $u'$ of the same norm projects broadly across common hidden states.

## Which poles flip?

The poles that flip sit near a review threshold. Dividing the 87 poles above layer 2 in the initial run into quarters of 21 or 22 by margin, ROME's 25 flips fall 16, 9, 0 and 0 from the quarter nearest a review threshold to the furthest (Figure 2). The random edits' 40 flips fall 24, 13, 3 and 0. Neither kind of edit flipped a single pole in the quarter furthest from a review threshold.

![Each edit flips a few poles above layer 2, and none at or below it.](media/flips.svg)

**Figure 2.** Each edit flips a few poles above layer 2, and none at or below it. Each cell is one of pythia-70m's 176 passing poles, by layer, nearest a review threshold first within each layer. The first 89 cells, shaded, are layers 0 to 2. A circle marks a pole that flips under the frame's ROME edit, and a triangle marks one that flips under its random edit. Each frame is one measured fact.

On the initial 176-pole run, a pole's alignment with the edit's write vector predicts its flip under ROME (AUROC 0.67, $p = 0.0009$ under within-fact, within-layer shuffles), whereas under the random edits the AUROC is 0.55 ($p = 0.14$). On the expanded 1,034-pole set, with roughly five times as many downstream readings, alignment predicts flips under both ROME and random edits at every layer (Table 1). At layer 1, the AUROC is 0.55 for ROME ($p = 0.0017$) and 0.56 for random ($p = 0.0009$). It rises to 0.62 against 0.58 at layer 2, 0.62 for both at layer 3, and 0.70 for both at layer 4 ($p = 0.0001$ for each). The rise with edit layer has a direct geometric explanation. At layer 4, every downstream pole sits in layer 5 and reads layer 4's residual perturbation directly through its layer norm and input weights. An edit at layer 1 passes through up to four intermediate layers before reaching downstream poles.

## Does the edit's key single out the passing neurons?

It does not. For each edit, we ranked the edit layer's passing neurons by $|u_j|$ among all 2,048 neurons of the layer. In the initial 176-pole run at layer 2 (21 passing poles), the median percentile ranges from 0.31 to 0.69 across the 10 facts, with a mean of 0.52 and 6 of 10 above 0.5 (Table 3 in Appendix B). The random edits' $u'$ gives a mean of 0.47. On the expanded 1,035-pole set, ROME's mean median percentile of $|u_j|$ is 0.51 at layer 1 (5 of 10 above 0.5) and 0.49 at layer 2 (5 of 10). It is 0.47 at layer 3 (0 of 10) and 0.49 at layer 4 (4 of 10). The random edits give means of 0.50, 0.50, 0.53 and 0.47. The review of Meng et al. (2022) speculated that $C^{-1}$ might aim edits at sparse, selective neurons such as those we explain. Across all four layers, ROME loads on passing neurons no more than on the rest of the layer.

## Do the results hold at other layers and under sequential edits?

Yes, and the larger sample separates ROME from matched random edits at layers 2 to 4 and under sequential stacking (Figure 3 and Table 1). Repeating the 10 single edits on the expanded set of 1,034 reproducing poles reveals two opposing effects of moving to a later edit layer. First, editing a later layer leaves more reproducing poles fixed at or below the edit—from 457 at layer 1 to 847 at layer 4. The overall keep share across all 1,034 poles therefore stays high and rises slightly from 97.6% at layer 1 to 98.4% at layer 4 under ROME. Second, above the edit layer, the keep share falls with edit layer, from 95.7% at layer 1 to 91.2% at layer 4 for ROME, and from 94.4% to 83.1% for matched random edits. That drop tracks the growth of the edits themselves. Fitting the same facts requires larger updates at later layers, so the mean Frobenius norm rises nearly threefold from 2.85 at layer 1 to 8.37 at layer 4. At the same time, edit success drops from 9 of 10 facts at layers 1 and 2 to 6 at layer 3 and 5 at layer 4, echoing Hase et al. (2023) on the advantage of early-to-mid MLPs.

![Above the edit, ROME keeps more explanations than a random edit, and the gap grows at later layers and under stacked edits.](media/layers.svg)

**Figure 3.** Above the edit, ROME keeps more explanations than a random edit, and the gap grows at later layers and under stacked edits. Each mark is the share of readings of pythia-70m's passing poles above the edit layer that still pass their tests across the 1,034 reproducing poles. The first four pairs are 10 single edits at layers 1 to 4, and the last pair stacks the 10 layer-2 edits. Circles are ROME and triangles are random rank-one edits of the same norm.

At every edit layer, ROME flips fewer downstream explanations than random edits of the same norm, and the gap widens as edit size grows. At layer 1, ROME keeps 95.7% above the edit against 94.4% for random edits (249 against 323 flips across 5,770 readings). ROME flips fewer in 8 of 10 facts (sign test $p = 0.11$). At layer 2, the gap reaches 3.7 percentage points, with ROME keeping 95.3% against 91.6% (219 against 391 flips across 4,630 readings, 9 of 10 facts, $p = 0.022$). At layer 3 and layer 4, ROME flips fewer than random in all 10 facts ($p = 0.0020$ each), keeping 92.5% against 86.6% at layer 3 and 91.2% against 83.1% at layer 4. Across all four layers, flips remain concentrated near the review thresholds. From the margin quarter nearest a review threshold to the furthest, ROME's flips fall 163, 62, 22 and 2 at layer 1, and 146, 55, 16 and 2 at layer 2. They fall 161, 69, 20 and 1 at layer 3, and 84, 48, 24 and 8 at layer 4.

**Table 1.** Expanded runs on 1,034 reproducing poles across edit layers 1 to 4 (10 single edits each) and 10 sequential layer-2 edits. Edit success counts facts with post-edit object probability above 0.5. Keep shares are over readings above the edit layer. We test alignment AUROCs against 10,000 within-fact, within-layer shuffles (not applicable to one stacked matrix).

| Run | Poles above | Mean norm | Edit success (> 0.5) | ROME keep (flips) | Random keep (flips) | ROME vs random $p$ | ROME alignment AUROC | Random alignment AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Layer 1 | 577 | 2.85 | 9 / 10 | 95.7% (249) | 94.4% (323) | 0.11 (8 / 10) | 0.55 ($p = 0.0017$) | 0.56 ($p = 0.0009$) |
| Layer 2 | 463 | 4.07 | 9 / 10 | 95.3% (219) | 91.6% (391) | 0.022 (9 / 10) | 0.62 ($p = 0.0001$) | 0.58 ($p = 0.0001$) |
| Layer 3 | 336 | 6.42 | 6 / 10 | 92.5% (251) | 86.6% (451) | 0.0020 (10 / 10) | 0.62 ($p = 0.0001$) | 0.62 ($p = 0.0001$) |
| Layer 4 | 187 | 8.37 | 5 / 10 | 91.2% (164) | 83.1% (316) | 0.0020 (10 / 10) | 0.70 ($p = 0.0001$) | 0.70 ($p = 0.0001$) |
| Layer 2, stacked (10) | 463 | 22.98 | 8 / 10 | 77.3% (105) | 61.3% (179) | $2.0 \times 10^{-9}$ | — | — |

Stacking the 10 layer-2 edits sequentially amplifies both the damage and ROME's advantage over random edits. After all 10 sequential edits, 8 of the 10 facts remain above probability 0.5 (0.51 to 0.998). Mount Everest drops to 0.40 and Toyota stays at 0.014. The combined update reaches a Frobenius norm of 22.98 (against 22.62 for the 10 stacked random edits), matching the norm of layer 2's entire base output matrix (about 22.6, `papers/rome-sequence/`). Above layer 2, ROME's keep share drops from 95.3% on single edits to 77.3% (358 of 463 poles, 105 flips, median Pearson 0.9552). The stacked random edits fall to 61.3% (284 of 463, 179 flips, median Pearson 0.8786). Paired over the same 463 poles, 114 keep under ROME while flipping under random, 40 keep under random while flipping under ROME, and 65 flip under both (exact McNemar $p = 2.0 \times 10^{-9}$). Flips still concentrate near the review thresholds (50, 29, 21 and 5 across margin quarters for ROME, against 68, 47, 45 and 19 for random), but stacking now breaks a few poles even in the furthest quarter. This 77.3% keep share after 10 sequential edits agrees with the steady decline with weight distance reported across 100 sequential city edits in `papers/rome-sequence/`, where 57 of 88 downstream poles (64.8%) kept after 10 larger edits.

## Does the edit's loading predict changes in a pole's write claims?

It strongly predicts write overlap and moderately predicts ablation KL change, while lookahead verdict changes are rare (Figure 4 and Table 2). Across the 114 passing poles of layer 2, none claims to be a lookahead pole. On the base model, 104 agree with that non-lookahead claim and 10 flag as lookahead. Seventy of the 114 poles carry an output-effect claim.

![The more an edit loads on a neuron, the more its write's top tokens change.](media/writes.svg)

**Figure 4.** The more an edit loads on a neuron, the more its write's top tokens change. Each mark is one of pythia-70m's 114 passing layer-2 poles under one of the 10 layer-2 edits. The horizontal axis shows the percentile of $|u_j|$ among layer 2's 2,048 neurons, and the vertical axis shows write overlap. Circles are ROME and triangles are random rank-one edits of the same norm.

On the output-projection proxy, $|u_j|$ is a strong predictor of write overlap for both ROME and random edits. Among the 70 layer-2 poles with an output-effect claim (700 readings per kind), the Spearman correlation between $|u_j|$ and write overlap is $-0.73$ under ROME and $-0.73$ under random edits (over all 114 poles, $-0.75$ and $-0.74$). Median write overlap is 0.90 under ROME (193 of 700 readings completely unchanged, mean 0.83) and 0.80 under random edits (149 unchanged, mean 0.81). Split by the percentile of $|u_j|$, ROME's mean write overlap falls from 0.97 (median 1.00) in the bottom quarter to 0.62 (median 0.70) in the top quarter, reaching 0.00 at the highest loadings (Figure 4). Because neuron $j$'s column shifts by $u_j \Lambda$, this strong negative correlation follows directly from the rank-one update's geometry, and holds equally for ROME and random directions.

**Table 2.** Write-claim changes across the 114 passing layer-2 poles over 10 layer-2 edits (1,140 readings per kind). On the base lookahead test, 104 poles agree with their claim, and 70 poles carry an output-effect claim (700 readings for write overlap).

| Condition | Lookahead verdict changes (broke base) | Lookahead change AUROC | Ablation KL change Spearman $\rho$ | Median ablation KL change | Write overlap Spearman $\rho$ | Median write overlap | Writes unchanged (of 700) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| ROME | 12 (2) | 0.50 | +0.40 | 0.039 | $-0.73$ | 0.90 | 193 |
| Random | 15 (5) | 0.69 | +0.25 | 0.053 | $-0.73$ | 0.80 | 149 |

On the lookahead test, categorical verdict changes are rare, though continuous ablation KL change tracks $|u_j|$. Across 1,140 ROME readings, the lookahead verdict changes 12 times (1.1%, 5 distinct poles), against 15 times (1.3%, 7 distinct poles) under random edits. Pooling all 12 ROME verdict changes gives an AUROC of 0.50 for $|u_j|$ (0.69 for random). That null AUROC occurs because 10 of the 12 verdict changes belong to three poles that already sat near the lookahead threshold and disagreed with their claim on the base model, crossing back under small perturbations. Only 2 of the 1,040 readings that agreed on the base model actually broke under ROME (0.2%, against 5 or 0.5% under random edits). Both ROME breaks occurred at the extreme top of $|u_j|$, at percentiles 0.92 and 1.00 (the single most loaded neuron in layer 2 for that fact, whose ablation KL jumped 5.3 times). All 5 random breaks lay between percentiles 0.60 and 0.98. Continuously, $|u_j|$ correlates positively with ablation KL change ($\rho = +0.40$ under ROME, $+0.25$ under random edits).

## Discussion

Together, the single-layer, multi-layer, sequential and write-claim results give a consistent picture of what a rank-one MLP edit does to passing neurons. A single ROME edit is gentle on activation explanations. Every pole at or below the edit layer stays intact by construction, and above the edit layer ROME preserves more explanations than a random rank-one change of the same norm at every layer. On the initial 176-pole sample, that advantage was small and non-significant. On the expanded 1,034-pole set, it is significant at layers 2, 3 and 4 and widens from 1.3 percentage points at layer 1 to 8.1 points at layer 4, and to 16.0 points when we stack 10 layer-2 edits. This agrees with ROME's least-squares constraint under the second moment $C$ (Meng et al., 2022) and the near-orthogonality of whitened keys $C^{-1/2}k$ (Hu et al., 2025), which keep the update small on common hidden states.

The explanations that ROME breaks above the edit layer share two traits. They sit near a review threshold on the base model, just as the poles broken by instruction tuning, NF4 rounding and dense random changes do in our companion papers. Their input weights also align with the edit's write vector $\Lambda$, an effect strongest immediately above the edit (AUROC 0.70 at layer 4) where downstream poles read $\Lambda$ directly from the residual stream. Once we fit $\Lambda$ and before we apply the edit, we can read alignment and margin cheaply from the weights and base scores to flag the downstream explanations most at risk.

Meanwhile, $|u_j|$ answers a different question than activation preservation. Because a ROME edit changes no input weights, $|u_j|$ cannot break an edit-layer pole's activation explanation, and ROME's key does not concentrate $|u_j|$ on passing neurons. Instead, $|u_j|$ governs what the edit-layer neuron writes. It correlates at $\rho = -0.73$ with write overlap and at $\rho = +0.40$ with ablation KL change. Moreover, the only two base-consistent lookahead claims broken by ROME occurred at percentiles 0.92 and 1.00. An audit that checks only when a neuron fires therefore misses substantial rewrites of what high-$|u_j|$ edit-layer neurons output.

Finally, stacking even 10 edits at one layer of pythia-70m already pushes the cumulative update norm to the scale of the layer's base weight matrix and drops downstream keep share from 95.3% to 77.3%. Editing at later layers trades fewer downstream poles against larger required updates and lower edit success, matching the layer trade-off of Hase et al. (2023). Our matched-norm random control adds to Gupta et al. (2024) and Yang et al. (2025) by showing that ROME's structure still saves 16.0 percentage points of downstream explanations over random drift of the same weight distance at 10 edits, consistent with the 100-edit curves in `papers/rome-sequence/`.

## Limitations

- **One small model.** pythia-70m has 6 layers and 2,048 MLP neurons per layer. Meng et al. (2022) designed ROME for much larger models such as GPT-2 XL and GPT-J, where one edit is a much smaller fraction of a layer's weight norm.
- **Ten facts and custom fitting settings.** The 10 facts are our own rather than CounterFact's, and the prefixes, learning rate, clamp, 40 optimization steps and 100,000-token scan-corpus second moment $C$ are our settings. One fact (Toyota) fails at layers 1 and 2 due to leading-space tokenization, and edit success drops further at layers 3 and 4 (6 and 5 of 10 above 0.5). We retain all 10 facts in every summary because every edit has ROME's rank-one form.
- **Proxy for output-effect claims.** We measured output-effect changes via the direct unembedding projection of the neuron's write rather than re-running steered text generations and an external judge model across 1,400 pole-edit pairs. The projection measures the exact linear write shift but skips the final layer norm and does not capture nonlinear interactions through layers 3 to 5.
- **No positive lookahead claims at layer 2.** None of the 114 passing layer-2 poles claims to be a lookahead pole, so our lookahead test checks whether edits induce spurious lookahead effects rather than whether edits erase claimed lookahead effects.
- **One editor and one sequential count.** We tested ROME alone and stacked 10 edits. Our companion paper `papers/rome-sequence/` studies single-layer null-space editors such as AlphaEdit (Fang et al., 2025) over 100 edits.
- **Passing poles only.** The tested units are our passing explanations, not a random sample of all neurons in the model.

## Conclusion

Across layers 1 to 4 of pythia-70m, a ROME edit leaves every explanation at or below its layer untouched across 54,422 readings. Above the edit, ROME breaks fewer explanations than a random rank-one edit of the same norm at every layer, keeping 95.7% to 91.2% against 94.4% to 83.1% for random edits, and 77.3% against 61.3% after 10 stacked layer-2 edits. The downstream poles that flip sit near a review threshold and align with the edit's write vector, especially one layer above the edit. At the edited layer itself, ROME's key does not single out passing neurons. Its loading $|u_j|$ leaves activation explanations intact while strongly predicting write overlap ($\rho = -0.73$) and ablation KL change ($\rho = +0.40$).

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. ICML 2023. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Fang, J., Jiang, H., Wang, K., Ma, Y., Jie, S., Wang, X., He, X., & Chua, T.-S. (2025). *AlphaEdit: Null-space constrained knowledge editing for language models*. ICLR 2025. [arXiv:2410.02355](https://arxiv.org/abs/2410.02355).
- Gupta, A., Rao, A., & Anumanchipalli, G. (2024). *Model editing at scale leads to gradual and catastrophic forgetting*. ACL 2024 Findings. [arXiv:2401.07453](https://arxiv.org/abs/2401.07453).
- Hase, P., Bansal, M., Kim, B., & Ghandeharioun, A. (2023). *Does localization inform editing? Surprising differences in causality-based localization vs. knowledge editing in language models*. NeurIPS 2023. [arXiv:2301.04213](https://arxiv.org/abs/2301.04213).
- Hu, C., Cao, P., Chen, Y., Liu, K., & Zhao, J. (2025). *Knowledge in superposition: Unveiling the failures of lifelong knowledge editing for large language models*. AAAI 2025. [arXiv:2408.07413](https://arxiv.org/abs/2408.07413).
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). *Locating and editing factual associations in GPT*. NeurIPS 2022. [arXiv:2202.05262](https://arxiv.org/abs/2202.05262).
- Yang, W., Sun, F., Tan, J., Ma, X., Cao, Q., Yin, D., Shen, H., & Cheng, X. (2025). *The mirage of model editing: Revisiting evaluation in the wild*. ACL 2025. [arXiv:2502.11177](https://arxiv.org/abs/2502.11177).

## Appendices

### A. Reproduce

Each run reads every VERIFIED pole of pythia-70m from `wiki/`, with errata applied, and loads the model in float32. The facts, the default edit layer and the fitting settings are constants of `scripts/rome_keep.py`. Each random edit uses its fact's index as its seed. The initial 176-pole run ran on one 12 GB CUDA GPU in about 4 minutes. The expanded 1,035-pole runs ran on Apple Silicon (MPS for the keep runs, CPU for the write-claim run).

    # Initial 176-pole layer-2 run
    uv run python scripts/rome_keep.py --device cuda --out papers/rome-keep/results.jsonl
    # Expanded 1,035-pole runs across layers 1 to 4, sequential layer-2 stack, and write claims
    uv run python scripts/rome_keep.py --device mps --layer 1 --out papers/rome-keep/results-layer1.jsonl
    uv run python scripts/rome_keep.py --device mps --layer 2 --out papers/rome-keep/results-layer2.jsonl
    uv run python scripts/rome_keep.py --device mps --layer 3 --out papers/rome-keep/results-layer3.jsonl
    uv run python scripts/rome_keep.py --device mps --layer 4 --out papers/rome-keep/results-layer4.jsonl
    uv run python scripts/rome_keep.py --device mps --sequential --out papers/rome-keep/results-sequential.jsonl
    uv run python scripts/rome_keep_writes.py --device cpu --out papers/rome-keep/results-writes.jsonl
    # Statistics and figures
    uv run python scripts/rome_keep_stats.py papers/rome-keep/results.jsonl
    uv run python scripts/rome_keep_stats.py papers/rome-keep/results-layer1.jsonl
    uv run python scripts/rome_keep_stats.py papers/rome-keep/results-layer2.jsonl
    uv run python scripts/rome_keep_stats.py papers/rome-keep/results-layer3.jsonl
    uv run python scripts/rome_keep_stats.py papers/rome-keep/results-layer4.jsonl
    uv run python scripts/rome_keep_stats.py papers/rome-keep/results-sequential.jsonl
    uv run python scripts/rome_keep_stats.py papers/rome-keep/results-writes.jsonl
    uv run python scripts/paper_figures.py

`results.jsonl` and `results-layer1.jsonl` through `results-layer4.jsonl` each hold a `base` row per pole and a `summary` row per fact and edit kind, with keep share, flipped poles, norm, object probability before and after, and $|u_j|$ percentiles. They also hold a `pole` row per pole, fact and kind, with edited scores, keep outcome, scale ratio, Pearson correlation and, above the edit layer, alignment. `results-sequential.jsonl` adds a `step` row after each stacked edit recording the object probabilities of all facts applied so far. `results-writes.jsonl` holds a `base` row per layer-2 pole and a `pole` row per pole, fact and kind with $|u_j|$, its percentile, lookahead measurements, KL ratio, ablation token overlap and write overlap.

### B. The edits

**Table 3.** Each fact's ROME edit and matched random edit in the initial 176-pole layer-2 run: the new object's probability before and after, the explanations that keep out of 176, and the edit's Frobenius norm. The last column is the median percentile of the 21 passing layer-2 neurons among the layer's 2,048 neurons, by $|u_j|$ of the ROME edit, where 0.5 is the expectation for a random set of neurons.

| Fact | Subject and new object | ROME: before | ROME: after | ROME: keep | Random: after | Random: keep | Norm | Median percentile of $\|u_j\|$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | The Eiffel Tower: Rome | 0.0013 | 0.9998 | 174 | 0.0014 | 169 | 4.52 | 0.69 |
| 2 | Barack Obama: France | 0.0003 | 0.9998 | 172 | 0.0003 | 172 | 3.95 | 0.31 |
| 3 | The Amazon River: Europe | 0.2404 | 0.9997 | 174 | 0.1313 | 172 | 3.97 | 0.31 |
| 4 | Mount Everest: Alps | 0.0062 | 0.7079 | 174 | 0.0063 | 175 | 3.84 | 0.68 |
| 5 | Albert Einstein: music | 0.0025 | 0.9938 | 172 | 0.0032 | 170 | 4.75 | 0.68 |
| 6 | The Great Wall: Brazil | 0.0002 | 0.9680 | 172 | 0.0003 | 173 | 3.80 | 0.57 |
| 7 | William Shakespeare: German | 0.0012 | 0.9884 | 175 | 0.0011 | 173 | 3.69 | 0.37 |
| 8 | The Pacific Ocean: desert | 0.0016 | 0.9875 | 173 | 0.0013 | 172 | 4.11 | 0.56 |
| 9 | Toyota: Canada | 0.0013 | 0.0039 | 173 | 0.0015 | 171 | 4.05 | 0.61 |
| 10 | The Moon: Mars | 0.0003 | 0.9956 | 176 | 0.0003 | 173 | 3.99 | 0.45 |

### C. Who did the work

Claude Opus 5.5 in Claude Code wrote the initial plan, layer-2 study, multi-layer and write-claim scripts, and initial text. Gemini ran the expanded multi-layer, sequential and write-claim experiments, sped up the shuffle test, updated the figures and wrote the revised paper text. Our project's agents wrote and reviewed the neuron explanations and their test prompts.

## Addenda

### 2026-12-30: the 176-pole run without the fused CUDA kernels (#15636)

The initial 176-pole run fitted its edits on a CUDA GPU. We later found that PyTorch's fused attention kernels there give wrong gradients for pythia-70m ([`docs/analyses/cuda-attention-gradients.md`](../../docs/analyses/cuda-attention-gradients.md)), and the fit of a ROME edit takes gradients through attention. The expanded runs used an Apple GPU, which does not use those kernels. The layer-2 run among them makes the same 10 edits and reads all 176 poles, so we compared the two runs on those poles.

**The conclusions hold.** ROME still flips fewer explanations than the random edits, and no pole at or below the edit changes. The random edits take no gradients, apart from their norm, and they flip the same 40 readings in both runs. ROME's flips are less stable: 13 readings flip in both runs, 12 only in the published one and 9 only in the new one. The poles that flip sit near a review threshold, so a small change of the edit can move them across it. The evidence that alignment predicts the flips is weaker than published.

**Table A1.** The 176 poles at layer 2, as published and from the run on the Apple GPU.

| Measure | Published (CUDA) | Apple GPU |
| --- | --- | --- |
| Readings that ROME flips, over 10 facts | 25 (12 distinct) | 22 (12 distinct) |
| Readings that the random edits flip | 40 (21 distinct) | 40 (21 distinct) |
| Facts where ROME flips fewer, the same, more | 7, 1, 2 | 8, 0, 2 |
| Sign test over the facts | $p$ = 0.18 | $p$ = 0.11 |
| Alignment predicts ROME flips, AUROC | 0.67 ($p$ = 0.0009) | 0.62 ($p$ = 0.024) |
| ROME flips by margin quarter, nearest first | 16, 9, 0, 0 | 12, 10, 0, 0 |
| Readings at or below the edit that change | 0 of 1,780 | 0 of 1,780 |

The results on the expanded set of poles, at layers 1 to 4 and for the stacked edits, come from the Apple GPU, so they stand as published. Both files are in this folder: `results.jsonl` and `results-layer2.jsonl`. The comparison keeps the rows of the second file whose poles are in the first, and runs `scripts/rome_keep_stats.py` on them.
