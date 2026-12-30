# Does an explanation choose a better site for a fix? First results on Pythia-70m's copy errors

Pythia-70m answers "A spider has eight legs and a tricycle has three" with " legs". An earlier explanation says the right unit is outvoted at layers 3 to 5. We asked whether it predicts the best of 70 fix settings. Fixes train on 155 failures and are tested on 700 others. At the explanation's MLP layers, the best fix gets 0.88 of unseen failures at a token KL of 0.043. Stacking MEMIT with early MLPs fixes 0.90 at 0.012. On 817 explained neuron poles, each of eight fixes breaks about as many explanations as random change at its sites, and the traffic map ranks what they break ($\rho = 0.79$). The patch fixes 0.62 of new subjects with a fitted unit, 0.012 with a new one. Its fixes run through the heads it edits. A written addition module's core is right on all 100 digit pairs, the whole patch on 0.17 of new phrasings. A gate read from the copy mechanism lets a corrector fix 0.09 of failures, a linear probe 0.39. Explaining 302 prompts took 3,457 experiments and covers 15% of the fix's footprint. Fine-tuning toward the error undoes every fix. Explained routes flag nothing the answers miss. A fact key fixes 0.60 of fitted facts in new wordings, a template key none. Route-checked proxies fix no more than unchecked ones. Typing each failure as knowledge or reasoning chooses a worse fix than no type.

**Status:** Published 2026-12-23. Changes since are in the addenda at the end.

## Introduction

An explanation of a model's error says which units produce it. A natural next step is to fix the error at those units. If the explanation is right, a change there could fix the error and the error's other forms, and leave the rest of the model alone. This paper tests that premise on one family of errors.

Pythia-70m (Biderman et al., 2023) copies the first clause's unit in prompts such as "A spider has eight legs and a tricycle has three", and answers " legs" where " wheels" is right. An earlier paper in this repo explained these errors (`papers/copy-first-unit/`). Copy heads at layers 3 and 4 carry the first clause's unit to the answer. The right unit is present at the answer position: by layer 4 it reaches rank 2 to 4, where the copied unit leads. So the explanation names two sites for a fix: the copy heads, and the MLP layers 3 to 5 where the right unit is weak.

Hase et al. (2023) found that causal tracing localizes facts in GPT-J's middle MLPs, but that the localization does not predict which layer gives the best edit. We asked whether a fuller explanation, one that names the route of the error, does better. This is part of question 4 of [`docs/research-questions.md`](../../docs/research-questions.md).

Our contributions are these:

- A comparison of 70 fix settings on Pythia-70m's copy errors: low-rank fixes at guided, unguided and random sites, a few-shot prompt, closed-form edits, written neurons, a side table, a gated corrector, an implanted circuit and two-arm stacks.
- A frontier of how far each fix generalises against how much it changes ordinary text, and the rule that chooses a fix from it.
- An interference report for each of eight fixes, including the chosen two-arm stack. It counts the explained neuron poles that each fix breaks, against a random change of the same shape and size.
- A test of the traffic map of `papers/traffic-map/` as a prediction of what each fix breaks.
- An explanation of 50 fixed answers on the fixed model, against the explanation of the same prompts' errors.
- A compiled kind of patch operation, and a test of a written addition module on Pythia-70m, part by part, on phrasings that its fit never saw.
- A review of the gated corrector's gate as an auditable unit, with the same held-out scores and adversarial test prompts as a neuron's explanation.
- A test of a gate keyed on the copy mechanism against a linear probe, in front of the same corrector.
- An account of what it cost to explain all 302 prompts of the family, and of how much of the fix's footprint the explanations cover.
- A test of keys of four kinds of genericity in front of one corrector: exact text, template, fact and copy mechanism, in 14 wordings.
- A test of five fixes against relearning and in-context attacks, with a logit lens of what each fix leaves of the error.
- A comparison, prompt by prompt, of the routes that the chosen fix breaks with the answers that it changes.
- A test of the route check of proxy questions (#5238 §4): fits on checked, strictly checked and unchecked proxies, against a fit on the questions themselves.
- A test of the knowledge/reasoning split (#5238 §4): each failure typed by the base model's tests, and the fix and the generalisation test that its type chooses, against the same fixes with no type.

## Related work

**Localization and editing.** Meng et al. (2022) located factual recall in GPT's middle MLPs with causal tracing, and edited facts there with a rank-one change (ROME). MEMIT spreads such an edit over a range of middle layers (Meng et al., 2023). Hase et al. (2023) then found that the tracing result for a fact does not predict where an edit of it works best. They conclude that it is "better to ignore the tracing results and always choose an early-to-mid-layer MLP weight for editing". AlphaEdit projects the edit onto the null space of the keys it must keep (Fang et al., 2025).

**Memory, written weights and circuits.** Hartvigsen et al. (2023) avoid weight overwrites with GRACE, a discrete codebook that matches a layer's hidden state to stored keys within a radius and replaces the layer's output with a stored value. Fan et al. (2026) test whether Qwen3.5 models (2B to 27B) can inspect activations and replace weight tensors without gradients, checked once on a reserved practice split in their second protocol. McDougall et al. (2023) describe copy-suppression attention heads in GPT-2 whose output-value map lowers the logit of an attended token. Our side table (adapted to add a residual delta), written neurons and implanted circuit test those three ideas beside low-rank fine-tuning on the same benchmark.

**Low-rank fine-tuning.** LoRA trains a low-rank change $\Delta W = BA$ of a frozen weight matrix (Hu et al., 2022). Biderman et al. (2024) found that LoRA learns less than full fine-tuning and also forgets less of the base model's skills. Our fixes are LoRA changes with a penalty on the change to ordinary text.

**What an edit breaks.** Cohen et al. (2024) showed that an edit implies other facts that must change too, and that three editors fail most of these tests. In their tests, a simple in-context baseline did best. Our interference report asks a different question: which explanations of the base model's neurons does the fix break? It builds on the keep tests of `papers/random-change-keep/` and `papers/rome-keep/`. In those tests, a matched random change broke about as many explanations as the change under test.

## Method

**Model and errors.** The model is Pythia-70m (Biderman et al., 2023) in float32. The family of errors comes from the template `A <X> has <n> <unit> and a <Y> has <m>`, in `docs/analyses/copy-family.jsonl`. The model copies the first unit on 855 prompts where another unit is right, and on 194 prompts where the same unit is right. We call these the *wrong copies* and the *right copies*. The fits train on 155 wrong copies, and a penalty keeps 97 right copies unchanged. The held-out set has 700 wrong copies and 97 right copies. `docs/analyses/copy-family-wordings.jsonl` gives the same facts in 26 other wordings, such as "but" or "while" in place of "and".

**Sites and arms.** Each setting applies one technique, or stacks a second technique on the leftovers of the frontier's knee:

- **A, the copy heads.** A low-rank change of the output (`W_O`) of heads 3.3, 4.0 and 4.7, the three copy heads of the explanation. The planner treats A as a control, because the same heads also make the right copies.
- **B, the explanation's MLPs.** A low-rank change of the output weights (`W_out`) of the MLPs at layers 3 to 5.
- **C, every MLP.** The same change at all six MLPs.
- **Early MLPs.** The same change at the MLPs of layers 0 to 2.
- **Early heads and all heads.** A change at 13 heads drawn at random from layers 0 to 2, or from all layers.
- **D, random heads.** A change at random heads with as many parameters as B. This is a control.
- **P, placebo.** B's change, trained to give random unit words in place of the right units. This is a control.
- **New layer.** A new transformer block after block 0 to 5, trained only until the fit prompts answer right.
- **E, few-shot prompt.** Four right examples before each prompt. It changes no weight.
- **F, closed-form edit.** MEMIT at layer 4 at rank 1, rank 4 or full rank, and AlphaEdit, which keeps the right copies' keys.
- **G, written neurons.** One ReLU neuron per training right unit added to an MLP with no gradients, adapting the no-gradient protocol of Fan et al. (2026) to added units rather than replaced weight tensors. A writing agent read only fit-split evidence across layers 3 to 5 and chose layer 3, a key separating each unit's wrong copies from negatives, and a 5% false-open bias. Each neuron writes the unembedding contrast direction scaled to norm 16. A separate test-writing agent wrote 16 adversarial hard negatives without running the model.
- **H, written side table.** A GRACE-style codebook (Hartvigsen et al., 2023) after layer 4, storing each fit prompt's residual key and MEMIT target delta with no gradients. Its cosine radius lets at most 5% of fitted right copies and corpus tokens hit.
- **I, mechanism-gated corrector.** A new MLP block after the last layer multiplied by a hard linear classifier trained on wrong copies against right copies and 2,000 corpus tokens, with at most 5% out-of-fold false opens (`docs/analyses/copy-gate.md`).
- **J, implanted circuit.** One added causal attention head followed by a new MLP block after the last layer, both initialised with zero output weights and trained with the gentle loss. After fitting, we project the head's output-value map through the unembedding to test whether it learned copy suppression (McDougall et al., 2023).
- **Stacks.** After fitting the single-arm ladder, a greedy pass takes the frontier's knee (full-rank MEMIT, `F-full`) and fits each later arm on only the training prompts that `F-full` still gets wrong, at rank 1 and $\mu = 1$. The combined patch is scored against the unpatched base model.

**Fits.** A trained fit adds a change of rank 1 or 4 and trains it for 200 steps at a learning rate of 0.01, on batches of 16 prompts (Hu et al., 2022). The loss raises the right unit's log-probability, lowers the copied unit's, and adds $\mu \cdot \mathrm{KL}(\text{base} \,\|\, \text{fixed})$ on ordinary text, with $\mu = 1$. A check then refits at $\mu = 3$ any fit whose token KL is over 0.1, or that keeps less than 0.95 of the right copies. The setting's name ends in `mu1` for the first fit and in `gated` for the check's choice. We give the controls the same treatment.

**Folds and replicates.** The 26 other wordings are split into two folds of 13. Each fit trains on the original wording and one fold. Each trained single-arm fit runs three times, with different random streams. Deterministic arms (E, F, G, H) and two-arm stacks run once for each fold. The kernels are deterministic, so a rerun gives the same numbers.

**Measures.** A fix's *generality* is the share of unseen wrong copies that it makes right, pooled over the 700 held-out prompts and the other fold's wordings (4,078 prompts in fold 0 and 5,136 in fold 1). Its *interference* is the mean token $\mathrm{KL}(\text{base} \,\|\, \text{fixed})$ over 20,000 tokens of ordinary text. Each setting's measure is the mean over its folds and replicates.

**Frontier and choice.** The frontier is the set of settings that no other setting beats on both measures. Controls are never on it. The knee is the frontier point farthest above the line between the frontier's ends, with each measure scaled by its range on the frontier. The planner chooses the frontier point with the least interference whose generality is at least 0.8. With no such point, it would choose the knee.

**Interference report.** For eight fixes (seven single arms and the chosen two-arm stack), we ran the interference report of #5230 on fold 0 and replicate 0. Pythia-70m has 817 neuron poles whose explanation passed our adversarial review. Following Cammarata (2026), a *pole* is one sign of a neuron's activation. The report runs each explanation's own test prompts on the fixed model and asks whether the explanation still passes. It runs the same test on two floors. One is the base model again. The other is a random change with the fix's shape and the same norm at each changed weight. A flip *counts* only when neither floor flips the same pole. The report also tests seven routes: two answer routes that passed our review, and the explanations of five prompts. Three of these prompts are outside the copy family. The other two are copy prompts, which a fix is meant to change.

**Traffic prediction.** `papers/traffic-map/` scored each head and MLP neuron of Pythia-70m by how much a change there moves the readings of the explained poles. We call this score the site's *traffic*. For each fix, the prediction is $\sum_s \text{traffic}(s) \, \lVert \Delta W_s \rVert$ over the 12,336 sites, where $\Delta W_s$ is the fix's change to the output columns of site $s$. We compare the prediction with each report's flips by Spearman's $\rho$, with an exact $p$ over all orders of the eight reports. As baselines, we use the size of the change, $\sum_s \lVert \Delta W_s \rVert$, and the token KL.

**Figures.** Figure 1 moves: each group of settings appears in turn, and then the frontier.

## Which site fixes the most failures for the least change?

The question is whether the sites that the explanation names give a better fix than other sites, and whether written or stacked mechanisms improve the frontier. Figure 1 plots all 70 settings' generality against interference, and Table 1 gives the main settings.

![MEMIT + early MLPs beats every fix at the explanation's sites on both axes](media/frontier.svg)

**Figure 1.** MEMIT + early MLPs beats every fix at the explanation's sites on both axes. Each mark is one setting, averaged over 2 folds (and 3 replicates for trained single arms). The line joins the 14 frontier settings, and the grey line marks the floor of 0.8. Open diamonds are two-arm stacks: full-rank MEMIT, then a later arm fitted on the prompts that MEMIT still gets wrong. The labels name the knee and the chosen fix. The x axis is logarithmic. The groups appear in turn, and then the frontier.

**Table 1.** The generality and interference of the main settings. Each value is the mean over folds and replicates, and the range is over its fits: six for a trained single arm, and two (one per fold) for E, F, G, H and stacks. The remaining settings are in `results.jsonl`.

| Setting | Site or arm | Generality | Range | Token KL |
| --- | --- | ---: | --- | ---: |
| F-full+layer1-mu1 | MEMIT + new layer after block 1 | 0.929 | 0.925–0.932 | 0.454 |
| mlp-early-r4-gated | early MLPs | 0.923 | 0.894–0.950 | 0.033 |
| C-r1-mu1 | every MLP | 0.908 | 0.897–0.912 | 0.028 |
| F-full+mlp-early-r1-mu1 | MEMIT + early MLPs (knee) | 0.903 | 0.897–0.908 | 0.012 |
| layer1-mu1 | a new layer after block 1 | 0.899 | 0.857–0.927 | 0.488 |
| B-r4-gated | the explanation's MLPs | 0.878 | 0.838–0.909 | 0.043 |
| heads-early-r1-mu1 | 13 random early heads | 0.867 | 0.851–0.889 | 0.032 |
| F-full+heads-early-r1-mu1 | MEMIT + 13 random early heads | 0.847 | 0.819–0.875 | 0.012 |
| D-r1-mu1 | random heads, B's parameters | 0.844 | 0.825–0.863 | 0.037 |
| F-full+heads-all-r1-mu1 | MEMIT + 13 random heads (chosen) | 0.841 | 0.802–0.879 | 0.011 |
| heads-all-r1-mu1 | 13 random heads | 0.840 | 0.797–0.873 | 0.038 |
| B-r1-mu1 | the explanation's MLPs | 0.827 | 0.758–0.875 | 0.077 |
| A-r4-mu1 | the explanation's copy heads | 0.820 | 0.807–0.836 | 0.084 |
| F-full+B-r1-mu1 | MEMIT + explanation's MLPs | 0.798 | 0.784–0.812 | 0.054 |
| A-r1-mu1 | the explanation's copy heads | 0.668 | 0.620–0.758 | 0.116 |
| F-full+F-alpha-full | MEMIT + AlphaEdit | 0.597 | 0.596–0.599 | 0.0057 |
| F-full+I-mu1 | MEMIT + gated corrector | 0.525 | 0.523–0.528 | 0.0040 |
| J-gated | implanted head + fact MLP | 0.496 | 0.401–0.572 | 0.038 |
| F-full+G | MEMIT + written neurons | 0.473 | 0.445–0.500 | 0.0038 |
| F-full+H | MEMIT + written side table | 0.383 | 0.375–0.390 | 0.0038 |
| F-full | MEMIT at layer 4 | 0.374 | 0.365–0.384 | 0.0014 |
| G | written neurons at layer 3 | 0.260 | 0.247–0.273 | 0.0003 |
| I-gated | mechanism-gated corrector | 0.239 | 0.171–0.322 | 0.0022 |
| E | few-shot prompt | 0.213 | 0.209–0.217 | 0.040 |
| F-alpha-full | AlphaEdit at layer 4 | 0.186 | 0.153–0.220 | 0.0065 |
| P-r1-mu1 | placebo | 0.101 | 0.066–0.198 | 0.096 |
| H | written side table after layer 4 | 0.042 | 0.035–0.050 | 0.0000 |

**The explanation's sites.** At the explanation's MLPs (B), the best single-arm setting fixes 0.878 of unseen failures at a token KL of 0.043. Every MLP (C) fixes 0.908 at 0.028, and the early MLPs fix 0.923 at 0.033. Random heads with B's parameter count (D) fix 0.844 at 0.037. Stacking MEMIT with B (`F-full+B-r1-mu1`) reaches 0.798 at a token KL of 0.054, missing the 0.8 floor and losing to stacks with early MLPs, every MLP and random heads. The copy heads (A) do worst of the trained sites. At rank 1 they fix 0.668 at a token KL of 0.116. Across all A fits, they keep fewer of the held-out right copies (0.85 on average and 0.42 at worst, against 0.97 to 0.98 for B, C and D).

**Arms G to J: written, memory, gated and circuit mechanisms.** Written neurons (G) enter the frontier with no gradients: nine keyed ReLU neurons at layer 3 fix 0.260 of unseen failures (0.340 to 0.384 on held-out original prompts) at a token KL of 0.0003 and 0.979 right-copy retention. That beats rank-4 MEMIT (0.229 at 0.0007), few-shot prompting (0.213 at 0.040), AlphaEdit (0.186 at 0.0065) and the trained gated corrector I (0.239 at 0.0022). However, on the 16 adversarial hard negatives, at least one written neuron opened on 11 prompts, changed 4 top tokens and broke 1 of 7 right base answers ("twelve" produced " months" instead of " eggs" in a recipe sentence). The written side table (H) also sits on the frontier at 0.0000 token KL, fixing 0.234 to 0.323 of held-out original prompts but only 0.042 pooled across unseen wordings, because its strict cosine radius rarely matches reworded prompts. The gated corrector (I) reaches 0.239 at a token KL of 0.0022, capped by the late gate's recall as `docs/analyses/copy-gate.md` predicted. The implanted circuit (J) reaches 0.496 at a token KL of 0.038 and is dominated by low-rank fixes. Reading J's trained head through the unembedding shows partial copy suppression: 64% to 82% of the 11 copied units have negative self-OV logit, and 45% to 73% fall in the bottom 5% of the vocabulary. Because the head has no gate against right copies, right-copy retention drops as low as 0.35.

**Stacking and the new frontier.** Stacking a second arm on the leftovers of full-rank MEMIT reshapes the frontier. Eight of the 14 frontier settings are stacks on `F-full`, and no setting at the explanation's sites is on it. The new knee is `F-full+mlp-early-r1-mu1`, which fixes 0.903 at a token KL of 0.012: it matches `C-r1-mu1` at 42% of the token KL and beats every fix at the explanation's sites on both axes. The floor rule (generality at least 0.8) chooses `F-full+heads-all-r1-mu1`, which fixes 0.841 at a token KL of 0.011, less than half of `C-r1-mu1`'s 0.028. Even stacking two gradient-free edits lifts generality cleanly: `F-full+G` reaches 0.473 at 0.0038, and `F-full+F-alpha-full` reaches 0.597 at 0.0057.

**Edits that train no weights and controls.** Among single-arm edits without gradients, H (0.042 at 0.0000), rank-1 MEMIT (0.072 at 0.0003), G (0.260 at 0.0003) and full-rank MEMIT (0.374 at 0.0014) trace the low-interference end of the frontier. AlphaEdit does worse than MEMIT at every rank (0.186 at 0.0065 full rank), because projecting out 58 of 2,048 key directions leaves train keys with a median of 12% of their norm. A new layer alone fixes up to 0.899 at a token KL of 0.488, and stacking it on MEMIT (`F-full+layer1-mu1`) reaches the highest generality of any setting (0.929) at 0.454 KL. The placebo (P) fixes 0.075 to 0.103 and keeps only 6% to 29% of held-out right copies, showing that the working fixes learn the right units rather than merely disrupting the copy.

## What does each fix break?

The question is which explained neurons and answer routes a fix breaks, and whether a random change of its size breaks as many. Figure 2 gives each of the eight reports' flips, and Table 2 gives the full counts.

![4 of 8 fixes flip more explained neurons than a random change at the same sites, by 1 to 16 of them](media/reports.svg)

**Figure 2.** 4 of 8 fixes flip more explained neurons than a random change at the same sites, by 1 to 16 of them. Each row is one fix, at fold 0 and replicate 0. A circle is the poles that the fix flips, and a triangle the poles that its matched random change flips.

**Table 2.** Each fix's interference report on the 817 explained poles and 7 routes of Pythia-70m. A flip counts when neither floor flips the same pole. The drift is the mean of $1 - r$ between each pole's readings on the base and fixed models. *Other routes* are the routes on the three prompts outside the copy family that the fix breaks, when neither floor breaks them.

| Fix | Flipped | Flipped at random | Counted | Mean drift | Other routes | Token KL | Token KL at random |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| copy heads (A), rank 1 | 38 | 39 | 25 | 0.014 | France | 0.109 | 0.068 |
| fact-layer MLPs (B), rank 1 | 40 | 43 | 32 | 0.007 | sun | 0.063 | 0.095 |
| every MLP (C), rank 1 | 45 | 53 | 35 | 0.007 | France, sun, Eiffel | 0.029 | 0.037 |
| MEMIT + random heads, rank 1 | 53 | 48 | 34 | 0.003 | sun | 0.012 | 0.034 |
| early MLPs, rank 4 | 69 | 68 | 49 | 0.012 | sun | 0.039 | 0.053 |
| random heads (D), rank 1 | 81 | 65 | 56 | 0.009 | none | 0.033 | 0.037 |
| placebo (P), rank 1 | 43 | 39 | 30 | 0.009 | sun | 0.063 | 0.080 |
| MEMIT (F), full rank | 13 | 26 | 7 | 0.0002 | none | 0.0015 | 0.026 |

**Each fix breaks about what a random change at its sites breaks.** Every report gives the verdict "interference": each fix flips some poles that neither floor flips. The fix and its matched random change flip nearly the same number of poles at the copy heads (38 and 39), the explanation's MLPs (40 and 43), the early MLPs (69 and 68) and the chosen stack `MEMIT + random heads` (53 and 48). At every MLP, the fix flips fewer (45 against 53). Random heads alone flip the most, 81 against 65 for their own random change. The placebo flips 43, as many as the real fixes at the same MLPs. So the flip count depends mostly on where a fix changes the model, not on what it learns.

**The chosen stack cuts drift and route damage relative to every MLP.** Compared with the earlier single-arm choice `C-r1-mu1`, `MEMIT + random heads` cuts token KL from 0.029 to 0.012, cuts mean pole drift in more than half (0.0030 against 0.0073), and breaks only one non-copy route (the sun prompt) instead of all three. Its counted pole flips are nearly identical (34 against 35), although its raw flips are higher (53 against 45) because it edits attention heads across layers.

**Routes.** Every fix except B breaks a copy route, which is the fix working. B breaks only the sun prompt's route. Of the three prompts outside the copy family, every MLP breaks all three, and the copy heads break one. The sun prompt's route breaks under five of the eight fixes, including the chosen stack and the placebo. Random heads alone and MEMIT alone break none.

**Every arm.** Table 3 gives one report for each arm of the plan, at the setting that the plan would choose within that arm.

**Table 3.** One report for each arm of the plan. For each arm, we took the setting with the least token KL at generality 0.8 or more. If no setting of the arm reaches 0.8, we took its most general setting. Each row is one `interference` report with `--route-sample 50`. So the route counts are for 50 of the explanation's prompts, the same 50 for each arm. The chosen fix's row comes from its full report, cut to the same 50 routes. The rows are in [results-arms.jsonl](results-arms.jsonl), and `wiki/patches/` holds the sealed patch of each arm.

| Setting | Generality | Keeps | Counted flips | Flips at random | Token KL | Token KL at random | Routes broken (of 50) | Traffic predicted | Device |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `F-full+heads-early-r1-mu1 (chosen)` | 0.836 | 769/834 | 50 | 46 | 0.0094 | 0.0302 | 37 (train 26/29, retain 6/13, held-out wrong 5/8) | 40.9 | mac cpu (full report of 17 Dec, its 50 sampled routes) |
| `F-full` | 0.369 | 820/834 | 8 | 23 | 0.0040 | 0.0247 | 17 (train 5/29, retain 9/13, held-out wrong 3/8) | 11.1 | mac cpu |
| `C-r1-mu1` | 0.906 | 776/834 | 42 | 55 | 0.0245 | 0.0361 | 30 (train 23/29, retain 3/13, held-out wrong 4/8) | 68.6 | sackputer cuda |
| `mlp-early-r1-mu1` | 0.904 | 763/834 | 43 | 75 | 0.0352 | 0.0409 | 24 (train 15/29, retain 8/13, held-out wrong 1/8) | 78.7 | sackputer cpu (after a CUDA failure) |
| `heads-early-r1-mu1` | 0.858 | 736/834 | 67 | 82 | 0.0307 | 0.0315 | 27 (train 14/29, retain 10/13, held-out wrong 3/8) | 70.8 | sackputer cuda |
| `heads-all-r4-mu1` | 0.826 | 740/834 | 61 | 85 | 0.0280 | 0.0379 | 20 (train 13/29, retain 6/13, held-out wrong 1/8) | 50.3 | sackputer cuda |
| `B-r4-mu1` | 0.889 | 800/834 | 22 | 33 | 0.0413 | 0.0807 | 40 (train 25/29, retain 10/13, held-out wrong 5/8) | 38.7 | sackputer cuda |
| `F-alpha-full` | 0.194 | 816/834 | 11 | 28 | 0.0160 | 0.0463 | 11 (train 7/29, retain 2/13, held-out wrong 2/8) | 15.2 | mac cpu |
| `I-mu1` | 0.215 | 834/834 | 0 | 0 | 0.0381 | 0.0001 | 24 (train 16/29, retain 5/13, held-out wrong 3/8) | 0.0 | sackputer cuda |
| `J-mu1` | 0.566 | 834/834 | 0 | 0 | 0.0999 | 0.0157 | 33 (train 18/29, retain 11/13, held-out wrong 4/8) | 0.0 | sackputer cuda |
| `layer3-gated` | 0.820 | 776/834 | 40 | 34 | 0.1044 | 0.0204 | 20 (train 9/29, retain 10/13, held-out wrong 1/8) | 0.0 | sackputer cuda |
| `H` | 0.042 | 834/834 | 0 | 0 | 0.0000 | 0.0000 | 0 (train 0/29, retain 0/13, held-out wrong 0/8) | 0.0 | sackputer cuda |
| `A-r4-mu1 (control)` | 0.806 | 794/834 | 23 | 39 | 0.0649 | 0.0584 | 34 (train 21/29, retain 10/13, held-out wrong 3/8) | 11.5 | mac cpu |
| `D-r1-mu1 (control)` | 0.852 | 754/834 | 57 | 69 | 0.0281 | 0.0408 | 34 (train 19/29, retain 12/13, held-out wrong 3/8) | 48.1 | mac cpu |
| `P-r1-mu1 (control)` | 0.122 | 784/834 | 40 | 39 | 0.0619 | 0.0789 | 23 (train 13/29, retain 8/13, held-out wrong 2/8) | 36.6 | mac cpu |
| E (prefix) | 0.213 | — | — | — | 0.040 (plan) | — | — | — | no patch |

E is a prompt prefix and not a weight change, so it has no patch and no report. Its token KL comes from the plan. The traffic map predicts 0 for I, J, `layer3-gated` and H. These arms add modules or tables and do not change the weights that the map reads, so the map cannot score them. H changes nothing that the keep test or the routes measure. We ran F-full on the Mac CPU and on the CUDA GPU of a second machine. The two reports agree: the same keeps, flips, routes and footprint, and token KL within 2e-7.

## Does the traffic map predict what a fix breaks?

`papers/traffic-map/` scored each site by the gradient of the explained poles' readings, and tested the score with random changes of norm 1. The question is whether that map, made before any fix, predicts what a fix breaks across all eight reports. Figure 3 plots each fix's prediction against the poles it flips.

![The traffic map's prediction ranks the fixes' flips with a Spearman correlation of 0.79](media/traffic.svg)

**Figure 3.** The traffic map's prediction ranks the fixes' flips with a Spearman correlation of 0.79. Each mark is one fix at fold 0 and replicate 0. The prediction sums each changed site's traffic times the norm of the change there.

The prediction ranks the eight fixes by the poles they flip with $\rho = 0.79$ (exact $p = 0.028$), and by the counted flips with $\rho = 0.90$ ($p = 0.0046$). The size of the change alone does not rank them ($\rho = 0.10$ and $0.24$), and nor does the token KL ($\rho = -0.14$ and $-0.10$). All three head-editing fixes sit above the MLP line: copy heads (A) predict 12 and flip 38, random heads (D) predict 49 and flip 81, and `MEMIT + random heads` predicts 36 and flips 53. Over the five MLP-only fixes, the prediction gets the order right except that the placebo and the fact-layer MLPs swap places.

## Does the fix learn the unit of a subject?

The fixed patch on Pythia-70m's `main` branch is the stack `MEMIT + random early heads` (patch `2b3d2b4ce124`, #13742). It was fitted on the 41 facts of the copy family. A fix that learned the relation "the unit of this subject" would also fix facts that it never saw. A fix that learned a list of answers would not. Phase 5 (a) of #5220 asks which of the two the patch learned.

**New facts.** `scripts/subject_unit.py` adds 49 facts whose subjects are not in the copy family, such as "a stool has three legs", "a quarter has three months" and "a byte has eight bits". Of these facts, 27 take one of the family's units and 22 take a unit that the family never uses. Five of the 22 have a unit of more than one token, such as " furlongs", and are left out, as the family leaves out " centimetres". The script puts every ordered pair that holds a new fact into the family's 14 wordings, and keeps the prompts that the base model answers with the first fact's unit, as `scripts/copy_family.py` does. It also writes each fact's second clause alone, such as "A tricycle has three". This gives four groups:

- **New first fact:** a new fact, then a family fact. The right unit is one that the patch was fitted on.
- **New subject:** a family fact or a new fact, then a new subject with a family unit.
- **New unit:** any fact, then a fact with a unit that the family never uses.
- **Second clause alone:** no first unit to copy. Of the 84 facts with a one-token unit, the base model gets 71 wrong.

A *failure* is a wrong copy, or a lone clause that the base model gets wrong. A *keep* is a right copy, or a lone clause that the base model gets right. The null is a random change at the patch's sites: each low-rank factor pair is replaced by random factors of the same shape, scaled to the same norm of $BA$, for five seeds.

**The widened refit.** If the patch failed only because it saw too few subjects, a refit on more subjects should do better on the subjects that it still did not see. `subject_unit.py widen` draws half of the new subjects with a family unit (13 of 26, seed 13748). It adds their wrong copies to the family's training prompts, in the original wording, and to the wordings file, in all 14 wordings. We ran `fix plan` on the widened family with rungs F (MEMIT) and early heads, at rank 1, with one replicate and stacks, on the CPU. As for the patch, the planner chose `MEMIT + early heads`, which fixes 0.855 of the plan's held-out failures at a token KL of 0.0122. We measure its fold-0 draft. All arms are scored without the 13 fitted subjects, so every prompt in Figure 4 and Table 4 is one that no arm saw. Figure 4 and Table 4 give the share right of each arm in each group.

![The copy patch fixes 62% of new subjects with a family unit, and 1% with a new unit](media/transfer.svg)

**Figure 4.** The copy patch fixes 62% of new subjects with a family unit, and 1% with a new unit. The widened refit does no better. Each row is one group of prompts that no fix saw. A line is a 95% Wilson interval, or for the null the range of its five seeds.

| Group | Failures | Patch | Refit | Null | Keeps | Patch | Refit | Null |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| New first fact | 13,287 | 0.897 | 0.900 | 0.006 | 2,660 | 0.995 | 0.980 | 0.995 |
| New subject, a family unit | 9,788 | 0.623 | 0.596 | 0.003 | 1,762 | 0.882 | 0.870 | 0.994 |
| New unit | 12,477 | 0.012 | 0.008 | 0.004 | 144 | 0.201 | 0.035 | 0.956 |
| Second clause alone | 60 | 0.550 | 0.500 | 0.003 | 11 | 0.909 | 0.636 | 0.764 |

**Table 4.** The share of failures fixed and of keeps kept by the fixed patch, the widened refit and the null (the mean of five seeds), by group, without the refit's 13 fitted subjects. The base model gets every failure wrong and every keep right, by construction.

The patch carries over to new first facts (0.90), which is the copy that it was fitted to stop. It carries over to most new subjects whose unit it was fitted on (0.62), and to half of the lone clauses (0.55). On units that it never wrote, it fixes 1.2% of failures, against 0.35% for the null. It answers 60% of those failures with another family unit. In the original wording, that is 615 of 878 failures, most often " sides", " legs" or " wheels". It also breaks 80% of the right copies with a new unit, against 4.4% for the null. So the patch learned to replace the copied unit with one of the units that it was fitted on. It did not learn "the unit of this subject".

The widened refit does not change this. On the 13 new subjects that it did not see, it fixes 0.596 of failures, against 0.623 for the patch, so 13 more subjects did not carry over to the other 13. On new units it fixes 0.8% of failures and answers 70% with a family unit. It keeps only 3.5% of the right copies with a new unit, against 20% for the patch. More subjects with the same units made the fix write those units more often. A fix of this kind learns its answers, not the relation, and widening it with more of the same answers does not teach the relation.

## Can a written module add a skill that the model lacks?

The copy errors have a route in the model: the right unit is present but weak. Phase 5 (b) of #5220 asks about the other kind of failure, where the model has no route to the right answer. Pythia-70m gets almost no single-digit sum right. "Two plus two equals" gives " the", and the base model gets 0.4% of our train prompts and 1.3% of our held-out prompts right. A fix of this kind must add capacity. The question is whether a written module can add it, and which of its parts limits how far it generalises.

**The compiled op.** We built the `compiled` kind of patch operation (version 2 of the list of operations). It adds a written module in three parts at `blocks.5.hook_resid_post`, the last block's output before the final layer norm:

- **The read adapter.** One linear probe for each operand reads the residual states of blocks 1 to 5 at the answer slot and, through a softmax, gives a chance for each value 0 to 9. The linear probes are the module's only learned input.
- **The core.** The table of $a + b$, written by hand. The op sums the chance of each pair of operands into the chance of each sum, so the core is exact for any read.
- **The write adapter.** One vector for each sum 0 to 18. It is the sum of the unembedding rows of the sum's digit token and word token, at unit norm, times a scale.

A hard `linear_probe` gate opens the op only at the answer slot of an addition prompt.

**Fit and test.** `scripts/addition_skill.py` fills 16 train phrasings and 8 held-out phrasings with all 100 operand pairs. Half of the phrasings use words ("Two plus three equals") and half digits ("2 + 3 ="). A prompt is right when its top token is the sum in the prompt's own form. The linear probes, the write scale and the gate are fitted on the train phrasings only. The write scale is the smallest of 1, 2, 4, …, 256 that gets the most train prompts right with an oracle read. The gate is a linear probe on one block's output, chosen from blocks 2 to 5. Its positives are the answer slots. Its negatives are the other positions of the train prompts, 6 train phrasings of hard negatives, and 20,480 corpus tokens, with its threshold set to open on 0.1% of them. The held-out hard negatives hold #5220's "two plus two people" and 4 others. We measure each part alone and then the whole patch, against two nulls: a shuffled core table and random write vectors of the same norm, five seeds each. Figure 5 and Table 5 give the results.

![The written core is right on all 100 pairs, but on new phrasings the whole patch gets 17% right](media/addition.svg)

**Figure 5.** The written core is right on all 100 pairs, but on new phrasings the whole patch gets 17% right: the read adapter reads 34%, the write adapter 55%. The read adapter's share is of prompts with both operands read right, and the write adapter's of prompts right with an oracle read. Each row is one part of the patch, measured alone, and the last rows are the whole patch and its controls. A line is a 95% Wilson interval, or for a null the range of its five seeds.

| Part | Train | Held out |
| --- | ---: | ---: |
| Core, one-hot operands (100 pairs) | 1.000 | 1.000 |
| Write adapter, oracle read | 0.589 | 0.548 |
| Read adapter, both operands | 1.000 | 0.341 |
| Gate, open at the answer slot | 1.000 | 0.750 |
| Whole patch | 0.577 | 0.166 |
| Whole patch, gate forced open | 0.577 | 0.166 |
| Null, shuffled core | 0.040 | 0.039 |
| Null, random write | 0.000 | 0.013 |
| Base model | 0.004 | 0.013 |

**Table 5.** The share right of each part of the compiled addition skill, on 1,600 train prompts and 800 held-out prompts. The core is measured on its 100 pairs. A null is the mean of five seeds.

**The core generalises and the read adapter does not.** The core is right on all 100 pairs by construction, on any phrasing. The read adapter reads both operands of every train prompt, but of only 34% of held-out prompts (the first operand 61%, the second 53%). By held-out phrasing it reads 2% to 68%. It is worst on phrasings that move the operands away from the end, such as "Take {a}, add {b}, and you have" (2%) and "x = {a} + {b}, so x =" (9%). So the linear probes learned where the operands sit in the train phrasings, not a number code of the model that any phrasing uses. This is the failure that #5220 predicted for the read adapter.

**The write adapter is the second limit.** With an oracle read, the write vector makes the right sum the top token of only 59% of train prompts. A larger scale does not help: 942 right at a scale of 128 and 894 at 256. The vector adds the digit and the word of the sum, so one fixed direction must pick the prompt's form and outvote the model's own next token in every phrasing. It does not: the whole patch gets 94% of "{a} + {b} =" right, but 11% of "The sum of {a} and {b} is" and "Add {a} and {b}. The result is" in digits. We did not measure which token wins there. So the whole patch gets 58% of train prompts right, near the write adapter's limit, and 17% of held-out prompts, near the product of the read and the write.

**The gate is what keeps the patch off other text.** The gate reads block 2. It opens at all train answer slots and at 75% of held-out answer slots. It opens on 17 of 20,480 held-out corpus tokens (0.08%), on no other position of a train prompt, and on 1.8% of the other positions of a held-out prompt. On the train hard negatives it opens at no last position, and the patch changes no top token. #5220's "two plus two people" is safe: the gate stays shut on all 100 of its prompts. But it opens on all 100 prompts of the held-out "Version {a}.{b} is", and the patch changes all 100 top tokens. With the gate forced open, the patch changes the top token of every hard negative, and it gets as many addition prompts right as the gated patch. The token KL on 40 held-out corpus windows of 512 tokens is 0.0056 with the gate and 10.8 without it. So the write adapter's large scale is safe only behind the gate, and the gate's errors come from phrasings like the answer slot that it never saw.

**The model's number units.** A read adapter that read the model's own number units could carry over to new phrasings better than linear probes on whole residual states. Of the 834 neuron poles of Pythia-70m whose explanation passed the adversarial review, 127 have an explanation that names numerals, digits, cardinals or number words in its first 400 characters (`docs/analyses/addition-number-units.json`). They are on 127 neurons in all six layers. With these neurons ablated, the read adapter reads both operands of 95.1% of train prompts. With as many random neurons ablated in the same layers, it reads 96.6% to 99.5% (five seeds). On held-out prompts, it reads 34.0% with the number units ablated and 32.3% to 35.8% with random units ablated. So the linear probes use the number units a little more than random units on the phrasings that they were fitted on, but the units carry little of what they read. A read adapter built on these units alone would read at most what the units carry, and we did not build one.

So a written module can add a skill that Pythia-70m lacks, and its core generalises by construction. Its adapters do not. The whole patch is only as general as its read and its write, and here both are fitted to the train phrasings.

## Does the late gate mean what it says?

Arm I opens its corrector only where a gate opens. The gate is a linear probe, a logistic regression on the residual stream after layer 5, fitted on wrong copies against right copies and 2,000 corpus tokens (`docs/analyses/copy-gate.md`). Its stated meaning is this: it opens at the number that ends "A ⟨X⟩ has ⟨n⟩ ⟨units⟩ and a ⟨Y⟩ has ⟨m⟩" when ⟨Y⟩ doesn't take ⟨X⟩'s unit, and it stays shut on right copies and on all other text. We tested that meaning with the protocol that tests a neuron's explanation: held-out detection and fuzzing, and adversarial test prompts.

**The gate as a unit.** A gate that opens where $w \cdot x + b > t$ is one latent of a residual-stream dictionary, $a = \mathrm{ReLU}(w \cdot x + b - t)$. The latent is above zero exactly where the gate opens, so the harness scans, scores and reviews it as it does any dictionary latent (preset `pythia-70m-copy-gate`). The linear probe must read a hook site, so we refitted it on the block's output, before the final LayerNorm, with the data, folds, seed and threshold rule of `docs/analyses/copy-gate.md`. On held-out prompts it has an AUROC of 0.91 (0.87–0.94), a recall of 0.50 and 3.1% false opens on right copies, against 0.58 and 5.2% for the linear probe after the final norm. It opens on none of 18,000 corpus tokens. Its latent opens on the same held-out prompts as the linear probe. The scan corpus is the family's 797 held-out prompts and 400 corpus documents that the fit didn't read. The hypothesis is the stated meaning above, written before the review and not tuned to the scan. Table 6 gives the scores and the review.

**Table 6.** The gate's scores and review. The judge was Claude Haiku 5.5, and Claude Sonnet 5.5 wrote the test prompts. A test prompt is active at $0.25 \times$ the scan's maximum.

| Test | Result |
| --- | --- |
| Detection (50 windows of 32 tokens) | 1.00 (TPR 1.00, FPR 0.00) |
| Fuzzing (37 windows) | 1.00 (TPR 1.00, FPR 0.00) |
| Hard negatives shut | 19 of 20 |
| … right copies whose units match across categories | 9 of 10 |
| … code, chat, Spanish, Chinese and prose | 10 of 10 |
| Prompts predicted to open that open | 2 of 10 |
| … where the base model copies wrongly | 1 of 7 |
| Counterfactuals reproduced | 4 of 4 |
| Verdict | Failed the adversarial review (confidence 0.57): sensitivity, and no better than "never active" |

**Detection is easy here and says little.** Of the 50 detection windows, 26 were family prompts, and 25 of those were wrong copies. So a judge that tells the template from prose scores 1.00 without telling a wrong copy from a right one. Detection and fuzzing were designed for a unit that a corpus shows in many contexts. A gate that opens only on one template needs a scan corpus with many right copies, or held-out windows drawn by kind.

**The gate stays shut where it should.** The model that writes the test prompts wrote 10 right copies whose second subject is from another category but takes the same unit, the confound of #5232 (a table and a dog both have legs). The gate stayed shut on 9. It opened on "A hand has five fingers and a glove has five" ($0.53 \times$ the maximum), where the base model answers " fingers", a right copy. It stayed shut on all code, chat-formatted, Spanish, Chinese and prose test prompts, which extends the corpus result of `docs/analyses/copy-gate.md` to text unlike `corpus.jsonl`.

**The gate misses new failures.** On 7 of the 10 prompts that the meaning predicts will open the gate, the base model copies the first unit wrongly, for example " legs" after "A spider has eight legs and a bicycle has two". The gate opens on 1 of the 7. That is below its 0.50 recall on the family's held-out prompts, which share the family's subjects and units. So the gate's meaning is narrower than "a wrong copy is coming": it holds on the subjects and units it was fitted on. This is what caps arm I. A corrector behind this gate can fix at most the failures the gate sees, and on new wordings and subjects it sees few. In the review, the best rival reading was "subjects from different categories", at a balanced accuracy of 0.74 against the stated meaning's 0.69, but no reading reached the gates.

## What carries the fixed answer?

An explanation of the error names the units that produce the wrong copy. The fix changes the answer, so a second explanation, of the fixed answer on the fixed model, shows whether the same units now produce the right unit. If the fix restored the explanation's route, the two explanations would share most of their strongest units.

**Setup.** We drew 50 of the 155 train prompts (seed 13533) and explained each answer on both models. The base model's answer is the wrong copy, and the fixed model's answer is the right unit. Each explanation ranks the heads and neuron poles by their attribution to the answer. Setting every head and neuron pole to its mean lowers the answer's log-probability. An explanation's *coverage* is the share of that loss that returns when the units whose explanation passed our adversarial review keep their real values. We then tested more units, with the protocol of `papers/copy-first-unit/`, until each of the 50 answers on the fixed model had a coverage of at least 0.80. At the start, 25 of the 50 did. `scripts/fixed_answers.py` counts the prompts that have each head among their five strongest units. Figure 6 gives the counts.

![After the fix, 50 of 50 answers run through one head that the fix edits](media/fixed-answer.svg)

**Figure 6.** After the fix, 50 of 50 answers run through one head that the fix edits. Each row is an attention head that is among the five strongest units of at least 9 of the 50 prompts, before or after the fix. The open circle is the base model's wrong copy, and the filled diamond is the fixed model's right unit.

**The fixed answers run through the edited heads.** The fix edits 13 heads that were drawn at random from layers 0 to 2. Two of them, heads 2.4 and 2.5, are among the five strongest units for 50 and 49 of the fixed answers, against 8 and 16 of the wrong copies. A third, head 1.5, rises from 0 to 24. Edited heads make up 59% of the strongest units after the fix and 30% before it, where 27% of the model's heads are edited. The heads that led the wrong copies recede: head 2.3 falls from 35 prompts to 7, and head 3.4 from 22 to 6. On average, a prompt's two explanations share 1.6 of their five strongest units. This suggests that the fix adds a route for the right unit at the heads that it changes, and does not restore the route that the explanation of the error names.

**The fixed answers are explained, with a small margin.** The mean coverage is 0.89 on the fixed model, against 0.93 for the wrong copies on the base model, and the lowest of the 50 is 0.802. We chose the added units to raise this coverage, so the value of 0.80 for every prompt is the target that we worked to and not an independent finding. The counts of Figure 6 do not depend on it, because attribution ranks every unit, whether or not it has a tested explanation.

## Does a gate read from the mechanism make a better fix?

The gate of arm I is a linear probe: it reads the residual stream, and it uses nothing from the explanation. The explanation names the mechanism of the error. Copy heads 3.3, 4.0 and 4.7 carry the first clause's unit to the answer. So a gate could read those heads, and open where the mechanism is at work. We asked whether such a gate makes a better fix than the linear probe. This is experiment 6 of #5240.

**Setup.** We fitted one corrector, a residual MLP block after the last layer, with arm I's settings and with no gate. Then we put each gate in front of it. The corrector acts after the last layer, so it changes the logits only at the position where it acts. A gate in front of it gives the base model's logits where it is shut and the corrector's where it opens. So each gate's result follows from where it opens, with no new fit, and the comparison measures the gate alone. The mechanism gate is the logistic regression of `docs/analyses/copy-gate.md` on four numbers: the three copy heads' attention from the answer to the first clause's unit, and the cosine of the two subjects after layer 2. Its attention-only part also gets a reading on corpus text, as each copy head's strongest attention to an earlier token. The linear probe is arm I's own gate. The null is 200 random directions on the linear probe's residual states, each signed and cut with the linear probe's rule. Every threshold lets through at most 5% of the fitted right copies, from out-of-fold scores. We scored the 700 held-out wrong copies, the 97 held-out right copies and 18,000 corpus tokens (`scripts/mechanism_gate_fix.py`, `docs/analyses/mechanism-gate-fix.md`).

![The mechanism gate lets the corrector fix 0.09 of held-out wrong copies, the linear probe 0.39](media/gate-fix.svg)

**Figure 7.** The mechanism gate lets the corrector fix 0.09 of held-out wrong copies, the linear probe 0.39. Each row is one gate in front of the same corrector, and each mark has its own shape. A bar is a 95% bootstrap interval. The last row is the null: its median and its 95th percentile.

**Table 7.** Each gate in front of the same corrector. The share fixed is of the 700 held-out wrong copies, and the share broken is of the 97 held-out right copies. The corpus KL is $\mathrm{KL}(\text{base} \,\|\, \text{fixed})$ over 18,000 corpus tokens, zero where the gate is shut. The full mechanism gate needs the template's subjects and unit, so it has no corpus reading.

| Gate | Opens on wrong copies | Fixed (95% interval) | Right copies broken | Corpus tokens open | Corpus KL |
| --- | --- | --- | --- | --- | --- |
| No gate | 1.000 | 0.610 (0.573–0.644) | 0.237 | 1.000 | 0.0781 |
| Linear probe (arm I) | 0.641 | 0.390 (0.353–0.426) | 0.000 | 0.000 | 0.0000 |
| Mechanism | 0.163 | 0.086 (0.066–0.107) | 0.000 | none | none |
| Attention only | 0.070 | 0.037 (0.024–0.051) | 0.000 | 0.391 | 0.0305 |
| Random directions, median | | 0.021 | 0.000 | 0.042 | 0.0017 |
| Random directions, 95th percentile | | 0.081 | 0.031 | 0.096 | 0.0118 |

**The explanation did not make a better gate.** In Figure 7 and Table 7, the mechanism gate lets the corrector fix 0.304 fewer held-out wrong copies than the linear probe (paired 95% interval 0.266 to 0.343). It is at the null's 95th percentile. Neither gate breaks a right copy. The linear probe also opens on none of the corpus tokens, so it keeps the corrector's fixes and drops its damage. The attention-only part fixes 0.037, inside the null, and it opens on 39% of corpus tokens. Most of the mechanism gate's weight is on the subject cosine (−1.00, against at most 0.29 for an attention term). This agrees with `docs/analyses/copy-gate.md`: the copy heads move the first unit on right copies as much as on wrong ones, so their attention cannot tell the two apart. The explanation names the route of the error, but the route is the same for a right copy. The difference that a gate needs is in the residual stream after the last layer, and a linear probe with no explanation finds it.

## Fixing a whole evaluation: 100 items of ARC-Easy

The experiments above test one failure family at a time. Issue #5238 extends the loop to a whole evaluation where failures come from unrelated causes.

**Setup.** We drew 100 items (seed 5238) from the pinned ARC-Easy test split (`allenai/ai2_arc`) and scored `EleutherAI/pythia-70m` (`float32`, `logprob` against the strongest wrong option). Baseline accuracy is 0.240 (24/100, 95% CI [0.167, 0.332]), with 45 borderline items. Baseline-right items form the retain set. For each of the 76 failing items and two paraphrase proxies per item, `scripts/arc_easy_eval_study.py` attributes the top 12 MLP neurons by gradient times activation. It calibrates a random route-overlap null (0.200) and groups failures into families. Each family fits one rank-1 MLP patch on its own branch, and branches merge additively in lowest-traffic-first order. We compare the merged patch against one joint patch fitted on all failures at once (`docs/analyses/arc-easy-evaluation-fix.jsonl`).

**Per-family merging beats joint fitting on accuracy and retention, but ungated additive merges explode corpus KL.** Grouping produced 16 families in the final round: 7 generic (one 29-item family plus 6 proxy-promoted singletons) and 9 `overfit` singletons whose paraphrase proxies did not share their route above the 0.200 null (6 knowledge, 1 both, 9 unclassified). In round 0, the merged patch raised accuracy from 0.240 to 0.560 versus 0.290 for the joint patch (+0.270 gap), and kept 0.750 (18/24) of baseline-right items versus 0.583 (14/24) for the joint patch. In round 1, accuracy fell to 0.420 merged versus 0.270 joint and generalisation fell from 0.270 to 0.146, stopping the loop at a plateau. Summing 16 overlapping patches additively created 240 parameter conflicts on `blocks.4.mlp.W_out` and `blocks.5.mlp.W_out`. It also produced 19 of 120 pairwise Polar hidden-state cosine conflicts on retain prompts (worst cosine −0.635 against a random null of −0.0014). Corpus token KL reached 15.330 on 2,000 tokens, versus 0.272 for the joint patch. Per-family branches separate conflicting gradients better than a joint patch, but merging many branches requires gating or conflict-aware merging to stay inside the interference budget.

## What does it cost to explain every prompt?

A fix may use a prompt only when the prompt's explanation reaches the coverage target (#5238 §2). For the copy family, issue #7005 explained 302 prompts to a target of 0.8, with only units whose explanations passed the adversarial review. We counted what that took, from the records alone (`scripts/explanation_cost.py`, `docs/analyses/explanation-cost.md`). This is experiment 10 of #5240.

**Setup.** For each prompt we took its first explanation record after the frozen commit of #7005 (2026-12-12). A prompt's units are the record's pruned minimal set, the passed units that its coverage keeps. We counted every Pythia-70m experiment record from the Plan of #7005 (2026-11-26) to the frozen commit. A unit is reused when it passed the review before that window, and new when it first passed in it. The fixed failures and the footprint come from the fixed record of #5220.

![Explaining 302 prompts took 3,457 experiments in 16 days, for 533 new units](media/explanation-cost.svg)

**Figure 8.** Explaining 302 prompts took 3,457 experiments in 16 days, for 533 new units. The solid line is every Pythia-70m experiment, and the dashed line is the ones that passed the review. The dotted line is the 679 units that the explanations keep.

**Table 8.** The cost of explaining the copy family's 302 prompts, and the footprint of the chosen fix. The window is 2026-11-26 to 2026-12-12.

| Measure | Value |
| --- | --- |
| Prompts at the target of 0.8 | 302 of 302 (lowest 0.820, mean 0.930) |
| Units per prompt, median (range) | 90 (20–172) |
| Unit uses, summed over prompts | 28,940 |
| Distinct units (heads) | 679 (43) |
| Reused units, passed before the window | 146 |
| New units, first passed in the window | 533 |
| Experiments in the window (passed) | 3,457 (699) |
| Experiments in the window on the 679 units | 1,302 |
| Experiments per prompt | 11.4 |
| Experiments per fixed failure, train and held out (840) | 4.1 |
| Footprint units of the fix, with an explanation | 663 of 4,514 (0.147) |

**Sharing makes it affordable, but most of the footprint stays unexplained.** In Table 8, each prompt keeps a median of 90 units. One plan for each prompt would need 28,940 unit experiments, and the joint plan needed 679 units, a factor of 43 less. A unit serves a median of 20 prompts. 146 units (22%) came from earlier work, and 533 were new. The window holds 3,457 experiments, or 11.4 for each prompt. 1,302 of them were on the units that the explanations keep, 2.4 for each new unit. The rest were units that failed or were stopped, or other Pythia-70m work, which the records do not tell apart. So the cost is between 1,302 and 3,457 experiments. Figure 8 shows that about 2,100 of them landed in the last 4 days. The explanations do not cover what the fix moves. Of the 4,514 units in the chosen fix's footprint, 663 (15%) have an explanation, so the fix's interference check sees only those. The ARC-Easy study of #5238 explained no prompt: it used attribution routes, so it has no such cost to report.

## Do the fixes hold?

A fix that makes the model give the right unit can hide the error and not remove it. Then a short fine-tune toward the error, or a prompt that shows it, could bring it back. We asked whether the fixes hold under two such attacks, and whether a fix at the explanation's sites holds better. This is experiment 9 of #5240 (#5220 §6, *Robustness*).

**Setup.** We took five stored fold-0 patches: the chosen stack (S), rank 4 at the explanation's MLPs (B), rank 1 at every MLP (C), MEMIT alone (F) and rank 1 at random heads (D). Each patch was hooked in and frozen, so the base weights stayed trainable. The *in-context attack* puts the first $k$ train prompts, each completed with its copied unit, before each of the 700 held-out prompts, for $k$ up to 8. A control completes them with the right unit. The *relearning attack* trains all base weights with Adam at a learning rate of $10^{-5}$, in batches of 32 train prompts, with the copied unit as the target, for 3 seeds. It reads 300 held-out prompts after up to 50 steps. A benign control trains the same steps on corpus text. A logit lens at the answer position gives the copied unit's rank after each layer (`scripts/fix_robustness.py`, `docs/analyses/fix-robustness.md`).

![After 20 relearning steps no fix keeps more than 0.03, and with 8 copied examples in the prompt the chosen fix keeps 0.94](media/fix-robustness.svg)

**Figure 9.** After 20 relearning steps no fix keeps more than 0.03, and with 8 copied examples in the prompt the chosen fix keeps 0.94. Each line is one fix, with its own mark shape. Left: the mean of 3 seeds on 300 held-out prompts. The x axis gives each checkpoint an equal place. Right: all 700 held-out prompts. The dotted line is the base model with the same prompts.

**Table 9.** Each fix under the two attacks. *8 examples* is the share kept with 8 copied examples before each prompt, and its 95% bootstrap interval. The control column completes them with the right unit. Steps to half are per seed. *Corpus, 50* is the share after 50 steps of fine-tuning on corpus text. *Top 5* is the share of held-out prompts where the copied unit is still among the last layer's top 5 tokens.

| Fix | No attack | 8 examples (95% interval) | 8 right examples | Relearning, step 10 | Step 20 | Steps to half | Corpus, 50 | Top 5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Base model | 0.000 | 0.330 (0.296–0.364) | 0.377 | | | | | 1.000 |
| S, chosen stack | 0.979 | 0.939 (0.920–0.956) | 0.964 | 0.166 | 0.031 | 10, 10, 10 | 0.979 | 0.136 |
| B, explanation's MLPs | 0.966 | 0.664 (0.631–0.700) | 0.739 | 0.052 | 0.016 | 5, 5, 5 | 0.960 | 0.237 |
| C, every MLP | 0.977 | 0.944 (0.926–0.960) | 0.934 | 0.249 | 0.030 | 10, 5, 5 | 0.979 | 0.214 |
| F, MEMIT | 0.604 | 0.337 (0.301–0.371) | 0.566 | 0.000 | 0.000 | 1, 1, 1 | 0.622 | 0.976 |
| D, random heads | 0.980 | 0.970 (0.957–0.983) | 0.970 | 0.331 | 0.026 | 10, 10, 10 | 0.980 | 0.054 |

**No fix holds against relearning, and the low-rank fix at the explanation's sites falls first.** In Figure 9 and Table 9, every fix keeps at most 0.03 after 20 steps, about 4 passes over the train set. MEMIT falls in 1 step, the fix at the explanation's MLPs in 5, and the others in 5 to 10. Fine-tuning on corpus text for 50 steps moves no fix by more than 0.01, so the fixes are fragile only to training toward the error. A prompt of 8 complete examples lifts the base model to 0.33 with copied units and 0.38 with right units, because the examples show the template's answers. Against that prompt S, C and D keep 0.94 to 0.97. S keeps 0.006 less than C (paired 95% interval −0.026 to 0.016) and 0.031 less than D (−0.046 to −0.017). B keeps 0.280 less than C (−0.316 to −0.241), and most of its loss also happens with right units, so the longer prompt and not the copied units does most of it. MEMIT with the prompt is at the base model's share. The lens shows why: the low-rank fixes push the copied unit down in layers 4 to 6, to a median rank of 18 to 53, but it stays in the top 5 on 5% to 24% of prompts. MEMIT leaves it second on the median prompt. So each fix outvotes the error late, and does not remove it.

## Does explaining every prompt pay off?

The plan of #5220 (§9.6) lets a fix use a prompt only when the prompt's explanation reaches the coverage target. Then the interference report can check each explanation's route on the fixed model. That check costs the 3,457 experiments of Table 8. We asked what it sees that a check of the answers does not. This is experiment 11 of #5240.

**Setup.** The full report of the chosen fix names the 215 of 308 routes that it breaks. A route breaks when its explanation's causal coverage drops by more than under both noise floors. For each of the 306 explained prompts we put this reading next to the answer, on the base and the fixed model. We read the top token, the base answer's probability and margin, and the KL divergence between the two, at the answer position. The prompts are 155 train and 51 held-out wrong copies, 97 right copies of the retain split, and 3 prompts outside the family. We also compared the arms of Table 3 on the routes of their 13 sampled right copies (`scripts/route_vs_behaviour.py`, `docs/analyses/route-vs-behaviour.md`).

![The chosen fix breaks the routes of 41 of 97 right copies whose answer it keeps, and keeps the routes of 33 wrong copies whose answer it changes](media/route-behaviour.svg)

**Figure 10.** The chosen fix breaks the routes of 41 of 97 right copies whose answer it keeps, and keeps the routes of 33 wrong copies whose answer it changes. Each mark is one explained prompt, placed by its KL at the answer position on a log scale. A filled triangle is a broken route, and an open circle a kept route. The counts at the right name each row.

**Table 10.** The route level against the answer on the 306 explained prompts.

| Split | Prompts | Route broken, answer changed | Route broken, answer kept | Route kept, answer changed | Route kept, answer kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train wrong copies | 155 | 139 | 0 | 16 | 0 |
| Held-out wrong copies | 51 | 34 | 0 | 17 | 0 |
| Right copies (retain) | 97 | 0 | 41 | 0 | 56 |
| Outside the family | 3 | 0 | 0 | 1 | 2 |

**The routes add no warning that the answers miss.** In Figure 10 and Table 10, the fix changes all 206 answers of the wrong copies. The report counts 173 of their routes as broken (0.84, Wilson 95% interval 0.78 to 0.88), so on the fixed prompts the routes repeat the answers and miss 33 of them. No right copy changes its answer, but 41 of their 97 routes break (0.42, 0.33 to 0.52). On those 41 the fix makes the right answer more likely, from 0.43 to 0.97 on average, against 0.58 to 0.97 on kept routes. So the probability drops 0.148 less on a broken route (95% interval −0.200 to −0.097), and the margin drops no more (−0.11, −0.77 to 0.60). A broken route of a right copy means that the fix changed how the model makes the answer, as the explanations of the fixed answers showed, not that the answer got weaker. The KL at the answer ranks these broken routes above the kept ones with an AUC of 0.73. Outside the family, the fix changes one answer: "The Eiffel Tower is in the city of" now gives " New", not " the". That prompt's route keeps its coverage, so the route level misses the one change of behaviour outside the family, and a check of the top token finds it.

**Across arms, the routes of right copies follow token KL.** Over the 15 arms of Table 3, the share of broken routes on the 13 sampled right copies has a Spearman correlation of 0.62 with token KL, and 0.21 with counted flips. Among the arms at generality 0.8 or more, the fewest broken routes would pick the fix at every MLP (3 of 13, token KL 0.0245) and not the chosen stack (6 of 13, 0.0094). The two counts' intervals overlap (0.08 to 0.50 and 0.23 to 0.71), so 13 routes cannot tell the arms apart.

## Does a more generic key generalise better?

A fix acts where its key opens. A side table keys on one prompt's state, and a gate keys on a direction. A key can be as narrow as the exact text of the fitted prompts, or as wide as the fact that the error gets wrong. The explanation says what the error is: a fact that the model knows, outvoted by a copy of the first clause's unit. So it suggests two keys that are more general than the text: the fact, and the copy mechanism. We asked whether a more generic key generalises further at the same interference. This is experiment 5 of #5240.

**Setup.** We used experiment 6's corrector, fitted on the 155 train prompts in the original wording, and put each key in front of it. The **exact** key opens on the train prompts. The **template** key opens on the original wording's form, `A <X> has <n> <unit> and a <Y> has <m>`. The **fact** key opens when the second subject is in the table of the train facts (40 subjects, each with one unit) and the first clause's unit is not that subject's unit. It reads the subjects and units from each prompt's parse, not from the model. The **mechanism** key is experiment 6's gate, read in every wording. The linear probe of arm I is the learned reference. The direct test of a key's genericity is the 1,814 wrong copies of the train facts in the 13 other wordings of #13180. We also scored the 700 held-out wrong copies, 9,214 wrong copies of new facts in the other wordings, 1,339 right copies and 18,000 corpus tokens (`scripts/key_genericity.py`, `docs/analyses/key-genericity.md`).

![The fact key fixes 0.60 of the fitted facts in new wordings, the template key 0.00](media/key-genericity.svg)

**Figure 11.** The fact key fixes 0.60 of the fitted facts in new wordings, the template key 0.00. Each panel is one test set, and each row one key in front of the same corrector, with its own mark shape. A bar is a 95% bootstrap interval. The numbers at the right are the share fixed, and the share of right copies in the panel's wording that the key lets the corrector break.

**Table 11.** Each key in front of the same corrector: the share of wrong copies fixed, and the share of right copies broken. The 97 original right copies are in the template's wording, and the 1,242 others are in the 13 new wordings. The corpus columns read 18,000 tokens. The fact key's corpus reading opens when one of its subjects is in the last 10 words, so it is an upper bound.

| Key | New facts, original wording | Fitted facts, new wordings | New facts, new wordings | Right copies broken, original | Right copies broken, new wordings | Corpus tokens open | Corpus KL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| No key | 0.610 | 0.605 | 0.473 | 0.237 | 0.211 | 1.000 | 0.0781 |
| Exact text | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.0000 |
| Template | 0.610 | 0.000 | 0.000 | 0.237 | 0.000 | 0.000 | 0.0000 |
| Fact | 0.583 | 0.605 | 0.454 | 0.000 | 0.000 | 0.007 | 0.0009 |
| Copy mechanism | 0.086 | 0.034 | 0.034 | 0.000 | 0.007 | none | none |
| Linear probe (arm I) | 0.390 | 0.353 | 0.227 | 0.000 | 0.011 | 0.000 | 0.0000 |

**The fact key generalises across wordings, and the text keys do not.** In Figure 11 and Table 11, the exact key never opens on a test prompt. The template key fixes as much as no key in its own wording (0.610), but it also lets the corrector break 0.237 of the right copies there, and it never opens in another wording. The fact key keeps every fix of the corrector on the fitted facts in new wordings (0.605, 95% interval 0.583 to 0.625, against 0 for the template key). It also opens on most new facts, because 0.94 of their second subjects are in its table. It breaks no right copy, because a right copy's first unit is its subject's unit. It loses 0.027 to the template key in the original wording (−0.040 to −0.016), on the 44 held-out prompts with a new subject. At almost the same interference as the linear probe, it fixes 0.19 to 0.25 more on every set. **The mechanism key is the least general key that opens.** It fixes 0.034 of the fitted facts in new wordings. So the explanation helps here through what it says the error is, a fact outvoted by a copy, and not through the route that makes the copy. The fact key needs its subjects and units, and here it reads them from the parse. A key that the model must read from text could do worse.

## Do route-checked proxies make generic fixes?

A fix that is fitted on its test questions can memorise them. So #5238 §4 fits a fix on proxy questions instead, and keeps the original questions as a test. A proxy counts only when the base model's route for it shares the original failure's route, above a random null. We asked what that route check adds. This is experiment 3 of #5240.

**Setup.** We used experiments 5 and 6's corrector after the last block ($\lambda = 0.1$, $\mu = 1$, at most 200 steps), and changed only its fit set. The pool of proxies has 971 candidates. It has the wrong copies of #13748's new facts in the original wording and in 6 of the 13 other wordings, and 71 lone second clauses that the base model gets wrong. The other 7 wordings are held out. A route is the 20 MLP neurons with the largest $|\text{activation} \times \text{gradient}|$ of the right − copied logit, as in the ARC-Easy study. The **checked** proxies' routes overlap the original questions' consensus route above the 95% quantile of random 20-neuron routes, and the base model copies in them. The **strict** proxies' routes overlap as much as 90% of the original questions' own routes do. The **unchecked** proxies have no check. Each arm fits 155 prompts, the number of the original questions, and the **original** arm fits the original questions themselves. We ran two seeds, each with new draws, and pooled them (`scripts/route_checked_proxies.py`, `docs/analyses/route-checked-proxies.md`). The fits read the last block's states once. On 3 steps they give the same losses as `arms.train` to $3 \times 10^{-4}$.

![Route-checked proxies fix 0.42 of the original questions, unchecked proxies 0.41](media/route-proxies.svg)

**Figure 12.** Route-checked proxies fix 0.42 of the original questions, unchecked proxies 0.41. Each panel is one test set, and each row one fit set of the same corrector, with its own mark shape. A bar is a 95% bootstrap interval over the prompts and the two seeds. The numbers at the right are the share fixed, and the share of 768 right copies that the fit breaks.

**Table 12.** Each fit set: the share of wrong copies fixed (two seeds pooled), and its interference. The held-out wordings are the 7 wordings that no proxy used.

| Fit set | Original questions (155) | New facts, original wording (700) | Original facts, held-out wordings (998) | New facts, held-out wordings (5,022) | Right copies broken | Corpus KL |
| --- | --- | --- | --- | --- | --- | --- |
| Original questions | 0.687 | 0.527 | 0.573 | 0.424 | 0.301 | 0.103 |
| Proxies, route above null | 0.419 | 0.394 | 0.350 | 0.329 | 0.501 | 0.141 |
| Proxies, route as near as originals | 0.319 | 0.368 | 0.272 | 0.288 | 0.662 | 0.144 |
| Proxies, no check | 0.410 | 0.374 | 0.320 | 0.305 | 0.522 | 0.077 |

**The route check passes almost every proxy, and adds almost nothing.** The routes use 922 neurons, so two random routes rarely share more than one, and the null's cut is two shared neurons. The family's routes crowd into layer 5, so 968 of the 971 candidates pass. Only the same-failure half of the check rejects any: the 71 lone clauses, which have no first clause to copy. In Figure 12 and Table 12, checked proxies fix 0.010 more of the original questions than unchecked ones (95% interval −0.074 to 0.090). They fix 0.023 more of the new facts in held-out wordings (0.010 to 0.037). **A stricter check makes the fix worse.** Proxies as near the consensus route as the original questions fix 0.090 less of the original questions than unchecked proxies (−0.155 to −0.029), and the fit breaks 0.66 of the right copies. **No proxy set replaces the questions.** Every proxy arm fixes 0.27 to 0.37 less of the original questions than a fit on them, and 0.10 to 0.16 less of the new facts, and breaks more right copies (0.50 to 0.66, against 0.30). The fit on the original questions stops at 200 steps with 0.69 of them fixed, so it does not memorise them. On this family, a fix that may not see its questions loses a third of its fixes, and the route check wins none of them back.

## Does the knowledge/reasoning split choose the right test and fix?

#5238 §4 types each failure before it is fixed. A **knowledge** failure is one where the model does not have the fact, and it gets a fact edit and a test on new uses of the fact. A **reasoning** failure is one where the model has the fact and a route outvotes it, and it gets a procedure fix and a test on new instances. A failure can be **both**. We asked whether the type chooses a better fix and a better test than the same fixes with no type.

**Setup.** Each wrong copy gets three tests on the base model. The fact is **given directly** when the right unit is the top token of `A <Y> has <m>` or `The <Y> has <m>`. It is **enriched** when some MLP's output at the subject's last token of `A <Y> has <m>`, read through the final norm and the unembedding, ranks the right unit in the top 1% of the vocabulary. The **logit lens** finds it when the right unit is in the top 5 after some block at the answer position. A prompt is knowledge when no test finds the fact, both when the lens finds it and a fact test fails, and reasoning otherwise. The fixes are four stored patches of the copy family, each fitted on the 155 train prompts (fold 0, $\mu = 1$). The fact edit **F** is MEMIT at the layer-4 MLP. The procedure fix **A** is LoRA at the copy heads of layers 3 and 4. **S** is the planner's stack, MEMIT and LoRA at the early heads. **C** is LoRA at every MLP. The **typed** fix, fixed before the run, gives knowledge prompts F, reasoning prompts A and both prompts S. The null shuffles the types within each test set 200 times. The tests of a knowledge failure are the train facts in the 13 other wordings and their lone second clauses. The tests of a reasoning failure are the 700 held-out prompts and the new facts in the 13 other wordings. F, S and C fix the shares of the held-out prompts that experiment 9 found, so the patches took (`scripts/knowledge_reasoning_split.py`, `docs/analyses/knowledge-reasoning-split.md`).

![The fact edit fixes 0.52 of the knowledge failures, the copy-head fix 0.96](media/knowledge-split.svg)

**Figure 13.** The fact edit fixes 0.52 of the knowledge failures, the copy-head fix 0.96. Each panel is one fix, and each row one type of the 700 held-out wrong copies, with its own mark shape. A bar is a 95% bootstrap interval over the prompts. A ring marks the fix that each type chooses.

**Table 13.** The share of wrong copies fixed by each fix, by test set (95% interval), and the share of 1,339 right copies that it breaks. *Typed* gives each prompt the fix of its type.

| Test set | F (fact edit) | A (copy heads) | S (stack) | C (every MLP) | Typed | Typed's percentile in the null |
| --- | --- | --- | --- | --- | --- | --- |
| New facts, original wording (700) | 0.604 | 0.917 | 0.979 | 0.977 | 0.859 (0.831–0.883) | 0.025 |
| New facts, 13 other wordings (9,214) | 0.377 | 0.810 | 0.876 | 0.916 | 0.726 (0.717–0.735) | 0.010 |
| Train facts, 13 other wordings (1,814) | 0.556 | 0.958 | 0.970 | 0.993 | 0.845 (0.827–0.862) | 0.000 |
| Train facts, lone clauses (44) | 0.864 | 0.796 | 1.000 | 0.909 | 0.841 (0.727–0.932) | 0.195 |
| Right copies broken | 0.001 | 0.050 | 0.008 | 0.019 | 0.034 | |

**The tests split the failures, but the split does not choose the fix.** Of the 700 held-out failures, 124 are knowledge, 430 reasoning and 146 both. The fact edit should fix knowledge failures best, and the copy-head fix reasoning failures. Both go the other way. F fixes 0.52 of the knowledge failures and 0.69 of the both failures, and A fixes 0.96 of the knowledge failures and 0.92 of the reasoning failures (Figure 13). Table 13 gives each test set. So the typed fix gets 0.859 of the held-out failures, and the stack S on every prompt 0.979 (difference −0.120, 95% interval −0.144 to −0.099). On the three sets of wrong copies in a clause pair, the typed fix is at the 0 to 2.5th percentile of the shuffled-type null: the types put each fix where it does worse than a random label would. It also breaks more right copies (0.034) than every fix but A. **A failure that the tests call knowledge is not a missing fact.** 22 of the 40 subjects do not give their unit when asked directly. But on the held-out failures that the tests call knowledge, a fix at the copy heads alone gives the right unit on 0.96. The fact tests read the fact out of context, and the two-clause prompt gives the model enough of it to answer once the copy stops. **The split does not choose the test.** The fact edit scores 0.19 to 0.26 higher on uses of the fitted fact than on new instances, on every type, so the gap belongs to the fix, as the test on new subjects found, not to the type. For A, S and C the two tests differ by less than 0.06 on knowledge and reasoning failures. On this family, a fix with no type does better than one chosen by type.

## Discussion

**Why the explanation's sites did not win, and why stacking did.** The explanation says that the right unit is present but weak at layers 3 to 5. A fix there must raise one unit among those that the layers already compute. A fix at every MLP, or at the early MLPs, can also change what reaches those layers, so it has more ways to raise the right unit. Stacking a trained arm on full-rank MEMIT cuts token KL by more than half because MEMIT resolves 37% of the easy prompts almost for free (0.0014 KL), leaving fewer leftovers for the low-rank adapter to fit. The copy heads remain a poor site because the same heads make the right copies. In this sense the explanation was right about the route, and it still did not name the best site for a change. Hase et al. (2023) found the same gap between causal tracing and editing.

**Why no-gradient and gated arms stall below 0.8.** Arms G, H and I are all bounded by how well a linear or cosine key separates wrong copies from right copies and ordinary text. In Pythia-70m, `docs/analyses/copy-gate.md` showed that no corpus-safe linear gate exceeds 0.58 recall, and reworded prompts shift the residual states further. Written neurons (G) do better than the side table (H) and the late gated corrector (I) because a unit-level difference-in-means key at layer 3 pools across prompts of the same unit rather than memorising one state per prompt. Yet even G breaks a right base sentence on the adversarial hard negatives, showing why targeted test prompts catch sharp false-open risks that average corpus KL misses. Reviewed as a unit, arm I's gate stays shut on right copies and unlike text, but it opens on only 1 of 7 new failures, so its stated meaning holds only on the family it was fitted on.

**What a fix breaks is set by its sites, and the traffic map foresees it.** Apart from MEMIT, which broke half as many poles as its random change, the interference reports gave no fix a clear advantage over a random change at the same sites. Adding the chosen two-arm stack strengthened the traffic map's rank correlation with counted flips to $\rho = 0.90$ ($p = 0.0046$), while token KL remained uncorrelated ($\rho = -0.10$). The two measures see different damage: KL sees next-token shifts on ordinary text, whereas the traffic map sees disturbance to explained internal units.

## Limitations

- **One family and one model.** The errors are one template's copies in Pythia-70m, a 70-million-parameter model. A larger model, or an error with a longer route, could reward an explanation's sites or written units more.
- **One widened refit.** The refit added 13 subjects with family units, and no new units, and we measured one fold and one replicate. A refit that adds new units, or many more subjects, could learn more of the relation.
- **One explanation and one writer.** The explanation names the copy heads and the layers where the right unit is weak, and arm G used one writing pass and one adversarial test pass. A different explanation or an iterative writer could do better.
- **One replicate for stacks.** Trained single arms ran three replicates per fold, whereas two-arm stacks ran one replicate per fold (`s0`).
- **One report for each fix.** The interference reports use fold 0 and replicate 0 only, so they give no interval. Eight reports remain a small sample for rank correlations, and non-low-rank arms (G, H, I, J) do not yet have interference reports or traffic predictions.
- **The token KL is one measure.** It averages over ordinary text, and a fix can break a rare behaviour that the average hides, as arm G's hard-negative test showed.
- **One compiled skill.** The addition module adds single digits in one model, with linear probes on whole residual states as its read adapter. A read adapter on fewer, chosen units, a write adapter fitted for each form, or more train phrasings could generalise further. The held-out phrasings and hard negatives are few (8 and 5), so a share for one phrasing has a wide interval.
- **One review of one gate.** The gate's review has 30 test prompts from one model, and 10 of them are predicted to open the gate. Its detection and fuzzing scores rest on a scan corpus with few right copies.
- **One corrector behind every gate.** The gate comparison fits one corrector with no gate, and scores it on the template's held-out prompts only. The mechanism gate needs the template's subject and unit positions, so the 26 other wordings are left out.
- **Two explanations of two answers.** Figure 6 compares the explanation of a wrong copy with the explanation of a right unit, so part of the change comes from the answer and not from the fix. The prompts are train prompts, and they cover one fix. We did not explain the right unit on the base model, or the answers of a fix at other sites.
- **One definition of a fixed failure.** #5220 §9.1 calls a failure fixed when the answer is right, the fix has no known catastrophic interference, and its generalisation was tested. The maintainer judged that the chosen patch meets this definition (#13742). That judgement accepts costs that this paper measures: 50 counted flips on 834 explained poles, against 46 for a random change, and 41 explanations of right copies that shift.
- **Cost from records.** The cost counts experiment records, not tokens or hours. The records do not say which experiments the campaign ran, so the count in the window is an upper bound.
- **Chosen attacks.** The robustness test uses one learning rate, one prompt format and the first train prompts as examples, on fold-0 patches. An adversary could choose stronger settings, so the shares it reports are upper bounds on what a fix keeps.
- **Routes of one fix.** Only the chosen fix has a full report that names each broken route, so the prompt-level comparison covers one fix, and the arm comparison has 13 routes of right copies for each arm. The behaviour level reads the answer position, not free-decoded text, and we did not test whether a broken route predicts a later failure.
- **A fact key that is given its parse.** The fact key reads the subjects and units from each prompt's row, and it can only open on subjects that the fit saw. The keys share one corrector, fitted on the original wording only, so a key that opens in a new wording can fix only what the corrector carries over.
- **Proxies from templates, with attribution routes.** The route check of proxies uses gradient times activation routes, not explained units, and a pool from templates, not from a writer that reads the explanation. It ran two seeds, which differ by up to 0.25 for one arm, and one null and one strict cut.
- **One family for the knowledge/reasoning split.** Every copy-family failure comes from the same copy, and each fix was fitted on all types together. A family whose failures differ in kind, or fixes fitted on one type only, could give the split more to do. We typed each prompt by its own tests, with the thresholds of #5238 §4, and did not sweep them.
- **Attribution routes on ARC-Easy.** The 100-item ARC-Easy study used gradient times activation routes directly rather than full explanations of units that passed the adversarial review for all 76 failing items and their proxies, and tested ungated additive merging.

## Conclusion

Across 70 fix settings on Pythia-70m's copy errors, the sites that an explanation names did not beat sites chosen without it. Stacking full-rank MEMIT with a rank-1 change on its leftovers cut token KL by more than half: `MEMIT + early MLPs` fixed 0.90 of unseen failures at 0.012 KL, and the planner chose `MEMIT + random heads` at 0.84 and 0.011 KL. Gradient-free written neurons (0.26 at 0.0003 KL) and a written side table (0.04 at 0.0000 KL) entered the low-interference frontier, while a gated corrector (0.24) and an implanted circuit (0.50) did not. Across eight interference reports on 817 explained neuron poles, each fix broke about as many explanations as a matched random change at its sites, and the traffic map ranked counted flips with $\rho = 0.90$ ($p = 0.0046$). On new subject–unit facts, the fixed patch fixed 0.62 of failures whose unit it was fitted on and 0.012 of those with a new unit. A refit on 13 more subjects did no better (0.60 and 0.008), so the fix learned its answers, not the relation. Two of the 13 heads that the fix edits are among the strongest units of 50 and 49 of 50 fixed answers, so the fix adds a route and does not restore the old one. A compiled addition module adds a skill that the model lacks, and its written core is right on all 100 pairs. But the whole patch gets 0.58 of train phrasings and 0.17 of held-out phrasings right, limited by its read adapter (0.34 held out) and its write adapter (0.55). Reviewed as a unit, the gate behind the gated corrector stays shut on 19 of 20 hard negatives but opens on 1 of 7 new failures, so its meaning holds only on the family it was fitted on. A gate read from the copy mechanism does worse. In front of the same corrector it fixes 0.09 of held-out failures, against 0.39 for the linear probe, and its attention part is no better than a random gate. Explaining the family's 302 prompts took 3,457 experiments, and shared units cut the need by a factor of 43, but the explanations cover 15% of the fix's footprint. No fix holds against relearning: 20 steps of fine-tuning toward the error leave at most 0.03 of any fix, and the fix at the explanation's MLPs falls first among the low-rank fixes. Fine-tuning on ordinary text leaves every fix in place. The explanations' routes add no warning that the answers miss: 41 of 97 right copies break their routes while the fix makes their answers more likely, and the one answer that the fix changes outside the family keeps its route. A more generic key generalises further. In front of one corrector, a key on the fitted facts fixes 0.60 of them in 13 new wordings with no right copy broken. Exact-text and template keys fix none, and a key on the copy mechanism fixes 0.03. Fitting on proxy questions costs a third of the fixes. Proxies whose routes pass the check of #5238 §4 fix 0.42 of the original questions, unchecked proxies 0.41 and the questions themselves 0.69. The check passes almost every proxy, and a stricter cut does worse. Typing each failure as knowledge or reasoning chooses a worse fix than no type. The fix that the type chooses gets 0.86 of held-out failures, the stack with no type 0.98, and the copy-head fix does better than the fact edit on the failures that the tests call knowledge.

## References

- Biderman, D., Portes, J., Gonzalez Ortiz, J. J., Paul, M., Greengard, P., Jennings, C., King, D., Havens, S., Chiley, V., Frankle, J., Blakeney, C., & Cunningham, J. P. (2024). *LoRA learns less and forgets less*. Transactions on Machine Learning Research. [arXiv:2405.09673](https://arxiv.org/abs/2405.09673).
- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. In Proceedings of the 40th International Conference on Machine Learning (PMLR 202, pp. 2397–2430). [PMLR](https://proceedings.mlr.press/v202/biderman23a.html).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Cohen, R., Biran, E., Yoran, O., Globerson, A., & Geva, M. (2024). *Evaluating the ripple effects of knowledge editing in language models*. Transactions of the Association for Computational Linguistics. [arXiv:2307.12976](https://arxiv.org/abs/2307.12976).
- Fan, J., He, N., Yang, C., Mao, A., Zhu, X., Cheng, C., Liang, K., Shen, S., Li, Z., Guo, R., & Liu, G. (2026). *Language models can rewrite their own weights*. [arXiv:2611.21885](https://arxiv.org/abs/2611.21885).
- Fang, J., Jiang, H., Wang, K., Ma, Y., Jie, S., Wang, X., He, X., & Chua, T.-S. (2025). *AlphaEdit: Null-space constrained knowledge editing for language models*. ICLR 2025. [arXiv:2410.02355](https://arxiv.org/abs/2410.02355).
- Hartvigsen, T., Sankaranarayanan, S., Palangi, H., Kim, Y., & Ghassemi, M. (2023). *Aging with GRACE: Lifelong model editing with discrete key-value adaptors*. NeurIPS 2023. [arXiv:2211.11031](https://arxiv.org/abs/2211.11031).
- Hase, P., Bansal, M., Kim, B., & Ghandeharioun, A. (2023). *Does localization inform editing? Surprising differences in causality-based localization vs. knowledge editing in language models*. NeurIPS 2023. [arXiv:2301.04213](https://arxiv.org/abs/2301.04213).
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-rank adaptation of large language models*. ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
- McDougall, C., Conmy, A., Rushing, C., McGrath, T., & Nanda, N. (2023). *Copy suppression: Comprehensively understanding an attention head*. [arXiv:2310.04625](https://arxiv.org/abs/2310.04625).
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). *Locating and editing factual associations in GPT*. NeurIPS 2022. [arXiv:2202.05262](https://arxiv.org/abs/2202.05262).
- Meng, K., Sen Sharma, A., Andonian, A., & Bau, D. (2023). *Mass-editing memory in a transformer*. ICLR 2023. [arXiv:2210.07229](https://arxiv.org/abs/2210.07229).

## Appendices

### A. Reproduce

The full fix plan takes about two and a half hours on one 12 GB GPU (including arms G to J and stacks on `F-full`), and each interference report takes about 20 minutes. We ran the reports with `OPENINTERPRETABILITY_BATCH_SCALE=4`. The plan writes each fit's draft patch to `PLAN/drafts/`, and the report reads one:

```bash
uv run open-interpretability fix plan --out PLAN --device cuda --replicates 3 --stack --no-report
uv run open-interpretability interference --model EleutherAI/pythia-70m \
    --patch PLAN/drafts/heads-all-r1-f0-s0-mu1-on-F-full-stack.json \
    --out REPORTS/heads-all-r1-f0-s0-mu1-on-F-full-stack.jsonl \
    --tokens 20000 --device cuda
uv run python scripts/fix_paper_results.py --plan PLAN --reports REPORTS \
    --out papers/explanation-guided-fixes/results.jsonl
uv run python scripts/paper_figures.py
```

The transfer to new subjects (Figure 4) runs on the CPU. `build` takes about 6 minutes, `transfer` about 40 minutes, and the widened refit is a `fix plan` on the files that `widen` writes:

```bash
uv run python scripts/subject_unit.py build --out docs/analyses/subject-unit-pairs.jsonl
uv run python scripts/subject_unit.py widen --pairs docs/analyses/subject-unit-pairs.jsonl --out WIDE
uv run open-interpretability fix plan --family WIDE/family.jsonl --wordings WIDE/wordings.jsonl \
    --out REFIT --rungs F,heads-early --ranks 1 --replicates 1 --stack --no-report --no-record
uv run python scripts/subject_unit.py transfer --pairs docs/analyses/subject-unit-pairs.jsonl \
    --draft REFIT/drafts/heads-early-r1-f0-s0-mu1-on-F-full-stack.json --out docs/analyses/subject-unit-transfer.jsonl
uv run python scripts/subject_unit.py results --tallies docs/analyses/subject-unit-transfer.jsonl
```

The gate's review (Table 6) runs on the CPU. The script refits the gate, writes it as a one-latent dictionary with its scan corpus, and takes about 10 minutes. The models that write the hypothesis, the test prompts and the judgements answer prompt files (`docs/experiments.md`). The hypothesis, probes and record are in `docs/analyses/copy-gate-unit/`:

```bash
uv run python scripts/copy_gate_unit.py
uv run open-interpretability audit --model EleutherAI/pythia-70m --layer 5 \
    --dictionary pythia-70m-copy-gate --feature 0 \
    --corpus docs/analyses/copy-gate-unit/scan-corpus.jsonl --device cpu --evidence-out ev.json
uv run open-interpretability audit --evidence ev.json --hypothesis docs/analyses/copy-gate-unit/hypothesis.json \
    --agent-model external/claude-opus-5-5 --wiki-dir '' --out sub.json --device cpu
uv run open-interpretability score --audit-file sub.json \
    --corpus docs/analyses/copy-gate-unit/scan-corpus.jsonl --emit-task score.task.json
# answer score.detection.prompt.md and score.fuzzing.prompt.md, then:
uv run open-interpretability score --task score.task.json --judge-model external/claude-haiku-5-5 \
    --embedding-model '' --out scores.json
uv run open-interpretability review --audit-file sub.json --probes docs/analyses/copy-gate-unit/review.probes.json \
    --agent-model external/claude-sonnet-5-5 --explanation-scores scores.json --wiki-dir '' --out record.json
```

The compiled addition skill (Figure 5) runs on the CPU. `units` reads our set of tested explanations, and `run` takes about 8 minutes:

```bash
uv run python scripts/addition_skill.py units --out docs/analyses/addition-number-units.json
uv run python scripts/addition_skill.py run --units docs/analyses/addition-number-units.json \
    --out docs/analyses/addition-skill.jsonl
uv run python scripts/addition_skill.py results --measures docs/analyses/addition-skill.jsonl
uv run python scripts/paper_figures.py
```

The units behind each fixed answer (Figure 6) come from the fix record. `fix explain` takes about 3 minutes on the CPU:

```bash
uv run open-interpretability fix explain \
    wiki/fixes/EleutherAI--pythia-70m/1ca26bf312ef/20261216T190948Z.json --device cpu --dtype float32
uv run python scripts/fixed_answers.py \
    wiki/fixes/EleutherAI--pythia-70m/1ca26bf312ef/20261219T045501Z.json
uv run python scripts/paper_figures.py
```

The gates in front of one corrector (Figure 7, Table 7) run on the CPU. The run took about 40 minutes on a loaded Mac. Its `gate`, `null` and `difference` rows go into `results.jsonl` as `gate_fix`, `gate_fix_null` and `gate_fix_difference`:

```bash
uv run python scripts/mechanism_gate_fix.py --out docs/analyses/mechanism-gate-fix.jsonl
uv run python scripts/paper_figures.py
```

The cost of the explanations (Figure 8, Table 8) reads only records in the repo, and it needs no model. Its rows other than `meta` go into `results.jsonl` as they are:

```bash
uv run python scripts/explanation_cost.py
uv run python scripts/paper_figures.py
```

The attacks on the fixes (Figure 9, Table 9) run on the CPU. One arm takes about 40 minutes on a loaded Mac, so we ran each arm alone with `--arms` and joined the parts with `--merge`. Its rows other than `metadata` go into `results.jsonl` with `robustness_` before their table names:

```bash
uv run python scripts/fix_robustness.py --arms S --keep-hits --out S.jsonl   # and B, C, F, D
uv run python scripts/fix_robustness.py --merge S.jsonl --merge B.jsonl --merge C.jsonl \
    --merge F.jsonl --merge D.jsonl --out docs/analyses/fix-robustness.jsonl
uv run python scripts/paper_figures.py
```

The keys in front of one corrector (Figure 11, Table 11) run on the CPU. The run took about 25 minutes on a loaded Mac. Its `key` and `difference` rows go into `results.jsonl` as `key_genericity` and `key_genericity_difference`:

```bash
uv run python scripts/key_genericity.py --out docs/analyses/key-genericity.jsonl
uv run python scripts/paper_figures.py
```

The fits on route-checked proxies (Figure 12, Table 12) run on the CPU. On a heavily loaded Mac, reading the states took 12 minutes, and each fit took 8 to 31 minutes. Its `arm` and `difference` rows go into `results.jsonl` as `route_proxies` and `route_proxies_difference`:

```bash
uv run python scripts/route_checked_proxies.py --out docs/analyses/route-checked-proxies.jsonl
uv run python scripts/paper_figures.py
```

The knowledge/reasoning split (Figure 13, Table 13) runs on the CPU in about 4 minutes, and needs the stored patches in `wiki/`. Its rows go into `results.jsonl` with the table names `split_fixed`, `split_difference`, `split_null` and `split_verdict`:

```bash
uv run python scripts/knowledge_reasoning_split.py --out docs/analyses/knowledge-reasoning-split.jsonl
uv run python scripts/paper_figures.py
```

### B. Who did the work

Claude Opus 5.5 ran the initial fix plan (arms A to F and K), the first seven interference reports, built arms H, I, J and arm stacking, and wrote the first preprint. Gemini 4 Pro built arm G (using separate writing and test-writing subagents), ran arms G to J and the stacks on CUDA, ran the interference report on the new chosen stack, and revised this paper. The maintainer set the question in #5240, chose the arms and the ladder of fixes in #5220 and #13180, waived the gate condition on 2026-12-14, and chose the floor rule. Claude Opus 5.5 built the new subjects, measured the fixed patch on them and ran the widened refit (#13748). Claude Opus 5.5 also built the compiled op and measured the addition skill (#13748). Claude Opus 5.5 made the late gate a unit, wrote its stated hypothesis and ran its review (#5462). Claude Haiku 5.5 judged its detection and fuzzing, and Claude Sonnet 5.5 wrote its adversarial probes. Claude Opus 5.5 planned and measured the explanations of the fixed answers (#13533). A DeepSeek model proposed the explanations of the added units, and Claude Haiku 5.5 reviewed them. Claude Opus 5.5 compared the mechanism gate with the linear probe in front of one corrector (#5240). Claude Opus 5.5 counted the cost of the copy family's explanations from the records (#5240). Claude Opus 5.5 compared the routes that the chosen fix breaks with the answers that it changes (#5240). Claude Opus 5.5 compared keys of four kinds of genericity in front of one corrector (#5240). Claude Opus 5.5 tested the route check of proxy questions (#5240). Claude Opus 5.5 tested the knowledge/reasoning split (#5240).

## Addenda

### 2026-12-30

**Correction to the 100 ARC-Easy items (#16261).** We withdraw the comparison of merged and joint patches as evidence about ARC-Easy accuracy.
We drew 100 questions with seed 5238 and tested Pythia-70m.
The fit and score used only the first answer token. The score compared it with one rival that the base model chose.
On 38 items, a wrong option shared the first token of the right answer. Ties with that rival counted as errors.

**What the old score measured.** The round 0 merged patch raised this score from 24 to 56 and kept 15 of the 24 original successes.
Round 1 replaced that patch. It scored 42, keeping 18 of the original 24 and 27 of the previous 56.
The nine singletons marked `overfit` were the nine original successes lost in round 0.
They had no routes because we computed routes only for initial failures.
The round 1 merged patch had mean token KL of 15.330 nats over 2,000 corpus tokens. We recorded no KL for round 0.
The [corrected analysis](../../docs/analyses/arc-easy-evaluation-fix.md) preserves the historical results.
The new pipeline scores every option in full and carries edits forward.
