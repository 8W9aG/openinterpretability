# Does an explanation choose a better site for a fix? First results on Pythia-70m's copy errors

Pythia-70m answers "A spider has eight legs and a tricycle has three" with " legs": it copies the first clause's unit. An earlier explanation says that the right unit is present but weak at layers 3 to 5, where the copy outvotes it. Hase et al. (2023) found that causal tracing does not predict the best layer for an edit. We asked the same question of this explanation. We fitted low-rank fixes at the explanation's sites, at sites chosen without it and at random sites, and tried a few-shot prompt and MEMIT. Each fix trains on 155 failures and their wordings in one fold, and we score it on 700 held-out failures and on unseen wordings. At the explanation's MLP layers, the best fix fixes 0.88 of the unseen failures. Every MLP fixes 0.91 at two thirds of the KL, random heads 0.84. The copy heads that the explanation names do worse than random heads. On 817 explained neuron poles, each fix breaks about as many explanations as a random change at its sites, from half as many (MEMIT) to a quarter more (random heads). The traffic map's prediction ranks the seven fixes by the explanations they break (Spearman $\rho = 0.86$). The explanation did not choose a better site, but the traffic map foresaw what each site breaks.

**Status:** Preprint. Work left: #5220 (the other fix arms and the definition of a fixed failure), #5238 (a whole evaluation and experiments 3 to 11 of #5240).

## Introduction

An explanation of a model's error says which units produce it. A natural next step is to fix the error at those units. If the explanation is right, a change there could fix the error and the error's other forms, and leave the rest of the model alone. This paper tests that premise on one family of errors.

Pythia-70m (Biderman et al., 2023) copies the first clause's unit in prompts such as "A spider has eight legs and a tricycle has three", and answers " legs" where " wheels" is right. An earlier paper in this repo explained these errors (`papers/copy-first-unit/`). Copy heads at layers 3 and 4 carry the first clause's unit to the answer. The right unit is present at the answer position: by layer 4 it reaches rank 2 to 4, where the copied unit leads. So the explanation names two sites for a fix: the copy heads, and the MLP layers 3 to 5 where the right unit is weak.

Hase et al. (2023) found that causal tracing localizes facts in GPT-J's middle MLPs, but that the localization does not predict which layer gives the best edit. We asked whether a fuller explanation, one that names the route of the error, does better. This is part of question 4 of [`docs/research-questions.md`](../../docs/research-questions.md).

Our contributions are these:

- A comparison of 47 fix settings on one family of errors in Pythia-70m: low-rank fixes at the explanation's sites, at sites chosen without it and at random sites, with a few-shot prompt and a closed-form edit. Each trained setting has two folds of unseen wordings and three training replicates.
- A frontier of how far each fix generalises against how much it changes ordinary text, and the rule that chooses a fix from it.
- An interference report for each of seven fixes. It counts the explained neuron poles that each fix breaks, against a random change of the same shape and size.
- A test of the traffic map of `papers/traffic-map/` as a prediction of what each fix breaks.

## Related work

**Localization and editing.** Meng et al. (2022) located factual recall in GPT's middle MLPs with causal tracing, and edited facts there with a rank-one change (ROME). MEMIT spreads such an edit over a range of middle layers (Meng et al., 2023). Hase et al. (2023) then found that the tracing result for a fact does not predict where an edit of it works best. They conclude that it is "better to ignore the tracing results and always choose an early-to-mid-layer MLP weight for editing". AlphaEdit projects the edit onto the null space of the keys it must keep (Fang et al., 2025).

**Low-rank fine-tuning.** LoRA trains a low-rank change $\Delta W = BA$ of a frozen weight matrix (Hu et al., 2022). Biderman et al. (2024) found that LoRA learns less than full fine-tuning and also forgets less of the base model's skills. Our fixes are LoRA changes with a penalty on the change to ordinary text.

**What an edit breaks.** Cohen et al. (2024) showed that an edit implies other facts that must change too, and that three editors fail most of these tests. In their tests, a simple in-context baseline did best. Our interference report asks a different question: which explanations of the base model's neurons does the fix break? It builds on the keep tests of `papers/random-change-keep/` and `papers/rome-keep/`. In those tests, a matched random change broke about as many explanations as the change under test.

## Method

**Model and errors.** The model is Pythia-70m (Biderman et al., 2023) in float32. The family of errors comes from the template `A <X> has <n> <unit> and a <Y> has <m>`, in `docs/analyses/copy-family.jsonl`. The model copies the first unit on 855 prompts where another unit is right, and on 194 prompts where the same unit is right. We call these the *wrong copies* and the *right copies*. The fits train on 155 wrong copies, and a penalty keeps 97 right copies unchanged. The held-out set has 700 wrong copies and 97 right copies. `docs/analyses/copy-family-wordings.jsonl` gives the same facts in 26 other wordings, such as "but" or "while" in place of "and".

**Sites.** Each setting changes one set of weights, or none:

- **A, the copy heads.** A low-rank change of the output (W_O) of heads 3.3, 4.0 and 4.7, the three copy heads of the explanation. The planner treats A as a control, because the same heads also make the right copies.
- **B, the explanation's MLPs.** A low-rank change of the output weights (W_out) of the MLPs at layers 3 to 5.
- **C, every MLP.** The same change at all six MLPs.
- **Early MLPs.** The same change at the MLPs of layers 0 to 2.
- **Early heads and all heads.** A change at 13 heads drawn at random from layers 0 to 2, or from all layers.
- **D, random heads.** A change at random heads with as many parameters as B. This is a control.
- **P, placebo.** B's change, trained to give random unit words in place of the right units. This is a control.
- **New layer.** A new transformer block after block 0 to 5, trained only until the fit prompts answer right.
- **E, few-shot prompt.** Four right examples before each prompt. It changes no weight.
- **F, closed-form edit.** MEMIT at layer 4 at rank 1, rank 4 or full rank, and AlphaEdit, which keeps the right copies' keys.

**Fits.** A trained fit adds a change of rank 1 or 4 and trains it for 200 steps at a learning rate of 0.01, on batches of 16 prompts (Hu et al., 2022). The loss raises the right unit's log-probability, lowers the copied unit's, and adds $\mu \cdot \mathrm{KL}(\text{base} \,\|\, \text{fixed})$ on ordinary text, with $\mu = 1$. A check then refits at $\mu = 3$ any fit whose token KL is over 0.1, or that keeps less than 0.95 of the right copies. The setting's name ends in `mu1` for the first fit and in `gated` for the check's choice. We give the controls the same treatment.

**Folds and replicates.** The 26 other wordings are split into two folds of 13. Each fit trains on the original wording and one fold. Each trained fit runs three times, with different random streams. E and F have no randomness, so they run once for each fold. The kernels are deterministic, so a rerun gives the same numbers.

**Measures.** A fix's *generality* is the share of unseen wrong copies that it makes right, pooled over the 700 held-out prompts and the other fold's wordings (4,078 prompts in fold 0 and 5,136 in fold 1). Its *interference* is the mean token $\mathrm{KL}(\text{base} \,\|\, \text{fixed})$ over 20,000 tokens of ordinary text. Each setting's measure is the mean over its folds and replicates.

**Frontier and choice.** The frontier is the set of settings that no other setting beats on both measures. Controls are never on it. The knee is the frontier point farthest above the line between the frontier's ends, with each measure scaled by its range on the frontier. The planner chooses the frontier point with the least interference whose generality is at least 0.8. With no such point, it would choose the knee.

**Interference report.** For seven fixes, we ran the interference report of #5230 on fold 0 and replicate 0. Pythia-70m has 817 neuron poles whose explanation passed our adversarial review. Following Cammarata (2026), a *pole* is one sign of a neuron's activation. The report runs each explanation's own test prompts on the fixed model and asks whether the explanation still passes. It runs the same test on two floors. One is the base model again. The other is a random change with the fix's shape and the same norm at each changed weight. A flip *counts* only when neither floor flips the same pole. The report also tests seven routes: two answer routes that passed our review, and the explanations of five prompts. Three of these prompts are outside the copy family. The other two are copy prompts, which a fix is meant to change.

**Traffic prediction.** `papers/traffic-map/` scored each head and MLP neuron of Pythia-70m by how much a change there moves the readings of the explained poles. We call this score the site's *traffic*. For each fix, the prediction is $\sum_s \text{traffic}(s) \, \lVert \Delta W_s \rVert$ over the 12,336 sites, where $\Delta W_s$ is the fix's change to the output columns of site s. We compare the prediction with each report's flips by Spearman's $\rho$, with an exact p over all orders of the seven reports. As baselines, we use the size of the change, $\sum_s \lVert \Delta W_s \rVert$, and the token KL.

**Figures.** Figure 1 moves: each group of settings appears in turn, and then the frontier.

## Which site fixes the most failures for the least change?

The question is whether the sites that the explanation names give a better fix than other sites. Figure 1 plots each setting's generality against its interference, and Table 1 gives the main settings.

![A fix at every MLP (C) beats every fix at the explanation's sites on both axes](media/frontier.svg)

**Figure 1.** A fix at every MLP (C) beats every fix at the explanation's sites on both axes. Each mark is one setting, the mean of 2 folds and 3 replicates. The line joins the frontier, and the grey line marks the floor of 0.8. The x axis is logarithmic. The groups appear in turn, and then the frontier.

**Table 1.** The generality and interference of the main settings. Each value is the mean over the folds and replicates, and the range is over its fits: six for a trained setting, and one for each fold for E and F. We give the best fit of each site here, and the other settings in `results.jsonl`.

| Setting | Site | Generality | Range | Token KL |
| --- | --- | ---: | --- | ---: |
| C-r1-mu1 | every MLP | 0.908 | 0.897–0.912 | 0.028 |
| mlp-early-r4-gated | early MLPs | 0.923 | 0.894–0.950 | 0.033 |
| heads-early-r1-mu1 | 13 random early heads | 0.867 | 0.851–0.889 | 0.032 |
| heads-all-r1-mu1 | 13 random heads | 0.840 | 0.797–0.873 | 0.038 |
| B-r4-gated | the explanation's MLPs | 0.878 | 0.838–0.909 | 0.043 |
| B-r1-mu1 | the explanation's MLPs | 0.827 | 0.758–0.875 | 0.077 |
| A-r4-mu1 | the explanation's copy heads | 0.820 | 0.807–0.836 | 0.084 |
| A-r1-mu1 | the explanation's copy heads | 0.668 | 0.620–0.758 | 0.116 |
| D-r1-mu1 | random heads, B's parameters | 0.844 | 0.825–0.863 | 0.037 |
| P-r1-mu1 | placebo | 0.101 | 0.066–0.198 | 0.096 |
| layer1-mu1 | a new layer after block 1 | 0.899 | 0.857–0.927 | 0.488 |
| E | few-shot prompt | 0.213 | 0.209–0.217 | 0.040 |
| F-full | MEMIT at layer 4 | 0.374 | 0.365–0.384 | 0.0014 |
| F-alpha-full | AlphaEdit at layer 4 | 0.186 | 0.153–0.220 | 0.0065 |

**The explanation's sites.** At the explanation's MLPs (B), the best setting fixes 0.878 of the unseen failures at a token KL of 0.043. Every MLP (C) fixes 0.908 at 0.028, and the early MLPs fix 0.923 at 0.033. Random heads with B's parameter count (D) fix 0.844 at 0.037. So a site that the explanation does not name beats B on both measures, and a random site nearly matches it. The copy heads (A) do worst of the trained sites: at rank 1 they fix 0.668, at a token KL of 0.116, four times that of C. A rank-4 change brings them to 0.820. They also keep fewer of the held-out right copies: 0.85 on average and 0.42 at worst, against 0.97 to 0.98 for B, C and D. The refit with $\mu = 3$ can raise the token KL: C at rank 4 moves from 0.084 to 0.370.

**The frontier.** The frontier has five settings: MEMIT at ranks 1, 4 and full, C-r1-mu1 and mlp-early-r4-gated. No setting at the explanation's sites is on it. The knee is MEMIT at full rank, which fixes only 0.374. The floor rule chooses C-r1-mu1.

**Edits that train no weights.** MEMIT changes ordinary text the least, with a token KL of 0.0014 at full rank, but it fixes at most 0.374. At rank 1 and rank 4 it fixes 0.072 and 0.229. The few-shot prompt fixes 0.213. AlphaEdit, which keeps the right copies' keys, does worse than MEMIT at every rank. At full rank it fixes 0.186 at a token KL of 0.0065, and at rank 4 it fixes 0.132 at 0.0059. Its projection removes 58 of the 2,048 key directions, and the train keys keep a median of only 12% of their norm after it. With so little of each key left, the edit needs larger weights in the directions that remain, and it changes ordinary text about four times as much as MEMIT. A new layer fixes up to 0.899, but at a token KL about 17 times that of C. Its generality falls with depth, from 0.88 to 0.90 after blocks 0 to 2 to 0.39 after block 5.

**The controls.** The placebo fixes 0.075 to 0.103, near zero, and it keeps only 6% to 29% of the held-out right copies. So the low-rank sites fix the errors because they learn the right units, not because any change moves the copy.

## What does each fix break?

The question is which explained neurons and answer routes a fix breaks, and whether a random change of its size breaks as many. Figure 2 gives each report's flips, and Table 2 gives the full counts.

![3 of 7 fixes flip more explained neurons than a random change at the same sites, by 1 to 16 of them](media/reports.svg)

**Figure 2.** 3 of 7 fixes flip more explained neurons than a random change at the same sites, by 1 to 16 of them. Each row is one fix, at fold 0 and replicate 0. A circle is the poles that the fix flips, and a triangle the poles that its matched random change flips.

**Table 2.** Each fix's interference report on the 817 explained poles and 7 routes of Pythia-70m. A flip counts when neither floor flips the same pole. The drift is the mean of 1 − r between each pole's readings on the base and fixed models. *Other routes* are the routes on the three prompts outside the copy family that the fix breaks, when neither floor breaks them.

| Fix | Flipped | Flipped at random | Counted | Mean drift | Other routes | Token KL | Token KL at random |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| copy heads (A), rank 1 | 38 | 39 | 25 | 0.014 | France | 0.109 | 0.068 |
| fact-layer MLPs (B), rank 1 | 40 | 43 | 32 | 0.007 | sun | 0.063 | 0.095 |
| every MLP (C), rank 1 | 45 | 53 | 35 | 0.007 | France, sun, Eiffel | 0.029 | 0.037 |
| early MLPs, rank 4 | 69 | 68 | 49 | 0.012 | sun | 0.039 | 0.053 |
| random heads (D), rank 1 | 81 | 65 | 56 | 0.009 | none | 0.033 | 0.037 |
| placebo (P), rank 1 | 43 | 39 | 30 | 0.009 | sun | 0.063 | 0.080 |
| MEMIT (F), full rank | 13 | 26 | 7 | 0.0002 | none | 0.0015 | 0.026 |

**Each fix breaks about what a random change at its sites breaks.** Every report gives the verdict "interference": each fix flips some poles that neither floor flips. The fix and its matched random change flip nearly the same number of poles at the copy heads (38 and 39), the explanation's MLPs (40 and 43) and the early MLPs (69 and 68). At every MLP, the fix flips fewer (45 against 53). Random heads flip the most, 81 against 65 for their own random change. The placebo, which learns the wrong units, flips 43, as many as the real fixes at the same MLPs. So the count depends on where a fix changes the model, not on what it learns.

**The explanation's sites break the fewest explanations of the trained fixes.** The copy heads and the explanation's MLPs flip 38 and 40 poles, against 45 for every MLP and 69 for the early MLPs. But their random changes flip as few, so the sites, not the explanation, set the count. MEMIT flips only 13, half of its random change's 26, with a token KL 17 times smaller.

**Routes.** Every fix but B breaks a copy route, which is the fix working. B breaks only the sun prompt's route. Of the three prompts outside the copy family, every MLP breaks the explanations of all three, and the copy heads break one. The sun prompt's route breaks under four of the seven fixes, the placebo included. Random heads and MEMIT break none.

## Does the traffic map predict what a fix breaks?

`papers/traffic-map/` scored each site by the gradient of the explained poles' readings, and tested the score with random changes of norm 1. The question is whether that map, made before any fix, predicts what a fix breaks. Figure 3 plots each fix's prediction against the poles it flips.

![The traffic map's prediction ranks the fixes' flips with a Spearman correlation of 0.86](media/traffic.svg)

**Figure 3.** The traffic map's prediction ranks the fixes' flips with a Spearman correlation of 0.86. Each mark is one fix at fold 0 and replicate 0. The prediction sums each changed site's traffic times the norm of the change there.

The prediction ranks the seven fixes by the poles they flip with $\rho = 0.86$ (exact p = 0.024), and by the counted flips with $\rho = 0.89$ (p = 0.012). The size of the change alone does not rank them ($\rho = 0.14$ and 0.25), and nor does the token KL ($\rho = -0.14$ and −0.11). Random heads are the main exception. Their prediction, 49, is about that of the fact-layer MLPs, 44, but they flip twice as many poles. Over the five fixes at MLPs, the prediction gets the order right except that the placebo and the fact-layer MLPs swap places.

## Discussion

**Why the explanation's sites did not win.** The explanation says that the right unit is present but weak at layers 3 to 5. A fix there must raise one unit among those that the layers already compute. A fix at every MLP, or at the early MLPs, can also change what reaches those layers, so it has more ways to raise the right unit. The copy heads are a poor site for another reason: the same heads make the right copies, so a change there that stops the wrong copies also costs right ones. In this sense the explanation was right about the route, and it still did not name the best site for a change. Hase et al. (2023) found the same gap between causal tracing and editing.

**What a fix breaks is set by its sites.** Apart from MEMIT, which broke half as many as its random change, the interference reports gave no fix a clear advantage over a random change at the same sites. The placebo, trained to the wrong units, broke as much as the real fixes at its sites. So the explanations that a fix breaks depend mostly on where the change is and how large it is, and the traffic map scores those. This agrees with `papers/random-change-keep/` and `papers/rome-keep/`, where random changes of a matched size broke about as many explanations as the change under test.

**What the traffic map adds.** The token KL is the plan's measure of interference, but it did not rank the reports' flips. The traffic map did, from a map made before any fix. So the two measures see different damage: the KL sees the change to the next token on ordinary text, and the traffic map sees the change to the units that we have explained. A planner could use the traffic map to choose among fixes of equal generality.

## Limitations

- **One family and one model.** The errors are one template's copies in Pythia-70m, a 70-million-parameter model. A larger model, or an error with a longer route, could reward an explanation's sites more.
- **One explanation.** The explanation names the copy heads and the layers where the right unit is weak. A different explanation of the same errors could name other sites.
- **One report for each fix.** The interference reports use fold 0 and replicate 0 only, so they give no interval. The frontier's measures have the range of six fits. Some ranges are wide: the early MLPs at rank 4 range from 0.668 to 0.950.
- **Seven reports.** The traffic map's $\rho$ comes from seven fixes, so one fix can move it much. The few-shot prompt changes no weight, so it has no report.
- **The token KL is one measure.** It averages over ordinary text, and a fix could break a rare behaviour that the average hides. The interference report tests the explained neurons and routes for this reason, but they cover only part of the model.
- **No fix is yet fixed.** #5220 defines a fixed failure as one with the right answer, no known interference with its studied footprint, and a tested generalisation. This paper measures the parts, but it does not yet apply that definition.

## Conclusion

On Pythia-70m's copy errors, the sites that an explanation names did not give a better fix than sites chosen without it. A low-rank change at every MLP fixed 0.91 of the unseen failures at two thirds of the token KL of the best fix at the explanation's MLP layers. Random heads did almost as well, and the explanation's copy heads did worse. Each fix broke about as many explained neuron poles as a random change at its sites, from half as many (MEMIT) to a quarter more (random heads). The traffic map's prediction ranked the fixes by what they broke ($\rho = 0.86$). This agrees with Hase et al. (2023), with a fuller explanation than causal tracing. The other experiments of #5240 are still to come.

## References

- Biderman, D., Portes, J., Gonzalez Ortiz, J. J., Paul, M., Greengard, P., Jennings, C., King, D., Havens, S., Chiley, V., Frankle, J., Blakeney, C., & Cunningham, J. P. (2024). *LoRA learns less and forgets less*. Transactions on Machine Learning Research. [arXiv:2405.09673](https://arxiv.org/abs/2405.09673).
- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. In Proceedings of the 40th International Conference on Machine Learning (PMLR 202, pp. 2397–2430). [PMLR](https://proceedings.mlr.press/v202/biderman23a.html).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Cohen, R., Biran, E., Yoran, O., Globerson, A., & Geva, M. (2024). *Evaluating the ripple effects of knowledge editing in language models*. Transactions of the Association for Computational Linguistics. [arXiv:2307.12976](https://arxiv.org/abs/2307.12976).
- Fang, J., Jiang, H., Wang, K., Ma, Y., Jie, S., Wang, X., He, X., & Chua, T.-S. (2025). *AlphaEdit: Null-space constrained knowledge editing for language models*. ICLR 2025. [arXiv:2410.02355](https://arxiv.org/abs/2410.02355).
- Hase, P., Bansal, M., Kim, B., & Ghandeharioun, A. (2023). *Does localization inform editing? Surprising differences in causality-based localization vs. knowledge editing in language models*. NeurIPS 2023. [arXiv:2301.04213](https://arxiv.org/abs/2301.04213).
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-rank adaptation of large language models*. ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). *Locating and editing factual associations in GPT*. NeurIPS 2022. [arXiv:2202.05262](https://arxiv.org/abs/2202.05262).
- Meng, K., Sen Sharma, A., Andonian, A., Belinkov, Y., & Bau, D. (2023). *Mass-editing memory in a transformer*. ICLR 2023. [arXiv:2210.07229](https://arxiv.org/abs/2210.07229).

## Appendices

### A. Reproduce

The fix plan takes about two hours on one 12 GB GPU, and each interference report about 25 minutes. We ran the reports with `OPENINTERPRETABILITY_BATCH_SCALE=4` and the one-line change of #13246, which cuts the corpus into batches of one window. The token KL and the readings are sums over tokens, so the batch size does not change them. The plan writes each fit's draft patch to `PLAN/drafts/`, and the report reads one:

```bash
uv run open-interpretability fix plan --out PLAN --device cuda --no-report
uv run open-interpretability interference --model EleutherAI/pythia-70m \
    --patch PLAN/drafts/C-r1-f0-s0-mu1.json --out REPORTS/C-r1-f0-s0-mu1.jsonl \
    --tokens 20000 --device cuda
uv run python scripts/fix_paper_results.py --plan PLAN --reports REPORTS \
    --out papers/explanation-guided-fixes/results.jsonl
uv run python scripts/paper_figures.py
```

### B. Who did the work

Claude Opus 5.5 ran the fix plan and the interference reports and wrote this paper. The maintainer set the question in #5240, chose the arms and the ladder of fixes in #5220 and #13180, and chose the floor rule.
