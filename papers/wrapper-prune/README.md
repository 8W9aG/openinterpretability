# Does pruning a few instruct-model neurons bring back the explanations that instruction tuning breaks?

Fine-tuning on narrow synthetic tasks can leave pretrained capabilities intact behind a thin wrapper that pruning a few neurons removes, but whether instruction tuning in a released language model works this way is unknown. On Qwen2.5-0.5B-Instruct, we scored each MLP neuron by gradient times weight of the Kullback–Leibler (KL) divergence to the base model, pruned the writes of the top 5 to 500 neurons, and retested 362 passing neuron explanations. We show that pruning the top 5 neurons recovers 16 of 63 failed explanations against 0 to 4 for layer-matched random prunes (McNemar $p \leq 0.002$). However, it also breaks 26 of 299 kept explanations and raises held-out KL from 0.075 to 0.188, reaching 158 lost and 2.373 at 500 neurons. Input-row pruning, failed-text pruning and measured-drop ranking recover no more at 5 neurons, though measured-drop ranking loses far fewer. Isolating the 30-explanation gap at 15 neurons shows that neuron 671 of layer 1 loses only 7 explanations alone (held-out KL 0.076), yet paired with position-0 neuron 813 of layer 2 loses 53 explanations and raises held-out KL to 0.402. These results show that one-step pruning does not uncover a clean wrapper in this model and that single-neuron screening misses severe pairwise interactions.

**Status:** Published 2026-12-28. Changes since are in the addenda at the end.

## Introduction

Instruction tuning breaks about one in six of Qwen2.5-0.5B's neuron explanations that passed an adversarial review: they pass their test prompts on the base model and fail on the instruct model ([`papers/random-change-keep/`](../random-change-keep/README.md)). Whether those explanations are gone, or only hidden, is open. Jain et al. (2024) study fine-tuning at a small learning rate on procedurally defined tasks, and find that it often leaves the pretrained capability in place. Fine-tuning learns a small transform on top of the capability, which they call a wrapper. In their grammar-counting task, pruning 5 to 15 neurons by gradient times weight on the pretraining loss removes the wrapper, and the pretraining task's accuracy comes back.

If instruction tuning works the same way on the neurons that we explain, a small set of instruct neurons should hold the change, and pruning them should bring the base model's explanations back. The test needs no training. It also differs from an earlier paper here, which pruned a neuron's own input weights ([`papers/pruning-keep/`](../pruning-keep/README.md)).

The paper's contributions are these:

- A test of Jain et al.'s pruning step on a real base-instruct pair, with the base model's next-token distribution as the old task.
- A layer-matched random control of the same size, with paired tests, at five sizes of the prune.
- Counts of both the explanations that the prune brings back and those that it breaks, beside the Kullback–Leibler (KL) divergence to the base model.
- A check of the gradient-times-weight first-order prediction, one neuron at a time.
- A prune ranked by each neuron's actual KL reduction when pruned alone, in place of gradient times weight.
- A single-neuron and pairwise decomposition of the 30-explanation gap at 15 neurons, isolating a two-neuron interaction between position-0 neurons in layers 1 and 2.

The paper bears on research question 4, how far an explanation carries to a changed model ([research questions](../../docs/research-questions.md)).

## Related work

**Wrappers.** Jain et al. (2024) study small transformers: compiled Tracr programs, and models pretrained on a probabilistic grammar or on TinyStories. They fine-tune each on a related task. With a small learning rate, the pretraining capability stays readable by linear probes, and pruning a few neurons brings the pretraining accuracy back in their counter task, where 5 to 15 neurons suffice. They prune weights or neurons in one step, by gradient times weight on the pretraining task's loss, and they test no random set of neurons. A neuron there is one row of a weight matrix. Their largest model has 91 million parameters, and most of their tasks are synthetic. We apply the step to a released instruct model, with a random control.

**Explanations under instruction tuning, starting tokens and multi-site interactions.** On Qwen2.5-0.5B, the explanations that instruction tuning breaks are mostly those that barely passed on the base model, and a random change of the instruct change's size breaks about as many, largely the same ones ([`papers/random-change-keep/`](../random-change-keep/README.md)). Neither a neuron's diagonal Fisher nor the size of the instruct change in its own weights predicts which explanations break ([`papers/fisher-keep/`](../fisher-keep/README.md), [`docs/analyses/base-instruct.md`](../../docs/analyses/base-instruct.md)). Explained neurons also carry little of the change in the instruct model's output, aside from a single position-0 neuron in layer 21 ([`papers/instruct-difference/`](../instruct-difference/README.md)). On starting tokens, Sun et al. (2024) report massive activations in language-model residual streams that act as constant biases and draw attention. For causal interventions, McGrath et al. (2023) show that later layers compensate after an earlier layer's ablation (self-repair), and Kadu et al. (2026) show that single-site interventions cannot in general reveal whether a component's effect holds once another site changes, defining a four-point contrast for two-site interactions. These results make a thin wrapper unlikely and warn that single-site checks can miss paired starting-token mechanisms, but none of them tests a pruning wrapper directly.

## Method

**Model and units.** The pair is Qwen2.5-0.5B and Qwen2.5-0.5B-Instruct (Yang et al., 2024), which share one architecture. Following Cammarata (2026), a *pole* is one sign of an MLP neuron's activation, positive or negative. A pole is *passing* when its explanation, a sentence that says when the pole fires, passed our adversarial review. In that review, a second model wrote test prompts to break the explanation. Hard negatives are near-miss texts that the explanation says should not fire, and positive test prompts are new texts that it says should fire. A pole's *firing threshold* is a quarter of its maximum activation over the scan corpus. An explanation passes when it meets both *review thresholds*: a specificity of at least 0.80 on the hard negatives and a sensitivity of at least 0.60 on the positive test prompts. A pole's *margin* is the smaller of the distances by which its base-model specificity and sensitivity exceed the two review thresholds. Our set of tested explanations holds 363 passing poles of Qwen2.5-0.5B, and 362 of them *reproduce* (pass both tests again on the base model).

**The loss.** Let $p_{\text{base}}$ and $p_{\text{inst}}$ be the two models' next-token distributions, on the first 20,000 tokens of our scan corpus (from `pile-10k`, as in [`papers/random-change-keep/`](../random-change-keep/README.md)), in whole windows of 512. The loss is their mean token KL,

$$
L = \frac{1}{T} \sum_{t=1}^{T} \mathrm{KL}\left(p_{\text{base}}(\cdot \mid x_{<t}) \,\middle\|\, p_{\text{inst}}(\cdot \mid x_{<t})\right).
$$

**The score.** For an MLP neuron $j$ of layer $\ell$, let $W_\ell$ be the layer's down projection and $w_{\ell j}$ its column $j$, the neuron's write to the residual stream. Its *column norm* is the Euclidean norm $\|w_{\ell j}\|_2$ of that write column. The neuron's *score* is

$$
s_{\ell j} = \sum_i \frac{\partial L}{\partial W_{\ell, ij}} W_{\ell, ij},
$$

which is the first-order drop in $L$ when we set $w_{\ell j}$ to zero. This is Jain et al.'s gradient times weight, with the base model's distribution as the old task. Their unit is a row of a weight matrix, and ours is the column that holds an MLP neuron's write, for the reason that the next paragraph gives.

**Pruning.** To prune a neuron is to zero its write column in the instruct model. Its own activation stays, so the test prompts of a passing pole still read the pole where it fires. Zeroing the neuron's input rows would switch the pole off, which could not show that its explanation passes again. We prune the top $K$ neurons by score over all 24 layers, for $K$ = 5, 15, 50, 150 and 500. The *random null* prunes $K$ random neurons with the same count in each layer as the top $K$, and none of them, with three seeds for each $K$.

**The keep test.** This is the test of the paper on random changes. Each pole's test prompts run on the base model and on the pruned instruct model. On the pruned model, the firing threshold is the base firing threshold times the *maximum-activation ratio*, the pole's maximum activation after the change over its maximum before on the same 20,000 tokens. We also record each pole's *activation correlation* (Pearson $r$ between pruned and base activations on those tokens). An explanation *keeps* when it passes both tests on both models. The *keep share* is the fraction of reproducing poles whose explanation keeps after the prune. Against the unpruned instruct model, an explanation is *recovered* when it fails there and keeps after the prune. It is *lost* when it keeps there and fails after the prune. The exact McNemar test compares top and random prunes of the same $K$ on the same poles.

**The KL.** After each prune, we read $L$ again on the next windows of the corpus, about 20,000 tokens that the score never saw. We call $L$ on those unseen windows the *held-out KL*, and $L$ on the first 20,000 tokens the *scoring KL*. As a check of the first order, we also prune each of the top 10 neurons alone. A neuron's *measured drop* is the scoring KL before pruning that neuron alone minus the scoring KL after it.

**Motion.** Figure 2 steps through the five values of $K$ for top pruning, one frame each. The frames show no state between two values.

## Does pruning by gradient times weight bring the failed explanations back?

It brings a few back, more than chance. Of the 63 explanations that fail on the instruct model, pruning the top 5 neurons brings back 16 (Figure 1, Table 1). Pruning 5 random neurons of the same layers brings back 1, 0 and 4 for the three seeds, and the paired tests give $p$ = $6.1 \times 10^{-5}$, $3.0 \times 10^{-5}$ and 0.0018. The top prune recovers 13 at 15 neurons and 15 at 50, still more than random prunes ($p$ from $2.4 \times 10^{-4}$ to 0.049). At 150 and 500 neurons, the random prunes recover as many as the top prune, 6 to 15 against 11.

![Pruning by gradient times weight brings back a few failed explanations, and breaks many more.](media/recovery.svg)

**Figure 1.** Pruning by gradient times weight brings back a few failed explanations, and breaks many more. Qwen2.5-0.5B's instruct model with the writes of $K$ MLP neurons pruned. Left: of the 63 explanations that fail on it, those that pass their test prompts again. Right: of the 299 that keep on it, those that fail. Circles prune the top $K$ by gradient times weight, and triangles $K$ random neurons of the same layers, one for each seed.

**Table 1.** The explanations recovered and lost at each $K$, the keep share over the 362 that reproduce, and the held-out KL. The unpruned instruct model keeps 299 (82.6%) at a held-out KL of 0.075. Random rows give the range over three seeds.

| $K$ | Prune | Recovered, of 63 | Lost, of 299 | Keep share | Held-out KL |
| --- | --- | --- | --- | --- | --- |
| 5 | top | 16 | 26 | 79.8% | 0.188 |
| 5 | random | 0–4 | 0–1 | 82.6–83.7% | 0.076 |
| 15 | top | 13 | 60 | 69.6% | 0.402 |
| 15 | random | 0–2 | 1–3 | 81.8–82.9% | 0.076–0.077 |
| 50 | top | 15 | 69 | 67.7% | 0.585 |
| 50 | random | 3–6 | 2–4 | 82.3–83.7% | 0.079–0.084 |
| 150 | top | 11 | 123 | 51.7% | 1.305 |
| 150 | random | 6–9 | 5–9 | 82.0–83.7% | 0.081–0.084 |
| 500 | top | 11 | 158 | 42.0% | 2.373 |
| 500 | random | 13–15 | 14–21 | 80.4–82.9% | 0.094–0.104 |

## What does the prune cost?

It costs more explanations than it brings back, at every $K$. Pruning the top 5 neurons breaks 26 of the 299 explanations that keep on the instruct model, so the keep share falls from 82.6% to 79.8%. At 500 neurons it breaks 158, and the keep share falls to 42.0%. Random prunes of the same layers break 0 to 21. On the lost explanations, top pruning differs from every random prune with $p < 10^{-7}$ (Table 6 in Appendix B).

The prune also moves the instruct model away from the base model, not towards it. Held-out KL rises from 0.075 to 0.188 at 5 neurons and to 2.373 at 500, while random prunes leave it between 0.076 and 0.104. The score predicted the opposite: the top 5 neurons' scores sum to a first-order drop of 0.050 on the scoring tokens.

Figure 2 shows where the losses fall. At small $K$ they fall near a review threshold, like the instruct model's own failures, and at large $K$ they fall everywhere. We cut the poles into quarters of 90 or 91 by margin. From the quarter nearest a review threshold to the furthest, the top 5 prune loses 8, 12, 5 and 1 explanations. The instruct model keeps 59, 76, 80 and 84 poles in those quarters, so 20 of the 26 losses are in the two quarters nearest a review threshold. At 500 neurons it loses 45, 32, 46 and 35, at every margin. The instruct model's own failures sit near a review threshold: 31, 15, 11 and 6. So a large top prune breaks explanations far from a review threshold, which instruction tuning does not.

![As more neurons go, top pruning breaks explanations at every margin.](media/grid.svg)

**Figure 2.** As more neurons go, top pruning breaks explanations at every margin. Each cell is one of the 362 passing poles of Qwen2.5-0.5B that reproduce on the base model, nearest a review threshold first. Circles are explanations that fail on the instruct model and pass again after top pruning. Triangles are explanations that keep on the instruct model and fail after it. Dark cells still fail. Each frame is one measured value of $K$.

## Why does the score fail?

Because the first order does not hold for the neurons it ranks highest. Pruning each of the top 10 neurons alone raises the scoring KL for 5 of them, where each score predicted a fall (Table 2). Neuron 813 of layer 2 has a score of 0.0033 and raises the scoring KL by 0.112 when pruned, from 0.0717, which more than doubles it. Neuron 567 of layer 21 has the highest score, 0.0288, and raises the scoring KL by 0.012. For the five neurons with small changes, the measured drop has the score's sign and a size within a factor of about two.

**Table 2.** The top 10 neurons by score, each pruned alone. The measured drop is the scoring KL before the prune (0.0717) minus the scoring KL after it. A negative drop is a rise. Each column norm sits beside its layer's median.

| Layer | Neuron | Score | Measured drop | Column norm | Layer median |
| --- | --- | --- | --- | --- | --- |
| 21 | 567 | 0.0288 | −0.0119 | 0.636 | 0.597 |
| 21 | 3486 | 0.0077 | −0.0083 | 0.610 | 0.597 |
| 21 | 3435 | 0.0069 | −0.0073 | 0.604 | 0.597 |
| 6 | 2765 | 0.0036 | 0.0029 | 0.436 | 0.534 |
| 2 | 813 | 0.0033 | −0.1121 | 0.449 | 0.509 |
| 21 | 2930 | 0.0032 | −0.0071 | 0.350 | 0.597 |
| 23 | 4512 | 0.0025 | 0.0020 | 0.383 | 0.560 |
| 5 | 419 | 0.0020 | 0.0023 | 0.399 | 0.495 |
| 6 | 4648 | 0.0010 | 0.0007 | 0.607 | 0.534 |
| 7 | 505 | 0.0009 | 0.0004 | 0.535 | 0.532 |

The failures do not come from unusually large column norms. No neuron's column norm is much above its layer's median, and two are well below it. So the harm comes from what the neuron's write does downstream, which the gradient at the unpruned model does not see. Linear estimates often fail for large changes: Syed et al. (2023) find that attribution patching, a first-order estimate of an edge's effect, fits exact patching with $R^2 = 0.27$ on one task. In this repo, a first-order estimate of a single pole's effect ranks its exact effect well, at a Spearman of 0.85 on Qwen2.5-0.5B ([`docs/analyses/pole-effects.md`](../../docs/analyses/pole-effects.md)), but it reads small changes to one activation, not the removal of a write. We suggest, as a hypothesis we did not test, that the rest of the network depends on these writes in a way that is flat for small changes and steep for their removal.

## Do the two variants do better?

No. We ran two variants that each change one part of the method and keep the rest.

- **Input-row prune.** In an *input-row prune*, we zero the neuron's rows of `gate_proj` and `up_proj`, in place of its write column. Its activation is then 0 everywhere. The score sums gradient times weight over both rows.
- **Failed-text prune.** In a *failed-text prune*, the old task is the KL to the base model on the test prompts of the 63 failed explanations, in place of the corpus, while keeping the write prune. To check whether those texts fit the score to the keep test, only a random half of the failed explanations, 32, give their texts to the score, with seed 0. The other 31 form the *unscored half*.

Our set of tested explanations grew to 379 passing poles of Qwen2.5-0.5B that reproduce after the paper's first run. Table 3 counts only the paper's 362, so that it compares with Table 1. The 17 new poles all keep on the instruct model.

![Neither variant recovers reliably more explanations, and the failed-text prune loses more.](media/variants.svg)

**Figure 3.** Neither variant recovers reliably more explanations, and the failed-text prune loses more. The top $K$ prune of the paper and of each variant, on the paper's 362 poles. Left: of the 63 explanations that fail on the instruct model, those that pass again. Right: of the 299 that keep on it, those that fail. Circles are the paper's write prune, triangles the input-row prune and squares the failed-text prune.

**Table 3.** The top $K$ prune of each variant against the paper's, on the paper's 362 poles. Each cell gives the explanations recovered, of 63, and lost, of 299, with the held-out KL. An input-row prune switches the pruned neurons' own poles off, so they count as neither: 1 pole for $K$ up to 150 and 6 at 500. For the failed-text prune, *unscored* counts the recovered explanations among the 31 whose texts the score never read.

| $K$ | Paper: recovered, lost, KL | Input rows: recovered, lost, KL | Failed texts: recovered, lost, KL | Failed texts: unscored, of 31 |
| --- | --- | --- | --- | --- |
| 5 | 16, 26, 0.188 | 16, 26, 0.188 | 16, 26, 0.190 | 6 |
| 15 | 13, 60, 0.402 | 16, 28, 0.200 | 18, 81, 0.547 | 7 |
| 50 | 15, 69, 0.585 | 13, 65, 0.597 | 14, 119, 1.079 | 8 |
| 150 | 11, 123, 1.305 | 9, 85, 0.848 | 9, 157, 1.712 | 3 |
| 500 | 11, 158, 2.373 | 11, 112, 1.200 | 6, 185, 1.985 | 1 |

**An input-row prune is the same change as a write prune, except for the pruned neuron's own poles.** A neuron whose activation is 0 writes nothing, so the rest of the model sees the same change either way. At $K$ = 5 the two scores choose the same five neurons, and the results match exactly: 16 recovered, 26 lost and a held-out KL of 0.188. Random prunes match too, since they copy the top prune's layers. At larger $K$ the two scores rank neurons a little differently, and so the counts differ. At $K$ = 15 the sets differ by one neuron. The input-row score takes neuron 765 of layer 12 in place of neuron 671 of layer 1, and the losses fall from 60 to 28. So the worry that an input-row prune tests a different question holds only for the 1 to 6 poles whose own neuron goes.

**A closer old task finds no lasting gain and breaks more explanations** (Figure 3). Scored on the failed explanations' texts, the top 5 neurons differ from the paper's by one: neuron 2116 of layer 3 in place of neuron 2765 of layer 6. They recover the same 16 explanations, and lose the same 26. At $K$ = 15 it recovers 18 against 13, but loses 81 against 60, and from $K$ = 15 on it loses more than the paper's prune at every $K$ (up to 185 against 158 at 500). Held-out KL rises faster too, to 0.547 at 15 against 0.402. The unscored half shows little fitting. At 5 neurons the unscored half recovers 6 of 31, against 10 of the 32 scored explanations, and the random prunes recover 0 or 1 unscored explanations ($p$ = 0.031 to 0.063). At 500 neurons the random prunes recover more unscored explanations than the top prune, 8 to 12 against 1. The paired tests against each random prune follow the same pattern as Table 6.

## Does ranking by measured drop do better?

It loses far fewer explanations, and brings back fewer too. The score is wrong for half of its top 10, so we tested *measured-drop ranking*, ordering neurons by their single-neuron measured drop. We took the top 500 neurons by score, pruned the write of each one alone, and read its measured drop on the scoring tokens, as for Table 2. That takes one pass of the 20,000 scoring tokens for each neuron. We then pruned the top $K$ by measured drop together, with the same keep test, random null and held-out KL as before.

The measurement shows how inaccurate the score's ranking is. Of the 500 neurons, 117 raise the scoring KL when pruned alone and 383 lower it, but the largest measured drop is only 0.0029, for neuron 2765 of layer 6. The best 5 measured drops sum to 0.0086, a sixth of the 0.050 that the scores of the top 5 summed to. The 5 neurons of the two rankings share 1 neuron, and the 50 share 25. The measured-drop set sits in the early layers: 9 of the top 50 are in layer 4, and 37 of the top 50 are in layers 0 to 8.

**Table 4.** Measured-drop ranking against the paper's gradient-times-weight score, on the poles of the paper's 362 that we still test: 62 that fail on the instruct model and 295 that keep. Our set of tested explanations changed after the paper's first run, so the score's counts are from Table 1, on 63 and 299. At $K$ = 500 both rankings take the same 500 neurons, so the rows equal. Random rows give the range over three seeds.

| $K$ | Prune | Recovered | Lost | Held-out KL |
| --- | --- | --- | --- | --- |
| 5 | measured | 2 | 2 | 0.071 |
| 5 | score | 16 | 26 | 0.188 |
| 5 | random | 0–1 | 1 | 0.076 |
| 15 | measured | 5 | 3 | 0.071 |
| 15 | score | 13 | 60 | 0.402 |
| 15 | random | 1–5 | 1–3 | 0.076 |
| 50 | measured | 13 | 11 | 0.071 |
| 50 | score | 15 | 69 | 0.585 |
| 50 | random | 3–5 | 2–6 | 0.077–0.088 |
| 150 | measured | 11 | 11 | 0.073 |
| 150 | score | 11 | 123 | 1.305 |
| 150 | random | 8–9 | 7–8 | 0.079–0.080 |

Table 4 gives the counts. Measured-drop ranking does what the score only claimed. Held-out KL falls from 0.0755 to 0.0714 at 5 neurons and 0.0705 at 15, and stays below the instruct model's up to 150 neurons. It loses 2, 3, 11 and 11 of the 295 explanations that keep, against 26, 60, 69 and 123 for the score. At 50 neurons, its 11 losses are not more than a random prune's 2 to 6 ($p$ from 0.012 to 0.18 for lost, against $10^{-17}$ or less for the score).

It does not bring back more. At 5 and 15 neurons it recovers 2 and 5 of the 62, no more than random prunes (0 to 1 and 1 to 5). At 50 neurons it recovers 13, more than random's 3 to 5 ($p$ from 0.013 to 0.096, so one of three seeds does not reach 0.05), but two fewer than the score's 15. At 150 it recovers 11, as many as the score, and as many as random prunes do (8 to 9). The 16 explanations that the score brings back at 5 neurons do not come from neurons that lower the KL. They come with the prune that raises it, and with the 26 losses. Thus measured-drop ranking loses far fewer explanations than gradient times weight, and brings back fewer. Its small set leaves the model close to the instruct model, and does not bring back the base model's explanations.

## Does neuron 671 of layer 1 alone break about 30 explanations?

No. Neuron 671 of layer 1 breaks few explanations alone, and causes the 30-explanation gap at $K$ = 15 only through a pairwise interaction with neuron 813 of layer 2. At $K$ = 15 in Table 3, the write prune and the input-row prune share 14 neurons and differ by one: neuron 671 of layer 1 against neuron 765 of layer 12. Yet the write prune loses 60 explanations at a held-out KL of 0.402, whereas the input-row prune loses 28 at a held-out KL of 0.200. To separate a single-neuron effect from a set interaction, we ran the write-prune keep test on the 357 reproducing poles (62 failed and 295 kept on the unpruned instruct model). We tested neuron 671 of layer 1 alone, neuron 765 of layer 12 alone, and three random layer-1 neurons alone. We also tested the 14 shared neurons alone, and paired with each of those additions. Finally, we measured pairwise and leave-one-out held-out KL between neuron 671 of layer 1 and every one of the 14 shared neurons.

![Neuron 671 of layer 1 breaks many explanations only when paired with neuron 813 of layer 2.](media/l1-n671.svg)

**Figure 4.** Neuron 671 of layer 1 breaks many explanations only when paired with neuron 813 of layer 2. Write prunes on the 357 reproducing poles (shorthand L$\ell$ N$j$ names neuron $j$ of layer $\ell$). Left: lost explanations of the 295 that keep on the instruct model. Right: held-out KL, with the unpruned instruct model (0.075) as a dashed line. Circles are prunes without the pair, triangles are three random layer-1 controls, and squares contain both neuron 671 of layer 1 and neuron 813 of layer 2.

**Table 5.** Single-neuron, shared-14 and pair write prunes on the 357 reproducing poles (62 failed and 295 kept on the unpruned instruct model at held-out KL 0.075). Shorthand L$\ell$ N$j$ names neuron $j$ of layer $\ell$. Random layer-1 rows give the range over three seeds.

| Prune | $K$ | Recovered, of 62 | Lost, of 295 | Keep share | Held-out KL |
| --- | --- | --- | --- | --- | --- |
| L1 N671 alone | 1 | 5 | 7 | 82.1% | 0.076 |
| L12 N765 alone | 1 | 1 | 2 | 82.4% | 0.075 |
| Random L1 alone | 1 | 0–1 | 0–1 | 82.6% | 0.075–0.076 |
| Top 15 minus L2 N813 | 14 | 6 | 9 | 81.8% | 0.103 |
| L2 N813 alone | 1 | 16 | 27 | 79.6% | 0.182 |
| Shared 14 | 14 | 16 | 29 | 79.0% | 0.201 |
| Shared 14 + L12 N765 | 15 | 16 | 28 | 79.3% | 0.200 |
| Shared 14 + random L1 | 15 | 16 | 28–29 | 79.0–79.3% | 0.201 |
| L1 N671 + L2 N813 | 2 | 15 | 53 | 72.0% | 0.402 |
| Shared 14 + L1 N671 | 15 | 13 | 58 | 70.0% | 0.402 |

**Alone, neuron 671 of layer 1 is nearly harmless.** Pruning its write alone loses 7 of 295 explanations and recovers 5 of 62, raising held-out KL by only 0.0009, from 0.0755 to 0.0763 (Figure 4, Table 5). That does not differ reliably from pruning neuron 765 of layer 12 alone, which loses 2 explanations at a held-out KL of 0.0751 (McNemar $p = 0.18$ for lost, $p = 0.22$ for recovered). Three random layer-1 neurons pruned alone lose 0, 0 and 1 explanations at held-out KL 0.0755 ($p = 0.016$, $0.016$ and $0.070$ against neuron 671 of layer 1). Pruning neuron 671 of layer 1 alone leaves median activation correlation across the 357 reproducing poles nearly unchanged at 0.974 (from 0.9742 to 0.9736).

**Added to the 14 shared neurons, neuron 671 of layer 1 creates the whole gap through neuron 813 of layer 2.** The 14 shared neurons alone lose 29 explanations and recover 16 at a held-out KL of 0.201. Adding neuron 765 of layer 12 as a write prune leaves that at 28 lost and 16 recovered (held-out KL 0.200). Adding a random layer-1 neuron gives 28 or 29 lost and 16 recovered (held-out KL 0.201). Adding neuron 671 of layer 1 doubles the losses to 58 and doubles the held-out KL to 0.402. Exact McNemar tests show a sharp jump: $p = 2.4 \times 10^{-6}$ against the shared 14, and $p = 1.4 \times 10^{-6}$ against adding neuron 765 of layer 12. Against the three random layer-1 additions, $p \leq 2.5 \times 10^{-6}$ ($2.4 \times 10^{-6}$ for seed 0 and $6.0 \times 10^{-7}$ for seeds 1 and 2). Pairwise diagnostics across all 14 shared neurons isolate a single partner: neuron 813 of layer 2. Pruned alone, neuron 813 of layer 2 loses 27 explanations (25 of them among the shared 14's 29) and recovers 16 (15 of 16 in common) at a held-out KL of 0.182. Pruning just the 2-neuron pair of neuron 671 of layer 1 and neuron 813 of layer 2 loses 53 explanations (52 of them among the 15-neuron prune's 58, McNemar $p = 1.3 \times 10^{-5}$ against neuron 813 alone). That 2-neuron pair reaches a held-out KL of 0.4025. The *excess pairwise KL* of two neurons is the held-out KL rise when we prune both minus the sum of their two single-neuron rises, matching the four-point contrast of Kadu et al. (2026). For neuron 671 of layer 1 and neuron 813 of layer 2, the excess pairwise KL is +0.220. Every other neuron of the shared 14 has an excess pairwise KL with neuron 671 of layer 1 between −0.0003 and +0.0007. Conversely, dropping neuron 813 of layer 2 from the 15-neuron set leaves 14 pruned neurons that still include neuron 671 of layer 1. That prune cuts lost explanations from 58 to 9 and held-out KL from 0.402 to 0.103.

**Both interacting neurons concentrate on the first token.** Neither neuron has an unusually large column norm: neuron 671 of layer 1 has 0.498 against its layer median of 0.511, and neuron 813 of layer 2 has 0.449 against 0.509. On the 20,000-token corpus sample, however, both fire strongly at token position 0. Neuron 813 of layer 2 has a mean position-0 activation of −1,638.3 (maximum magnitude 1,957.4) against a 99th-percentile magnitude of 0.046 on all later tokens. Neuron 671 of layer 1 has a mean position-0 activation of −4.27 (maximum magnitude 6.89) against a 99th-percentile magnitude of 0.61 on later tokens, whereas neuron 765 of layer 12 has a mean position-0 activation of 0.060. These measurements are MLP neuron activations rather than the residual-stream states measured by Sun et al. (2024), who report massive activations at the starting token that act as constant biases and draw attention. Our observation that both neurons concentrate at position 0 suggests that they jointly sustain a starting-token representation. Under that hypothesis, neuron 813 of layer 2 cushions the removal of neuron 671 of layer 1, resembling the self-repair that McGrath et al. (2023) report in later layers, until pruning both removes the mechanism.

**What the newly broken explanations have in common.** Adding neuron 671 of layer 1 to the 14 shared neurons breaks 42 explanations that kept on the shared 14 (and 38 when added to neuron 813 of layer 2 alone, with 35 in common). We call these 42 poles *newly broken* and the remaining 240 poles that still keep on the 15-neuron prune *surviving*. The newly broken poles share three properties:

- **Deeper layers.** All 42 sit in layers 2 to 23, since a layer-1 write cannot reach layers 0 or 1. Their median layer is 15.0 against 9.0 for the 240 surviving poles (Mann-Whitney $p = 0.0011$). Even restricting to layers 2 to 23, 31 of the 42 newly broken poles (73.8%) sit in the deeper half (layers 12 to 23), against 110 of 201 surviving poles above layer 1 (54.7%, Fisher exact $p = 0.026$).
- **Smaller margins.** Their median margin above the nearer review threshold is 0.046 against 0.109 for surviving poles (Mann-Whitney $p = 0.0029$). Across the four margin quarters from nearest a review threshold to furthest, the 42 newly broken poles fall 13, 14, 9 and 6, against 44, 54, 64 and 78 for surviving poles. Both tests fail across both pole signs: 23 fail sensitivity and 19 fail specificity, on 24 positive and 18 negative poles.
- **Larger maximum-activation ratio shifts.** Adding neuron 671 of layer 1 lowers median activation correlation across both newly broken (−0.062) and surviving (−0.051) poles. However, it shifts the maximum-activation ratio more than twice as much on the newly broken poles: a median absolute shift of 0.092 against 0.042 for surviving poles (Mann-Whitney $p = 0.0062$).

**What this means for measured-drop ranking.** Measured-drop ranking evaluates each prune alone. Alone, neuron 671 of layer 1 raises the scoring KL by only 0.000037 and the held-out KL by 0.0009, making it look nearly inert. Measured-drop ranking therefore cannot detect an excess pairwise KL such as the +0.220 jump of neuron 671 of layer 1 with neuron 813 of layer 2. Table 4 avoided this pair only because neuron 813 of layer 2 already raised the scoring KL sharply on its own (measured drop −0.112) and neuron 671 of layer 1 had a slight negative drop. Any pair of mutually compensating neurons that each look safe alone would pass measured-drop ranking and still degrade the model together.

## Discussion

In Qwen2.5-0.5B-Instruct, gradient times weight on the KL to the base model does not find a wrapper whose removal restores the base model. It finds neurons whose removal brings back some explanations, more than chance at small $K$, but it breaks more explanations than it brings back, and it moves the model further from the base. Jain et al. (2024) found the opposite in small models fine-tuned at a small learning rate, mostly on synthetic tasks. Our setting differs in three ways that could explain it. The model is larger and trained on natural text. Instruction tuning is a long fine-tune on broad data, not a short one on a related synthetic task. And our old task is the base model's whole next-token distribution, not one capability.

The 16 explanations that come back at 5 neurons are not a clean wrapper, and the single-neuron decomposition reveals why. Pruning neuron 813 of layer 2 alone recovers 16 explanations and loses 27 at a held-out KL of 0.182, reproducing almost the entire effect of the top 5 and shared 14 prunes. Its large position-0 activation (−1,638.3) distorts downstream activations broadly enough to nudge some small-margin failed poles back over a review threshold while pushing more kept poles below it. Ranking by measured drop finds a cleaner set: it loses 2 to 11 explanations in place of 26 to 123, and lowers held-out KL. But that cleaner set brings back no more than random prunes do at 5 and 15 neurons (Table 4). A closer old task does not help either: scored on the failed explanations' own texts, the top 5 neurons bring back the same 16 (Table 3). Without such a set, the result agrees with the earlier finding that the instruct change is spread over almost every neuron ([`docs/analyses/base-instruct.md`](../../docs/analyses/base-instruct.md)): no small set of neurons holds it.

The failure of the first order is itself a warning for any pruning step that ranks neurons by gradient times weight, as Jain et al.'s does, and the pairwise interaction extends that warning to measured-drop ranking. In this model, a few neurons with ordinary column norms and modest scores do great harm when pruned. Moreover, two position-0 neurons interact super-additively. Neuron 671 of layer 1 looks nearly harmless alone (+0.0009 held-out KL, 7 lost), yet adds +0.202 held-out KL and 29 lost explanations on top of the shared 14. On top of neuron 813 of layer 2 alone, it adds +0.220 excess pairwise KL and 26 lost explanations. A pruning study that ranks by the score, or even by single-neuron measured drops without sequential re-measurement, can remove pairs that the model depends on jointly (Kadu et al., 2026).

## Limitations

- **One pair.** Qwen2.5-0.5B is the only pair with enough failed explanations. Qwen2.5-1.5B has 10, too few for this test.
- **One score, in one step.** We use Jain et al.'s one-step gradient times weight. An iterative prune or a second-order score could find a different set. Measured-drop ranking takes the measured drops of the top 500 neurons by score, so a neuron with a small score but a large drop is never tried, and the drops are not re-measured as the set grows. As Table 5 shows, one-pass measured-drop ranking also misses pairwise interactions.
- **The base model's whole distribution as the old task.** Jain et al. use one task's loss. A failed-text prune recovers no more at 5 neurons and loses more from 15 neurons on (Table 3), but other task losses were not tried.
- **Writes, not activations.** Pruning a neuron's write keeps its activation, so a pruned passing pole is still read. An input-row prune is the same change for every other pole (Table 3).
- **One interaction pair tested in depth.** Table 5 decomposes the $K$ = 15 difference between the write and input-row sets. Larger $K$ prunes may contain further multi-neuron interactions that we did not enumerate.
- **Three seeds.** Each random null has three seeds.
- **A rescaled firing threshold.** The keep test rescales each pole's firing threshold by its maximum-activation ratio.

## Conclusion

Pruning the top 5 instruct neurons by gradient times weight on the KL to the base model brings back 16 of the 63 explanations that instruction tuning breaks, more than random prunes. But it breaks 26 others, raises the held-out KL that it was meant to lower, and does more harm as more neurons go. Nearly all of that small-set effect comes from position-0 neuron 813 of layer 2, and the 30-explanation gap at 15 neurons comes from its non-additive interaction with neuron 671 of layer 1 rather than from neuron 671 alone. Measured-drop ranking lowers held-out KL and loses few explanations, but brings back no more than random prunes up to 15 neurons and remains blind to pairwise interactions. In Qwen2.5-0.5B, instruction tuning's effect on the explained neurons is not a thin wrapper that either ranking can find.

## References

- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Jain, S., Kirk, R., Lubana, E. S., Dick, R. P., Tanaka, H., Grefenstette, E., Rocktäschel, T., & Krueger, D. (2024). *Mechanistically analyzing the effects of fine-tuning on procedurally defined tasks*. ICLR 2024. [arXiv:2311.12786](https://arxiv.org/abs/2311.12786).
- Kadu, A., Kalyanasundaram, A., & Krishnan, A. (2026). *What can activation patching actually establish? Reachable-state geometry and the limits of mechanistic evidence*. [arXiv:2611.39166](https://arxiv.org/abs/2611.39166).
- McGrath, T., Rahtz, M., Kramár, J., Mikulik, V., & Legg, S. (2023). *The hydra effect: Emergent self-repair in language model computations*. [arXiv:2307.15771](https://arxiv.org/abs/2307.15771).
- Sun, M., Chen, X., Kolter, J. Z., & Liu, Z. (2024). *Massive activations in large language models*. First Conference on Language Modeling (COLM 2024). [arXiv:2402.17762](https://arxiv.org/abs/2402.17762).
- Syed, A., Rager, C., & Conmy, A. (2023). *Attribution patching outperforms automated circuit discovery*. [arXiv:2310.10348](https://arxiv.org/abs/2310.10348).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### A. Reproduce

The run reads every VERIFIED pole of Qwen2.5-0.5B from `wiki/`, with errata applied. It loads the base model in float32 on the GPU, and the instruct model on the CPU, only to take the instruct change. We keep the base model's log-probabilities on the 40,000 tokens on the CPU in float16. A random prune's neurons come from one generator per seed. The run took about 45 minutes on one GPU with 12 GB.

    uv run python scripts/wrapper_prune.py --base Qwen/Qwen2.5-0.5B --device cuda --out runs.jsonl
    uv run python scripts/wrapper_prune_check.py --base Qwen/Qwen2.5-0.5B --device cuda \
        --results runs.jsonl --out check.jsonl
    cat runs.jsonl check.jsonl > papers/wrapper-prune/results.jsonl
    uv run python scripts/wrapper_prune_stats.py papers/wrapper-prune/results.jsonl
    uv run python scripts/paper_figures.py

The two variants of Table 3 (#7071) ran on the same GPU, in about 20 minutes each. Each writes its own file, and every row names its `unit` and `loss`. The paper's own rows have neither field, and count as `write` and `base`. We wrote the variant files before adding those fields to the base rows, so a short script added each file's values when merging them:

    uv run python scripts/wrapper_prune.py --base Qwen/Qwen2.5-0.5B --device cuda --unit input \
        --out variant1.jsonl
    uv run python scripts/wrapper_prune.py --base Qwen/Qwen2.5-0.5B --device cuda --loss failed \
        --out variant2.jsonl
    cat variant1.jsonl variant2.jsonl >> papers/wrapper-prune/results.jsonl
    uv run python scripts/wrapper_prune_stats.py papers/wrapper-prune/results.jsonl --unit input --paper-poles
    uv run python scripts/wrapper_prune_stats.py papers/wrapper-prune/results.jsonl --loss failed --paper-poles

The measured-drop ranking of Table 4 (#6892) ran on the same GPU in about 100 minutes, 500 single prunes and the 16 conditions. Its rows name `rank` as `measured`, and the other rows count as `gradient`. Its `measured` row holds each candidate's drop:

    uv run python scripts/wrapper_prune.py --base Qwen/Qwen2.5-0.5B --device cuda --rank measured \
        --out measured.jsonl
    cat measured.jsonl >> papers/wrapper-prune/results.jsonl
    uv run python scripts/wrapper_prune_stats.py papers/wrapper-prune/results.jsonl --rank measured --paper-poles

The single-neuron and pairwise decomposition of Table 5 and Figure 4 (#7164) ran in float32 on Apple MPS with three random layer-1 seeds (`--seeds 3`) on the 358 paper poles remaining in `wiki/` (357 reproducing on base):

    uv run python scripts/wrapper_prune_single.py --base Qwen/Qwen2.5-0.5B \
        --results papers/wrapper-prune/results.jsonl --device mps --seeds 3 \
        --out papers/wrapper-prune/results-l1-n671.jsonl
    uv run python scripts/wrapper_prune_single_stats.py papers/wrapper-prune/results-l1-n671.jsonl
    uv run python scripts/paper_figures.py

`results.jsonl` holds a `base` row for each pole and a `scores` row with every neuron's score. It holds a `summary` row for each condition, with the neurons pruned, the keep share and the held-out KL. It holds a `pole` row for each pole and condition, and a `single` row for each of the top 10 neurons pruned alone. `results-l1-n671.jsonl` holds the single-neuron, shared-14, random layer-1, partner keep-test, `neuron_profile` and `kl_interaction` rows of Table 5 and Figure 4.

### B. Paired tests for each seed

**Table 6.** Top pruning against each random prune of the same $K$, on the same poles. *Recovered p* is the exact McNemar test on the 63 explanations that fail on the instruct model, and *lost p* the test on the 299 that keep.

| $K$ | Seed | Random recovered | Random lost | Recovered $p$ | Lost $p$ |
| --- | --- | --- | --- | --- | --- |
| 5 | 0 | 1 | 1 | $6.1 \times 10^{-5}$ | $6.0 \times 10^{-8}$ |
| 5 | 1 | 0 | 0 | $3.0 \times 10^{-5}$ | $3.0 \times 10^{-8}$ |
| 5 | 2 | 4 | 0 | 0.0018 | $3.0 \times 10^{-8}$ |
| 15 | 0 | 1 | 2 | $4.9 \times 10^{-4}$ | $6.9 \times 10^{-18}$ |
| 15 | 1 | 0 | 3 | $2.4 \times 10^{-4}$ | $1.6 \times 10^{-15}$ |
| 15 | 2 | 2 | 1 | 0.0074 | $5.4 \times 10^{-17}$ |
| 50 | 0 | 5 | 2 | 0.021 | $2.4 \times 10^{-19}$ |
| 50 | 1 | 3 | 4 | 0.0018 | $5.1 \times 10^{-17}$ |
| 50 | 2 | 6 | 2 | 0.049 | $1.4 \times 10^{-20}$ |
| 150 | 0 | 9 | 5 | 0.8 | $1.8 \times 10^{-34}$ |
| 150 | 1 | 7 | 9 | 0.45 | $4.2 \times 10^{-32}$ |
| 150 | 2 | 6 | 8 | 0.3 | $2.1 \times 10^{-32}$ |
| 500 | 0 | 13 | 21 | 0.8 | $1.1 \times 10^{-33}$ |
| 500 | 1 | 14 | 14 | 0.66 | $6.1 \times 10^{-38}$ |
| 500 | 2 | 15 | 14 | 0.5 | $6.1 \times 10^{-38}$ |

### C. Who did the work

Claude Opus 5.5 in Claude Code wrote the initial plan, code, analysis and text (#5163, #7071, #6892). Gemini in Antigravity added the single-neuron and pairwise interaction study of neuron 671 of layer 1 and neuron 813 of layer 2, its figure and the final revision (#7164). Earlier automated runs wrote and reviewed the explanations and their test prompts.

## Addenda

### 2026-12-31: the scores with exact gradients (#15636)

The neuron scores take gradients through attention. The stored scores ran on a CUDA GPU (`--device cuda`), before we found that PyTorch's fused attention kernels there give wrong gradients for pythia-70m and small errors for Qwen2.5-0.5B ([`docs/analyses/cuda-attention-gradients.md`](../../docs/analyses/cuda-attention-gradients.md)). `scripts/wrapper_prune.py` now runs its gradient pass inside `exact_attention_grads`. We measured the three stored score rows again on an Apple M1 Max CPU: `write`/`base`, `input`/`base` and `write`/`failed`. A CPU run does not use the CUDA kernels. The keep tests, held-out KL, single-neuron drops and measured drops are forward passes, so their stored values stand.

**No claim changes.** The sets of the top 5, 15, 50, 150 and 500 neurons are the same in all three variants, and the top 10 order is the same. The top 500 candidates of the measured-drop ranking are the same set. So every pruned set, every matched random set, the measured-drop ranking and every keep share stay the same.

**Table A1.** The new scores against the stored CUDA scores, over the 116,736 neuron scores of each variant.

| Variant | Scores equal at 8 decimals | Largest absolute difference | Median absolute difference |
| --- | ---: | ---: | ---: |
| `write`/`base` | 55,070 | $1.21 \times 10^{-5}$ | $10^{-8}$ |
| `input`/`base` | 38,656 | $2.42 \times 10^{-5}$ | $10^{-8}$ |
| `write`/`failed` | 40,230 | $2.46 \times 10^{-5}$ | $10^{-8}$ |

Relative differences are largest near zero, where the stored score rounds to 8 decimals, and they move no neuron into or out of the top 500. `addendum-exact-scores.jsonl` holds the three new score rows. We computed them with `wrapper_prune.scores` on the CPU for the same corpus windows and the same failed-pole split as the stored run, on the `wiki/` records of commit 9c696ad71.
