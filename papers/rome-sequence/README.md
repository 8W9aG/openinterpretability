# How do neuron explanations fail as ROME edits pile up at one layer?

Sequential edits can make a language model collapse. When do its neuron explanations fail? We tested 180 explanations during sequences of 100 edits to pythia-70m with ROME, AlphaEdit and MEMIT, and repeated one order across all 1,035 reviewed poles. We found that the explanations above a ROME edit fade steadily with the layer's weight distance $d$, as $88 \, e^{-0.24 d}$, with no threshold, and more slowly than under random edits of the same norms. AlphaEdit keeps no more explanations per edit. MEMIT spreads each edit over three layers and caps its size more tightly, keeping 78 of 88 explanations after 50 edits against 16 under ROME. The cap does most of that: ROME with MEMIT's cap keeps 63, and after 80 edits it keeps more than MEMIT. Later edits grow because the cap rises with the layer's output. Holding each cap at its base value raises the mean count after 100 edits from 6 to 55 for ROME and from 14 to 75 for MEMIT. Across all 463 base-passing poles above layer 2, the same ranking holds (from 4% for AlphaEdit to 74% for held-cap MEMIT at 100 edits), so holding the edit cap is the main lever for preserving explanations under sequential editing.

**Status:** Published 2026-12-28. Changes since are in the addenda at the end.

## Introduction

A model editor changes one fact that a language model has learned, with a change small enough to leave the rest of the model alone. ROME does this with one rank-one change to one MLP's output matrix (Meng et al., 2022). A single edit can be precise, but an editor that is useful in practice must make many edits, one after another. Gupta et al. (2024) found that under such sequences ROME and MEMIT first forget slowly and then collapse, losing almost all earlier edits and their downstream skill at once. They attribute both phases to the edited layer drifting away from its starting weights. Their evidence is that the drift and the forgetting coincide, which is a correlation, not a causal test (`docs/literature/editing-at-scale-forgetting.md`).

Benchmarks of editing, such as those of Gupta et al. (2024), measure behaviour: whether edited facts are recalled, whether neighbouring facts change, and how downstream tasks score. They do not say what happens to the units inside the model. A set of tested explanations of single neurons allows a finer test. An explanation is a claim about what makes one neuron fire, checked against test prompts that a second model wrote to break it. When the model changes, each explanation can be tested again on its own test prompts. This gives a count of explained structure that survives, unit by unit, as edits accumulate.

Our earlier paper made 10 single ROME edits to pythia-70m, each on the base model, and found that one edit breaks no more explanations than a random edit of its size (`papers/rome-keep/`). The present paper asks what happens when the edits pile up. Its contributions are these:

- A sequence of 100 ROME edits at one layer of pythia-70m, with all 180 explanations that passed the adversarial review tested again at 19 checkpoints.
- A matched null: a sequence of random rank-one edits, each with the norm of the corresponding ROME edit.
- A test of the shape of the decline: whether explanations fail gradually, at a jump in weight change, or not at all.
- A record of how the edits themselves change along the sequence, with the loss and the recall of the edited facts.
- The rate over three orders of facts, with an interval over orders, at layers 2 and 3 (#6987).
- A second editor, AlphaEdit (Fang et al., 2025), at layer 2 over the same three orders, against ROME and against its own random null.
- A third editor, MEMIT (Meng et al., 2023), over layers 0 to 2 and layers 1 to 3, against ROME and against its own random null (#15703).
- Each of the two editors with the other's cap on the size of an edit, to separate the cap from the spread over layers.
- The reason that later edits are larger, from a test that holds the editor's cap on an edit fixed.
- A test of what tells the explanations that fail and pass again from those that fail for good.
- A replication of one order (5362) across all 1,035 reviewed explanations of pythia-70m for ROME, MEMIT, AlphaEdit and both caps held at their base values, with matched random nulls (#16004).

The question belongs to research question 4 of `docs/research-questions.md`, which asks when an explanation carries across a change of the model.

## Related work

**Sequential editing.** Gupta et al. (2024) edit GPT2-XL and GPT-J with ROME and MEMIT, one fact at a time from CounterFact. They report two phases: gradual forgetting of earlier edits and a gradual fall in downstream scores, then a sudden collapse at one edit. In their data the collapse comes after about 100 to 1,000 ROME edits, and the normalised weight distance of a collapsing edit is far larger than that of a normal one. Our test uses their design at a much smaller scale, and it adds the unit-level measure that their benchmarks lack.

**Rank-one editing.** ROME locates a fact in a middle MLP and writes it with a rank-one change $W \to W + \Lambda u^\top$ (Meng et al., 2022). Here $u = C^{-1} k^*$ is set by the subject's key $k^*$ and the second moment $C$ of the layer's hidden activations. MEMIT spreads the change over several layers (Meng et al., 2023), and we run it here one fact at a time. Our ROME paper found that the explanations which flip under a single edit tend to sit near one of the review's thresholds, and that their input weights tend to face the edit's write (`papers/rome-keep/`).

**Random changes as a null.** A random change of the same norm is the repo's standard comparison for a keep test. On Qwen2.5-0.5B, a random change as large as instruction tuning flips about as many explanations as the tuning does (`papers/random-change-keep/`). Our traffic map found that the damage of a random change depends strongly on where it is placed (`papers/traffic-map/`). Here the place is fixed, and the comparison is between structured and random directions at that place.

## Method

**Model and explanations.** The model is pythia-70m (Biderman et al., 2023), with 6 layers and 2,048 MLP neurons in each. Our set of tested explanations holds 180 explanations of its MLP neurons that passed the adversarial review, 4 more than when `papers/rome-keep/` was run. Following Cammarata (2026), each explains one *pole*, the positive or the negative side of one neuron's activation. An explanation passes when it survives an adversarial review (`docs/PROTOCOL.md`). An agent that did not write the explanation wrote test prompts to break it. Among other tests, the pole then fired on at least 60% of the positive test prompts and stayed quiet on at least 80% of the negative ones. A pole *fires* when its activation reaches its threshold, a quarter of the largest activation that its scan recorded.

**The edits.** We made 100 counterfactual edits, each of the form "{city} is located in the country of" followed by a wrong country of one token, such as Baghdad to Turkey. Each of 100 cities is edited once. The cities' order and their new countries are drawn with seed 5362, and the new country is never the true one. Every edit is at layer 2, the layer of `papers/rome-keep/`, with that paper's fit. There, $k^*$ is the mean hidden activation at the subject's last token after 10 corpus prefixes. $v^*$ is fitted by Adam, with a KL term that keeps the subject's other predictions. Each edit is fitted on the model as the earlier edits left it. $C$ is fixed at the base model's second moment, which ROME computes once as a constant (Meng et al., 2022). Here it comes from our scan corpus, not from Wikipedia.

**The null.** The $n$-th random edit is $\Lambda' u'^\top$, with $\Lambda'$ and $u'$ Gaussian and scaled to the norms of the $n$-th ROME edit's $\Lambda$ and $u$. The random edits are summed in the same way.

**Measures.** We test both sequences after 0, 1, 2, 3, 4, 5, 6, 8, 10, 13, 16, 20, 25, 30, 40, 50, 60, 80 and 100 edits. At each checkpoint we measure:

- **Keeps.** We run the keep test of `papers/random-change-keep/` on every pole. An explanation *keeps* when it passes its tests on the base model and on the edited model. On the edited model, the threshold is scaled by the ratio of the pole's largest activation after the change to its largest before, both on a 20,000-token sample of the scan corpus.
- **Weight distance.** The distance $d_n$ of layer 2's output matrix from its start:

$$
d_n = \frac{\lVert W_n - W_0 \rVert_F}{\lVert W_0 \rVert_F} .
$$

- **Edits.** We call the share of edits so far whose new country is the model's top prediction *retention*. We also check whether the latest edit made its new country the top prediction.
- **Loss.** The model's mean next-token loss on the 20,000-token sample.

**Statistics.** For each checkpoint we give the keep count with a 95% Wilson interval, and an exact McNemar test of ROME against random over the same poles. To ask whether the decline has a threshold, we fit one rate $h$ to each sequence,

$$
K(d) = N \, e^{-h d} ,
$$

by least squares on the log scale through the base point, where $K$ is the number of explanations above the layer that keep and $N$ = 88. A constant $h$ gives the same proportional net decline per unit of distance. A threshold would show as a poor fit, with a step that no constant rate explains. The interval on $h$ comes from 2,000 bootstrap draws of the poles.

**Other orders, a second layer and AlphaEdit.** For #6987 we ran 8 more sequences, each with its own random null:

- ROME at layer 2 with order seeds 5363 and 5364, beside the first run with seed 5362.
- ROME at layer 3 with order seeds 5362, 5363 and 5364.
- AlphaEdit at layer 2 with order seeds 5362, 5363 and 5364.

The order seed sets the cities' order and their new countries, and the null's seed is the same. These runs test the same 180 poles as the first run, on an Apple GPU, so they test 12 checkpoints: 0, 1, 2, 3, 5, 8, 13, 20, 30, 50, 80 and 100 edits. To compare runs, we fit every rate at these 12 checkpoints only. A random sequence that reaches 0 keeps loses that checkpoint from its fit, on the log scale. The interval over orders is a $t$ interval with 2 degrees of freedom. Two poles read differently on the base model on the Apple GPU than in the first run, L0 N1625-negative and L3 N1350-positive. Each run's keep test uses its own base readings.

**AlphaEdit.** AlphaEdit projects each update onto the null space of the keys that it must keep (Fang et al., 2025). We follow its single-layer form. The projector $P$ keeps the eigendirections of $C$ with an eigenvalue below $10^{-2}$, which is 773 of 2,048 directions at layer 2. The $n$-th update is $\Delta W = r u^\top$, with

$$
u = \left( P (K_p K_p^\top + k^* k^{*\top}) + \lambda I \right)^{-1} P k^* ,
$$

where $r = v^* - W k^* - b$ is the residual at the new key, $K_p$ holds the keys of the earlier edits, and $\lambda$ = 0.1. So each update is rank one, like ROME's. With $\lambda$ = 1, an update wrote only about 75% of $r$ at its key, and the first edits failed. With 0.1 it writes at least 94% of $r$, and 97% on average. $k^*$ and $v^*$ come from the same fit as ROME's.

**MEMIT.** MEMIT spreads each edit over a range of layers up to a last layer $L$ (Meng et al., 2023). It fits a target $z$ for the hidden state after layer $L$, at the subject's last token. It then goes up through the range, and layer $l$ writes an equal share of what remains,

$$
r_l = \frac{z - h_L}{L - l + 1} , \qquad \Delta W_l = r_l u_l^\top , \qquad u_l = \left( \lambda C_l + k_l k_l^\top \right)^{-1} k_l ,
$$

where $h_L$ and the key $k_l$ are read again after each layer's write. We make one edit at a time, as for ROME. In pythia-70m, the MLP's output adds directly to the hidden state after the layer, so ROME's fit at layer $L$ gives $z$, with the same steps. Only the cap on the fitted change differs. ROME's cap is 4 times the norm of the MLP's output, and MEMIT's is 0.75 times the norm of the hidden state after layer $L$. The authors give these multipliers in the GPT-J settings for [ROME](https://github.com/kmeng01/rome/blob/main/hparams/ROME/EleutherAI_gpt-j-6B.json) and [MEMIT](https://github.com/kmeng01/memit/blob/main/hparams/MEMIT/EleutherAI_gpt-j-6B.json). On our facts, MEMIT's cap is about half of ROME's on the base model. With one layer, $\lambda$ = 0 and ROME's cap, the edit is ROME's. Meng et al. (2023) use $\lambda$ = 15,000 on GPT-J, for batches of up to 10,000 facts. For one fact here, that value writes only 11% to 17% of $r_l$. We fixed a rule before any explanation was tested: the largest power of ten at which five pilot edits write at least 90% of $r_l$ on average. It gives $\lambda$ = 100, which writes 96% to 97%.

We ran layers 0 to 2, beside ROME at layer 2, and layers 1 to 3, beside ROME at layer 3, with the same three orders. In each pair the last edited layer is the same, so the same explanations lie above it. MEMIT's null draws a random rank-one edit for each layer, with the norm of MEMIT's write there. MEMIT's weight distance is taken over its three matrices together, so its rate per unit of distance does not compare directly with ROME's. We therefore compare the two editors at equal numbers of edits.

MEMIT differs from ROME in two ways, the spread over layers and the tighter cap. To tell them apart, we ran all four combinations: each editor with its own cap and with the other's, over the same facts, orders and explanations. We ran MEMIT with ROME's cap first, by mistake, and found the difference in the authors' code afterwards. We then added the other two conditions, so this comparison was not in our plan.

**The size of an edit.** A ROME edit has the norm $\lVert r \rVert \cdot g$, with $g = \lVert u \rVert / (u^\top k^*)$. So its growth is the product of the growth of the residual $r$ and that of the key's gain $g$. The fit of $v^*$ caps the residual at 4 times the norm of the layer's output at the subject, on the model as it is then. The authors' released code for ROME does the same. We fitted the same 100 facts at layer 2 in three ways: in sequence with this cap, in sequence with each fact's cap held at its value on the base model, and each fact alone on the base model. Growth is the ratio of the geometric mean of edits 6 to 100 to that of the first five.

**Explanations that pass again.** At the 12 checkpoints, an explanation *returns* when it fails at one checkpoint and keeps at a later one. Otherwise a failure is *for good*. The pass marks of 60% and 80% are the test's *gates*, one for each score. The *margin* is the smaller of sensitivity minus 0.60 and specificity minus 0.80. We ask if the margin on the base model, or the margin at the first failure, tells which explanations return. The measure is the AUROC, the chance that a returning explanation has the larger margin. An early failure leaves more checkpoints in which to pass again, so we compare only explanations that first fail at the same checkpoint.

**Holding the cap.** A *moving cap* uses the current model on each fact’s prompts. A *held cap* uses the original model on those same prompts. For ROME we took four times the norm of the mean MLP output at layer 2. For MEMIT we took 0.75 times the norm of the mean hidden state after layer 2. We fitted the edit on the current model with that cap or half of it. The cap applies to the target change. It does not bound the weight distance or each of MEMIT's three writes.

**Prediction across editors.** We used the original caps and the three editors whose edits end at layer 2. At each of the 11 shared checkpoints after the start, let $n$ be the edit count. We predicted the count that keeps as $88 \exp[-a d (d/n)^{\beta}]$. The ratio $d/n$ is the net distance per edit. Changes can cancel, so this ratio differs from the mean of the edit norms.

We left out one editor with all three orders and fitted the other two together. For each $\beta$ from −1 to 1 in steps of 0.01 we fitted $a$ by least squares on the log share, with no intercept. We took the pair with the least squared error and compared it with a separate fit with $\beta = 0$. We omitted zero counts from the fits and included them in the mean absolute error on the omitted editor. We repeated the comparison on the random sequences alone.

**Expanded sample.** To test whether the 180-pole sample reflects the full set of reviewed poles, we repeated order 5362 on every reviewed neuron pole of pythia-70m at commit `9d9f81a54` with errata applied. Three moving-cap sequences end at layer 2: ROME at layer 2, MEMIT over layers 0 to 2, and AlphaEdit at layer 2. Two held-cap sequences repeat ROME at layer 2 and MEMIT over layers 0 to 2 at full base scale. Each sequence runs with its matched random null at the 12 shared checkpoints on the Apple GPU in float32. We evaluate the original 180-pole subset on the exact same edits to separate sample effects from run-to-run variation.

**Figures.** Figure 1 moves: it adds the checkpoints in order of edits, so that a reader sees the decline unfold.

## Do the explanations below the edit stay as they were?

The question is a check of the method. A ROME edit changes only the output matrix of one MLP, so no neuron at or below that layer can change its activation. All 92 explanations at layers 0 to 2 kept at every checkpoint of both sequences, from the first edit to the hundredth. The keep test therefore reads no change where none is possible, and every flip in the rest of the paper is above the edit.

## How do the explanations above the edit fail?

The question is whether the 88 explanations above layer 2 fail gradually, at a jump in weight change, or not at all. They fail gradually, in step with the weight distance (Figure 1 and Table 1). After one ROME edit 83 keep, after 10 edits 57, after 30 edits 31 and after 100 edits 4. A single rate fits the decline well: $h$ = 0.24 per unit of distance (95% interval 0.20 to 0.31), with $R^2$ = 0.98 on the log scale. So the net loss of explanations is about the same for each unit of weight change, early and late, and the decline has no threshold that these checkpoints resolve.

![As ROME edits pile up, the explanations above the layer fade steadily, with no threshold, and more slowly than under random edits of the same size.](media/decay.svg)

**Figure 1.** As ROME edits pile up, the explanations above the layer fade steadily, with no threshold, and more slowly than under random edits of the same size. The poles above layer 2 of pythia-70m whose explanations still pass their test prompts, against the weight distance of layer 2, at each checkpoint of 0 to 100 edits. Circles are the ROME sequence, and triangles the random sequence of the same norms. The curves are $88 \, e^{-h d}$, fitted to each sequence. The marks appear in order of edits.

**Table 1.** The explanations above layer 2 that keep, out of 88, with a 95% Wilson interval, at selected checkpoints, with the weight distance and the loss. The last column is the exact McNemar $p$ of ROME against random over the same poles.

| Edits | ROME keeps | Distance | Loss | Random keeps | Distance | Loss | McNemar $p$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 88 | 0 | 3.45 | 88 | 0 | 3.45 | 1 |
| 1 | 83 [0.87, 0.98] | 0.20 | 3.46 | 85 [0.90, 0.99] | 0.20 | 3.47 | 0.73 |
| 3 | 78 [0.80, 0.94] | 0.56 | 3.51 | 63 [0.61, 0.80] | 0.54 | 3.77 | 0.0026 |
| 5 | 77 [0.79, 0.93] | 0.66 | 3.53 | 63 [0.61, 0.80] | 0.64 | 3.82 | 0.016 |
| 10 | 57 [0.54, 0.74] | 2.04 | 4.23 | 41 [0.37, 0.57] | 1.93 | 5.53 | 0.011 |
| 20 | 47 [0.43, 0.63] | 3.66 | 5.66 | 21 [0.16, 0.34] | 3.57 | 8.05 | 0.0001 |
| 30 | 31 [0.26, 0.46] | 4.84 | 7.14 | 11 [0.07, 0.21] | 4.80 | 9.53 | 0.0005 |
| 50 | 16 [0.12, 0.28] | 6.95 | 9.33 | 7 [0.04, 0.16] | 6.85 | 11.31 | 0.064 |
| 100 | 4 [0.02, 0.11] | 11.98 | 12.78 | 2 [0.01, 0.08] | 11.79 | 14.40 | 0.63 |

The fit is not perfect, and 18 checkpoints with gaps of up to 20 edits can resolve only a coarse shape. In the middle of the sequence, from about 10 to 30 edits, ROME keeps a few more explanations than the fitted curve, which suggests a slightly slower decline there. But no interval of the sequence loses explanations much faster than the rest for its step in distance. Between checkpoints, the loss per unit of distance is highest in the first edits, at about 20 to 30 explanations per unit, and it falls as fewer explanations remain, as a constant rate predicts.

The failures are not one-way. 40 of the 88 explanations flip at some checkpoint and pass again at a later one, and 46 under the random sequence. The rate $h$ therefore describes the net decline, not a risk of failing for good. A flip is a pole crossing a gate, and our earlier keep tests found that the poles which flip under a change mostly sit near a gate on the base model (`papers/random-change-keep/`, `papers/rome-keep/`). As edits accumulate, such a pole can cross back and forth before it fails for good.

## Is a ROME sequence gentler than random edits of its size?

The question is whether the direction of the edits matters, or only their size. It matters. The random sequence of the same norms erases explanations faster, at a rate of 0.34 (0.29 to 0.41, $R^2$ = 0.94), against 0.24 for ROME. The two intervals overlap a little, so the paired test at each checkpoint carries the comparison. At every checkpoint from 3 to 30 edits, ROME keeps more explanations over the same poles, by 13 to 26, with exact McNemar $p$ from 0.00002 to 0.019 (Table 1). After 40 edits the gap is no longer significant, because few explanations remain under either sequence. The two sequences reach almost the same weight distance, 11.98 and 11.79 after 100 edits, so the difference is in the directions, not in the size.

The loss tells the same story (Figure 2). It rises from 3.45 to 12.78 under ROME and to 14.40 under the random edits. At 10 edits it is 4.23 under ROME and 5.53 under random edits. This agrees with our single-edit result, where ROME edits flipped fewer explanations in total than random edits of their norms, although not significantly (`papers/rome-keep/`). Here the gap holds while the edits pile up.

## How do the edits change along the sequence?

The question is what drives the decline in the number of edits. Later edits are larger (Figure 2). The first five edits have a mean norm of 6.2, and edits 6 to 100 a mean of 26.3, with a largest edit of 42.6. Layer 2's output matrix has a norm of about 22.6, so even the first edit, at 4.6, is about a fifth of the layer's norm. The weight distance therefore grows fast: past 1 between 6 and 8 edits, and to 12 after 100.

![Later edits are larger, and the loss rises with them.](media/edits.svg)

**Figure 2.** Later edits are larger, and the loss rises with them. Left: the Frobenius norm of each of the 100 ROME edits, in the order made. Right: the language-model loss on 20,000 corpus tokens after each checkpoint, for the ROME sequence (circles) and the random sequence of the same norms (triangles).

This accounts for the shape in the number of edits. One of the steepest falls in explanations comes between edits 5 and 10, from 77 to 57, which is where the edits grow from about 6 to 15 to 24 in norm. Counted in weight distance, however, that interval loses no more than the rest. So what looks like an acceleration over the number of edits is the growth of the edits themselves.

The edits also stop holding. Retention of the edited facts falls to 0.4 after 10 edits, 0.17 after 30 and 0.09 after 100. The latest edit is the top prediction at 12 of the 18 checkpoints after the base. It fails at 2, 4, 6, 40, 50 and 60 edits. That is the forgetting of earlier edits that Gupta et al. (2024) describe, here alongside the loss of the model's own explained structure.

## Does the rate hold over orders and at another layer?

The question is whether the rate of the first run is a property of ROME at that layer, or of one order of facts. It holds over orders (Figure 3 and Table 2). At layer 2, the three orders give rates of 0.24, 0.26 and 0.23, a mean of 0.24 with a 95% interval of 0.20 to 0.28 over orders. Their random nulls give 0.33, 0.35 and 0.32. Each order's fit has $R^2$ of 0.98 or more. After 100 edits, 4 to 7 of the 88 explanations keep.

At layer 3, 60 reviewed poles lie above the edit. The rate is 0.26 (0.17 to 0.35) for the edits and 0.42 (0.19 to 0.64) for the random nulls. The fits are worse, with $R^2$ from 0.88 to 0.91, and the edits are larger: a mean norm of about 41 after the first five edits, against 26 at layer 2. So the explanations above layer 3 fall faster per edit, from 60 to 18, 23 and 27 by 13 edits. Per unit of distance, the rate is close to layer 2's.

In each of the 9 sequences, the edits have a lower rate than their random null. The chance of that under no difference is $2^{-9}$, about 0.002. Per order, the edits' rate is 0.69 to 0.77 of the null's, except one order at layer 3, where it is 0.46.

![Every sequence of edits fades the explanations above it more slowly than random edits of its size.](media/rates.svg)

**Figure 3.** In every group, the edits fade the explanations above them more slowly than random edits of their size. AlphaEdit's rate is lower, and so is its null's. The fitted rate $h$ of each sequence of 100 edits, by editor and layer, at 12 shared checkpoints. Circles are the editor's sequences, and triangles their random nulls. Small marks are single orders of facts. Large marks are the means, with a 95% $t$ interval over the three orders.

**Table 2.** The rate $h$ by editor and layer: the mean over three orders, with its 95% interval and the three values. The last columns are the mean weight distance and loss after 100 edits.

| Editor, layer | Sequence | Mean $h$ [95%] | Orders 5362, 5363, 5364 | Distance at 100 | Loss at 100 |
| --- | --- | --- | --- | --- | --- |
| ROME, 2 | edits | 0.24 [0.20, 0.28] | 0.24, 0.26, 0.23 | 11.7 | 11.5 |
| ROME, 2 | random | 0.33 [0.30, 0.36] | 0.33, 0.35, 0.32 | 11.8 | 14.5 |
| ROME, 3 | edits | 0.26 [0.17, 0.35] | 0.30, 0.24, 0.24 | 13.7 | 11.2 |
| ROME, 3 | random | 0.42 [0.19, 0.64] | 0.41, 0.51, 0.33 | 15.4 | 24.1 |
| AlphaEdit, 2 | edits | 0.17 [0.16, 0.18] | 0.16, 0.17, 0.17 | 21.0 | 13.0 |
| AlphaEdit, 2 | random | 0.23 [0.19, 0.27] | 0.21, 0.23, 0.24 | 21.1 | 19.7 |

## Is AlphaEdit gentler than ROME?

AlphaEdit projects the update away from the main directions of the corpus keys and penalizes changes on the keys of earlier edits (Fang et al., 2025). The question is whether that slows the loss of explanations. Per unit of distance it does: AlphaEdit's rate is 0.17 over three orders, below ROME's 0.24, and the intervals do not overlap. But this does not make AlphaEdit gentler per edit, for two reasons.

First, AlphaEdit's edits are about twice as large as ROME's. The projection takes out most of the directions that the layer's inputs use, so the update must be larger to write the same residual. The mean norm is 9 to 11 for the first five edits and 45 to 46 after them, against 6 to 9 and 24 to 27 for ROME. After 100 edits the distance is 21, against 12 for ROME.

Second, the rate itself falls with the scale of the distance. The random null of AlphaEdit's norms has a rate of 0.23, against 0.33 for the null of ROME's norms. The edits' rate is about 0.73 of the null's for both editors. So the decline is not exactly exponential in the distance, and a lower rate over a longer distance does not mean fewer failures.

Counted by edits, the two editors keep about as many explanations. We paired AlphaEdit and ROME over the same 88 poles for each order, at the 11 checkpoints after the base, which gives 33 exact McNemar tests. 5 of them reach $p$ < 0.05. AlphaEdit keeps more at 13 edits in two orders, 63 against 50 and 65 against 51 ($p$ = 0.019 and 0.007), and at 20 edits in the third, 55 against 43 ($p$ = 0.029). ROME keeps more at 8 edits in one order and at 50 edits in another ($p$ = 0.039 each). With 33 tests, about 2 would reach 0.05 by chance, and the significant gaps point both ways. After 100 edits, AlphaEdit keeps 3 to 4 explanations and ROME 4 to 7. The loss after 100 edits is 12.7 to 13.2 under AlphaEdit and 10.5 to 12.8 under ROME. The retention of the edited facts is low under both, 0.05 to 0.14 for AlphaEdit and 0 to 0.24 for ROME.

So at one layer of this small model, AlphaEdit's null-space projection does not save the explanations above the edit. It moves the damage into directions that the corpus rarely uses, but it needs larger edits to do so, and the explanations above fail at about the same rate per edit.

## Does it help to spread each edit over several layers?

MEMIT makes several small writes where ROME makes one, and the question is whether that saves the explanations above the edited layers. With its own cap, MEMIT keeps far more than ROME (Figure 4 and Table 3). At layers 0 to 2 it keeps 78.0 of 88 on average after 50 edits, against 15.7 under ROME at layer 2. It keeps significantly more in all three orders from 5 to 80 edits, by exact McNemar tests at 0.05. At layers 1 to 3 the same holds from 5 to 30 edits, and by 50 edits the two are level.

Most of this advantage comes from the cap, not from the spread. ROME with MEMIT's cap keeps 63.3 of 88 after 50 edits at layer 2. At both layers it keeps significantly more than ROME with its own cap, in all three orders from 8 to 30 edits. With the same tight cap, spreading the edit adds little at first. MEMIT keeps significantly more than ROME in one or two of three orders from 3 to 50 edits at layers 0 to 2, and in at most one at layers 1 to 3. Later the spread does harm. After 80 and 100 edits, MEMIT keeps fewer than ROME with the same cap, in two of three orders at layers 0 to 2 and in all three at layers 1 to 3.

![A tighter cap on each edit saves more explanations than spreading the edit over three layers.](media/memit.svg)

**Figure 4.** A tighter cap on each edit saves more explanations than spreading the edit over three layers. The explanations above the last edited layer that still pass, after each count of edits, as the mean of three orders of facts. Circles are ROME with its own cap, and triangles ROME with MEMIT's cap. Diamonds are MEMIT with ROME's cap, and squares MEMIT with its own cap. The edit axis has one step for each checkpoint, so it is not to scale.

**Table 3.** The explanations above the last edited layer that keep, for each editor with each cap, as the mean over three orders, with the model's loss in parentheses. The last edited layer is 2, with 88 explanations above it. Appendix C gives layer 3.

| Edits | ROME 2, own cap | ROME 2, MEMIT's cap | MEMIT 0–2, ROME's cap | MEMIT 0–2, own cap |
| --- | --- | --- | --- | --- |
| 5 | 75.7 (3.56) | 83.7 (3.47) | 86.3 (3.46) | 87.0 (3.46) |
| 13 | 50.7 (4.46) | 78.3 (3.50) | 80.7 (3.53) | 84.7 (3.47) |
| 20 | 45.3 (5.41) | 77.3 (3.52) | 70.7 (3.79) | 82.7 (3.48) |
| 30 | 29.7 (6.61) | 74.3 (3.59) | 49.7 (5.02) | 82.3 (3.51) |
| 50 | 15.7 (8.49) | 63.3 (3.90) | 15.7 (12.21) | 78.0 (3.67) |
| 80 | 8.7 (11.00) | 54.3 (4.75) | 1.3 (27.28) | 41.3 (7.20) |
| 100 | 5.7 (11.49) | 36.7 (5.64) | 0.0 (31.27) | 14.0 (12.67) |

With ROME's looser cap, the spread helps early and hurts late. At layers 0 to 2, MEMIT then keeps more than ROME from 5 to 30 edits in all three orders. By 50 edits the two are level, and after 100 MEMIT keeps none. So a study of MEMIT with only one of the two caps would tell a different story about the spread.

The tight cap does not come free, but its price is small here. After 5 edits at layer 2, ROME holds 53% of its edited facts with its own cap and 40% with MEMIT's. After 20 edits the two are close, at 52% and 48%. After 100 edits the order is reversed, at 11% and 24%, because the larger edits also erase the earlier facts.

The tight cap delays the collapse and does not prevent it. After 100 edits, MEMIT with its own cap has a loss of 12.7 at layers 0 to 2 and 34.3 at layers 1 to 3. ROME with the same cap ends at 5.6 and 7.6. A uniform guess over the vocabulary has a loss of 10.8, so only ROME with the tight cap still does better than a guess. The edits still grow. At layers 0 to 2, the mean residual that MEMIT's last layer must write goes from 5.4 over the first five edits to 51 over the last twenty, and at layers 1 to 3 from 6.1 to 434.

Appendix C compares each condition with its random null, and counts the explanations that MEMIT's extra layers expose.

## Why do later edits grow?

The question is which part of an edit grows along the sequence, and what makes it grow. The key cannot be the cause for ROME at one layer. The key $k^*$ comes from below the layer's output matrix, which is all that the edits change, so each fact's key is the same as on the base model. The data agree. Later edits are 3.8 times the size of the first five (95% interval over orders 2.1 to 6.7), and the residual accounts for all of it. The residual grows 3.9 times, and the key's gain 0.95 times (0.77 to 1.18).

The cause is the cap on the residual (Figure 5). The cap is 4 times the norm of the layer's output at the subject, and each edit adds to that output. Over the sequence, the output's norm grows 13.6 times. The cap binds in only 7 to 9 of the 100 edits, whereas on the base model it binds for every fact. So after the first few edits nothing holds the residual back. When each fact's cap is held at its base value, later edits are 1.01 times the size of the first five (0.95 to 1.07), although the edits are still made in sequence.

![Later edits grow because ROME's cap on the edit grows with the layer's output. With the cap held at its base value, they do not.](media/growth.svg)

**Figure 5.** Later edits grow because ROME's cap on the edit grows with the layer's output. With the cap held at its base value, they do not. The Frobenius norm of each ROME edit at layer 2, in the order made, as the mean of three orders of facts. Circles are the sequence with ROME's cap, and squares the sequence with the cap held. Triangles are the same facts, each fitted alone on the base model, and they lie under the squares.

The held cap costs some edits. The new country is the top prediction right after the edit for 73 of 100 facts on average with ROME's cap, and for 62 with the held cap. Each fact alone on the base model succeeds in 58 cases. So the larger edits buy about 11 more successes in 100, at about six times the size. MEMIT's cap also follows the current model, through the norm of the hidden state, so the same feedback is open to it. With that cap, ROME's edits 6 to 100 are still 1.9 to 2.4 times the size of its first five at layer 2, and 3.4 to 4.0 times at layer 3. We next tested both editors with the cap held for each fact.

## Which explanations pass again?

The question is whether the failures that reverse are those of explanations that started near a gate. Failures mostly last. Over the 9 ROME and AlphaEdit sequences, 10 to 27 explanations return, where 40 to 68 would if each checkpoint's failures fell on explanations at random. Under MEMIT, 3 to 7 return.

The base margin tells when an explanation first fails, but says less about whether it returns. Its rank correlation with the number of edits at the first failure is 0.27 to 0.62 over the 15 sequences. We then compare explanations that first fail at the same checkpoint, which 14 of the sequences allow (Figure 6). The margin at the first failure has a mean AUROC of 0.75 for a return, and is above 0.5 in 13 of the 14. The base margin has a mean of 0.58, and is above 0.5 in 9. MEMIT's sequences have few returns to compare, so their scores are rough. Over the 9 ROME and AlphaEdit sequences alone, the means are 0.68 and 0.58. So an explanation that falls just past its gate is more likely to pass again than one that falls far past it. This holds for the editors' changes only: in the random sequences the two margins score the same, 0.58 and 0.60.

![How far an explanation falls at its first failure hints whether it will pass again. How near its gate it started says less.](media/returns.svg)

**Figure 6.** How far an explanation falls at its first failure hints whether it will pass again. How near its gate it started says less. The chance that a returning explanation has a larger margin than one that fails for good, over pairs that first fail at the same checkpoint. Circles are the margin at the first failure, and triangles the margin on the base model. Each mark is one sequence of 100 edits, and 0.5 is chance.

The comparison at one checkpoint matters. Without it, the margin at the first failure has a mean AUROC of 0.78, because early failures are both shallower and more likely to reverse. The time of the first failure alone has a mean AUROC of 0.77. The 15 sequences share their explanations and facts, so they are not independent, and we give no $p$ value.

## Does holding the cap save explanations?

Yes, for both editors in every order (Figure 7 and Table 4). After 100 edits the full held cap also preserves more of the edited facts. ROME retains 43% instead of 11%, even though it writes fewer facts successfully at the time of each edit. MEMIT retains 52% instead of 12%. With both caps held, the loss stays below 4.5 on average for each editor.

![Holding the cap saves explanations in both editors.](media/held.svg)

**Figure 7.** Holding the cap saves explanations in both editors. Each point gives the mean count out of 88 above layer 2 over three orders. Circles use the moving cap, squares the full held cap and triangles half the held cap. The horizontal axis spaces checkpoints equally.

**Table 4.** Mean counts above layer 2 out of 88 after 50 and 100 edits. The last four columns give the three counts in seed order, the mean count for random edits of the same norms, retention and mean loss, all after 100 edits.

| Editor | Cap | 50 | 100 | By order | Random | Retention | Loss |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| ROME | Moving | 15.7 | 5.7 | 6, 7, 4 | 2.3 | 11.0% | 11.49 |
| ROME | Held | 62.7 | 55.0 | 56, 53, 56 | 40.7 | 42.7% | 4.39 |
| ROME | Half | 73.7 | 72.3 | 76, 70, 71 | 56.7 | 41.0% | 3.74 |
| MEMIT | Moving | 78.0 | 14.0 | 27, 7, 8 | 5.0 | 12.0% | 12.67 |
| MEMIT | Held | 82.0 | 75.0 | 78, 75, 72 | 64.0 | 51.7% | 3.83 |
| MEMIT | Half | 83.0 | 80.0 | 82, 79, 79 | 77.3 | 35.7% | 3.51 |

Halving the held cap saves another 17.3 explanations for ROME at a cost of 1.7 percentage points of retention. For MEMIT it saves five but costs 16 points. At this smaller size even random edits with MEMIT's norms keep 77.3 of 88. Much of the protection therefore comes with small changes in any direction we tested.

## Does one rate predict a new editor?

Allowing the rate to vary with distance per edit cuts the error for ROME and AlphaEdit but raises it for MEMIT (Table 5). The fitted powers are close even when the predictions differ. For the random edits the exception changes to AlphaEdit. All the tests use the same explanations, and each sequence contributes 11 related counts. These errors describe prediction across these editors on this model.

**Table 5.** Mean absolute error in explanations out of 88, over the 33 counts for each omitted editor. Each pair of errors gives the constant rate first and the variable rate second. The power is from the variable fit.

| Omitted editor | Errors for edits | Power | Errors for random edits | Random power |
| --- | ---: | ---: | ---: | ---: |
| ROME | 5.91 / 2.97 | −0.60 | 10.86 / 7.45 | −0.65 |
| AlphaEdit | 8.21 / 3.19 | −0.56 | 3.59 / 8.60 | −0.61 |
| MEMIT | 7.43 / 10.81 | −0.65 | 11.46 / 7.25 | −0.61 |

## Does the ranking hold across all 1,035 reviewed poles?

At commit `9d9f81a54`, our set of tested explanations holds 1,035 reviewed neuron poles of pythia-70m: 288 at layer 0, 169 at layer 1, 114 at layer 2, 128 at layer 3, 149 at layer 4, and 187 at layer 5. On the base model, 1,034 pass their gates and one fails: L3 N739-positive reaches specificity 0.85 but sensitivity 0.50, below the 0.60 gate. That leaves 463 base-passing poles above layer 2 and 571 at or below it. All 180 original poles appear in this set, and all 88 above layer 2 pass on the base model. Every one of the 571 poles at or below layer 2 kept at every checkpoint of the three layer-2-only sequences.

The expanded sample preserves every qualitative conclusion of the paper with narrower 95% Wilson intervals (Figure 8 and Table 6). Every editor keeps more explanations than its random null at every checkpoint where keeps remain above the floor. Under ROME with a moving cap, the 5-fold larger sample resolves the advantage over random edits all the way to 100 edits. It keeps 46 of 463 (9.9%) against 25 of 463 (5.4%), exact McNemar $p$ = 0.0075, where the 88-pole subset alone gave 8 against 4 ($p$ = 0.34). Its fitted rate is $h$ = 0.236 (95% bootstrap interval 0.217 to 0.258, $R^2$ = 0.972), against 0.313 (0.287 to 0.346) for random edits.

![Across all 463 poles above layer 2, the ranking of editors and caps holds.](media/all.svg)

**Figure 8.** Across all 463 poles above layer 2, the ranking of editors and caps holds. Share of base-passing poles above layer 2 that keep at 50 and 100 edits for order 5362, with 95% Wilson intervals. Circles show all 463 poles under each editor, squares show the original 88-pole subset on the same edits, and triangles show random nulls on all 463 poles.

**Table 6.** Keep counts and shares above layer 2 out of 463 base-passing poles for order 5362, with 95% Wilson intervals, random nulls, exact McNemar $p$ against random, and the original 88-pole subset on the same edits.

| Condition | Edits | All 463 [95% CI] | Random 463 | McNemar $p$ | Original 88 | Retention | Loss |
| --- | ---: | --- | --- | ---: | --- | ---: | ---: |
| ROME, moving | 50 | 73 (15.8%) [12.7%, 19.4%] | 33 (7.1%) | 0.000009 | 17 (19.3%) | 22% | 8.96 |
| ROME, moving | 100 | 46 (9.9%) [7.5%, 13.0%] | 25 (5.4%) | 0.0075 | 8 (9.1%) | 12% | 10.69 |
| AlphaEdit | 50 | 37 (8.0%) [5.9%, 10.8%] | 20 (4.3%) | 0.0186 | 12 (13.6%) | 0% | 9.54 |
| AlphaEdit | 100 | 17 (3.7%) [2.3%, 5.8%] | 17 (3.7%) | 1.0000 | 3 (3.4%) | 14% | 12.96 |
| MEMIT, moving | 50 | 373 (80.6%) [76.7%, 83.9%] | 321 (69.3%) | 0.000023 | 80 (90.9%) | 42% | 3.60 |
| MEMIT, moving | 100 | 102 (22.0%) [18.5%, 26.0%] | 60 (13.0%) | 0.00018 | 27 (30.7%) | 18% | 8.10 |
| ROME, held | 50 | 283 (61.1%) [56.6%, 65.5%] | 196 (42.3%) | $< 10^{-6}$ | 59 (67.0%) | 32% | 3.92 |
| ROME, held | 100 | 240 (51.8%) [47.3%, 56.4%] | 176 (38.0%) | 0.000002 | 56 (63.6%) | 41% | 4.45 |
| MEMIT, held | 50 | 397 (85.8%) [82.3%, 88.6%] | 347 (75.0%) | 0.00001 | 84 (95.5%) | 40% | 3.54 |
| MEMIT, held | 100 | 344 (74.3%) [70.1%, 78.1%] | 308 (66.5%) | 0.0036 | 78 (88.6%) | 50% | 3.83 |

Paired tests between conditions on all 463 poles sharpen the comparisons. AlphaEdit keeps slightly more than ROME at 13 edits (273 against 241, $p$ = 0.0067) and ties at 30 edits (104 against 107, $p$ = 0.84). From 50 to 100 edits it keeps significantly fewer: 37 against 73 at 50 edits ($p = 1.0 \times 10^{-5}$) and 17 against 46 at 100 edits ($p = 2.5 \times 10^{-5}$). Its fitted rate per unit distance is lower ($h$ = 0.177, 95% interval 0.161 to 0.199, against 0.199 for random), because its edits reach nearly twice ROME's distance. MEMIT with a moving cap beats ROME with a moving cap at every checkpoint ($p < 10^{-6}$). Holding the cap raises 100-edit keeps more than fivefold for ROME (from 46 to 240, $p < 10^{-6}$, $h$ = 0.333 against 0.585 random) and more than threefold for MEMIT (from 102 to 344, $p < 10^{-6}$, $h$ = 0.551 against 0.965 random). With held caps, MEMIT beats ROME at every checkpoint from 13 to 100 edits ($p < 10^{-6}$).

Comparing the original 88-pole subset against all 463 poles on the exact same edits shows one systematic shift. Under the two harsher moving-cap conditions at 100 edits, the subset matches the full sample closely: 9.1% against 9.9% for ROME, and 3.4% against 3.7% for AlphaEdit. Under the gentler conditions, however, the original 88 poles are more resilient than the 375 poles added later. At 100 edits the subset sits 8.7 percentage points higher for moving-cap MEMIT (30.7% against 22.0%), 11.8 points higher for held-cap ROME (63.6% against 51.8%), and 14.3 points higher for held-cap MEMIT (88.6% against 74.3%). The ordering of editors, caps and random nulls does not change, so the conclusions stand, but the earlier 180-pole figures overstated absolute keep shares under the gentler edits.

## Discussion

In this small model, the explanations above a sequence of ROME edits fail in step with the edited layer's weight distance, with about the same proportional net decline per unit of distance. That is the gradual phase of Gupta et al. (2024), but we see no separate catastrophic phase in the explanations. The model as a whole does degrade badly: by 100 edits its loss is almost four times the base model's. One reading is that pythia-70m has no gradual phase to speak of, because each edit is already about a fifth of the layer's norm. In Gupta et al.'s Table 2, a single disabling ROME edit made first lies about 400 times further from the original weights than a normal one, by our ratio of their numbers. Every edit here is large, so the model may be in the regime of their collapse from the first few edits.

The comparison with random edits shows that the direction of the change matters at a fixed size. ROME's edits are built to change one fact's output, with $u = C^{-1} k^*$. Our reading, not a result of Meng et al. (2022), is that this weights the hidden directions by how rarely they occur, and so keeps each edit away from the directions that the layer's typical inputs use (`docs/literature/locating-editing-factual-associations.md`). A random rank-one edit has no such constraint. That ROME is gentler on the explanations, and on the loss, is consistent with this design, although we did not test the mechanism. Hu et al. (2025) give a related account: in their analysis, a sequential edit disturbs other facts by the overlap of their keys, which is small but not zero in real models. That would give a steady loss with each edit, as we see, rather than a threshold. AlphaEdit projects each update onto the null space of preserved keys to cancel that overlap (Fang et al., 2025). At one layer of pythia-70m, that does not slow the decline per edit, because the projected edits must be about twice as large. Fang et al. edit several layers of larger models. The same comparison there may come out differently.

The comparison of the two caps shows that the size of each edit matters more than the number of layers that share it. MEMIT's advantage over ROME here has both parts, and the cap carries most of it. The spread has a cost of its own late in the sequence, when three layers grow together. For ROME, the test of the held cap shows that the growth is not a need of the facts. It is a feedback in the fit: edits enlarge the layer's output, and the larger output permits larger edits. The released code of both editors scales its cap with the current model's activations. MEMIT's cap is tighter, but it follows the hidden state in the same way, and its model collapses too, only later. A cap set on the original model stops this feedback. Gupta et al. (2024) report a sudden collapse for both editors on larger models. Here the collapse of the loss comes with growing edits.

The result also bears on the repo's plan for fixes (#5220). A fix is one change, or a few, so the single-edit result of `papers/rome-keep/` is the closer guide. But if fixes accumulate on one model, as the patch format allows (#5229), the explanations above them will fade with the weight change at the fixed sites. The interference report (#5230) should then be read against the accumulated change, not against each fix alone.

## Limitations

- **One model, few layers, three orders.** Every result is on pythia-70m, with a last edited layer of 2 or 3 and three orders of 100 facts. An interval from three orders is wide, and at layer 3 the null's interval spans 0.19 to 0.64.
- **Multi-order runs use 180 poles, and the 1,035-pole check uses one order.** The three-order comparisons and layer-3 runs test the 180 poles of the first run so every order shares the same set. The expanded 1,035-pole replication tests order 5362 at layer 2 only, and shows that the original 88 poles above layer 2 were 9 to 14 percentage points more resilient under the gentler conditions.
- **Two platforms.** The first run used a CUDA GPU and 19 checkpoints. The others used an Apple GPU and 12. Two poles read differently on the base model between the two.
- **Large edits from the start.** Each edit is about a fifth of the layer's norm or more. A larger model, where single edits are small, may show the two phases that Gupta et al. report.
- **MEMIT in a small model, one fact at a time.** Its range covers three of the six layers, including layer 0 in one case, whereas Meng et al. (2023) edit middle layers of much larger models. Our $\lambda$ is set for single edits. A batch of facts at once, which is MEMIT's main use, is not tested here.
- **AlphaEdit at one layer.** AlphaEdit is tested in its single-layer form.
- **Two fixed sizes.** We tested each held cap at its full and half value only for sequences that end at layer 2. The comparison with a moving cap uses the full value.
- **The cap comparison was added after a mistake.** We chose MEMIT's own cap and the exchanged caps after we had seen MEMIT with ROME's cap. Each moving cap has one multiplier, from the authors' code, so we do not know where the best one lies. The two caps also differ in what they scale with, the layer's output or the hidden state.
- **Flips cross gates both ways.** 40 explanations flip and come back. The keep count at one checkpoint is therefore noisier than a monotone decline would suggest.
- **The edited facts are of one form.** All edits change a city's country. Other relations may give other edit norms.

## Conclusion

As ROME edits pile up at one layer of pythia-70m, the explanations above the layer that passed the review fade steadily, about as $88 \, e^{-0.24 d}$ in the layer's weight distance, with no threshold. Random edits of the same norms erase them faster, in all three orders and at layer 3 too. AlphaEdit has a lower rate per unit of distance, but its edits are twice as large, and per edit it keeps no more explanations than ROME. MEMIT keeps far more explanations than ROME, but mostly because its cap on each edit is tighter: ROME with that cap comes close to it, and outlasts it after 80 edits. The apparent speed-up over the first edits comes from the edits growing larger, not from a tipping point in the explanations. Holding each cap at its value on the original model preserves more explanations and more edited facts after 100 edits. Halving that cap protects still more explanations but costs MEMIT 16 percentage points of retention. Repeating one order across all 1,035 reviewed poles (463 passing above layer 2) preserves every ranking of editors, caps and random nulls. Under the gentler conditions, however, absolute keep shares sit 9 to 14 percentage points lower than in the initial 180-pole sample.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. ICML 2023. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Fang, J., Jiang, H., Wang, K., Ma, Y., Jie, S., Wang, X., He, X., & Chua, T.-S. (2025). *AlphaEdit: Null-space constrained knowledge editing for language models*. ICLR 2025. [arXiv:2410.02355](https://arxiv.org/abs/2410.02355).
- Gupta, A., Rao, A., & Anumanchipalli, G. (2024). *Model editing at scale leads to gradual and catastrophic forgetting*. Findings of ACL 2024. [arXiv:2401.07453](https://arxiv.org/abs/2401.07453).
- Hu, C., Cao, P., Chen, Y., Liu, K., & Zhao, J. (2025). *Knowledge in superposition: Unveiling the failures of lifelong knowledge editing for large language models*. AAAI 2025. [arXiv:2408.07413](https://arxiv.org/abs/2408.07413).
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). *Locating and editing factual associations in GPT*. NeurIPS 2022. [arXiv:2202.05262](https://arxiv.org/abs/2202.05262).
- Meng, K., Sharma, A. S., Andonian, A., Belinkov, Y., & Bau, D. (2023). *Mass-editing memory in a transformer*. ICLR 2023. [arXiv:2210.07229](https://arxiv.org/abs/2210.07229).

## Appendices

### A. Reproduce

The run reads every VERIFIED pole of pythia-70m from `wiki/`, with errata applied, and loads the model in float32 on the GPU. The facts, their order and the random sequence are seeded with 5362, and the $n$-th random edit with 5362 + $n$. The run took about 8 minutes on one GPU with 12 GB, and gives the same rows when it runs again.

    uv run python scripts/rome_sequence.py --device cuda --out papers/rome-sequence/results.jsonl
    uv run python scripts/rome_sequence_stats.py papers/rome-sequence/results.jsonl
    uv run python scripts/paper_figures.py

`results.jsonl` holds a `base` row for each pole, with its readings on the base model, and a `fact` row for each edit, with its city, its new country and the norm of its ROME edit. It holds a `checkpoint` row for each sequence and checkpoint, with the keeps above and below the layer, the weight distance, the loss and the retention. It holds a `pole` row for each pole, sequence and checkpoint, with its readings on the edited model.

The 8 runs of #6987 ran on an Apple GPU, each in 20 to 60 minutes depending on the machine's load. Each run is named by its editor, layer and order seed, here AlphaEdit at layer 2 with seed 5363. A run stops at the time that `--minutes` gives and goes on from its files when it runs again, and `--edits-cache` keeps the fitted edits, $C$ and the context windows between calls:

    uv run python scripts/rome_sequence.py --device mps --editor alphaedit --layer 2 \
      --order-seed 5363 --null-seed 5363 --sparse \
      --poles-from papers/rome-sequence/results.jsonl \
      --out papers/rome-sequence/results-alphaedit-L2-s5363.jsonl \
      --edits-cache /tmp/alphaedit-L2-s5363.pt --minutes 8
    uv run python scripts/rome_sequence_stats.py papers/rome-sequence/results*.jsonl
    uv run python scripts/rome_sequence_stats.py papers/rome-sequence/results-alphaedit-L2-s5363.jsonl \
      --versus papers/rome-sequence/results-rome-L2-s5363.jsonl

Their `fact` rows also hold `written`, the share of the residual that each edit writes at its key.

The 6 MEMIT runs are named by their range of layers and order seed. The first command below prints the share that five pilot edits write at each $\lambda$. A stopped run continues from its files. The random edit of the last layer has the seed of the order plus $n$, and that of each lower layer adds 100,000 more.

    uv run python scripts/memit_sequence.py --device mps --layers 0,1,2 --pilot 5 --cache-dir /tmp/memit
    uv run python scripts/memit_sequence.py --device mps --layers 0,1,2 --order-seed 5363 \
      --cache-dir /tmp/memit --out papers/rome-sequence/results-memit-L0-2-s5363.jsonl
    uv run python scripts/memit_stats.py papers/rome-sequence/results*.jsonl

The 12 runs with exchanged caps come from the same script. `memit-rome-cap-*.jsonl` holds MEMIT with ROME's cap, and `rome-memit-cap-*.jsonl` ROME with MEMIT's cap, which is a range of one layer with $\lambda$ = 0. The last command prints Table 3 and its tests.

    uv run python scripts/memit_sequence.py --device mps --layers 0,1,2 --cap output --order-seed 5363 \
      --cache-dir /tmp/memit --out papers/rome-sequence/memit-rome-cap-L0-2-s5363.jsonl
    uv run python scripts/memit_sequence.py --device mps --layers 2 --lam 0 --order-seed 5363 \
      --cache-dir /tmp/memit --out papers/rome-sequence/rome-memit-cap-L2-s5363.jsonl
    uv run python scripts/memit_caps.py papers/rome-sequence/*.jsonl

Their `fact` rows hold each layer's residual, norm and written share. `growth.jsonl` holds the three fits of the size test, one row for each fact, order and fit. A refit of ROME's sequence on the Apple GPU gives a mean norm of 24.25 after the first five edits for seed 5363, against 24.15 in the recorded run. The last command reads every results file for the explanations that pass again.

    uv run python scripts/rome_growth.py --device mps --order-seed 5363 \
      --cache-dir /tmp/memit --out papers/rome-sequence/growth.jsonl
    uv run python scripts/rome_growth_stats.py papers/rome-sequence/growth.jsonl
    uv run python scripts/rome_returns.py papers/rome-sequence/results*.jsonl

For the held caps, repeat these commands for seeds 5362, 5363 and 5364 and scales 1 and 0.5. The last command gives the fits and errors of Table 5 from the original runs.

    seed=5362
    scale=1
    dir=papers/rome-sequence/results-held
    mkdir -p "$dir"
    uv run python scripts/memit_sequence.py --device mps --layers 2 --lam 0 --cap output \
      --order-seed "$seed" --hold-scale "$scale" --cache-dir /tmp/memit \
      --out "$dir/held-output-$scale-s$seed.jsonl"
    uv run python scripts/memit_sequence.py --device mps --layers 0,1,2 --cap hidden \
      --order-seed "$seed" --hold-scale "$scale" --cache-dir /tmp/memit \
      --out "$dir/held-hidden-$scale-s$seed.jsonl"
    uv run python scripts/rome_scale.py

For the expanded all-reviewed-poles replication on order 5362 (commit `9d9f81a54`), run all five layer-2 arms into `papers/rome-sequence/results-all/` and compute Table 6 and the paired comparisons:

    uv run python scripts/rome_all_poles.py --device mps \
      --out-dir papers/rome-sequence/results-all --cache-dir /tmp/rome-all-poles
    uv run python scripts/rome_all_stats.py papers/rome-sequence/results-all/*.jsonl

### B. Keeps by layer

**Table 7.** The explanations that keep at each layer above the edit, under ROME and under random edits, at selected checkpoints.

| Edits | Layer 3 (28) | Layer 4 (36) | Layer 5 (24) |
| --- | --- | --- | --- |
| 5, ROME / random | 26 / 21 | 29 / 26 | 22 / 16 |
| 10, ROME / random | 21 / 16 | 22 / 17 | 14 / 8 |
| 20, ROME / random | 17 / 8 | 20 / 9 | 10 / 4 |
| 50, ROME / random | 7 / 2 | 6 / 2 | 3 / 3 |

### C. Both caps at layer 3, the random nulls and the exposed explanations

**Table 8.** As Table 3, for last edited layer 3, with 60 explanations above it.

| Edits | ROME 3, own cap | ROME 3, MEMIT's cap | MEMIT 1–3, ROME's cap | MEMIT 1–3, own cap |
| --- | --- | --- | --- | --- |
| 5 | 44.3 (3.83) | 54.0 (3.48) | 52.7 (3.54) | 57.3 (3.47) |
| 13 | 22.7 (5.29) | 50.0 (3.56) | 25.7 (5.63) | 52.3 (3.56) |
| 20 | 15.3 (6.51) | 44.7 (3.64) | 10.0 (9.90) | 50.0 (3.66) |
| 30 | 9.0 (7.77) | 34.0 (4.15) | 2.0 (22.22) | 36.3 (4.30) |
| 50 | 6.7 (9.17) | 17.3 (6.75) | 0.3 (33.30) | 7.0 (14.10) |
| 80 | 3.3 (10.44) | 14.7 (7.41) | 0.0 (32.80) | 0.3 (33.21) |
| 100 | 3.0 (11.23) | 8.3 (7.60) | 0.0 (32.80) | 0.0 (34.28) |

Against its random null, each result depends on the last edited layer. At layer 2, both editors with the tight cap are gentler than random edits of the same norms wherever a test finds a difference. At layer 3 that reverses in the middle of the sequence. MEMIT keeps fewer than its null in two of three orders at 30 edits, and in all three at 50. ROME with MEMIT's cap does too, in one order at 20 and 50 edits and two at 30, but it keeps more than its null in two orders at 80. So with small edits, the editors' directions are not always gentler than random ones.

Spreading the edit also exposes more explanations. ROME at layer 2 cannot change the 59 explanations in layers 1 and 2, whereas MEMIT over layers 0 to 2 can. With its own cap, 55.3 of those 59 keep on average after 30 edits, and 33.7 after 100. The 33 explanations at layer 0 kept at every checkpoint, as the edit's form requires. So did the 71 at layers 0 and 1 when layers 1 to 3 were edited.

### D. Who did the work

Two models in Claude Code wrote the plan, the code, the analysis and the text: Claude Opus 5.5, and Claude Opus 5.6 for MEMIT, the size of the edits and the explanations that pass again. Codex added the held-cap runs and the cross-editor rate test, and Gemini ran the 1,035-pole replication, its analysis and the final text update. The registry's agents wrote and reviewed the explanations and their probes.
