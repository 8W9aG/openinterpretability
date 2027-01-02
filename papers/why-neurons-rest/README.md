# Why training rests neurons below GELU's dip

Training moves most of GPT-2's neurons to a median pre-activation $h$ of about −1, as [the paper on default-on negative poles](../default-on-poles/README.md) found. That is below GELU's minimum at −0.75. That paper also found that the input weights do this. It did not find why. This paper trains small GPT-2s and changes one thing at a time. It finds a small push on each neuron's rest that is steady over many steps, and that the optimizer's step size sets how far the push takes the rest.

**Status:** Published 2026-11-28. Changes since are in the addenda at the end.

## Introduction

A transformer's MLP neuron applies an activation function to its pre-activation $h$, and GPT-2 uses GELU (Hendrycks & Gimpel, 2016). GELU is not monotone. Below 0 its output is negative, falls to a minimum at −0.75 and then rises back toward 0. We call this minimum *GELU's dip*. We call the median of a neuron's $h$ over tokens its *rest*: the level where the neuron sits on a typical token. At random initialisation a neuron rests at about 0. In trained GPT-2 small (Radford et al., 2019), most neurons rest near −1, below the dip (Table 1).

The rest matters for anyone who reads neurons one at a time. We study each sign of a neuron apart, and call one sign a *pole*, after Cammarata (2026), as the Method defines. An explanation of a pole *passes the adversarial review* when it passes every test of a review in which a second model writes test prompts meant to break it. A neuron that rests below 0 keeps its negative pole active on most tokens. Our protocol stops before the review on such a *default-on* pole, because no test prompt can stay silent on it. Most of GPT-2's neurons rest below GELU's dip, and that resting level is most of what a default-on pole costs. A protocol that ignores the rest must first know where it comes from.

The paper on default-on negative poles found that the input weights set the rest, by turning against the MLP's mean input. It did not find what in training makes them do so. We therefore ask what in training sets the level where a neuron rests. We train small GPT-2s from fresh weights and change one thing at a time: the activation, the width, dropout, weight decay, the optimizer and its rate, and the routes by which the loss reaches the MLP's output.

Our main measure is the *push*: the gradient on a neuron's whole $h$, with its sign reversed. It gives the direction in which one step of gradient descent moves the rest. The *push ratio* is the push's mean over 100 steps divided by its root mean square, so it measures how steady the push is. Under AdamW (Loshchilov & Hutter, 2019), a parameter moves by about the learning rate times such a ratio at each step. All of the results are on small models, except the figures for GPT-2 small and Pythia-70m, and each number is from one or two seeds.

![GELU, ReLU and tanh curves, with the rest of layers L1 to L3 marked on each](media/activations.svg)

**Figure 1.** Neurons rest low under one-sided activations, with or without a dip. GELU, ReLU and tanh, each with the rest of layers L1 to L3 of a small model marked on its curve. Each moving dot is one layer's median neuron, measured every 500 steps from the start of training near $h = 0$. Under GELU and ReLU the layers rest near −1, and under tanh they stay at 0. ReLU has no dip, and its neurons rest as deep as GELU's.

The paper's contributions are these:

- Controlled training runs of small GPT-2s that show GPT-2's rest, by the same route of weights set against the MLP's mean input. They test the activation, the width, dropout, weight decay, the optimizer and its rate one at a time.
- Evidence that the rest needs a one-sided activation but not GELU's dip. ReLU rests as deep as GELU, tanh does not move, and no dip and no floor gives the order of depth of the activations that we tried.
- A record of the push on each neuron's rest. It points down on only 50%–52% of single steps, but in 85%–100% of 100-step windows for each one-sided activation. Its steadiness, with AdamW's step size, sets the depth.
- A split of the push into a slope term and a spread term. It shows that a neuron's mean output decides which term carries the push, and that the final LayerNorm and dropout carry a pull on the MLP's mean output toward 0.
- Tests on trained GPT-2 small and on Pythia-70m's public checkpoints. They find no steady push at GPT-2's trained weights, and only a weak one in Pythia.

The paper bears on research question 5, *What makes a neuron rest, stay dead or stay on?* ([research questions](../../docs/research-questions.md)).

## Related work

**Activation functions.** GELU (Hendrycks & Gimpel, 2016) and SiLU (Elfwing et al., 2017) both dip below 0, and softplus (Dugas et al., 2001) is a smooth curve with no dip. We compare these with ReLU, leaky ReLU and tanh. The works that proposed these activations measured how well networks learn with them. We ask a different question: where each activation leaves a neuron's pre-activation after training, and why.

**Interference and a negative bias.** In toy models, Elhage et al. (2022) show that a negative bias can turn small positive interference into negative interference, which is free under a ReLU in their one-sparse case. A low rest could therefore be a filter against interference. Our step is to apply this idea to the rest of real MLPs. The idea predicts that narrower MLPs, with more interference, rest lower. Our runs do not show that (Table 2). So they count against that version of the idea, and not against the toy result.

**Neurons that act through the final LayerNorm.** Stolfo et al. (2024) find two kinds of neuron in trained models. Entropy neurons change the final LayerNorm's scale, and token frequency neurons move the output toward or away from the unigram distribution. We find that a constant offset along the MLPs' mean output has both effects (Table 10). In our models the second effect sets the sign of the pull on the mean output.

**Dead and dormant units.** Dohare et al. (2024) study loss of plasticity in continual learning, and count dead units as one of its correlates. On their Online Permuted MNIST task, "up to 25% of units die after 800 tasks" under backpropagation. Under Adam, the dead units rise early and plateau "at around 60%". A dead ReLU unit is off on almost every input. A neuron that rests below 0 is a weaker form of the same state: its positive pole is mostly off. Both works thus find that the optimizer drives units toward rest. Neither study tests the other's setting, so this is agreement in direction only.

**Training runs in public.** Pythia publishes the checkpoints of its training runs (Biderman et al., 2023). This lets us read the push while a real model's rest forms, which GPT-2's closed training run does not allow.

## Method

**Terms.** A neuron in a transformer's MLP layer can carry a different meaning when it is strongly positive and when it is strongly negative. Following Cammarata (2026), we study one side at a time, and call it a *pole*. For each neuron, $h_t$ is its pre-activation on token $t$, and the rest is the median of $h_t$ over tokens. A layer's rest is the median over its neurons. The *offset* is $\mathbf{w} \cdot \bar{x}$, with $\mathbf{w}$ the neuron's input weights and $\bar{x}$ the mean of the MLP's input. A neuron's weights are *against the mean input* when its offset is below 0. At each step we recorded $-\partial L / \partial h$ summed over the batch's tokens, for each neuron:

$$
p = -\sum_t \frac{\partial L}{\partial h_t}
$$

Here $L$ is the loss and $h_t$ is the neuron's $h$ on token $t$. This $p$ is the push: the direction in which one gradient step moves the neuron's whole $h$. It is negative when it moves the rest down. Without centring, it is the gradient on the bias with its sign reversed. We also recorded how far each step moves each neuron's rest, $\bar{x} \cdot \Delta W + \Delta b$, at the batch's mean input $\bar{x}$. Each row of the data sums 100 steps. The push ratio is the push's mean over those 100 steps divided by its RMS, as a median over neurons:

$$
\text{push ratio} = \frac{\mathrm{mean}(p)}{\mathrm{RMS}(p)}
$$

AdamW moves a parameter by about the learning rate times this kind of ratio.

**Setup.** The script is `scripts/train_resting.py`. Its output is in `results.jsonl`. `scripts/paper_figures.py` draws the figures from that output, with no model.

- **Models.** The architecture of GPT-2 (Radford et al., 2019) with 4 layers, width 256 and 8 heads, trained from fresh weights for 4,000 steps. Each step is 32 windows of 128 tokens, with AdamW (Loshchilov & Hutter, 2019) at a learning rate of 3e-4 and gradient clipping at 1.0.
- **Data.** Training uses the first 10,000 documents of the Pile (Gao et al., 2020) without the documents of the `corpus.jsonl` sample, which leaves 9,482 of 10,000 documents. Evaluation uses 128 test windows of the same split as [What default-on negative poles do as a population](../default-on-poles/README.md).
- **Activation.** The baseline uses GELU (Hendrycks & Gimpel, 2016). Other conditions use ReLU, tanh, softplus (Dugas et al., 2001), leaky ReLU and SiLU (Elfwing et al., 2017). Softplus is $\log(1 + e^h)$. Leaky ReLU is $h$ above 0 and $0.1h$ below 0, or $0.01h$ for the condition `leaky_relu_0.01`. SiLU is $h \cdot \sigma(h)$, with $\sigma$ the logistic sigmoid.
- **Optimizer.** Other conditions use AdamW at 1e-4 or 1e-3, or SGD with momentum 0.9 at 0.1. We chose 0.1 from 0.01, 0.03, 0.1 and 0.3 over 500 steps. 0.1 and 0.3 reached the same loss, and 0.3 was less steady at step 250. Each of these conditions ran once, on seed 0.
- **Measures.** The median over neurons of each neuron's median $h$, and the median offset ($\mathbf{w} \cdot \bar{x}$). Then the median bias, the skew, and the share of neurons with weights against $\bar{x}$.
- **Push.** With `--push-every 100`, each run also records the gradient on each neuron's rest at every step, and how far the step moves the rest. It writes a summary of each 100 steps as a `push` row. Recording does not change training: a 500-step GELU run with it matched the earlier run's loss and rests exactly.
- **Centred conditions.** $h$ is centred per neuron over each batch, then moved to a rest. That rest is fixed for `rest_0` and `rest_-1`, and is a parameter for each neuron for `rest_learned` and `rest_learned_fast`. Centring removes the weights' effect on the rest, so we report the rest as applied, not the raw $h$.
- **Held rests.** Conditions such as `relu_rest_0` and `softplus_rest_-2` centre $h$ in the same way and hold it at a fixed rest, with another activation. The gradient on that rest is then the push at a rest chosen in advance (Tables 7 and 11).
- **Norm conditions.** `relu_norms_centred` centres the input of each block's LayerNorms over the batch's tokens, and `relu_all_norms_centred` also the final LayerNorm's, so that no LayerNorm sees a constant offset. `relu_final_norm_centred_dropout_0` centres only the final LayerNorm's input. A `_dropout_0` suffix, and the `dropout_0` condition for GELU, set every dropout to 0.
- **GPT-2 push.** `scripts/pretrained_push.py gpt2` records the same terms for trained GPT-2 small, over 50 batches of the corpus sample's windows, with no optimizer step. It records with dropout off (`eval`) and with GPT-2's dropout of 0.1 (`train`).
- **Output conditions.** `gelu_output_centred` and `silu_output_centred` centre each neuron's output $a$ over the batch, so the output's gradient sums to 0 over tokens. `relu_output_shift` and `gelu_output_shift` add a constant to the output that moves its mean at init to the other activation's.
- **Pythia's setup.** Each `pythia_` condition adds one part of Pythia's training to the no-dropout model. The parts are its warm-up, its AdamW settings, parallel attention, its learning rate and a larger batch. `pythia_all` adds all of them (Table 20).
- **Offsets.** `scripts/ln_offset.py` adds an offset to the input of a trained model's LayerNorm. It measures the loss's slope by autograd (Table 10). The small models are saved with `--save-every`.
- **Terms of the push.** The recorder also splits the push into a slope term and a spread term, and keeps the push ratio of the weights along $\bar{x}$. It keeps the cosine of the MLP's mean output with the gradient on its output bias. It also keeps two correlations: the mean output against the output's push over neurons, and the output against its gradient over tokens. `--push-part` labels the push rows of a rerun so that they do not mix with the first run's rows. `--spread-bins` also splits the spread term by bins of $h$, with the edges in `PUSH_BINS`.

**Figures.** Figure 1, Figure 3 and Figure 8 move. In Figures 1 and 3, each dot follows one layer's median neuron along the activation's curve, every 500 steps. Figure 8 draws the rest over 12,000 steps as training goes on.

## What sets the rest, and do the activations differ?

The first question is whether small models rest as GPT-2 does, and by the same route, so that they are a fair place to test causes. On GPT-2 small itself, the rest is an offset, not a skew (Table 1). On every layer but L1, the mean of $h$ is close to its median, and skew is small. L0's skew is the largest, at 0.62. L1 is the exception, with a skew of −0.33 and a shallow rest of −0.24. In every layer, 89% to 100% of neurons have weights against the mean input, against about half at random initialisation.

| Layer | Median $h$ | Offset from the mean input | Bias | Skew | Against mean input | Random init: median $h$, against |
| --- | --- | --- | --- | --- | --- | --- |
| L0 | −1.16 | −1.01 | −0.07 | 0.62 | 93% | 0.00, 50% |
| L1 | −0.24 | −0.33 | −0.05 | −0.33 | 89% | 0.01, 49% |
| L2 | −1.15 | −1.04 | −0.09 | 0.08 | 95% | 0.00, 50% |
| L3 | −1.25 | −1.13 | −0.09 | 0.10 | 99% | 0.01, 49% |
| L4 | −0.99 | −0.92 | −0.08 | 0.04 | 99% | 0.01, 49% |
| L5 | −1.11 | −1.02 | −0.07 | 0.10 | 99% | −0.01, 51% |
| L6 | −1.05 | −0.95 | −0.08 | 0.11 | 99% | −0.01, 51% |
| L7 | −1.01 | −0.91 | −0.08 | 0.11 | 99% | 0.00, 50% |
| L8 | −1.03 | −0.93 | −0.08 | 0.12 | 99% | 0.00, 50% |
| L9 | −1.04 | −0.95 | −0.08 | 0.13 | 100% | −0.01, 51% |
| L10 | −0.99 | −0.90 | −0.08 | 0.15 | 99% | 0.00, 49% |
| L11 | −0.86 | −0.78 | −0.07 | 0.15 | 97% | 0.00, 50% |

**Table 1.** GPT-2 small, by layer: the median $h$, the median offset from the mean input, the median bias, the skew, and the share of neurons with weights against the mean input. The last column gives the median $h$ and that share for the same architecture at random initialisation.

The small models show GPT-2's pattern (Table 2). Their rest comes from weights set against the MLP's mean input, and not from the bias or from a skewed tail. So a small model is a fair place to test causes, with the limits that *Limitations* gives. The rest does not need GELU's dip. ReLU has no dip, and its neurons rest at the same depth (Figure 1). Tanh's neurons do not move at all. So the rest goes with a one-sided activation, and "below the dip" may be a side effect.

| Condition | Loss, seed 0 | Loss, seed 1 | L0 | L1 | L2 | L3 | Against mean input, L1–L3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline: GELU, 4× width, dropout 0.1, no weight decay | 5.509 | 5.509 | −0.34 | −1.11 | −1.06 | −0.78 | 100% |
| $-\mathrm{GELU}(-h)$: a check, since this is the baseline with signs reversed | 5.501 | | 0.33 | 1.08 | 0.99 | 0.78 | 0% |
| ReLU | 5.486 | 5.484 | −0.40 | −1.13 | −1.18 | −1.01 | 100% |
| Tanh | 5.686 | | 0.00 | 0.00 | 0.00 | 0.00 | 48%–50% |
| 1× width | 5.546 | | −0.29 | −1.11 | −1.05 | −0.76 | 100% |
| 16× width | 5.504 | | −0.37 | −1.17 | −1.13 | −0.73 | 100% |
| No dropout | 5.452 | | −0.16 | −0.97 | −1.00 | −0.76 | 100% |
| Dropout 0.3 | 5.675 | | −0.57 | −0.84 | −0.98 | −0.74 | 100% |
| Weight decay 0.1 | 5.523 | | −0.28 | −0.98 | −0.94 | −0.67 | 100% |

**Table 2.** What changes the rest, at step 4,000 of each condition. Columns L0–L3 are the median $h$. A blank seed 1 entry means that the condition ran once.

Width, dropout and weight decay do not set the rest (Figure 2). It forms with no dropout and no weight decay. A 16× range of width changes L1–L3 by at most 0.08. The interference explanation predicts that narrower MLPs rest lower, and we do not see that. The appendix *Reading the changes to the baseline* gives the detail of each condition.

![Median h of layers L0 to L3 under each change to the baseline](media/effects.svg)

**Figure 2.** Width and regularisation barely move the rest, and only tanh removes it. The median $h$ at step 4,000 under each change to the baseline, one panel for each of layers L0 to L3. Width, dropout, weight decay and ReLU stay close to the baseline at L1 to L3, and only tanh removes the rest. L0 is the exception, and deepens with dropout on one seed.

No dip and no floor sets the depth (Table 3 and Figure 3). Every one-sided activation that we tried rests below 0, with its weights against the mean input. But softplus rests at −4.68, leaky ReLU at −0.69 and SiLU at −0.49 at L1. SiLU's dip is deeper than GELU's, and its neurons rest shallower than GELU's. So no single property of these shapes that we checked gives their order (appendix *Reading the other activations*).

| Activation | Loss | L0 | L1 | L2 | L3 | SD of $h$, L1–L3 | Against mean input, L1–L3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GELU (baseline) | 5.509 | −0.34 | −1.11 | −1.06 | −0.78 | 0.78–0.95 | 100% |
| ReLU | 5.486 | −0.40 | −1.13 | −1.18 | −1.01 | 0.62–0.74 | 100% |
| Softplus | 5.826 | −3.83 | −4.68 | −4.60 | −3.52 | 1.55–2.17 | 99%–100% |
| Leaky ReLU, slope 0.1 | 5.518 | −0.41 | −0.69 | −0.79 | −0.68 | 0.55–0.68 | 100% |
| Leaky ReLU, slope 0.01 | 5.496 | −0.40 | −1.11 | −1.20 | −1.06 | 0.62–0.74 | 100% |
| SiLU | 5.588 | −0.30 | −0.49 | −0.42 | −0.24 | 0.46–0.71 | 98%–99% |
| Tanh | 5.686 | 0.00 | 0.00 | 0.00 | 0.00 | 0.15–0.19 | 48%–50% |

**Table 3.** More activations, at step 4,000 of each condition, with AdamW at the base rate. Columns L0–L3 are the median $h$.

![Softplus, leaky ReLU and SiLU curves, with the rest of layers L1 to L3 marked on each](media/more-activations.svg)

**Figure 3.** Every one-sided activation rests below 0, but neither a dip nor a floor sets the depth. Softplus, leaky ReLU and SiLU, each with the rest of layers L1 to L3 marked on its curve, every 500 steps. Softplus has no dip and goes deepest. SiLU's dip is deeper than GELU's, yet it rests shallower. Leaky ReLU passes 10% below 0 and rests shallower than ReLU.

## How do the optimizer and the learning rate set the depth?

The second question is whether the depth is a target of the loss or a product of how the optimizer moves. The optimizer's step size sets the depth. With AdamW, L1's rest at step 4,000 is −0.37, −1.11 and −3.18 at learning rates of 1e-4, 3e-4 and 1e-3 (Table 4). That is close to proportional to the rate. The two larger rates end at the same loss, so the loss does not need a particular depth (Figure 4). Under SGD the rest forms, but it is shallower than AdamW's at the same loss.

| Activation | Optimizer | Loss | L0 | L1 | L2 | L3 | L1 at a loss of 5.9 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GELU | AdamW 1e-4 | 5.877 | −0.14 | −0.37 | −0.30 | −0.24 | −0.37 |
| GELU | AdamW 3e-4 | 5.509 | −0.34 | −1.11 | −1.06 | −0.78 | −0.68 |
| GELU | AdamW 1e-3 | 5.505 | −1.71 | −3.18 | −3.07 | −2.47 | −2.55 |
| GELU | SGD 0.1 | 5.804 | −0.62 | −0.32 | −0.25 | −0.23 | −0.28 |
| ReLU | AdamW 1e-4 | 5.863 | −0.17 | −0.40 | −0.43 | −0.38 | −0.39 |
| ReLU | AdamW 3e-4 | 5.486 | −0.40 | −1.13 | −1.18 | −1.01 | −0.87 |
| ReLU | AdamW 1e-3 | 5.494 | −2.74 | −4.04 | −4.43 | −3.33 | −2.95 |
| ReLU | SGD 0.1 | 5.797 | −0.68 | −0.59 | −0.59 | −0.60 | −0.55 |

**Table 4.** The optimizer and the learning rate, at step 4,000 of each condition, seed 0. The AdamW 3e-4 rows are the baseline and ReLU from Table 2. Columns L0–L3 are the median $h$. The last column interpolates linearly between the two evaluations around a loss of 5.9.

![L1's rest against held-out loss for each optimizer and rate, for GELU and ReLU](media/rates.svg)

**Figure 4.** At the same loss, the rest is as deep as the optimizer's steps take it. L1's median $h$ against held-out loss, every 500 steps to step 4,000, on seed 0, for GELU and ReLU. A larger AdamW rate reaches the same loss with a deeper rest. Under SGD, GELU and ReLU part.

ReLU and GELU agree only under AdamW. They rest at the same depth at AdamW's two lower rates. Under SGD, ReLU rests nearly twice as deep as GELU (−0.59 against −0.32 at L1). At 1e-3, ReLU is deeper (−4.04 against −3.18). The first version of this paper used only Adam at one rate, and warned that GELU and ReLU might agree because of it. These runs show that this is so in part.

The push accounts for this pattern (Table 5). Its ratio does not depend on the rate: for ReLU it is −0.018 to −0.020 at all three AdamW rates, and for GELU −0.014 to −0.019. So AdamW takes a step in proportion to its rate on a push of about the same steadiness, which is a fixed distance per step. SGD's step instead follows the push's raw size. ReLU's raw push under SGD is 1.7× GELU's, and ReLU rests 2.3× as deep as GELU under SGD. The appendix *Reading the optimizer runs* gives the detail and seed 1.

| Activation | Optimizer | Rest, L1–L3 | Push ratio, steps 1–4,000 | Median raw push |
| --- | --- | --- | --- | --- |
| GELU | AdamW 1e-4 | −0.29 | −0.016 | $-5.2 \times 10^{-6}$ |
| GELU | AdamW 3e-4 | −0.98 | −0.019 | $-3.4 \times 10^{-6}$ |
| GELU | AdamW 1e-3 | −2.95 | −0.014 | $-1.1 \times 10^{-6}$ |
| GELU | SGD 0.1 | −0.26 | −0.015 | $-3.0 \times 10^{-6}$ |
| ReLU | AdamW 1e-4 | −0.40 | −0.018 | $-5.8 \times 10^{-6}$ |
| ReLU | AdamW 3e-4 | −1.10 | −0.020 | $-4.1 \times 10^{-6}$ |
| ReLU | AdamW 1e-3 | −4.32 | −0.018 | $-9.3 \times 10^{-7}$ |
| ReLU | SGD 0.1 | −0.59 | −0.021 | $-5.0 \times 10^{-6}$ |

**Table 5.** The push on the rest under each optimizer and rate, from the runs that recorded it. The rows are seed 1, except AdamW 3e-4, which is the seed-0 reruns of Table 6. Rest, L1–L3 is the mean of the three layers' median $h$ at step 4,000.

## What pushes the rest down, and where does the push come from?

The third question is what in each step of training moves the rest. A small, steady push sets the depth (Table 6 and Figure 5). The gradient on each neuron's rest points down on only 50%–52% of single steps. But its mean over 100 steps points down in 85%–100% of windows for each one-sided activation. Its size, as mean over RMS, gives the order of depth. Softplus is first. ReLU, GELU and leaky ReLU at slope 0.01 are next, then leaky ReLU at slope 0.1, SiLU and tanh. The push moves the rest through the weights, which carry 97%–99% of each step's movement.

| Activation | Seed | Loss | L1 | Rest, L1–L3 | Push ratio, steps 1–1,000 | Push ratio, steps 1–4,000 | Windows pushed down | Single steps pushed down |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Softplus | 0 | 5.826 | −4.69 | −4.27 | −0.080 | −0.043 | 100% | 51.7% |
| Softplus | 1 | 5.797 | −4.96 | −4.41 | −0.082 | −0.044 | 100% | 51.6% |
| ReLU | 0 | 5.491 | −1.11 | −1.10 | −0.036 | −0.020 | 100% | 50.0% |
| Leaky ReLU, slope 0.01 | 0 | 5.496 | −1.11 | −1.12 | −0.036 | −0.020 | 100% | 50.1% |
| Leaky ReLU, slope 0.01 | 1 | 5.470 | −1.16 | −1.12 | −0.036 | −0.020 | 100% | 50.1% |
| GELU | 0 | 5.509 | −1.11 | −0.98 | −0.022 | −0.019 | 97% | 50.4% |
| Leaky ReLU, slope 0.1 | 0 | 5.557 | −0.70 | −0.70 | −0.026 | −0.015 | 93% | 50.0% |
| Leaky ReLU, slope 0.1 | 1 | 5.517 | −0.70 | −0.74 | −0.027 | −0.017 | 100% | 50.1% |
| SiLU | 0 | 5.588 | −0.49 | −0.38 | +0.002 | −0.010 | 85% | 50.2% |
| SiLU | 1 | 5.588 | −0.55 | −0.40 | +0.001 | −0.010 | 87% | 50.3% |
| Tanh | 0 | 5.686 | 0.00 | 0.00 | +0.001 | +0.001 | 42% | 50.0% |

**Table 6.** The push on the rest, at step 4,000 of each run, with AdamW at the base rate. The push columns are means over L1–L3. Rest, L1–L3 is the mean of the three layers' median $h$.

![The push ratio over training for each activation, and L1's rest against the mean push ratio](media/push.svg)

**Figure 5.** A steadier push down gives a deeper rest. Left: the push ratio over 4,000 steps for each activation, as a median over neurons and a mean over L1–L3, on seed 0. Right: L1's median $h$ at step 4,000 against the mean push ratio, one dot for each seed. A steadier push down gives a deeper rest.

Table 6 is a correlation along each run, because each push is measured where that run's neurons rest. Runs that hold every activation at the same rest separate the activation's effect from the depth's (Table 7 and Figure 6). At an equal rest, the activation sets only a coarse order. Held at a rest of 0, softplus, ReLU and leaky ReLU at slope 0.1 get the same push, to 0.001, on two seeds. GELU's push is a little weaker, SiLU's is weaker again, and tanh gets none. So the depth that a neuron reaches changes its push, and that change sets most of the order (appendix *Reading the push*).

| Activation | Push ratio held at 0, seed 0 | Seed 1 | Free push ratio | Free rest, L1–L3 | Loss held at 0, seed 0 |
| --- | --- | --- | --- | --- | --- |
| Softplus | −0.069 | −0.070 | −0.043 | −4.27 | 6.019 |
| ReLU | −0.070 | −0.070 | −0.020 | −1.10 | 5.659 |
| Leaky ReLU, slope 0.1 | −0.070 | −0.070 | −0.015 | −0.70 | 5.674 |
| GELU | −0.064 | −0.065 | −0.019 | −0.98 | 5.645 |
| SiLU | −0.041 | −0.043 | −0.010 | −0.38 | 5.686 |
| Tanh | 0.000 | +0.002 | +0.001 | 0.00 | 5.757 |

**Table 7.** The push at an equal rest. $h$ is centred per neuron over each batch and held at 0. Push ratios are means over steps 1–4,000 and over L1–L3. The free columns are from Table 6.

![The push ratio at rest 0 over training, and the mean push ratio at each held rest](media/equal-rest.svg)

**Figure 6.** Held at the same rest, the push depends on the depth. Left: the push ratio over 4,000 steps with every activation held at a rest of 0, on seed 0. Right: the mean push ratio over steps 1–4,000 at each held rest. Held at the same rest, the push depends on the depth.

To find where the push comes from, we split it. On each token $t$, the push on $h$ is the output's push, $g_t = -\partial L / \partial a_t$, times the slope $a'(h_t)$. So the push over the batch is the sum of two terms:

$$
p = \sum_t g_t \, a'(h_t) = \left(\sum_t g_t\right) \overline{a'} + \sum_t g_t \left(a'(h_t) - \overline{a'}\right)
$$

Here $\overline{a'}$ is the mean slope over tokens. The *slope term* is the output's push summed over tokens, times the mean slope over tokens. The *spread term* is the remainder. It comes from tokens whose slope differs from the mean.

The push has two terms, and each one-sided activation has at least one that points down (Table 8). For ReLU and softplus, the output's push points down all through training, and the slope term carries the push. For GELU and SiLU, the output's push points up, and the spread term carries the push down. For tanh, both terms are 0.

| Activation | Output's push, steps 1–200 | Slope term | Spread term | Output's push, steps 1,001–2,000 | Slope term | Spread term |
| --- | --- | --- | --- | --- | --- | --- |
| ReLU | −12.3 | −5.9 | +1.6 | −30.5 | −3.4 | −0.7 |
| Softplus | −3.1 | −1.4 | +0.1 | −7.3 | −1.1 | +0.3 |
| GELU | +8.9 | +1.6 | −1.5 | +16.3 | +2.6 | −6.9 |
| SiLU | +11.4 | +3.9 | −1.1 | +8.2 | +2.9 | −4.5 |
| ReLU, shifted down | +7.4 | −1.1 | −1.6 | +15.3 | +1.5 | −6.0 |
| GELU, shifted up | +0.2 | −2.6 | −0.1 | +2.4 | −0.5 | −3.6 |
| Tanh | +0.6 | +0.5 | 0.0 | 0.0 | 0.0 | 0.0 |

**Table 8.** The terms of the push, from runs that repeat seven activations for 2,000 steps. Units are $10^{-6}$, as medians over neurons and means over L1–L3 and over the steps. Medians of the terms do not add up to the median of the push.

A neuron's mean output decides which term carries the push. ReLU and softplus have large mean outputs at init, and GELU and SiLU small ones. Adding a constant to the output leaves the activation's shape the same. ReLU shifted to GELU's mean output then gets GELU's pattern: its output's push points up, and it rests about a third shallower. GELU shifted to ReLU's mean output loses its up phase and rests about twice as deep. One cause is a weak pull of the loss on the MLP's mean output toward 0, which holds in every window of every run.

The spread term comes from tokens with a low slope, not from the steepest tokens (Table 16, in the appendices). For GELU and SiLU, the output's push points up mostly on tokens below the rest (Table 23), also when no norm and no dropout can see a constant. Their slope is below the mean, so they make the spread term point down. In GELU's dip their slope is negative, so they push $h$ down directly. The steepest tokens, from 0.75 to 1.5, make the spread term point up. Two seeds agree to 0.13 ($10^{-6}$) in each bin. The appendix *The terms of the push* gives the detail.

## How do the final LayerNorm and depth shape the push?

The fourth question is how the loss reaches the MLP's mean output, and how the push changes as the rest deepens. A constant offset in the residual stream can reach the loss in two ways. It adds to each token's input to the LayerNorms that read the stream. Dropout on the MLP's output also turns it into noise on each token. The norm conditions close the LayerNorm routes, and the `_dropout_0` conditions close the dropout route, each for 2,000 steps on ReLU (Table 9).

| Run | Routes open | Cosine, seed 0 | Cosine, seed 1 | Windows above 0, seed 0 |
| --- | --- | --- | --- | --- |
| ReLU | block norms, final norm, dropout | +0.072 | +0.072 | 20 of 20 |
| ReLU, no dropout | block norms, final norm | +0.043 | +0.044 | 20 of 20 |
| Block norms centred | final norm, dropout | +0.051 | +0.052 | 20 of 20 |
| Block norms centred, no dropout | final norm | +0.046 | +0.048 | 20 of 20 |
| All norms centred | dropout | +0.059 | +0.060 | 20 of 20 |
| Final norm centred, no dropout | block norms | −0.017 | −0.019 | 1 of 20 |
| All norms centred, no dropout | none | −0.001 | 0.000 | 6 of 20 |
| GELU | block norms, final norm, dropout | +0.063 | +0.066 | 20 of 20 |
| GELU, no dropout | block norms, final norm | +0.049 | +0.053 | 20 of 20 |

**Table 9.** The routes of the pull. The cosine is between the MLP's mean output and the gradient on its output bias, as a mean over L1–L3 and over the 20 windows. A positive cosine means that gradient descent shrinks the mean output.

The pull on the mean output goes through the final LayerNorm and dropout. With dropout at 0, the pull stays, but it is weaker: ReLU's cosine falls from +0.072 to +0.043, on two seeds. When the final LayerNorm cannot see a constant and nothing drops out, the pull stops. The block LayerNorms alone do not make it. With nothing to pull it back, the MLPs' mean output then grows until a shared constant fills the input of the later blocks' LayerNorms, and L2 and L3 nearly shut (appendix *Why L2 and L3 shut*). Dropout's own pull goes through the block LayerNorms and the final LayerNorm alike (appendix *Dropout's routes*). With both routes closed, the push on ReLU's rest keeps its pace, so the pull is not needed for the rest. The appendix *The pull on the mean output* gives the detail.

The final LayerNorm's pull comes from the unigram prior. One reading was that a constant takes part of each token's norm. Then the LayerNorm divides by a larger norm, shrinks the parts that differ between tokens, and flattens the logits. `scripts/ln_offset.py` tests this on trained models. It adds an offset $c$ along a direction to the input $x$ of a LayerNorm, in three ways:

- **Full** is what the model computes: $\mathrm{ln}(x + c)$.
- **Shrink** keeps only the larger divisor. It normalises $x$ by the standard deviation of $x + c$.
- **Shift** keeps only the moved input. It normalises $x + c$ by the standard deviation of $x$.

To first order, the full effect is the sum of the other two. So autograd gives the loss's slope as $c$ grows from 0, for each way. The unit of $c$ is the mean norm of $x - \bar{x}$, the part of $x$ that differs between tokens. The models are the base GELU on seeds 0 and 1, and ReLU on seed 0, saved every 1,000 steps. Retrained, GELU on seed 0 matches the earlier run exactly, and the others are within 0.003 in loss. Each slope is over the 128 test windows, in eval mode, so dropout is off.

| Model, step 4,000 | Layer | Full | Shrink | Shift |
| --- | --- | --- | --- | --- |
| GELU, seed 0 | L1 | +0.053 | −0.057 | +0.110 |
| GELU, seed 0 | L2 | +0.058 | −0.035 | +0.093 |
| GELU, seed 1 | L1 | +0.093 | −0.052 | +0.145 |
| ReLU, seed 0 | L1 | +0.234 | −0.053 | +0.287 |
| ReLU, seed 0 | L2 | +0.074 | −0.035 | +0.109 |

**Table 10.** Slopes of the loss per unit of offset at the final LayerNorm, along the layer's MLP mean output.

An offset along the MLPs' mean output costs loss through the final LayerNorm only by moving its input (Table 10). That move adds a fixed logit vector that follows token frequency ($r = +0.75$ to $+0.91$). The larger divisor flattens the logits and lowers the loss. The later blocks' LayerNorms use the same offset, and it lowers their loss. So they do not make the pull. The two ways match two kinds of neuron that Stolfo et al. (2024) found in trained models. Entropy neurons change the final LayerNorm's scale, which is the shrink. Token frequency neurons move the output toward or away from the unigram distribution, which is the shift. Here a constant in the MLPs' output does both, and the shift sets the sign. The appendix *What the final LayerNorm does with a constant* gives the detail.

The push survives at depth only if the slope does (Table 11). Held at −1, ReLU keeps a ninth of its push at 0, and at −2 none. Softplus keeps three quarters of its push even at −4, because every token still has a slope. So softplus keeps sinking long after ReLU slows, and rests about twice as deep as its mean push predicts. Leaky ReLU at slope 0.1 is pushed back up at −1, where its mean output turns negative. So it settles between 0 and −1.

| Held rest | ReLU | Softplus | GELU | Leaky ReLU, slope 0.1 | SiLU |
| --- | --- | --- | --- | --- | --- |
| 0 | −0.070 | −0.069 | −0.064 | −0.070 | −0.041 |
| −0.5 | −0.038 | | −0.032 | | |
| −1 | −0.008 | −0.064 | −0.042 | +0.031 | −0.018 |
| −2 | 0 | −0.062 | | | |
| −4 | 0 | −0.052 | | | |

**Table 11.** Push against depth: the push ratio of runs held at rests below 0, on seed 0. Push ratios are means over steps 1–4,000 and over L1–L3. The rows at 0 are the equal-rest runs of Table 7. Seed 1 gives the same push ratios to 0.003.

## Does the model need the rest?

The fifth question is whether the rest helps the model, or whether training only drifts there. Forcing the rest to 0 costs 0.136 of loss on seed 0 and 0.155 on seed 1. But centring is part of that change, so we added controls (Table 12 and Figure 7).

| Condition | Loss, seed 0 | Loss, seed 1 | Rest set by | L0 | L1 | L2 | L3 | Against mean input, L1–L3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Baseline | 5.509 | 5.509 | the weights | −0.34 | −1.11 | −1.06 | −0.78 | 100% |
| Centred, learned rest at 30× the rate | 5.574 | 5.581 | the learned value | −0.44 | −0.92 | −0.85 | −0.71 | 47%–58% |
| Centred, learned rest at the base rate | 5.635 | | the learned value | −0.05 | −0.09 | −0.08 | −0.08 | 29%–52% |
| Centred, rest 0 | 5.645 | 5.664 | forced | 0.00 | 0.00 | 0.00 | 0.00 | 26%–49% |
| Centred, rest −1 | 5.657 | 5.664 | forced | −1.00 | −1.00 | −1.00 | −1.00 | 38%–56% |

**Table 12.** The centred controls, at step 4,000. Columns L0–L3 are the rest.

![Loss at step 4,000 for each condition, and the fast control's gap to the baseline over steps](media/loss.svg)

**Figure 7.** A learned rest beats a forced one, but a gap to the baseline stays. Left: the loss at step 4,000 for each condition. ReLU and GELU are lowest, the learned rest at 30 times the rate is next, and the forced rests and tanh are worst. Right: the fast control's gap to the baseline over steps. A forced rest of −1 trains as badly as a forced rest of 0, and longer training does not close the gap.

Training pushes the rest down by whichever route it has. Centring can stop the weights from setting the rest. Then a learned value for each neuron goes down at nearly the same pace, with the same order of layers. So the weights' turn against the mean input is one route to the rest, not its cause.

The rest seems to help, but this is not proven. Letting the learned value reach that depth lowers the loss by 0.061 on seed 0, with seeds differing by about 0.02. A centred model still does not match the baseline, and a forced rest of −1 trains as badly as a forced rest of 0.

Step 4,000 is early, because the rest is still moving. So seed 0 of the baseline and of the fast control ran to step 12,000, and ReLU ran to step 12,000 later (Table 13). The value −1 is not a target. Over 12,000 steps the rest keeps deepening, to −1.46 at L1 with the weights and −1.32 with the learned value (Figure 8 and Figure 9). ReLU keeps pace, at −1.49. Its growth slows, but it passes GPT-2's −1.04. The closeness to −1 at step 4,000 is partly the moment that we measured. The appendix *Reading the runs on the rest's value* gives the detail.

| Step | Baseline loss | Fast control loss | Gap | Baseline rest: L0 | L1 | L2 | L3 | Fast control rest: L0 | L1 | L2 | L3 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2,000 | 5.841 | 5.910 | 0.070 | −0.21 | −0.74 | −0.68 | −0.50 | −0.30 | −0.60 | −0.53 | −0.41 |
| 4,000 | 5.510 | 5.574 | 0.064 | −0.34 | −1.10 | −1.06 | −0.78 | −0.44 | −0.92 | −0.85 | −0.71 |
| 6,000 | 5.348 | 5.418 | 0.070 | −0.42 | −1.28 | −1.24 | −0.95 | −0.51 | −1.08 | −1.02 | −0.86 |
| 8,000 | 5.241 | 5.311 | 0.070 | −0.47 | −1.35 | −1.37 | −1.04 | −0.55 | −1.19 | −1.12 | −0.96 |
| 10,000 | 5.163 | 5.231 | 0.068 | −0.50 | −1.43 | −1.44 | −1.13 | −0.58 | −1.26 | −1.20 | −1.02 |
| 12,000 | 5.137 | 5.213 | 0.076 | −0.54 | −1.46 | −1.49 | −1.15 | −0.60 | −1.32 | −1.23 | −1.07 |

**Table 13.** Longer training, seed 0: the loss and the rest of the baseline and of the fast control, every 2,000 steps to step 12,000.

![Rest over 12,000 steps on layers L0 to L3, for the baseline and the fast control](media/long-run.svg)

**Figure 8.** Two routes reach the rest at nearly the same pace, and −1 is not where it stops. The rest over 12,000 steps on layers L0 to L3, for the baseline, where the weights set the rest, and for the fast control, where a learned value sets it. The lines draw themselves as training goes on. The two routes reach the rest at nearly the same pace, and −1 is not where the rest stops.

![Surfaces of rest over layers and steps, for the baseline and the fast control](media/surface.svg)

**Figure 9.** Two routes dig nearly the same valley. The rest as a surface over layer and step, on seed 0, for the baseline and the fast control. Height is the rest, and a deeper rest has a stronger colour. A bold line marks where each surface crosses GELU's dip. Both fall steeply on L1 and L2, and less on L0 and L3.

## Is the push there in GPT-2 small and Pythia-70m?

The last question is whether trained models show the push that the small models show. At its trained weights, GPT-2 small has no steady push and no pull (Table 14). The slope term points up and the spread term down, as for the small GELU models, but they cancel. Half of its neurons are pushed down, and the cosine of the mean output with its gradient is negative in all 12 layers.

| Measure, over the 12 layers | No dropout | Dropout 0.1 |
| --- | --- | --- |
| Push ratio, median over neurons | −0.041 to +0.043 | −0.116 to +0.234 |
| Share of neurons pushed down | 48%–52% | 39%–58% |
| Slope term above 0 | 12 layers | 8 layers |
| Spread term below 0 | 11 layers | 2 layers |
| Cosine, mean output to its gradient | −0.075 to −0.006 | −0.046 to +0.042 |
| Output against its gradient, over tokens | 0.000 to +0.001 | −0.003 to 0.000 |

**Table 14.** The push in trained GPT-2 small, over 50 batches of 32 windows from the corpus sample, with no optimizer step.

GPT-2's training run is not public, but Pythia's checkpoints are (Biderman et al., 2023). Pythia-70m's checkpoints do not show the push clearly (Table 15). Its rest forms by step 4,000, through its weights, as in the small models. But the push at each checkpoint points down in only a few layers, and its sign matches each neuron's next move at chance. The same test finds the push at the checkpoints of a small model (Table 19). So Pythia's push is weaker or less steady, or its far-apart checkpoints hide it. No part of Pythia's training setup weakens the push in a small model, alone or together (Table 20). A batch of 32 times ours brings the push's match with the next move down to Pythia's, but the push still points down in most checkpoints and layers. Pythia-70m's size does the same (Table 26). Trained on one pass of Pythia's own data, Pythia-70m's size with that batch still pushes down as often (Table 29). With Pythia's window of 2,048 tokens as well, the push's direction moves to Pythia's, but the rest deepens far past it (Table 30). The depth comes from the learned positions. Over 2,048 positions, they fill L1's input, and L1's weights turn against it. With Pythia's rotary positions, the rest stays near that of the 128-token windows (Table 31, Figure 11). With Pythia's full batch as well, over Pythia's first 512 steps, the rest and the push follow Pythia-70m's on two seeds: the push is as weak and mixed as Pythia's (Table 32).

| Step | Loss | Rest, L0–L5 | Layers with the push down | Push against the next move |
| --- | --- | --- | --- | --- |
| 0 | 11.10 | 0.00 to −0.02 | 4 of 6 | −0.00 to +0.15 |
| 512 | 5.19 | −0.03 to −0.22 | 2 of 6 | −0.06 to +0.16 |
| 1,000 | 4.28 | −0.25 to −0.39 | 1 of 6 | +0.04 to +0.24 |
| 2,000 | 3.79 | −0.39 to −0.64 | 2 of 6 | −0.00 to +0.12 |
| 4,000 | 3.56 | −0.42 to −0.72 | 4 of 6 | +0.03 to +0.14 |
| 16,000 | 3.39 | −0.47 to −0.78 | 2 of 6 | −0.01 to +0.07 |
| 143,000 | 3.35 | −0.46 to −0.87 | 2 of 6 | |

**Table 15.** The push in Pythia-70m at its checkpoints. "Layers with the push down" counts layers whose median push ratio is below 0. The last column is the correlation over neurons between a neuron's push and how far its rest moves by the next checkpoint. The rows at steps 8,000, 32,000 and 64,000 are in `results.jsonl`.

The appendices *The push in GPT-2 small* and *The push in Pythia-70m* give the detail, with the calibration of the checkpoint test and Pythia's setup one part at a time.

## Discussion

**Why neurons rest low.** Training keeps up a weak push on each neuron's rest that is steady over many steps. Under AdamW, a steady sign is what moves a parameter. So at each step the rest drifts by about the learning rate times the push's steadiness. Two terms make up the push. When a neuron's mean output is large, the output's own gradient points down, partly because the loss pulls the MLP's mean output toward 0. When the mean output is small, the output's push points up instead. It points up most on tokens below the rest, where the slope is low, so it moves $h$ less than the mean slope predicts. In GELU's dip the slope is negative, and there a push up on the output is a push down on $h$. Neither term needs a dip or a floor, and tanh, with a symmetric shape and a mean output of 0, gets neither.

**Where the rest slows.** The rest slows when few tokens keep a slope to carry the push. So ReLU slows near 1.6 SDs below its mean, and softplus keeps going. Leaky ReLU at slope 0.1 can make its mean output negative, so it stops where its mean output is near 0. The loss pulls the MLP's mean output toward 0 through the final LayerNorm and through dropout, and the block LayerNorms do not take part. A constant offset at the final LayerNorm raises the loss because it adds the model's unigram prior to every token's logits (Table 10). One cause stays open. We do not know why the output's push points up most on tokens below the rest.

**Other explanations.** Three explanations that the results count against are worth stating. The first is that neurons seek GELU's dip. ReLU has no dip and rests as deep, and SiLU's deeper dip gives a shallower rest (Table 3). The second is that neurons rest low to filter interference, after Elhage et al. (2022). Width does not move the rest (Table 2), although these widths may not change interference enough. The third is that the loss needs a particular depth. Two AdamW rates end at the same loss with rests of −1.11 and −3.18 (Table 4). The word "seeks" in this paper means only that the gradient pushes that way. It does not show a designed function.

**Links to other work.** Dohare et al. (2024) find that dead units rise under Adam in continual learning, and we find that AdamW's step size sets how deep a neuron rests. The two results point the same way, but their units are off on almost every input, and ours rest at a level that keeps the negative pole on. Tigges et al. (2026) report, of a large mixture-of-experts model, that "neurons are never actually off". A neuron that rests below GELU's dip fits that description: its positive pole is mostly off, and its negative pole is on for most tokens. Our step from their model to GPT-2's dense GELU MLPs is untested.

**Why this matters for reading negative poles.** Most of the cost of the negative side in GPT-2 is its resting level ([What default-on negative poles do as a population](../default-on-poles/README.md)). Clamping it at its mean adds 0.19 nats, and zeroing it adds 3.72. These runs fit that. Training pushes the level down, while variation below the dip has less effect. This supports the protocol's stop on auditing a default-on pole, but it does not show that a pole has no content.

## Limitations

- **These are small models.** They have 4 layers and short training. Their pattern matches GPT-2 on offset, bias and weights, but not everywhere. GPT-2's L1 rests shallow (−0.24) and its L0 deep (−1.16), and small models show the opposite order. Results on small models suggest causes for GPT-2, and do not prove them.
- **The optimizer shapes the depth.** The first version of this analysis used only Adam at one rate, and warned that GELU and ReLU might agree because of it. Table 4 shows this in part. We tried one SGD rate, with momentum, and three AdamW rates. Other schedules, warm-up, and Adam's $\beta$ values were not tried, except in the Pythia conditions.
- **Runs can go wrong with no error.** One 12,000-step run and two push runs went wrong, and we discarded them. Same-seed reruns match to about 0.001, so a mismatch is easy to see, but most conditions here were not rerun. The appendix *Failed, slow and drifting runs* gives each case.
- **Few seeds.** The baseline, ReLU, the fixed and fast centred conditions, softplus, both leaky ReLUs, SiLU, SGD and each AdamW rate have two seeds. The rest have one. The push has two seeds for softplus, both leaky ReLUs and SiLU, and one for GELU, ReLU and tanh.
- **Some of the newest runs have one seed.** The equal-rest runs at 0 have two seeds, which agree to 0.002 in push ratio. The offset, norm and no-dropout runs have two, which agree to 0.008 in cosine. The output and split runs have two, and every term has the same sign on both seeds. The depth runs and the calibration runs now have two. The depth runs agree to 0.003 in push ratio. The calibration runs agree in direction, but GELU's push at the checkpoints is weaker on seed 1 (Table 19).
- **Two leaky slopes.** At slope 0.01, the usual default, leaky ReLU rests like ReLU. At 0.1 it rests shallower. We did not try slopes between them.
- **Centring is a blunt tool.** It takes its mean from the batch, also at evaluation, and the gradient passes through that mean.
- **A held rest changes the model.** The held runs centre $h$, so the weights can no longer turn against $\bar{x}$. They train worse than free runs, at a loss of 5.56–6.02 against 5.49–5.83. So the push at an equal rest is the push in a centred model. A free model at that rest may get a different push.
- **Medians do not add.** The slope term, the spread term and the push are each a median over neurons, so the first two do not sum to the third.
- **GPT-2 is seen only at its end point.** Its training run is not public, so a match at the end point is a weak test.

## Conclusion

Training sets where a neuron rests through a weak push on its rest that is steady over many steps, and the optimizer's step size sets how far that push takes it. The push needs a one-sided activation, but not GELU's dip. A neuron's mean output decides whether the slope term or the spread term carries it, and the final LayerNorm and dropout carry a pull on the MLP's mean output toward 0. Open questions are issues in the Linear project *Why neurons rest* ([open issues](https://github.com/8W9aG/openinterpretability/issues?q=is%3Aopen+%22papers%2Fwhy-neurons-rest%22)). Three tests would sharpen the result:

- Find why the output's push of GELU and SiLU points up most on tokens below the rest. This is the one cause that stays open.
- Split dropout's part in the pull in the same way as the final LayerNorm's. Through the final LayerNorm, a constant offset costs loss because it adds the unigram prior. Dropout's part in the pull is not split up in the same way.
- Test whether Pythia's full batch keeps its push weak past step 512. At Pythia's full batch, window, rotary positions and warm-up, a small run's rest and push follow Pythia-70m's over the first 512 steps (Table 32), but Pythia's rest forms by step 4,000. A longer run would show whether the batch keeps the push weak while the rest forms.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. ICML 2023. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Dohare, S., Hernandez-Garcia, J. F., Lan, Q., Rahman, P., Mahmood, A. R., & Sutton, R. S. (2024). *Loss of plasticity in deep continual learning*. Nature, 632, 768–774. [doi:10.1038/s41586-024-07711-7](https://doi.org/10.1038/s41586-024-07711-7).
- Dugas, C., Bengio, Y., Bélisle, F., Nadeau, C., & Garcia, R. (2001). *Incorporating second-order functional knowledge for better option pricing*. Advances in Neural Information Processing Systems 13 (NIPS 2000), 472–478. [NeurIPS proceedings](https://proceedings.neurips.cc/paper/2000/hash/44968aece94f667e4095002d140b5896-Abstract.html).
- Elfwing, S., Uchibe, E., & Doya, K. (2017). *Sigmoid-weighted linear units for neural network function approximation in reinforcement learning*. [arXiv:1702.03118](https://arxiv.org/abs/1702.03118).
- Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., Kravec, S., Hatfield-Dodds, Z., Lasenby, R., Drain, D., Chen, C., Grosse, R., McCandlish, S., Kaplan, J., Amodei, D., Wattenberg, M., & Olah, C. (2022). *Toy models of superposition*. Transformer Circuits Thread. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652).
- Gao, L., Biderman, S., Black, S., Golding, L., Hoppe, T., Foster, C., Phang, J., He, H., Thite, A., Nabeshima, N., Presser, S., & Leahy, C. (2020). *The Pile: An 800GB dataset of diverse text for language modeling*. [arXiv:2101.00027](https://arxiv.org/abs/2101.00027).
- Hendrycks, D., & Gimpel, K. (2016). *Gaussian error linear units (GELUs)*. [arXiv:1606.08415](https://arxiv.org/abs/1606.08415).
- Loshchilov, I., & Hutter, F. (2019). *Decoupled weight decay regularization*. ICLR 2019. [arXiv:1711.05101](https://arxiv.org/abs/1711.05101).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. [OpenAI](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Stolfo, A., Wu, B., Gurnee, W., Belinkov, Y., Song, X., Sachan, M., & Nanda, N. (2024). *Confidence regulation neurons in language models*. NeurIPS 2024. [arXiv:2406.16254](https://arxiv.org/abs/2406.16254).
- Tigges, C., Kowal, M., McGrath, T., Lewis, O., & Cammarata, N. (2026). *Neurons as an interpretable basis*. Goodfire Research. [goodfire.com](https://www.goodfire.com/research/neurons-as-an-interpretable-basis).

### Data

- [`NeelNanda/pile-10k`](https://huggingface.co/datasets/NeelNanda/pile-10k), revision `127bfedc`: the first 10,000 documents of the Pile. Its card gives the licence as `bigscience-bloom-rail-1.0`.

## Appendices

### Reproduce

Each command appends to its `--out`. The runs took about 25–40 minutes each on an Apple GPU. Run nothing else on the machine at the same time. Parallel runs on MPS were slower and failed once, and one run that overlapped other jobs went wrong with no error.

```bash
OUT=papers/why-neurons-rest/results.jsonl
uv run python scripts/train_resting.py gpt2 --out $OUT
uv run python scripts/train_resting.py train --seed 0 --steps 4000 --eval-every 500 --cache tokens.pt --out $OUT
uv run python scripts/train_resting.py train --seed 1 --steps 4000 --eval-every 500 --cache tokens.pt \
    --condition gelu --condition rest_0 --condition rest_learned_fast --condition relu \
    --condition rest_-1 --out $OUT
uv run python scripts/train_resting.py train --seed 0 --steps 12000 --eval-every 2000 --cache tokens.pt \
    --condition gelu --condition rest_learned_fast --out $OUT
uv run python scripts/train_resting.py train --seed 0 --steps 4000 --eval-every 500 --cache tokens.pt \
    --condition sgd --condition relu_sgd --condition softplus --condition leaky_relu --condition silu \
    --condition lr_1e-4 --condition lr_1e-3 --condition relu_lr_1e-4 --condition relu_lr_1e-3 --out $OUT
uv run python scripts/train_resting.py train --seed 0 --steps 12000 --eval-every 2000 --cache tokens.pt \
    --part training_long --condition relu --out $OUT
PUSH="--steps 4000 --eval-every 500 --push-every 100 --cache tokens.pt --out $OUT"
uv run python scripts/train_resting.py train --seed 0 --condition leaky_relu_0.01 $PUSH
uv run python scripts/train_resting.py train --seed 0 --part training_push_rerun --condition gelu \
    --condition relu --condition softplus --condition leaky_relu --condition silu --condition tanh $PUSH
uv run python scripts/train_resting.py train --seed 1 --condition softplus --condition leaky_relu \
    --condition silu --condition leaky_relu_0.01 --condition sgd --condition relu_sgd \
    --condition lr_1e-4 --condition lr_1e-3 --condition relu_lr_1e-4 --condition relu_lr_1e-3 $PUSH
T="--eval-every 500 --push-every 100 --cache tokens.pt --out $OUT"
uv run python scripts/train_resting.py train --seed 0 --seed 1 --steps 4000 --part training_equal_rest \
    --condition rest_0 --condition relu_rest_0 --condition softplus_rest_0 \
    --condition leaky_relu_rest_0 --condition silu_rest_0 --condition tanh_rest_0 $T
uv run python scripts/train_resting.py train --seed 0 --steps 1000 --part training_push_split \
    --push-part push_split --condition gelu --condition silu $T
uv run python scripts/train_resting.py train --seed 0 --steps 4000 --part training_push_split \
    --push-part push_split --condition softplus --condition relu $T
uv run python scripts/train_resting.py train --seed 0 --steps 1000 --part training_output \
    --push-part push_output --condition gelu_output_centred --condition silu_output_centred \
    --condition relu_output_shift --condition gelu_output_shift $T
uv run python scripts/train_resting.py train --seed 0 --steps 4000 --part training_depth \
    --push-part push_depth --condition relu_rest_-1 --condition relu_rest_-2 --condition relu_rest_-4 \
    --condition softplus_rest_-1 --condition softplus_rest_-2 --condition softplus_rest_-4 \
    --condition rest_-1 --condition rest_-0.5 --condition relu_rest_-0.5 \
    --condition leaky_relu_rest_-1 --condition silu_rest_-1 $T
uv run python scripts/train_resting.py train --seed 0 --steps 2000 --part training_offset \
    --push-part push_offset --condition relu --condition gelu --condition relu_output_shift \
    --condition gelu_output_shift --condition softplus --condition silu --condition tanh $T
uv run python scripts/train_resting.py train --seed 0 --steps 2000 --part training_offset \
    --push-part push_offset --condition relu_norms_centred --condition relu_all_norms_centred $T
O="--steps 2000 --part training_offset --push-part push_offset $T"
uv run python scripts/train_resting.py train --seed 0 --condition relu_dropout_0 --condition dropout_0 $O
uv run python scripts/train_resting.py train --seed 0 --condition relu_norms_centred_dropout_0 \
    --condition relu_all_norms_centred_dropout_0 $O
uv run python scripts/train_resting.py train --seed 1 --condition relu_dropout_0 --condition dropout_0 $O
uv run python scripts/train_resting.py train --seed 1 --condition relu --condition gelu \
    --condition relu_norms_centred --condition relu_all_norms_centred $O
uv run python scripts/train_resting.py train --seed 0 --condition relu_final_norm_centred_dropout_0 $O
uv run python scripts/pretrained_push.py gpt2 --out $OUT
uv run python scripts/pretrained_push.py pythia --out $OUT
uv run python scripts/train_resting.py train --seed 1 --steps 2000 --part training_offset \
    --push-part push_offset --condition relu_output_shift --condition gelu_output_shift \
    --condition softplus --condition silu --condition tanh $T
uv run python scripts/train_resting.py train --seed 1 --steps 1000 --part training_output \
    --push-part push_output --condition gelu_output_centred --condition silu_output_centred \
    --condition relu_output_shift --condition gelu_output_shift $T
uv run python scripts/train_resting.py train --seed 1 --steps 1000 --part training_push_split \
    --push-part push_split --condition gelu --condition silu $T
uv run python scripts/train_resting.py train --seed 1 --steps 4000 --part training_push_split \
    --push-part push_split --condition softplus --condition relu $T
for SEED in 0 1; do
  uv run python scripts/train_resting.py train --seed $SEED --steps 1000 --part training_spread_bins \
      --push-part push_spread_bins --spread-bins --device cpu --condition gelu --condition silu \
      --condition relu $T
done
for SEED in 0 1; do  # Table 23, on an NVIDIA GPU (#3193)
  uv run python scripts/train_resting.py train --seed $SEED --steps 1000 --part training_output_bins \
      --push-part push_output_bins --spread-bins --device cuda --condition gelu --condition silu \
      --condition relu --condition dropout_0 --condition gelu_all_norms_centred_dropout_0 \
      --condition gelu_final_norm_centred_dropout_0 $T
done
C="--condition gelu_final_norm_centred_dropout_0 --condition gelu_all_norms_centred_dropout_0"
for L in 0 1 2 3; do C="$C --condition gelu_final_L${L}_ln1_dropout_0 --condition gelu_final_L${L}_ln2_dropout_0"; done
for SEED in 0 1; do  # Table 25 and Figure 10, on an Apple GPU (#6465)
  uv run python scripts/train_resting.py train --seed $SEED --steps 1000 --part training_norm_pairs \
      --push-part push_norm_pairs --spread-bins --device mps $C $T
done
for SEED in 0 1; do  # Table 25's every-ln_1 and every-ln_2 rows, on an Apple GPU (#6785)
  uv run python scripts/train_resting.py train --seed $SEED --steps 1000 --part training_norm_sets \
      --push-part push_norm_sets --spread-bins --device mps --condition gelu_final_all_ln1_dropout_0 \
      --condition gelu_final_all_ln2_dropout_0 $T
done
for C in dropout_0 relu_dropout_0; do
  uv run python scripts/train_resting.py train --seed 0 --condition $C --steps 2000 \
      --part training_calib --push-part push_calib --save-every 250 --save-dir ckpt $T
  uv run python scripts/pretrained_push.py small --condition $C --save-dir ckpt --out $OUT
done
uv run python scripts/train_resting.py train --seed 1 --condition relu_norms_centred_dropout_0 \
    --condition relu_all_norms_centred_dropout_0 --condition relu_final_norm_centred_dropout_0 $O
for C in gelu relu; do
  uv run python scripts/train_resting.py train --seed 0 --condition $C --steps 4000 --eval-every 1000 \
      --cache tokens.pt --part training_ln_offset --save-every 1000 --save-dir ckpt --out $OUT
done
uv run python scripts/train_resting.py train --seed 1 --condition gelu --steps 4000 --eval-every 1000 \
    --cache tokens.pt --part training_ln_offset --save-every 1000 --save-dir ckpt --out $OUT
for C in pythia_warmup pythia_adam pythia_parallel pythia_lr pythia_batch pythia_all; do
  uv run python scripts/train_resting.py train --seed 0 --condition $C --steps 2000 \
      --part training_pythia --push-part push_pythia --save-every 250 --save-dir ckpt $T
  uv run python scripts/pretrained_push.py small --condition $C --save-dir ckpt --out $OUT
done
for SEED in 0 1; do  # Table 24, on an NVIDIA GPU (#4093)
  uv run python scripts/train_resting.py train --seed $SEED --condition dropout_0 --steps 2000 \
      --part training_thinned --push-part push_thinned --save-every 50 --save-dir ckpt $T
  uv run python scripts/pretrained_push.py small --condition dropout_0 --seed $SEED --save-dir ckpt \
      --step 0 --step 250 --step 500 --step 1000 --step 2000 --part thinned_pythia --out $OUT
  uv run python scripts/pretrained_push.py small --condition dropout_0 --seed $SEED --save-dir ckpt \
      $(for S in 0 250 500 750 1000 1250 1500 1750 2000; do echo --step $S; done) \
      --part thinned_every_250 --out $OUT
  uv run python scripts/pretrained_push.py small --condition dropout_0 --seed $SEED --save-dir ckpt \
      --part thinned_every_50 --out $OUT
done
for SEED in 0 1; do  # Table 26, on an NVIDIA GPU with 12 GB (#6499)
  for C in pythia_size pythia_batch_32x; do
    uv run python scripts/train_resting.py train --seed $SEED --condition $C --steps 2000 --eval-every 250 \
        --micro-batch 32 --part training_pythia_scale --save-every 250 --save-dir ckpt \
        --cache tokens.pt --device cuda --out $OUT
    uv run python scripts/pretrained_push.py small --condition $C --seed $SEED --save-dir ckpt \
        --step 0 --step 250 --step 500 --step 1000 --step 2000 --part scale_pythia --out $OUT
    uv run python scripts/pretrained_push.py small --condition $C --seed $SEED --save-dir ckpt \
        --part scale_every_250 --out $OUT
  done
done
for SEED in 0 1; do  # Table 27, on an NVIDIA GPU with 12 GB (#6806)
  C=pythia_size_batch_32x
  uv run python scripts/train_resting.py train --seed $SEED --condition $C --steps 2000 --eval-every 250 \
      --micro-batch 32 --part training_pythia_scale --save-every 250 --save-dir ckpt \
      --cache tokens.pt --device cuda --out $OUT
  uv run python scripts/pretrained_push.py small --condition $C --seed $SEED --save-dir ckpt \
      --step 0 --step 250 --step 500 --step 1000 --step 2000 --part scale_pythia --out $OUT
  uv run python scripts/pretrained_push.py small --condition $C --seed $SEED --save-dir ckpt \
      --part scale_every_250 --out $OUT
done
uv run python scripts/pythia_tokens.py --tokens 300000000 --out tokens_280m.pt  # Table 29 (#6935)
for SEED in 0 1; do  # Table 29, on an NVIDIA GPU with 12 GB
  for C in pythia_batch_32x pythia_size_batch_32x; do
    uv run python scripts/train_resting.py train --seed $SEED --condition $C --steps 2000 --eval-every 250 \
        --micro-batch 32 --part training_one_pass --save-every 250 --save-dir ckpt_one_pass \
        --cache tokens_280m.pt --device cuda --out $OUT
    uv run python scripts/pretrained_push.py small --condition $C --seed $SEED --save-dir ckpt_one_pass \
        --step 0 --step 250 --step 500 --step 1000 --step 2000 --part one_pass_pythia --out $OUT
    uv run python scripts/pretrained_push.py small --condition $C --seed $SEED --save-dir ckpt_one_pass \
        --part one_pass_every_250 --out $OUT
  done
done
for SEED in 0 1; do  # Table 30 (#7140), on an NVIDIA GPU with 12 GB
  C=pythia_size_batch_32x_window
  uv run python scripts/train_resting.py train --seed $SEED --condition $C --steps 2000 --eval-every 250 \
      --micro-batch 4 --part training_window --save-every 250 --save-dir ckpt_window \
      --cache tokens_280m.pt --device cuda --out $OUT
  uv run python scripts/pretrained_push.py small --condition $C --seed $SEED --save-dir ckpt_window \
      --step 0 --step 250 --step 500 --step 1000 --step 2000 --part window_pythia --out $OUT
  uv run python scripts/pretrained_push.py small --condition $C --seed $SEED --save-dir ckpt_window \
      --part window_every_250 --out $OUT
done
for SEED in 0 1; do  # Table 31 and Figure 11 (#7202), on an NVIDIA GPU with 12 GB
  for C in pythia_size_batch_32x_window pythia_size_batch_32x_window_rotary; do
    P=training_window; [ $C = pythia_size_batch_32x_window_rotary ] && P=training_window_rotary
    uv run python scripts/train_resting.py train --seed $SEED --condition $C --steps 2000 --eval-every 250 \
        --micro-batch 4 --part $P --save-every 250 --save-dir ckpt_window \
        --cache tokens_280m.pt --device cuda --out runs_7202.jsonl
    uv run python scripts/rest_by_position.py small --condition $C --seed $SEED --save-dir ckpt_window \
        --device cpu --out $OUT
  done
  uv run python scripts/rest_by_position.py small --condition pythia_size_batch_32x --seed $SEED \
      --save-dir ckpt_one_pass --step 0 --step 1000 --step 2000 --length 128 --device cpu --out $OUT
done
grep training_window_rotary runs_7202.jsonl >> $OUT  # Table 30 holds the window runs' own rows
uv run python scripts/rest_by_position.py pythia --step 0 --step 1000 --step 2000 --step 4000 \
    --step 143000 --device cpu --out $OUT
# Table 32 (#7243, #7317), on an NVIDIA GPU with 12 GB: about 6.3 hours a seed
uv run python scripts/pythia_tokens.py --tokens 1000000000 --out tokens_1100m.pt
for SEED in 0 1; do  # seed 1 is #7317
  uv run python scripts/train_resting.py train --seed $SEED --condition pythia_full_batch_rotary --steps 512 \
      --eval-every 64 --micro-batch 4 --part training_full_batch --save-every 64 --save-dir ckpt_full \
      --cache tokens_1100m.pt --device cuda --out $OUT
  uv run python scripts/rest_by_position.py small --condition pythia_full_batch_rotary --seed $SEED \
      --save-dir ckpt_full --device cuda --out $OUT
  uv run python scripts/pretrained_push.py small --condition pythia_full_batch_rotary --seed $SEED \
      --save-dir ckpt_full --step 0 --step 64 --step 128 --step 256 --step 512 --part full_batch_push \
      --device cuda --out $OUT
done
uv run python scripts/rest_by_position.py pythia --step 64 --step 128 --step 256 --step 512 \
    --device cuda --out $OUT
uv run python scripts/pretrained_push.py pythia --step 0 --step 64 --step 128 --step 256 --step 512 \
    --part pythia_push_early --device cuda --out $OUT
# Table 28 (#6806): the push in training, at a 32x batch and on the baseline
uv run python scripts/train_resting.py train --seed 0 --condition pythia_batch_32x --steps 2000 \
    --eval-every 250 --micro-batch 32 --push-every 100 --part training_batch_push \
    --push-part push_batch_32x --cache tokens.pt --device cuda --out $OUT
uv run python scripts/train_resting.py train --seed 0 --condition dropout_0 --steps 16000 \
    --eval-every 2000 --push-every 100 --part training_batch_push --push-part push_batch_base \
    --cache tokens.pt --device cuda --out $OUT
uv run python scripts/batch_push_compare.py $OUT
uv run python scripts/ln_offset.py gpt2 --out $OUT
uv run python scripts/ln_offset.py small --checkpoint ckpt/gelu_seed0_step4000.pt --out $OUT
for F in ckpt/gelu_seed1_step*.pt ckpt/relu_seed0_step*.pt ckpt/gelu_seed0_step0.pt; do
  C=$(basename $F | cut -d_ -f1)
  uv run python scripts/ln_offset.py small --slopes-only --condition $C --checkpoint $F --out $OUT
done
uv run python scripts/ln_offset.py frequency --condition gelu --cache tokens.pt --out $OUT \
    $(for F in ckpt/gelu_*.pt; do echo --checkpoint $F; done)
uv run python scripts/ln_offset.py frequency --condition relu --cache tokens.pt --out $OUT \
    $(for F in ckpt/relu_*.pt; do echo --checkpoint $F; done)
# Why L2 and L3 shut, and dropout's routes (#3192), on an NVIDIA GPU
for S in 0 1; do
  for C in relu_final_norm_centred_dropout_0 relu_dropout_0 relu_norms_centred_dropout_0; do
    uv run python scripts/train_resting.py train --seed $S --condition $C --steps 2000 --eval-every 100 \
        --cache tokens.pt --device cuda --part training_shut --out $OUT
  done
  for C in relu gelu; do
    uv run python scripts/train_resting.py train --seed $S --condition $C --steps 2000 --eval-every 500 \
        --cache tokens.pt --device cuda --part training_dropout_routes --save-every 2000 --save-dir ckpt --out $OUT
  done
done
for C in relu gelu; do
  uv run python scripts/dropout_routes.py --condition $C --device cuda --out $OUT \
      --checkpoint ckpt/${C}_seed0_step2000.pt --checkpoint ckpt/${C}_seed1_step2000.pt
done
uv run python scripts/paper_figures.py
```

The seed-1 equal-rest runs ran after the seed-0 ones, in a run of their own. The split and output runs ran before the recorder kept the offset and token correlations, so their rows lack those fields. The binned runs ran on the CPU, while the GPU ran other runs.

The 12,000-step runs of GELU and the fast control were labelled `training_long` by hand. The `--part` option does this now.

### Reading the changes to the baseline

The seeds agree on Table 2. The baseline's depth differs by at most 0.04 between seeds, and ReLU's by at most 0.03. Conditions with no seed 1 entry ran once. Mirrored GELU is only a check. It is the baseline with $h$ and the weights negated, so its rest must flip, and it does.

ReLU rests as deep as GELU. It has no dip and no flat region below zero that differs by depth, so the dip cannot be its target. ReLU is also indifferent to scale, so a rest near −1 has no special meaning for it. That similarity may have a simple cause in the training (see *Limitations*). Tanh does not shift. This is weak evidence, because tanh is symmetric and no explanation gives it a direction. Its spread of $h$ falls to 0.15–0.19 on L1–L3, so these neurons mostly stay in its near-linear region. It has the worst loss here.

Width does not move the rest. If neurons rest low to filter interference, as the toy models of *Related work* suggest, narrower MLPs have more interference and should rest lower. They do not. These widths may not change interference enough, so this counts against that version of the idea and does not remove it.

Regularisation is not needed. The no-dropout run also has no weight decay, and its rest forms at L1–L3. Dropout changes L1–L3 without a clear trend. L0 is the exception, and deepens with dropout (−0.16, −0.34, −0.57). L0 reads the embeddings, so this may be real, but it is three points on one seed.

### Reading the other activations

Each one-sided activation in Table 3 rests below 0, by the same route. The weights turn against $\bar{x}$, and the bias stays between −0.06 and 0.

The dip does not set the depth. SiLU is GELU's shape stretched along $h$ by about 1.7, so its dip is at −1.28 and not −0.75. If neurons sought the dip, or the activation's scale, SiLU would rest deeper than GELU. It rests at about half GELU's depth.

A floor does not set the depth either. One idea was that a neuron goes down until its output is near 0, its "off" state. Softplus fits: its output at −4.68 is 0.009. Leaky ReLU fits too: it passes 10% below 0, so going deeper never turns it off, and it rests shallower than ReLU. SiLU does not fit. Its output is within 0.1 of 0 only below −3.54, against −2.25 for softplus, so this idea puts SiLU deeper than softplus. It rests at −0.49, where its output is −0.19.

Softplus widens as well as shifts. Its SD of $h$ reaches 2.17, more than twice the baseline's, and it trains the worst of the one-sided activations here.

### Reading the optimizer runs

At the same step, the depth in Table 4 is close to proportional to the rate. For GELU, L1's depth grows 3.0× from 1e-4 to 3e-4, and 2.9× from 3e-4 to 1e-3. Adam moves each weight by about the learning rate at each step, whatever the gradient's size. So this is what a push of the same sign at every step gives, with nothing that pushes back.

At the same loss, a larger rate still rests deeper. The 3e-4 and 1e-3 runs end at nearly the same loss (5.509 and 5.505 for GELU), with rests of −1.11 and −3.18. So the loss does not need a particular depth, and the depth is not only a measure of how far training has progressed.

SGD gives a shallower rest. At a loss of 5.9, GELU's L1 is at −0.28 under SGD and −0.68 under AdamW at the base rate. The weights still turn against $\bar{x}$ for 99%–100% of neurons. So the rest does not need Adam, but its depth depends on the optimizer.

ReLU and GELU part outside AdamW's lower rates. Under SGD, ReLU rests about twice as deep as GELU at every layer from L1 to L3. So their agreement at the base rate comes partly from AdamW, as the caveats of the first version of this analysis suspected. L0 deepens fastest under SGD, where it rests deepest of the four layers. That is the order of GPT-2 small, whose L0 rests at −1.16. With one seed and one rate, this is only a hint.

Seed 1 agrees. At step 4,000 on seed 1, GELU's L1 rests at −0.37, −3.22 and −0.30 at AdamW 1e-4, AdamW 1e-3 and SGD. ReLU's rests at −0.42, −4.75 and −0.60. The largest difference from seed 0 is ReLU at 1e-3, at 0.71. The two larger rates still end at nearly the same loss.

The push ratio in Table 5 does not depend on the rate. For ReLU it is −0.018 to −0.020 at all three AdamW rates, and for GELU −0.014 to −0.019. The depth grows about 3× with each 3× step in rate. So AdamW takes a step in proportion to its rate on a push of about the same steadiness. That is the fixed distance per step that the long runs and the rates suggest.

SGD has a push of the same steadiness but a shallower rest. SGD's step follows the push's raw size, not its ratio to its RMS. ReLU's raw push under SGD is 1.7× GELU's, and ReLU rests 2.3× as deep as GELU under SGD. Under AdamW the two have about the same ratio and rest at about the same depth. This may explain why ReLU and GELU agree only under AdamW, but it is two pairs of runs.

The raw push gets smaller as the rest gets deeper. At 1e-3 the raw push is 3–6× smaller than at 1e-4, while its ratio stays the same. So the push's size cannot set the depth under AdamW. Its steadiness can.

### Reading the push

The push in Table 6 keeps its sign over many steps, not over one. On a single step it is close to a coin toss, at 50.0%–51.7%. Its mean over 100 steps points down in 85%–100% of windows for each one-sided activation, and in 42% for tanh. So it is a small bias in a noisy gradient. The gradient on the weights along $\bar{x}$ behaves the same way. This fits the rest's steady deepening and its dependence on the learning rate (Table 4). It does not fit a large push that stops at a target.

Its size gives the order of depth. Softplus has the largest ratio and the deepest rest. Then come ReLU, leaky ReLU at slope 0.01 and GELU, at −0.019 to −0.020 and about −1.1. Then come leaky ReLU at slope 0.1, SiLU and tanh. That is the order in which they rest. The relation is not linear. Softplus rests about twice as deep as the others' ratio of depth to push would give.

The order forms early. Over steps 3,500–4,000, ReLU, leaky ReLU at slope 0.01, GELU and SiLU all have push ratios of −0.010 to −0.013, and softplus has −0.019. So late in the run, the push no longer gives the order. The differences come from the first 1,000 steps. There, the order is softplus, ReLU and leaky ReLU at slope 0.01, leaky ReLU at slope 0.1, GELU, then SiLU and tanh. That is the order of depth, except that GELU's early push is weaker than that of leaky ReLU at slope 0.1, while GELU rests deeper.

GELU and SiLU are first pushed up. Their push points up until step 200 for GELU and step 400 for SiLU. The push on ReLU, leaky ReLU and softplus points down from the first step. The gradient on the output of GELU and SiLU points up all through training. Their push on $h$ turns down only because the activation's slope weights the tokens, and where those tokens lie changes as the rest moves. For ReLU, both leaky ReLUs early on, and softplus, the gradient on the output points down from the start. So a single property of the loss, such as "make each neuron's output smaller", does not explain all six.

The weights carry the push. 97%–99% of each step's movement of the rest is $\bar{x} \cdot \Delta W$, and 1%–3% is the bias. This matches GPT-2 small (Table 1), where the offset and not the bias sets the rest.

Table 6 is a correlation along each run. We measured each push where that run's neurons rest at that step. So the activation may set the push, or the depth that a run reaches may set its push. The equal-rest runs of Table 7 separate the two: the depth sets most of the order.

Leaky ReLU at slope 0.01 rests like ReLU. It rests at −1.11 and −1.16 at L1, against −1.13 for ReLU. So the shallow rest of leaky ReLU at slope 0.1 comes from its large slope below 0. One run has gradient spikes. Leaky ReLU at slope 0.1, seed 0, has a few windows near step 3,600–3,900 where the push ratio jumps above 0. Its seed 1 has none. We report medians and ratios, because such spikes dominate the means of the raw push.

The runs of Table 7 hold every activation at the same rest. $h$ is centred per neuron over each batch and moved to 0, as in `rest_0`. Then no parameter can move the rest, and the gradient on that rest is the push at an equal state for all 4,000 steps. Held at 0, softplus, ReLU and leaky ReLU at slope 0.1 get the same push, to 0.001. GELU is a little weaker, SiLU is weaker again, and tanh gets none. The two seeds agree to 0.002.

Softplus and leaky ReLU differ from ReLU only by depth. At the same rest they get ReLU's push. In free runs, softplus rests 4 times as deep as ReLU and leaky ReLU 0.6 times as deep. So where a neuron rests changes the push it gets, and the order of depth comes from that change.

A held rest gets a stronger push than a free one. Each held run's push is 1.6–4.7 times its free run's. A free rest moves away from the push, and the push weakens as it does (Table 11). GELU and SiLU are pushed up for the first 100 steps. Held at 0, as in free runs, their first window points up. ReLU, leaky ReLU and softplus point down from the start.

### The terms of the push

Runs labelled `training_offset` repeat seven activations for 2,000 steps, seed 0, and record both terms of Table 8. Runs labelled `training_push_split` record them for GELU and SiLU over 1,000 steps, in finer detail. The losses of both sets match the earlier runs exactly, except ReLU's, which differ by up to 0.004.

Table 8 shows two groups of activations. For ReLU and softplus, the output's push points down all through training, and the slope term carries the push. Their spread term is small, and points up early. For GELU and SiLU, the output's push points up, and the spread term carries the push down. For tanh, both terms are 0.

GELU and SiLU start up because their output's push points up. Near $h = 0$, GELU's and SiLU's slopes are close to 0.5 on every token. So the slope term follows the output's push, which points up for both. The spread term points down from the first steps and grows as $h$ spreads. It passes the slope term near step 200 for GELU, and between steps 400 and 500 for SiLU. SiLU turns later because its slope varies less. Near 0, GELU's slope changes by 0.80 for each unit of $h$, and SiLU's by 0.50. So the same spread of $h$ gives GELU a larger spread term. SiLU also has a larger slope term.

The spread term comes from tokens with a low slope. Runs labelled `training_spread_bins` repeat GELU, SiLU and ReLU for 1,000 steps on seeds 0 and 1. They split each neuron's spread term by bins of $h$, and the bins add up to the same spread term as `training_push_split`. Table 16 gives each bin's part as a median over neurons. It is a mean over L1–L3, over steps 201–1,000 and over the two seeds. The seeds agree to 0.13 in each bin.

| Activation | Below −1.5 | −1.5 to −0.75 | −0.75 to −0.25 | −0.25 to 0.25 | 0.25 to 0.75 | 0.75 to 1.5 | Above 1.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GELU | −0.10 | −3.09 | −1.62 | −1.58 | +0.24 | +0.53 | 0.00 |
| SiLU | 0.00 | −1.20 | −1.73 | −0.66 | +0.14 | +0.31 | 0.00 |
| ReLU | −0.01 | −1.61 | −0.18 | −1.93 | +3.41 | +0.65 | 0.00 |

**Table 16.** The spread term by bins of $h$, as a median over neurons and a mean over L1–L3, steps 201–1,000 and two seeds. Units are $10^{-6}$.

The steepest tokens push up, not down. From 0.75 to 1.5, each activation's part is above 0, and only 28%–32% of neurons get a part below 0. So the spread term does not come from the steep part of the activation.

The push down comes from below the rest. A token's part is its output's push times the amount by which its slope differs from the mean. Below the rest the slope is below the mean, so a negative part means that the output's push points up there. For GELU, the bin from −1.5 to −0.75 gives the largest part, and 90% of neurons get a part below 0 there. Most of that bin lies in GELU's dip, where the slope is negative. There, a push up on the output is a push down on $h$. SiLU's slope is still above 0 down to −1.28, so its largest part comes from −0.75 to −0.25.

In the first 200 steps, the push down comes from just below 0. Then the rests are shallow, and few tokens reach the dip. GELU's largest part is then −1.3 to −1.4, from −0.75 to −0.25, on each seed.

ReLU has the same pattern, but its two sides cancel. Below 0 its slope is 0, and its part is below 0. Above 0 its slope is 1, and its part is above 0, at +3.4 from 0.25 to 0.75. So ReLU's spread term is small, and its slope term carries its push. We do not know why the output's push points up below the rest. Over tokens, the output and its gradient do not correlate (Table 17), so it is not a pull on each token's output.

The output's push itself points up below the rest, and it still does when no LayerNorm and no dropout can see a constant (#3193). Runs labelled `training_output_bins` repeat Table 16's runs and add three conditions. For each neuron and each bin, they record the output's push per token, not only its part of the spread term. These runs are on an NVIDIA GPU, and they reproduce Table 16's spread-term shares to 0.01 in every bin. Table 23 gives the share of neurons whose output's push points up in each bin.

| Condition | Below −1.5 | −1.5 to −0.75 | −0.75 to −0.25 | −0.25 to 0.25 | 0.25 to 0.75 | 0.75 to 1.5 | Above 1.5 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GELU | 0.73 | 0.90 | 0.68 | 0.18 | 0.53 | 0.67 | 0.54 |
| SiLU | 0.73 | 0.86 | 0.83 | 0.16 | 0.53 | 0.69 | 0.61 |
| ReLU | 0.49 | 0.62 | 0.23 | 0.05 | 0.62 | 0.62 | 0.50 |
| GELU, no dropout | 0.73 | 0.90 | 0.67 | 0.18 | 0.52 | 0.66 | 0.53 |
| GELU, every norm centred, no dropout | 0.73 | 0.88 | 0.71 | 0.12 | 0.26 | 0.51 | 0.64 |
| GELU, final norm centred, no dropout | 0.56 | 0.60 | 0.63 | 0.36 | 0.43 | 0.52 | 0.56 |

**Table 23.** The share of neurons whose output's push per token points up, in each bin of $h$. It is a mean over L1–L3, steps 201–1,000 and two seeds. The seeds agree to 0.04 in each bin.

For GELU and SiLU, the output's push points up on 68%–90% of neurons below −0.25, and on 16%–18% near 0. So the up push comes from the tokens below the rest, as Table 16 inferred from the spread term. ReLU has no such pattern below −0.75. Without dropout, GELU's shares change by at most 0.01. With every norm centred and no dropout, no LayerNorm and no dropout mask can see a constant offset. The shares below −0.25 then stay within 0.03 of GELU's. So the pattern does not reach the output's push through a constant offset.

Centring only the final norm, with no dropout, weakens the pattern: 56%–63% of neurons below −0.25 have an up push. Centring every norm does not weaken it. At step 1,000 both conditions have a higher loss than GELU, 6.37–6.45 against 6.20–6.21, by about the same amount. So the loss does not explain the difference.

No single block norm brings the pattern back (#6465). Runs labelled `training_norm_pairs` centre the final norm and one block norm, for each of the eight, with no dropout. They also repeat the final-only and every-norm conditions on the same machine, an Apple GPU, and match Table 23 to 0.01. Adding a block norm before attention (`ln_1`) leaves the shares at or below the final-only level. Adding one before the MLP (`ln_2`) lifts the −1.5 to −0.75 bin most: to 0.72 at L1, 0.71 at L2 and 0.67 at L3, from 0.60. Every norm centred gives 0.88. The seeds differ by up to 0.11 in a bin, so even that lift is small. So the restoration needs several block norms, mostly the MLP's. The losses lie between 6.32 and 6.54, near the reference conditions', so they do not explain the shares.

The four norms before the MLP together bring the pattern back (#6785). Runs labelled `training_norm_sets` centre the final norm with all four `ln_2`, or with all four `ln_1`, with no dropout, on the same machine. With every `ln_2`, the −1.5 to −0.75 bin reaches 0.85, against 0.88 with every norm. The other bins are within 0.05 of the every-norm row too. With every `ln_1`, that bin stays at 0.63, near the final-only level of 0.60, and the −0.75 to −0.25 bin falls to 0.49. The two seeds agree to 0.03 with every `ln_2` and to 0.06 with every `ln_1`. So the up push below the rest comes from centring the norms before the MLP, as a set. No single one of them is enough. The loss with every `ln_2` is 6.54, the highest in Table 25, and with every `ln_1` it is 6.33, the lowest. A lower loss does not go with more up push here.

![Each condition's share of neurons with an up push below the rest, for each seed.](media/norm-pairs.svg)

**Figure 10.** No single block norm restores the up push, but the four before the MLP together do. The share of GELU neurons whose output's push points up below h = −0.25, a mean over its three bins, L1–L3 and steps 201–1,000. One row per condition, one mark per seed. The last three rows centre every `ln_1`, every `ln_2` and every norm, with the final norm.

| Centred, no dropout | Below −1.5 | −1.5 to −0.75 | −0.75 to −0.25 | −0.25 to 0.25 | Loss at step 1,000 |
| --- | --- | --- | --- | --- | --- |
| final only | 0.55 | 0.60 | 0.63 | 0.36 | 6.38 |
| final + L0 `ln_1` | 0.53 | 0.58 | 0.63 | 0.36 | 6.38 |
| final + L0 `ln_2` | 0.58 | 0.61 | 0.63 | 0.37 | 6.40 |
| final + L1 `ln_1` | 0.55 | 0.59 | 0.56 | 0.37 | 6.40 |
| final + L1 `ln_2` | 0.60 | 0.72 | 0.65 | 0.27 | 6.54 |
| final + L2 `ln_1` | 0.53 | 0.59 | 0.59 | 0.38 | 6.37 |
| final + L2 `ln_2` | 0.61 | 0.71 | 0.62 | 0.32 | 6.39 |
| final + L3 `ln_1` | 0.47 | 0.55 | 0.58 | 0.40 | 6.35 |
| final + L3 `ln_2` | 0.59 | 0.67 | 0.54 | 0.34 | 6.32 |
| final + every `ln_1` | 0.50 | 0.63 | 0.49 | 0.36 | 6.33 |
| final + every `ln_2` | 0.73 | 0.85 | 0.69 | 0.18 | 6.54 |
| every norm | 0.73 | 0.88 | 0.70 | 0.13 | 6.44 |

**Table 25.** The share of neurons whose output's push points up, by bin of $h$, for each norm condition, as in Table 23. A mean over L1–L3, steps 201–1,000 and two seeds. The loss is the mean of the two seeds.

Removing the output's push removes the up phase. Runs labelled `training_output` centre each neuron's output $a$ over the batch. Then $-\partial L / \partial a$ sums to 0 over tokens, and only the spread term remains. GELU's push ratio is then −0.048 over steps 1–100 and SiLU's −0.045, against +0.005 and +0.016 in free runs. At step 1,000, GELU's L1 rests at −0.60 against −0.42, and SiLU's at −0.40 against −0.15.

A neuron's mean output decides the group. At init, with $h$'s SD near 0.31, ReLU's mean output is 0.124 and GELU's is 0.038. `relu_output_shift` adds −0.086 to ReLU's output, and `gelu_output_shift` adds +0.086 to GELU's. A constant changes neither the slope nor the shape. It moves only the mean output. Shifted ReLU then falls in GELU's group: its output's push points up, and the spread term carries its push. Shifted GELU's output's push falls to about 0, and its push points down from the first step.

Swapping the mean outputs swaps the depths. At step 1,000, shifted ReLU rests at −0.44 to −0.48 at L1–L3, against −0.64 to −0.69 for ReLU. Shifted GELU rests at −0.51 to −0.85, against −0.28 to −0.42 for GELU. So a larger mean output gives a deeper rest, with the same activation shape.

### The pull on the mean output

The loss pulls the MLP's mean output toward 0. Runs labelled `training_offset` repeat seven activations for 2,000 steps. At every step they record the cosine between the MLP's mean output, $\bar{a} \cdot W_{\mathrm{out}} + b_{\mathrm{out}}$, and the gradient on $b_{\mathrm{out}}$. A positive cosine means that gradient descent shrinks the mean output. It is positive in all 140 windows of the seven runs, at +0.007 to +0.10. The correlation over neurons between each neuron's mean output $\bar{a}$ and its output's push is negative in all 140 windows, at −0.002 to −0.10. So a neuron with a larger mean output is pushed down more (Table 17). Tanh shows the same pull, but its neurons' mean outputs have both signs, so the pull has no net direction.

It is a pull on the mean, not on each token. If the loss pulled each token's output toward 0, the output's gradient on each token would follow the output. Over tokens, the two correlate at −0.003 to +0.002, a median over neurons. So the pull acts on the mean output only.

| Activation | Cosine, mean output to its gradient | Mean output against output push, over neurons | Output against its gradient, over tokens |
| --- | --- | --- | --- |
| ReLU | +0.07 | −0.03 | −0.002 |
| GELU | +0.06 | −0.04 | 0.000 |
| ReLU, shifted down | +0.06 | −0.04 | −0.001 |
| GELU, shifted up | +0.05 | −0.05 | −0.001 |
| Softplus | +0.07 | −0.02 | −0.003 |
| SiLU | +0.04 | −0.03 | +0.001 |
| Tanh | +0.02 | −0.03 | +0.002 |

**Table 17.** The pull on the mean output by activation, as means over steps 1–2,000 and over L1–L3. The last column is a median over neurons.

The final LayerNorm and dropout carry the pull (Table 9). Each of the two routes makes the pull alone. Dropout alone gives +0.059, and the final LayerNorm alone gives +0.046. Removing dropout from a model with every route open lowers the cosine by 0.03 for ReLU and 0.013–0.014 for GELU, on each seed. The earlier test centred every norm but kept dropout, so it could not rule LayerNorm out.

The block LayerNorms do not make the pull. With only them open, the cosine is −0.017 and −0.019 on the two seeds, and is above 0 in 1 window of 20 on each. But in these runs L2 and L3 nearly shut: $h$'s SD there fell to 0.07–0.10, against about 0.5 in the other runs. Their loss is 5.937 and 5.950, against 5.758 and 5.753 with no dropout. At L1, where $h$'s SD is 0.42, the cosine is −0.02 to −0.04 over the last 5 windows. The appendix *Why L2 and L3 shut* gives the cause.

With no route open, the pull is 0. Then every reader of the residual stream centres it over tokens. So the gradient on $b_{\mathrm{out}}$ is exactly 0, and so is the output's push summed over tokens. The cosine is noise, at −0.008 to +0.007 over the two seeds.

The rest does not need the pull. In that run, the slope term is 0, because the output's push is. But ReLU's push ratio at L1 over steps 1,001–2,000 is −0.075 and −0.074 on the two seeds, against −0.077 with dropout. The spread term carries all of it, at −17.3 against −15.0 ($10^{-6}$). So for ReLU the pull adds to the slope term, but the spread term alone gives the same push. These runs shrink $\bar{x}$, so their depths say nothing here.

### What the final LayerNorm does with a constant

The cost comes from the shift, and the shrink lowers the loss. The direction is each MLP's mean output, at the final LayerNorm. Over the 9 trained checkpoints and 4 layers, the shrink lowers the loss in 36 of 36. The shift raises it in 34 of 36, and the full slope is a pull in 32 of 36. So a constant does flatten the logits, but flatter logits help these models.

The shift adds the model's unigram prior. Through the final LayerNorm, the MLPs' mean output changes the logits by one fixed vector, the same on every token. In every trained checkpoint, that vector correlates with the log frequency of each token in the training text, at +0.75 to +0.91. At initialisation the correlation is 0.00. On GELU seed 0 at step 4,000, the tokens it raises most are `,` `the` `\n` `in` `a` and `.`. Those it lowers are rare. So more mean output makes the model more sure of frequent tokens, and the loss rises.

The direction matters, not the sharing. A random direction of the same norm, shared by all tokens, has a full slope of −0.023 on GELU seed 0. GPT-2 small gives the same answer: a random direction costs as much when each token gets its own as when all tokens share one. This is in the size sweep, which also has GPT-2.

The block LayerNorms push the other way. The same offset, seen only by the LayerNorms of the later blocks, lowers the loss. At L0 and L1 it does so in 9 of 9 trained checkpoints each, and the shift carries it. At L2, which only one block reads, the sign is mixed. So the later blocks use a constant in the residual stream. This is why the block LayerNorms do not make the pull. With only them open, the earlier runs measured a cosine of −0.017 and −0.019.

With every route open, the sign depends on the layer. L0's total is a push up in 9 of 9 checkpoints, and L1's in 8 of 9, because the block route is larger. L2's and L3's totals are pulls, in 8 and 6 of 9. In training, dropout adds a pull of its own, and these slopes leave it out.

GPT-2 small has no pull here either. Along its MLP mean output, the full slope is −0.099 at the final LayerNorm, with shrink at −0.032 and shift at −0.067. The shrink still flattens its logits, with an entropy slope of +1.82, and the shift sharpens them, at −1.13.

### Why L2 and L3 shut

With only the block LayerNorms open, nothing pulls the MLPs' mean output toward 0, and the later blocks even use a constant in the residual stream (*What the final LayerNorm does with a constant*). So the mean output grows until it fills the input of those LayerNorms. A LayerNorm centres each token over its features, not over tokens, so a constant that all tokens share passes through it. When the shared part is several times the part that differs between tokens, the LayerNorm's output barely differs between tokens, and neither does the next MLP's $h$.

To test this, the evaluation of `train_resting.py` records two more measures for each block. The *offset ratio* $r$ at a LayerNorm's input is the norm of the residual stream's mean over tokens, over the mean norm of each token's deviation from that mean. The other is the norm of the MLP's mean output. Three ReLU conditions with no dropout ran for 2,000 steps on two seeds, evaluated every 100 steps (Table 21). The runs were on an NVIDIA GPU. They reproduce the earlier losses to 0.016 or better.

| Run | Seed | Loss | MLP mean output, L0–L3 | $r$ at L2's `ln_2` | $r$ at L3's `ln_2` | $h$ SD, L2 | $h$ SD, L3 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Only block norms open | 0 | 5.937 | 4.1, 6.0, 5.6, 2.5 | 2.93 | 3.72 | 0.10 | 0.08 |
| Only block norms open | 1 | 5.934 | 4.2, 7.5, 8.1, 3.6 | 3.73 | 4.41 | 0.09 | 0.07 |
| Block and final norms open | 0 | 5.758 | 2.3, 0.7, 0.8, 1.5 | 0.46 | 0.38 | 0.58 | 0.57 |
| Block and final norms open | 1 | 5.753 | 2.4, 0.6, 0.7, 1.5 | 0.49 | 0.38 | 0.57 | 0.58 |
| Only the final norm open | 0 | 5.898 | 2.3, 1.9, 2.1, 4.1 | 0.31 | 0.30 | 0.57 | 0.58 |
| Only the final norm open | 1 | 5.914 | 2.5, 2.1, 1.9, 4.2 | 0.34 | 0.29 | 0.57 | 0.59 |

**Table 21.** The three ReLU runs with no dropout at step 2,000. $r$ is the offset ratio at the input of the block's second LayerNorm, which feeds its MLP.

The hypothesis holds on both seeds. With only the block norms open, the shared constant at the input of L2's and L3's MLP LayerNorms is 2.9 to 4.4 times the part that differs between tokens. With the final norm open as well, it is 0.38 to 0.49. The mean outputs show why: with no pull, L1 and L2 reach norms of 5.6 to 8.1, against 0.6 to 0.8 with the final norm open. When the block norms are centred and only the final norm is open, the mean outputs are also large, at up to 4.2. But no block LayerNorm sees them, and nothing shuts. L1 has a ratio of about 0.8 in the shut runs, and its $h$ keeps an SD of 0.44–0.45.

The constant comes first, and the shut follows. By step 100, the ratio at L3's MLP LayerNorm is already 3.9 and 5.6 on the two seeds, while $h$'s SD there is still 0.24 and 0.17. The ratio then settles at about 3 to 4.4, and $h$'s SD keeps falling to 0.07–0.08 by step 2,000. A LayerNorm alone would scale the varying part by about $1/\sqrt{1 + r^2}$, which is 0.26 at $r = 3.72$. $h$'s SD falls further, to about 0.14 of the open run's. So the weights also turn away from what is left. These runs saved no checkpoints, so the paper does not test this by removing the constant from a trained model.

### Dropout's routes

Dropout makes a pull of its own (Table 9). It drops each element of the MLP's output on each token, so a mean output $c$ that every token shares becomes per-token noise:

$$
n_t = c \odot \left(\frac{m_t}{1 - p} - 1\right),
$$

where $m_t$ keeps each element with probability $1 - p$, and $p = 0.1$. The noise grows with $c$. If it costs loss, gradient descent shrinks $c$. `scripts/dropout_routes.py` splits this as `ln_offset.py` splits the final LayerNorm's part. On checkpoints of ReLU and GELU at step 2,000, it adds the noise of one MLP, times a scale $\alpha$, to one set of readers at a time. The sets are the later blocks' LayerNorms only, the final LayerNorm only, and the residual stream itself, as in training. It gives the slope of the expected loss at $\alpha = 1$ by autograd, over 8 masks for each batch of the 128 test windows. The model is otherwise in eval mode. A positive slope is a pull.

| Checkpoint | Later blocks' LayerNorms | Final LayerNorm | Residual stream | Block share |
| --- | --- | --- | --- | --- |
| ReLU, seed 0 | +3.5 | +1.8 | +4.4 | 0.67 |
| ReLU, seed 1 | +3.1 | +2.0 | +4.3 | 0.60 |
| GELU, seed 0 | +2.1 | +1.6 | +2.7 | 0.57 |
| GELU, seed 1 | +2.5 | +1.5 | +3.1 | 0.62 |

**Table 22.** Dropout's pull on the MLPs' mean output by route, as the slope of the loss summed over L0–L3, in units of $10^{-3}$ nats. The block share is the block route's part of the two routes' sum.

Every route pulls. The slope is positive for every MLP on each route that it can reach, in all four checkpoints. The noise that dropout makes from the constant costs loss through the later blocks' LayerNorms too, although the same constant without noise lowers the loss there. The later blocks carry 57%–67% of the two routes' sum, mostly from L0, whose mean output is the largest (1.3–1.7). For L2 and L3 the final LayerNorm carries most of it. The residual stream's slope is less than the two routes' sum, by 0.7–0.8 ($10^{-3}$) at L0. The noise has mean 0, so its cost is of second order in its size, and a cross term between the two routes is negative.

### Push against depth

Runs labelled `training_depth` hold activations at rests below 0, on seeds 0 and 1. Tables 11 and 18 give seed 0. Seed 1 gives the same push ratios to 0.003 and the same losses to 0.025. The rows at 0 are the equal-rest runs.

| Held rest | ReLU | Softplus | GELU | Leaky ReLU, slope 0.1 | SiLU |
| --- | --- | --- | --- | --- | --- |
| 0 | 5.659 | 6.019 | 5.645 | 5.674 | 5.686 |
| −0.5 | 5.526 | | 5.613 | | |
| −1 | 5.562 | 5.919 | 5.657 | 5.717 | 5.749 |
| −2 | 5.748 | 5.820 | | | |
| −4 | 5.748 | 5.645 | | | |

**Table 18.** The loss at step 4,000 of the runs held at rests below 0, on seed 0.

ReLU's push fades as its neurons sink. At −1 it keeps a ninth of its push at 0. At −2 and −4 no token reaches 0, because $h$'s SD stays near 0.3. So no gradient passes ReLU, its MLPs never train, and both runs end at the same loss.

Leaky ReLU at slope 0.1 is pushed back up from −1. So it has a rest between 0 and −1 where the push is 0, and its free rest of −0.70 lies there. Below 0, it outputs $0.1h$, so a deep rest makes its mean output negative. The pull on the mean output toward 0 then points up (Table 9). At its free rest, with an SD of about 0.6, its mean output is about −0.04. ReLU and softplus cannot have a negative mean output, so the pull never turns them back.

GELU's push is steadier at −1, not larger. Its push ratio is −0.032 at −0.5 and −0.042 at −1. But its push, as a median over neurons and a mean over L1–L3 and the steps, is smaller at −1: −5.2 against −7.3 ($10^{-6}$). The slope term falls from +2.1 to +0.7, because few tokens near −1 have a large slope. The push's size from step to step falls more, from about 230 to about 125 ($10^{-6}$), estimated as the push over its ratio. The push ratio is the mean over that size, so it grows. Its $h$ also widens as the rest deepens, to an SD of 0.95 at −1. SiLU keeps less than half its push at −1. It falls from −0.041 to −0.018, and its $h$ widens to an SD of 1.26.

Softplus keeps its push at every depth. Its slope $\sigma(h)$ is above 0 on every token. The push ratio is a mean over an RMS, so a small slope does not weaken it. Only fewer tokens, or noisier ones, weaken it.

This is why softplus rests about twice as deep as its push predicts. In free runs, ReLU's push ratio falls from −0.044 in steps 1–500 to −0.011 in steps 3,001–4,000. Over that time its rest goes from 1.2 to 1.6 SDs below the mean. Softplus's falls from −0.089 to −0.020, and its rest goes down to 2.2 SDs. Under AdamW, depth adds up the push over the run. So an activation whose push survives at depth keeps going.

Softplus also turns a push into more movement late in the run. After step 1,000, each unit of its push ratio moves the rest about twice as far as ReLU's, GELU's and leaky ReLU's. Its mean input is also larger, at 0.47 of the input's norm against 0.39 for ReLU. We did not find the rest of the cause.

Some depth helps. Softplus's loss falls from 6.019 at 0 to 5.645 at −4, better than free softplus at 5.826. ReLU trains best of its held rests at −0.5, and GELU at −0.5. Leaky ReLU and SiLU train worse at −1 than at 0, which fits their shallower free rests.

### Reading the runs on the rest's value

A forced rest does not separate the causes in Table 12. `rest_-1` is near the baseline's depth and trains as badly as `rest_0`. It is also fixed for every neuron. It starts at −1, where the fresh model's narrow $h$ (SD about 0.31) sits on GELU's flat part. Its loss at step 1,000 is 6.40–6.42, against 6.27–6.28 for `rest_0`, and it has almost caught up by step 4,000. So its cost looks like a slow start, but we did not test this directly.

At the base rate, a learned rest stays near 0. It reaches only −0.09 at L1, so this control mostly repeats `rest_0`. Adam at this rate can move one parameter by about 1.2 in 4,000 steps, and only if every step has the same sign. The baseline's bias moves only about 0.03. The weights can shift the rest faster, because many weights multiply a large mean input.

At 30× the rate, a learned rest reaches nearly the same depth by step 4,000. It reaches −0.92, −0.85 and −0.71 at L1–L3 on seed 0 and −0.92, −0.86 and −0.69 on seed 1. That keeps the baseline's order: L1, then L2, then L3, then L0. The weights no longer turn against $\bar{x}$. Reaching that depth lowers the loss to 5.574 and 5.581. A gap remains. The fast control's loss stays 0.065–0.072 above the baseline at step 4,000, and longer training does not close it.

The rest does not settle at −1 in Table 13. The baseline's L1 passes −1 by step 4,000 and reaches −1.46. Growth slows, with only 0.03 added over the last 2,000 steps at L1, so it may settle later. We cannot say where.

ReLU keeps pace with GELU. Its L1 is at −0.92, −1.12, −1.27, −1.35, −1.40 and −1.49 at the six steps of the table. Its loss is within 0.04 of the baseline's at each. Its L3 goes deeper, to −1.43 against −1.15.

The two routes keep pace. At every step the learned value is at 81–90% of the baseline's depth at L1. The learned value has a much higher limit on its rate, so a limit on one parameter's rate does not explain the pace of this control.

The loss gap does not close. It stays between 0.064 and 0.076 at every step in the table. So the gap is not only unfinished training. Centring itself, or the difference in depth, may cost this much. So the runs do not measure the rest's full value.

### Failed, slow and drifting runs

One run was discarded. The first 12,000-step baseline gave a loss of 5.908 at step 4,000 and a much wider $h$. The earlier run with the same seed gave 5.509. It overlapped other jobs on the machine, and it showed no error. A rerun with nothing else running gave 5.510. The fast control ran after that overlap, and it matched its earlier values at steps 2,000 and 4,000. We did not find the cause, so we kept the discarded rows in the data as `training_long_discarded`.

Same-seed reruns match to about 0.001, so a mismatch is easy to see. The leaky ReLU run took 42 minutes against about 25 for the others, while a browser process used much of the CPU. A rerun of its first 500 steps matched to 0.0005 in loss. At step 4,000, ReLU's 12,000-step run differs from the earlier ReLU run by 0.006 in loss and at most 0.01 in rest. That is more than the usual 0.001.

The push runs found two more failures. The seed-1 run of AdamW at 1e-4 moved L1's rest to +3.92 by step 500. It ended at a loss of 7.37, against 5.877 for seed 0, whose L1 rests at −0.37. The next run, ReLU at the same rate, stopped with a NaN loss at step 112. We did not find the cause. We kept the first as `training_discarded` and `push_discarded`, and reran both. The seed-0 reruns that recorded the push matched the earlier rows exactly for GELU, softplus, SiLU and tanh. ReLU's differed by 0.005 in loss, and leaky ReLU at slope 0.1 by 0.039 in loss and 0.05 in rest. The push table uses the reruns, labelled `training_push_rerun`, and the other tables keep the earlier rows.

One norm run partly failed. With only the final LayerNorm centred and no dropout, L2 and L3 nearly shut on seed 0 (*The pull on the mean output*). Seed 1 shows the same, with $h$'s SD there at 0.10 and 0.08. So the condition causes it, and the run did not fail. We do not know why.

ReLU reruns drift a little. Same-seed reruns of GELU, SiLU, softplus and tanh match the earlier rows exactly, also with the new recording. ReLU's differ by up to 0.004 in loss at step 2,000 and 0.002 at step 4,000, as the earlier ReLU rerun did. The step-0 evaluation of one GELU rerun differed by 0.007, while every later step matched exactly.

Some runs were slow. Leaky ReLU held at 0 and ReLU held at −1 took 37–39 minutes against about 25, while other jobs used the machine. The same-seed reruns before and after them matched.

### The push in GPT-2 small

Rows labelled `gpt2_push` record the push and its terms for trained GPT-2 small, as `scripts/resting_push.py` does for the small models. Each is over 50 batches of 32 windows from the corpus sample, with no optimizer step. So they show the push at the end of training, and not while the rest formed.

At its trained weights, GPT-2's rest is not pushed (Table 14). Half of its neurons are pushed down and half up, and the median push ratio is near 0 in every layer. The small models' push points down in 85%–100% of windows while their rest forms. So GPT-2's rest looks settled. With no dropout, the terms have the small GELU models' signs. The slope term points up in all 12 layers and the spread term down in 11, as for GELU in Table 8. Here they cancel.

There is no pull toward 0. With no dropout, the cosine of the mean output with its gradient is below 0 in all 12 layers. So at these weights the loss would grow the mean output a little. With dropout it has both signs. For 768 dimensions, a random cosine has an SD of about 0.036, so the mean over 50 batches has an SD of about 0.005. We cannot see GPT-2 while it trains. Its training run is not public, so these rows cannot show whether the two terms carried its rest down.

### The push in Pythia-70m

Rows labelled `pythia_push` record Pythia-70m at 10 checkpoints from step 0 to step 143,000, with `scripts/pretrained_push.py pythia`. Each row reads the rest and the push as the GPT-2 rows do, over 50 batches of the corpus sample's windows. Pythia has GELU, parallel attention and no dropout. Each row also gives, for each layer, the correlation over neurons between a neuron's push and how far its rest moves by the next checkpoint (Table 15).

Pythia's rest forms early and by the same route. Its neurons rest at −0.25 to −0.39 by step 1,000 and at −0.42 to −0.72 by step 4,000. Then they change little. From step 512 on, the median neuron's weights point against the mean input, as in GPT-2 and the small models.

The push at a checkpoint does not point down steadily. While the rest forms, at steps 512–2,000, only 1 or 2 of the 6 layers have a median push below 0. Half the neurons are pushed down at every checkpoint (43%–56%). A neuron's push predicts its move only weakly. Up to step 4,000, the correlation is above 0 in 27 of 30 layers and intervals, at up to +0.24. But the push's sign matches the move's for only 45%–54% of neurons. After step 8,000 the correlation is near 0 (−0.11 to +0.07).

The pull on the mean output is there late. From step 16,000 on, the cosine of the mean output with its gradient is above 0 in 5 or 6 of the 6 layers. Early on it has both signs. Pythia has no dropout. So by the small models' result, its final LayerNorm is the likely route.

The checkpoints are far apart. Between checkpoints are 488–79,000 steps, each with 2 million tokens of the Pile, during warm-up for the first 1,430. Our push is from 50 batches of 4,000 tokens of another corpus, at fixed weights. The calibration below asks whether such a test can find a push that is known to be there.

**Calibrating the checkpoint test.** Rows labelled `small_push` apply the same test to small models whose push during training is known. GELU and ReLU, both with no dropout as in Pythia, trained for 2,000 steps and saved a checkpoint every 250 steps. `scripts/pretrained_push.py small` then read each checkpoint as the `pythia` command reads Pythia's. The same runs recorded their push during training, in rows labelled `push_calib`. During training, the push over each 250 steps points down in most layers and intervals. It does so in 47 of 48 on seed 0, and in 45 of 48 on seed 1.

| Test, L1–L3 for the small models, L0–L5 for Pythia | GELU, seed 0 | GELU, seed 1 | ReLU, seed 0 | ReLU, seed 1 | Pythia-70m, steps 0–4,000 |
| --- | --- | --- | --- | --- | --- |
| Checkpoints and layers with the push down | 24 of 27 | 18 of 27 | 26 of 27 | 23 of 27 | 13 of 30 |
| Push against the next move, median | +0.16 | +0.14 | +0.12 | +0.15 | +0.07 |
| Push against the next move, above 0 | 23 of 24 | 24 of 24 | 24 of 24 | 24 of 24 | 27 of 30 |
| Neurons whose push has the sign of their move, median | 58% | 55% | 55% | 56% | 51% |

**Table 19.** The checkpoint test on small models whose push is known, against Pythia-70m.

The test finds a steady push where there is one (Table 19). In the small models, the push at a checkpoint points down in nearly every layer. Its sign matches the neuron's next move for more than half the neurons. That holds in 47 of 48 layers and intervals on seed 0, and 46 of 48 on seed 1. GELU's seed 1 is weaker at the checkpoints. Its push points down in 18 of 27 checkpoints and layers, against 24 on seed 0. That is still more than Pythia's 13 of 30. On both seeds, the correlation with the next move and the share of neurons that match it are above Pythia's.

Pythia's push is weaker or less steady. Its push points down in fewer than half its layers while its rest forms. Its sign matches the move at chance, and the correlation is about half the small models'. So the weak result is a property of Pythia or of its gaps between checkpoints, and not of the test alone. The gaps can still hide a push. Pythia's checkpoints are 2 to 300 times further apart than ours, and each step sees 500 times the tokens. A run with Pythia's batch size and schedule would tell the two apart.

**Pythia's training setup, one part at a time.** Pythia differs from the small models in its schedule, its optimizer, its parallel attention and its batch. The `pythia_` conditions add one of these at a time to the no-dropout GELU model. Each trains for 2,000 steps on seed 0 and saves a checkpoint every 250 steps, and `pretrained_push.py small` reads the checkpoints. Their rows are labelled `training_pythia`, `push_pythia` and `small_push`.

- `pythia_warmup` uses Pythia's learning rate of 1e-3. It grows the rate linearly over the first 715 steps. Pythia warms up over 1,430 of the 4,000 steps that the test reads, and 715 keeps that share.
- `pythia_adam` uses Pythia's AdamW betas of (0.9, 0.95) and weight decay of 0.01.
- `pythia_parallel` lets the attention and the MLP read the same input, as in GPT-NeoX, Pythia's architecture.
- `pythia_lr` uses Pythia's learning rate of 1e-3 with no warm-up.
- `pythia_batch` uses 4 times our batch. Pythia's batch is 500 times ours, and 4 times fits the time we have.
- `pythia_all` adds all of these parts at once.

| Test, L1–L3 | No dropout, seed 0 | No dropout, seed 1 | Warm-up at 1e-3 | Pythia's AdamW | Parallel attention | Rate 1e-3, no warm-up | 4× batch | All of Pythia's parts | Pythia-70m |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Checkpoints and layers with the push down | 24 of 27 | 18 of 27 | 22 of 27 | 19 of 27 | 24 of 27 | 22 of 27 | 21 of 27 | 21 of 27 | 13 of 30 |
| Push against the next move, median | +0.16 | +0.14 | +0.12 | +0.10 | +0.15 | +0.13 | +0.13 | +0.12 | +0.07 |
| Push against the next move, above 0 | 23 of 24 | 24 of 24 | 22 of 24 | 22 of 24 | 23 of 24 | 20 of 24 | 23 of 24 | 22 of 24 | 27 of 30 |
| Neurons whose push has the sign of their move, median | 58% | 55% | 59% | 56% | 56% | 55% | 55% | 55% | 51% |
| Intervals of 250 steps with the push down in training | 23 of 24 | 21 of 24 | 21 of 24 | 24 of 24 | 22 of 24 | 22 of 24 | 24 of 24 | 21 of 24 | |

**Table 20.** The checkpoint test on small models with one part of Pythia's training setup at a time, and with all of them.

No part of Pythia's setup makes the push look like Pythia's, and neither do all of them together (Table 20). Each condition stays inside or near the range of the two no-dropout seeds. The push points down in 19 to 24 of 27 checkpoints and layers, against 13 of 30 in Pythia-70m. Its correlation with the next move is +0.10 to +0.15, against +0.07. Pythia's AdamW comes closest on that correlation. With all the parts, the push in training still points down in 21 of 24 intervals.

So the setup, at the sizes tested here, does not explain Pythia's weak push. What is left is Pythia's scale: its size, its batch of 500 times ours, and its far-apart checkpoints. These runs cannot tell those apart. Each condition has one seed. The two no-dropout seeds differ by 6 of 27 in the first row, so a difference that size between conditions is noise.

**The gaps between checkpoints don't explain it either** (#4093). Runs labelled `training_thinned` train the no-dropout GELU model on seeds 0 and 1 for 2,000 steps, and save a checkpoint every 50 steps. `pretrained_push.py small --step` then reads each run at three spacings, in rows labelled `thinned_every_250`, `thinned_pythia` and `thinned_every_50`. These runs were on an NVIDIA GPU.

- **Every 250 steps** is Table 19's spacing, and it reproduces Table 19 exactly on both seeds.
- **Pythia's spacing** reads steps 0, 250, 500, 1,000 and 2,000. Those are Pythia's checkpoints 0, 512, 1,000, 2,000 and 4,000, scaled from its first 4,000 steps onto our 2,000, with 256 rounded to the nearest saved step.
- **Every 50 steps** is the densest that the runs allow.

| Test, L1–L3 | Every 250, seed 0 | Every 250, seed 1 | Pythia's spacing, seed 0 | Pythia's spacing, seed 1 | Every 50, seed 0 | Every 50, seed 1 | Pythia-70m |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Checkpoints and layers with the push down | 24 of 27 | 18 of 27 | 13 of 15 | 10 of 15 | 104 of 123 | 93 of 123 | 13 of 30 |
| Push against the next move, median | +0.16 | +0.14 | +0.15 | +0.13 | +0.20 | +0.20 | +0.07 |
| Push against the next move, above 0 | 23 of 24 | 24 of 24 | 10 of 12 | 12 of 12 | 119 of 120 | 114 of 120 | 27 of 30 |
| Neurons whose push has the sign of their move, median | 58% | 55% | 58% | 56% | 58% | 57% | 51% |

**Table 24.** The checkpoint test on one densely saved run per seed, read at three spacings, against Pythia-70m.

Thinning the checkpoints to Pythia's spacing leaves the test where it was (Table 24). The push points down in 67%–87% of checkpoints and layers, against 43% in Pythia-70m. Its correlation with the next move is +0.13 to +0.15, against +0.07. Denser checkpoints make the correlation stronger, at +0.20, but thinner ones don't bring it near Pythia's. So, at this relative spacing, the gaps don't explain Pythia's weak push. The scaling is a choice: Pythia's gaps hold far more tokens, at 2 million a step. The full batch and the size are left.

**A larger batch and Pythia-70m's size each weaken the match, but not the push's direction** (#6499). Runs labelled `training_pythia_scale` train two conditions on seeds 0 and 1 for 2,000 steps, and save a checkpoint every 250 steps. These runs were on an NVIDIA GPU with 12 GB. The rows labelled `scale_pythia` read them at Pythia's spacing, and the rows labelled `scale_every_250` read them at every checkpoint.

- `pythia_batch_32x` is the no-dropout model with 32 times our batch: 1,024 windows, or about 131,000 tokens a step. That is 8 times the 4× batch of Table 20, and still a 16th of Pythia's. Each step goes through the model in 32 parts of 32 windows, and `train --micro-batch` adds up their gradients. The sum is the gradient of the whole batch, except for rounding.
- `pythia_size` is `pythia_all` at Pythia-70m's width and depth: 512 wide, 6 layers and 8 heads, with an MLP of 2,048. Its batch is 4 times ours, as in `pythia_all`. Its first three blocks are counted as in the small models. Its six layers are also counted as Pythia-70m's are, which is the only like-for-like comparison.

| Test, at Pythia's spacing | No dropout, seed 0 | No dropout, seed 1 | 32× batch, seed 0 | 32× batch, seed 1 | Pythia-70m's size, seed 0 | Pythia-70m's size, seed 1 | Size, L0–L5, seed 0 | Size, L0–L5, seed 1 | Pythia-70m, L0–L5 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Checkpoints and layers with the push down | 13 of 15 | 10 of 15 | 7 of 15 | 10 of 15 | 15 of 15 | 10 of 15 | 25 of 30 | 18 of 30 | 13 of 30 |
| Push against the next move, median | +0.15 | +0.13 | +0.09 | +0.06 | +0.05 | +0.07 | +0.05 | +0.07 | +0.07 |
| Push against the next move, above 0 | 10 of 12 | 12 of 12 | 11 of 12 | 9 of 12 | 11 of 12 | 12 of 12 | 17 of 24 | 22 of 24 | 27 of 30 |
| Neurons whose push has the sign of their move, median | 58% | 56% | 49% | 54% | 55% | 53% | 55% | 53% | 51% |
| Loss at step 2,000 | 5.79 | 5.79 | 5.15 | 5.15 | 5.07 | 5.07 | | | |
| Rest of L1 at step 2,000 | −0.66 | −0.71 | −0.31 | −0.31 | −2.12 | −2.19 | | | |

**Table 26.** The checkpoint test on a 32× batch and on Pythia-70m's size, read at Pythia's spacing, against the no-dropout runs of Table 24 and Pythia-70m. The columns without L0–L5 count L1–L3. Pythia-70m's column counts L0–L5 at steps 0 to 4,000, as in Table 15.

Neither change alone gives Pythia's result (Table 26). Each brings the push's match with the next move down to Pythia's. At Pythia's spacing the correlation is +0.05 to +0.09 on all four runs, against +0.13 to +0.15 for the no-dropout runs and +0.07 for Pythia-70m. With the 32× batch, the sign of the push matches the move in 49% and 54% of neurons, against Pythia's 51%. But the push still points down in most checkpoints and layers. The 32× batch has 7 and 10 of 15, inside the range of the no-dropout seeds. Pythia-70m's size, counted over L0–L5 as Pythia is, has 25 and 18 of 30, against Pythia's 13 of 30. Read at every checkpoint, the order is the same. The push points down in 16 and 18 of 27 with the 32× batch, 26 and 22 of 27 with the size, and 21 of 27 with `pythia_all` at our size (Table 20). The correlation is +0.07 to +0.10, against +0.12 to +0.16.

So a larger batch and a larger model each make the push a weaker guide to the next move, and neither makes it point down less often than in the small models. Two cautions apply. First, at each step the 32× run sees 32 times the tokens, so at each checkpoint it is further trained. Its loss at step 2,000 is 5.15, against 5.79, and its rest is shallower, with L1 at −0.31 against −0.66. Its weaker match can come from a model that is further along, and not from a weaker push. Second, the runs did not record the push in training. #6806 tests both changes together, and records the push in training at a 32× batch (Tables 27 and 28).

**Batch and size together don't give Pythia's result either** (#6806). Runs labelled `training_pythia_scale` with the condition `pythia_size_batch_32x` train Pythia-70m's size with 32 times our batch, on seeds 0 and 1, for 2,000 steps. Each step goes through the model in 32 parts of 32 windows, as for the 32× batch. The rows labelled `scale_pythia` and `scale_every_250` read the runs, as in Table 26.

| Test | Size and 32× batch, seed 0 | Size and 32× batch, seed 1 | L0–L5, seed 0 | L0–L5, seed 1 | Pythia-70m, L0–L5 |
| --- | --- | --- | --- | --- | --- |
| Checkpoints and layers with the push down, at Pythia's spacing | 14 of 15 | 13 of 15 | 24 of 30 | 20 of 30 | 13 of 30 |
| Push against the next move, median | +0.03 | +0.07 | +0.06 | +0.07 | +0.07 |
| Push against the next move, above 0 | 11 of 12 | 12 of 12 | 22 of 24 | 22 of 24 | 27 of 30 |
| Neurons whose push has the sign of their move, median | 52% | 52% | 53% | 52% | 51% |
| Push down, steps 0 to 750 only | 11 of 12 | 10 of 12 | 19 of 24 | 16 of 24 | |
| Loss at step 1,000 | 4.94 | 4.93 | | | |
| Loss at step 2,000 | 5.69 | 5.72 | | | |

**Table 27.** The checkpoint test on Pythia-70m's size with 32 times our batch, read at Pythia's spacing as in Table 26. The row "steps 0 to 750 only" reads the checkpoints every 250 steps up to step 750, before the loss turns. The columns without L0–L5 count L1–L3.

The two changes together bring the push's match with the next move to Pythia's, but not its direction (Table 27). At Pythia's spacing, the correlation of the push with the next move is +0.03 to +0.07, against +0.07 for Pythia-70m. The sign of the push matches the move in 52% and 53% of neurons, against 51%. But the push points down in 24 and 20 of 30 checkpoints and layers, against Pythia's 13 of 30.

These runs overfit their training sample. The sample holds 15.3 million tokens, and a 32× batch over 2,000 steps reads about 262 million, or the sample about 17 times. The held-out loss falls to 4.94 at step 1,000, then rises to 5.69 by step 2,000, while the 4× batch of Pythia-70m's size reads the sample about twice and keeps falling to 5.07. Read only up to step 750, before the loss turns, the push still points down in 19 and 16 of 24 checkpoints and layers. So the memorisation does not explain the direction of the push. The small 32× model of Table 26 also reads its sample about 17 times, although its held-out loss still falls. Table 29 trains both again on a sample large enough for one pass.

**A 32× batch makes the push less steady, not weaker** (#6806). `PushRecorder` now adds the push over the parts of a step, each part weighted by its share of the batch. So `train --push-every` records the push of the whole batch when the step goes through the model in parts. A test checks that a step in parts records the same push as the whole batch in one pass. Runs labelled `training_batch_push` record the push every 100 steps. The 32× batch runs for 2,000 steps, with rows labelled `push_batch_32x`. The no-dropout baseline runs for 16,000 steps, which reads as many tokens as 500 steps of the 32× batch, with rows labelled `push_batch_base`. Table 28 compares the two at the same steps, at the same tokens and at the same loss.

| Range | Steps | Loss | Median push | Mean over root mean square | Rest's move, per 100 steps | Windows with the push down |
| --- | --- | --- | --- | --- | --- | --- |
| 32× batch, same steps | 1,000–2,000 | 5.36–5.15 | $-4.5 \times 10^{-6}$ | −0.0085 | −0.0084 | 10 of 10 |
| Baseline, same steps | 1,000–2,000 | to 5.79 | $-3.8 \times 10^{-6}$ | −0.0218 | −0.0245 | 10 of 10 |
| 32× batch, same tokens | 0–500 | to 5.71 | $-4.6 \times 10^{-6}$ | −0.0136 | −0.0251 | 4 of 5 |
| Baseline, same tokens | 0–16,000 | to 5.09 | $-2.0 \times 10^{-6}$ | −0.0082 | −0.0085 | 159 of 160 |
| 32× batch, same loss | 1,500–2,000 | 5.21–5.15 | $-4.0 \times 10^{-6}$ | −0.0069 | −0.0072 | 5 of 5 |
| Baseline, same loss | 8,000–12,000 | 5.21–5.12 | $-1.6 \times 10^{-6}$ | −0.0051 | −0.0031 | 40 of 40 |

**Table 28.** The push on the rest in training, at a 32× batch and on the no-dropout baseline, on seed 0. Each value is the median over L1–L3, then the mean over the range's windows of 100 steps. The ratio of the push's mean to its root mean square over a window is how steady it is: Adam moves a parameter by about the rate times this ratio.

At the same step, the 32× batch's push is as large as the baseline's, and points down in every window, but it is less steady (Table 28). From step 1,000 to 2,000, its median push is $-4.5 \times 10^{-6}$ against $-3.8 \times 10^{-6}$. But its ratio of mean to root mean square is −0.0085, against −0.0218, which is 2.6 times smaller. So Adam moves the rest less, by −0.0084 per 100 steps against −0.0245, about 3 times less. This fits the 32× batch's shallower rest in Table 26, at −0.31 against −0.66.

At the same loss, the 32× batch's push is larger and steadier than the baseline's. The baseline reaches the 32× batch's loss at step 2,000 only after about 10,000 steps. There, its push is $-1.6 \times 10^{-6}$ with a ratio of −0.0051, against the 32× batch's $-4.0 \times 10^{-6}$ and −0.0069. At the same number of tokens, the baseline has taken 32 times as many steps and is further trained, with a loss of 5.09 against 5.71, so that comparison mixes the two.

So the 32× batch does not weaken the push, and it does not make it point up. At each step it makes the push less steady, so the rest moves less, and at each checkpoint the model is further trained. A less steady push is a weaker guide to the next move, which fits the weaker match of Table 26. But the push's direction stays down, as the checkpoint test of Tables 26 and 27 also finds.

**One pass over Pythia's own data gives the same checkpoint test** (#6935). The 32× batch runs of Tables 26 and 27 read their 15.3-million-token sample about 17 times. Pythia reads its data less than once. `scripts/pythia_tokens.py` builds a new sample from the start of `EleutherAI/pile-deduped-pythia-preshuffled`, the deduplicated Pile in Pythia's training order. It decodes GPT-NeoX's ids, cuts out the held-out corpus documents as the old sample does, and encodes the rest with GPT-2's tokenizer: 290.8 million tokens (`tokens_280m.pt`). Runs labelled `training_one_pass` train `pythia_batch_32x` and `pythia_size_batch_32x` on it, on seeds 0 and 1, for 2,000 steps. The rows labelled `one_pass_pythia` and `one_pass_every_250` read them, as in Table 26. The runs draw their windows at random, so each token is read 0.9 times on average. About 41% of the sample is never read and about 23% is read twice or more, against about 17 reads of every token before.

| Test, at Pythia's spacing | 32× batch, seed 0 | 32× batch, seed 1 | Size and 32× batch, L0–L5, seed 0 | Size and 32× batch, L0–L5, seed 1 | Pythia-70m, L0–L5 |
| --- | --- | --- | --- | --- | --- |
| Checkpoints and layers with the push down, one pass | 5 of 15 | 6 of 15 | 24 of 30 | 19 of 30 | 13 of 30 |
| The same, on the old sample (Tables 26 and 27) | 7 of 15 | 10 of 15 | 24 of 30 | 20 of 30 | |
| Push against the next move, median, one pass | +0.08 | +0.09 | +0.07 | +0.06 | +0.07 |
| Neurons whose push has the sign of their move, median, one pass | 50% | 53% | 52% | 51% | 51% |
| Push down at every checkpoint, one pass | 14 of 27 | 11 of 27 | 41 of 54 | 33 of 54 | |
| Loss at step 1,000, one pass | 5.11 | 5.12 | 4.33 | 4.35 | |
| Loss at step 2,000, one pass | 4.65 | 4.63 | 4.04 | 4.05 | |
| Loss at step 2,000, old sample | 5.15 | 5.15 | 5.69 | 5.72 | |
| Rest of L1 at step 2,000, one pass | −0.28 | −0.30 | −1.06 | −1.24 | |

**Table 29.** The checkpoint test on the one-pass sample, read at Pythia's spacing as in Tables 26 and 27. The 32× batch columns count L1–L3. The size columns count L0–L5, as Pythia-70m's does. "Push down at every checkpoint" reads the checkpoints every 250 steps. The losses are on the held-out corpus sample, so the two samples' losses compare.

The memorisation is gone, and the checkpoint test of Pythia-70m's size is the same (Table 29). With one pass, the held-out loss of the size and 32× batch falls at every checkpoint, to 4.04 and 4.05 at step 2,000, against 5.69 and 5.72 on the old sample. But the push still points down in 24 and 19 of 30 checkpoints and layers, against 24 and 20 before and Pythia's 13. Its rest at step 2,000 is about the same, −1.06 and −1.24 against −1.09 and −1.17. So repeated data does not explain why this model's push points down more often than Pythia's.

The small model with the 32× batch moves toward Pythia. Its push points down in 5 and 6 of 15, against 7 and 10 before, and in 14 and 11 of 27 at every checkpoint, against 16 and 18. That is about Pythia's share. Its match with the next move and its rest don't change. Two seeds with a gap this size can't separate the data's effect from the seeds' spread, so we read it only as a direction. The one-pass sample also changes the data, from the first 10,000 Pile documents to Pythia's own order, so the test does not separate repetition from the data itself. Two parts of Pythia's setup were still not tried: its window of 2,048 tokens, against our 128, and its batch, still 16 times ours. Table 30 tries the window.

**Pythia's window moves the push's direction toward Pythia's, and deepens the rest far past it** (#7140). Runs labelled `training_window` train `pythia_size_batch_32x_window` on the one-pass sample, on seeds 0 and 1, for 2,000 steps. It is Pythia-70m's size with Pythia's window of 2,048 tokens. It has 64 windows a step, so a step reads 131,072 tokens, as the 32× batch does. The rows labelled `window_pythia` and `window_every_250` read the runs, as in Table 29. The held-out windows stay 128 tokens long, so the readings use the first 128 of the model's 2,048 positions.

| Test, L0–L5 | Window of 2,048, seed 0 | Window of 2,048, seed 1 | Window of 128, seed 0 (Table 29) | Window of 128, seed 1 (Table 29) | Pythia-70m |
| --- | --- | --- | --- | --- | --- |
| Checkpoints and layers with the push down, at Pythia's spacing | 19 of 30 | 13 of 30 | 24 of 30 | 19 of 30 | 13 of 30 |
| Push against the next move, median | +0.10 | +0.07 | +0.07 | +0.06 | +0.07 |
| Neurons whose push has the sign of their move, median | 53% | 51% | 52% | 51% | 51% |
| Push down at every checkpoint | 29 of 54 | 29 of 54 | 41 of 54 | 33 of 54 | |
| Loss at step 2,000 | 4.35 | 4.33 | 4.04 | 4.05 | |
| Rest of L1 at step 2,000 | −4.41 | −4.57 | −1.06 | −1.24 | |

**Table 30.** The checkpoint test with Pythia's window of 2,048 tokens, against the 128-token windows of Table 29, both on the one-pass sample. Every column counts L0–L5. The losses are on the 128-token held-out windows.

Pythia's window brings the push's direction toward Pythia's (Table 30). The push points down in 19 and 13 of 30 checkpoints and layers, against 24 and 19 with 128-token windows. Seed 1 matches Pythia-70m's 13. At every checkpoint, it points down in 29 of 54 on both seeds, against 41 and 33. The match with the next move doesn't change. So of the parts of Pythia's setup tried here, the window is the first to move the push's direction.

The rest goes the other way. At step 2,000, L1 rests at −4.41 and −4.57, about four times as deep as with 128-token windows, and far below Pythia-70m's −0.39 to −0.64 over its six layers at the same step (Table 15). The held-out loss on 128-token windows is higher too, at 4.35 against 4.04. A model trained on long windows may read short ones differently, and Pythia's rotary positions differ from our learned ones. So the window brings the direction of the push to Pythia's but not the depth of the rest. The appendix *Why Pythia's window deepens the rest* finds the cause in the learned positions (Table 31).

### Why Pythia's window deepens the rest

**The long window deepens the rest through learned positions** (#7202). We trained `pythia_size_batch_32x_window` again on seeds 0 and 1, and saved its weights every 250 steps. The new runs repeat Table 30. On seed 0, L1 rests at −4.39 at step 2,000, against −4.41, at the same loss of 4.35. On seed 1, it rests at −4.28, against −4.57, at a loss of 4.33 on both runs. The rest falls fast after step 1,000, so small differences between two GPU runs grow there. Rows labelled `rest_by_position` read these runs with `scripts/rest_by_position.py`, on 84 held-out windows of 2,048 tokens. The windows join the corpus sample's windows in order, with an end-of-text token between documents, as the training text has. Each row gives each layer's rest at positions 0, 1–15, 16–127, 128–511 and 512–2,047, with the rest measured as in the rest of this paper.

The row also gives the *position share* of each MLP input. Write $x^{(w,t)}$ for the input at position $t$ of window $w$, and $\bar{x}^{(t)}$ for the mean of the inputs at position $t$ over the windows. With $\mathbb{E}^{t}$ the mean over positions and $\mathbb{E}^{w,t}$ the mean over windows and positions, the position share $s$ is

$$
s = \frac{\mathbb{E}^{t} \lVert \bar{x}^{(t)} \rVert^2}{\mathbb{E}^{w,t} \lVert x^{(w,t)} \rVert^2}.
$$

It is the share of the input's energy that is the same for every token at one position. It includes the *global share*, the same ratio for the mean of every input. The part of $s$ above the global share changes from one position to the next.

| At step 2,000, L1 | Window of 2,048, learned, seed 0 | Seed 1 | Window of 2,048, rotary, seed 0 | Seed 1 | Window of 128, learned, seed 0 (Table 29) | Seed 1 | Pythia-70m |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Loss on the 128-token held-out windows | 4.35 | 4.33 | 4.18 | 4.17 | 4.04 | 4.05 | |
| Rest on the 128-token held-out windows | −4.39 | −4.28 | −1.46 | −1.56 | −1.06 | −1.24 | |
| Rest at positions 1–15 | −4.02 | −4.08 | −1.39 | −1.54 | −1.06 | −1.23 | −0.42 |
| Rest at positions 16–127 | −4.45 | −4.31 | −1.50 | −1.62 | −1.08 | −1.25 | −0.45 |
| Rest at positions 512–2,047 | −4.67 | −4.83 | −1.53 | −1.61 | | | −0.47 |
| Position share of the input | 0.80 | 0.79 | 0.25 | 0.22 | 0.41 | 0.39 | 0.10 |
| Global share of the input | 0.42 | 0.43 | 0.24 | 0.21 | 0.26 | 0.24 | 0.09 |
| Cosine of the weights to the mean input, median | −0.32 | −0.31 | −0.15 | −0.18 | −0.12 | −0.14 | |
| SD of $h$, median over neurons | 0.33 | 0.31 | 1.09 | 1.11 | 0.89 | 0.95 | |
| Rest of L2, on the 128-token held-out windows | −0.65 | −0.70 | −1.31 | −1.32 | −1.34 | −1.22 | |
| Position share of L2's input | 0.80 | 0.78 | 0.28 | 0.23 | 0.28 | 0.29 | 0.11 |

**Table 31.** L1 at step 2,000 with Pythia's window and learned or rotary positions, against the 128-token windows of Table 29 and Pythia-70m at its step 2,000. The rows by position are on the 2,048-token held-out windows, or on 128-token windows for the 128-token runs. The other rows come from the training runs' own evaluation, as in Table 30. The learned-position columns are the runs trained again for this table. Pythia-70m's rest and shares come from `rest_by_position.py pythia`.

The held-out windows do not cause the depth. L1 rests deep at every position, at −4.02 and −4.08 at positions 1–15 and at −4.67 and −4.83 at positions 512–2,047 (Table 31). The 128-token held-out windows read the first 128 positions of the model, and a causal model reads them as it reads the start of a long window. So the depth is in the weights. Only L1 rests far deeper. L2 rests shallower than with 128-token windows, at −0.65 and −0.70 against −1.34 and −1.22, and L3–L5 rest about as deep. Pythia-70m's rest hardly changes with position: at step 2,000, L1 rests at −0.42 at positions 1–15 and −0.47 at positions 512–2,047.

L1's input is mostly position. Its position share is 0.80 and 0.79, against 0.41 and 0.39 with 128-token windows and 0.10 in Pythia-70m. The global share is 0.42 and 0.43, so about 0.37 of the input's energy is a vector that every token at a position shares, and that changes with the position. Each run with learned positions starts with a position share near 0.51, because its token and position vectors start at the same scale. The rotary runs start near 0.10. With 128-token windows, training lowers the share in L1 to 0.39 or 0.41 by step 2,000. With 2,048-token windows, it falls to 0.30 and 0.28 by step 250, then rises to 0.75 and 0.74 by step 1,000. L1's rest then falls from −0.80 to −4.39 and −4.28 by step 2,000 (Figure 11). L1's weights turn against their mean input, as in every run of this paper, but further: the median cosine is −0.32 and −0.31, against −0.12 and −0.14. Its neurons' $h$ hardly varies, with a median SD of 0.33 and 0.31 against 0.89 and 0.95. So most of L1's neurons rest far below the dip on almost every token. L2's input is as much position, at 0.80 and 0.78, but its weights barely turn against their mean input (−0.05 on both seeds), and it rests shallower. A positional input therefore does not set the depth by itself. It gives L1's push a large, steady input to act on, and L1's weights turn against it.

Rotary positions test this. Pythia-70m is a GPT-NeoX model with rotary positions: its configuration on the Hugging Face Hub sets `rotary_pct` to 0.25 and `rotary_emb_base` to 10,000. Rotary positions turn each head's queries and keys by an angle that grows with the position, and add no position vector to the stream. The condition `pythia_size_batch_32x_window_rotary` turns the first quarter of each head's 64 dimensions, with base 10,000, as that configuration does. It holds the learned position vectors at 0. Everything else is as in `pythia_size_batch_32x_window`. With rotary positions, L1 rests at −1.46 and −1.56 at step 2,000, close to the 128-token runs' −1.06 and −1.24 (Table 31). The rest no longer depends on the position: it is −1.39 to −1.53 at positions 1–2,047 on seed 0, and −1.54 to −1.62 on seed 1. L1's position share is 0.25 and 0.22, and nearly all of it is the global share, 0.24 and 0.21. The weights' cosine to the mean input and the SD of $h$ come back to those of the 128-token runs, and L2 rests at −1.31 and −1.32. The loss is lower too, at 4.17 and 4.18 against 4.33 and 4.35.

So the long window does not deepen the rest by its length. With learned positions, a model of this size fills L1's input with the position vectors of 2,048 positions, and L1's weights turn against that input, as against any steady mean input. Pythia has no learned position vectors, so its window cannot deepen its rest in this way. With rotary positions, the rest is still about three times as deep as Pythia-70m's at step 2,000, at −1.46 and −1.56 against −0.45. So Pythia's positions explain the window's effect on the depth, but not the rest of the gap to Pythia. We did not read the push at Pythia's spacing in the rotary runs, so Table 30's result on the push's direction is for learned positions only.

![With learned positions, a long window fills L1's input with position, and L1's neurons rest deep.](media/position.svg)

**Figure 11.** With learned positions, a long window fills L1's input with position, and L1's neurons rest deep. Left: the position share of L1's MLP input over training. Right: L1's rest at positions 16–127. Each line is one run and seed: Pythia's window with learned positions, the same with rotary positions, the 128-token windows of Table 29, and Pythia-70m at steps 0, 64, 128, 256, 512, 1,000 and 2,000.

The warm-up deepens the rest, as a higher rate does. At step 2,000, L1 rests at −1.48, against −0.66 for the no-dropout run at 3e-4 (Table 4). Pythia's rate without the warm-up deepens the rest further. At step 2,000, L1 rests at −2.63, against −1.48 with the warm-up. With all of Pythia's parts, it rests at −0.93.

### Pythia's full batch

**Over Pythia's first 512 steps, Pythia's full batch brings the rest and the push to Pythia-70m's** (#7243). Pythia's batch is 1,024 windows of 2,048 tokens, 16 times the 32× batch of Tables 26–31. Pythia keeps checkpoints at steps 0, 64, 128, 256 and 512, so a run of 512 steps can be compared with Pythia-70m at each of them. The condition `pythia_full_batch_rotary` is `pythia_size_batch_32x_window_rotary` with Pythia's batch and Pythia's warm-up of 1,430 steps. The earlier runs scale the warm-up to their 2,000 steps, but Pythia is still in its warm-up up to step 512, so only its own warm-up gives its learning rate at each step. The sample is built as in Table 29, from the start of Pythia's own data, and holds 1.12 billion GPT-2 tokens (`tokens_1100m.pt`). The run draws random windows from it, as every run of this paper does, and reads 1.07 billion tokens, so each token is read about 0.96 times on average. Rows labelled `training_full_batch` record the run on seeds 0 and 1, each of which took 6.3 hours on the 12 GB GPU. Rows labelled `rest_by_position` read its checkpoints as in Table 31, and rows labelled `full_batch_push` apply the checkpoint test of Table 15 to them. Rows labelled `pythia_push_early` apply the same test to Pythia-70m at the same five steps. The next checkpoint of each row is the next one of these five, so the test of Table 15, with other gaps, does not give the same numbers.

| Steps 0–512 | Pythia's full batch, rotary, seed 0 | Seed 1 | Both seeds | Pythia-70m |
| --- | --- | --- | --- | --- |
| Loss on the corpus sample at steps 64, 128, 256 and 512 | 8.69, 7.19, 6.03, 4.93 | 8.68, 7.18, 6.03, 4.94 | | 9.02, 7.45, 6.24, 5.19 |
| Rest of L1 at positions 16–127, at steps 256 and 512 | −0.08, −0.15 | −0.08, −0.15 | | −0.12, −0.22 |
| Rest of L0–L5 at positions 16–127, at step 512 | −0.05, −0.15, −0.17, −0.16, −0.14, −0.14 | −0.05, −0.15, −0.16, −0.17, −0.14, −0.13 | | −0.03, −0.22, −0.19, −0.12, −0.10, −0.06 |
| Rest of L1 at positions 1–15 and 512–2,047, at step 512 | −0.14, −0.15 | −0.14, −0.15 | | −0.21, −0.23 |
| Position share of L1's input at step 512 | 0.20 | 0.22 | | 0.18 |
| Global share of L1's input at step 512 | 0.19 | 0.21 | | 0.17 |
| Cosine of L1's weights to the mean input at step 512, median | −0.03 | −0.03 | | −0.04 |
| Checkpoints and layers with the push down | 14 of 30 | 11 of 30 | 25 of 60 | 11 of 30 |
| Push against the next move, median | +0.04 | +0.05 | +0.04 | +0.01 |
| Push against the next move, above 0 | 17 of 24 | 16 of 24 | 33 of 48 | 14 of 24 |
| Neurons whose push has the sign of their move, median | 52% | 51% | 52% | 51% |

**Table 32.** The run at Pythia's full batch, window, rotary positions and warm-up, on two seeds, against Pythia-70m, at steps 0, 64, 128, 256 and 512. Every count is over L0–L5, and the column for both seeds pools the checkpoints and layers of the two seeds. The rests and shares are on the 2,048-token held-out windows. The losses and the push are on 50 batches of the corpus sample's windows, as in Table 15.

At Pythia's full batch, the run follows Pythia-70m closely over its first 512 steps, on both seeds (Table 32). The two seeds agree to 0.01 in loss and in every layer's rest at step 512. Their loss is 0.21 to 0.34 below Pythia's at each step, so they learn at about Pythia's pace. L1 rests at −0.15 at step 512 on both seeds, against −0.22 in Pythia-70m, and every layer rests within 0.08 of Pythia's layer. The deepest gap is in L4 and L5, which rest at −0.14 and −0.13 to −0.14 against −0.10 and −0.06. The rest hardly changes with position in either model, and L1's position share is 0.20 and 0.22 against 0.18, nearly all of it the global share. In both, the median neuron's weights have just begun to turn against the mean input, at a cosine of −0.03 and −0.04.

The push is as weak and mixed as Pythia's, and seed 1 gives the same result as seed 0. It points down in 14 and 11 of 30 checkpoints and layers on the two seeds, 25 of 60 together, against 11 in Pythia-70m at these steps and 13 of 30 at its checkpoints of steps 0–4,000 (Table 19). Its correlation with the next move has a median of +0.04 and +0.05, against +0.01, and its sign matches the move for 52% and 51% of neurons, against 51%. In both models the correlation is largest at step 0, at +0.17 to +0.22 in L1–L5 of the run's seed 0, +0.19 to +0.22 on seed 1 and +0.19 to +0.30 in Pythia-70m. After that it is near 0 in both. The 32× batch with rotary positions (Table 31) is deeper at the same step. At step 500, L1 rests at −0.29 and −0.30 on its two seeds, and L3 at −0.41 and −0.44, at a loss of 5.30 on the 128-token held-out windows, against 5.09 for this run at step 512. Its warm-up of 715 steps gives it a higher rate at each step, so the comparison does not separate the batch from the rate.

So with Pythia's size, window, rotary positions, batch and warm-up, a small run's rest and push over the first 512 steps are close to Pythia-70m's. The checkpoint test then finds a weak, mixed push in both, and the test of Table 19 finds a steady push at the checkpoints of runs with smaller batches. This suggests that Pythia's weak push at its checkpoints comes from its training setup, and that the full batch, with Pythia's own warm-up, is the part of it that the earlier runs lacked. Two seeds agree on this, so it is not the noise of one run. One caution applies. Pythia's push stays weak to step 143,000, but this run stops at step 512, where Pythia's rest has only begun to form. A full run to step 4,000 at this batch would take about 50 hours on the 12 GB GPU.

## Addenda

### 2027-01-02: the exact-gradient comparison for the CUDA tables (#15636)

The audit in [`docs/analyses/cuda-attention-gradients.md`](../../docs/analyses/cuda-attention-gradients.md) found that PyTorch's fused CUDA attention kernels can give wrong gradients, so some stored GPU runs of `scripts/train_resting.py` and `scripts/pretrained_push.py` could carry the error. We compared what this machine could measure again.

**The push tables hold.** We ran `scripts/pretrained_push.py` again on an Apple M1 Max MPS, which does not use the fused CUDA kernels:

- **GPT-2 (Table 14).** The eval loss differs by at most $3.6 \times 10^{-7}$, and every layer keeps its signs. The `train` row uses dropout, which draws new masks each run, so it differs by that noise.
- **Pythia-70m (Table 15).** All 10 checkpoints differ in loss by at most $3.4 \times 10^{-7}$ and in median push ratio by at most $8.9 \times 10^{-4}$. All 60 layer push signs and every Table 15 count are the same.
- **Pythia-70m early steps (Table 32).** The five steps differ in loss by at most $2.2 \times 10^{-6}$ and in median push ratio by at most $2.3 \times 10^{-4}$, with the largest relative gap 0.36% at L0 of step 512. Every Table 32 count stays the same: 11 of 30 checkpoints and layers with the push down, median correlation +0.01, 14 of 24 above 0, and 51% median sign match.
- **Table 23 repeats already on other devices.** `push_spread_bins` on the CPU (Table 16) and `push_norm_pairs` on the Apple GPU (Table 25) agree with the stored Table 23 rows in their spread-bin shares and up-push shares, within the tolerances that the paper reports.

**The training tables could not be re-run here.** These are the `scripts/train_resting.py` runs of Tables 21–24 and 26–32. This machine has no CUDA GPU (`torch.cuda.is_available()` is false), and `sackputer` and `sackputer.hopto.org` do not resolve from this network. The largest run took 6.3 hours per seed on a 12 GB CUDA GPU, and several read 262 million to 1 billion tokens, so a CPU or MPS repeat is not practical. The stored results stand, and no claim changes on the evidence above. The limit is that the training tables were not measured again with exact gradients. `docs/analyses/cuda-attention-gradients.md` records the comparison.
