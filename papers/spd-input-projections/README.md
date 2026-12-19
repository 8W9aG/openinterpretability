# Where SPD can favour GPT-2's neurons

A parameter decomposition keeps whichever basis it starts in on GPT-2 small's down projections, so it says little about neurons there. The input projection is a sharper test, because GELU acts on each neuron separately. We decomposed both MLP projections for 50,000 steps from each of two starts, with three seeds per start. At equal active subcomponents, the start from the neurons ends with a mean KL of 0.091 against 0.146, a gap of 0.055 (95% interval 0.016–0.093), and fits better at all 24 sites at one count per site. Continuing the random start to 200,000 steps at peak learning rate closes its KL to 0.095, inside the neuron start's 50,000-step range of 0.084–0.097. Yet its objective stays higher (5.08 against 4.28), middle input projections stay 0.10–0.19 behind, and closest-neuron cosine stays at 0.08–0.11, near a random direction's 0.07. With four copies of each neuron, SPD splits almost no input-projection neuron (0.6%) but 28% of down-projection neurons, and splits failed neurons no more often. In an independently reviewed 255-unit audit (85 per arm), 21 of 85 split subcomponents passed (0.25), matching random alive subcomponents (20 of 85, 0.24, $p = 1.00$) and ahead of matched parent poles (10 of 85, 0.12, $p = 0.046$).

**Status:** Published 2026-12-15. Changes since are in the addenda at the end.

## Introduction

Much interpretability work on language models explains the neurons of an MLP layer one at a time. That choice assumes that the neuron basis is special: that the model's computation is sparse in the neurons, and not only in some rotation of them. Most tests of this assumption come from the reader's side. They ask whether a neuron gets an explanation that holds. A test from the weights would ask a different question: whether the model's parameters themselves prefer the neurons.

A parameter decomposition gives such a test. Stochastic Parameter Decomposition, or SPD (Bushnaq et al., 2025), splits each weight matrix into rank-one pieces that sum to the matrix. We call these pieces *subcomponents*. SPD trains them so that few of them are needed on each token. If a decomposition that starts from no basis found the neurons on its own, that would show that the neuron basis is special. If it found some other basis, the neurons would be one choice among many.

Earlier work leaves this test open for GPT-2's MLPs. An MLP layer has two weight matrices. The *input projection* reads the residual stream and writes the neurons' pre-activations. The *output projection*, which we call the *down projection*, reads the neurons' activations and writes back to the residual stream. Our earlier runs decomposed only the down projections ([the baseline write-up](../../docs/analyses/spd-baseline.md)). There, a decomposition keeps whichever basis it starts in. Any rotation of the neurons sums to the down projection exactly, and nothing in its losses breaks that symmetry. So that test says nothing about the neurons.

The input projection is a sharper test, because GELU (Hendrycks & Gimpel, 2016) acts on each neuron separately. A neuron that is off on a token can then be dropped at no cost. A subcomponent that writes to many neurons cannot. We therefore decomposed both projections of GPT-2 small (Radford et al., 2019), from two starts, and asked two things. Do a parameter decomposition's losses favour GPT-2's neurons, and does training find them from a random start?

The question matters for audits of single neurons. We study each neuron one sign at a time, and call one sign of a neuron a *pole*, after Cammarata (2026), as the Method defines. An explanation of a pole *passes the adversarial review* when it passes every test of a review in which a second model writes test prompts meant to break it. Such audits assume that a neuron is a unit of the model, and not an arbitrary axis. The question bears on research question 3, *Do native neurons explain a model as well as learned dictionaries do?* ([research questions](../../docs/research-questions.md)).

The paper's contributions are these:

- 50,000-step SPD runs of both MLP projections in all 12 layers of GPT-2 small, from random directions and from the neurons, with three seeds per start.
- A whole-model comparison at about the same total of active subcomponents. The start from the neurons ends with a mean KL of 0.091, against 0.146 from random. The gap of 0.055 has a 95% interval of 0.016–0.093 over seeds, and the gap in the objective, 1.57, has one of 1.21–1.93.
- A comparison per site, through a shared neuron yardstick and a neuron baseline that picks each token's best neurons on an input projection.
- A measure of alignment, which shows that a random start does not turn towards the neurons, although its subcomponents move.
- A comparison at one count per site, which cuts both runs to the lower of their two active counts. The start from the neurons fits better at all 24 sites, in each of the three seeds.
- Continuations of the random start at the peak constant learning rate, first for 10,000 steps (which do not narrow the KL gap) and then to 200,000 steps. Over 200,000 steps, KL falls to 0.095 (within the neuron start's 50,000-step 3-seed range), but the objective plateaus at 5.08 against 4.28, input projections in layers 1–9 stay 0.10–0.19 behind at one count, and closest-neuron cosine stays at 0.08–0.11.
- A second reading of the earlier runs on the down projections alone. The objective favoured the neurons there too, by less.
- A run with four copies of each neuron, which lets SPD split a neuron. It splits 0.6% of input-projection neurons and 28% of down-projection neurons, mostly in the first six layers, and it splits neurons whose explanations failed review no more often than others.
- Audits of run F's down-projection subcomponents. In a 30-unit single-model pilot, 7 of 15 split subcomponents of failed poles pass, against 2 of 15 random alive subcomponents. In a 255-unit independently reviewed three-arm audit, 21 of 85 split subcomponents pass, matching 20 of 85 random alive subcomponents and ahead of 10 of 85 matched parent poles.

## Related work

**Parameter decomposition.** SPD (Bushnaq et al., 2025) follows attribution-based parameter decomposition, APD (Braun et al., 2025). It splits each matrix into rank-one subcomponents, trained to sum to the matrix. A causal importance says how far each subcomponent can be ablated on a token. Its losses ask that the subcomponents sum to the matrix, that the output stays close to the model's when subcomponents are masked at random by their importance, and that few subcomponents are important. The source tests SPD on toy models. Applying it to GPT-2, with the changes in the Method, is our step.

**Privileged bases.** Elhage et al. (2022) show in toy models that a network can store more features than it has dimensions, which they call superposition. In their models, superposition gives polysemantic neurons. They call a basis privileged when an activation function breaks the rotation symmetry of a layer. They also note that "having a privileged basis doesn't guarantee that features will be basis-aligned". Our test follows from their definition. The down projection's losses see no privileged basis, because its input is already the neurons' activations. The input projection's losses see one, because GELU follows it. The step from their toy models to SPD's objective on GPT-2 is ours.

**The neuron basis as a unit.** Opinions differ on whether neurons are good units. Elhage et al. (2022) write that in large language models "it actually seems rare for neurons to correspond to clean features". Marks et al. (2025) build circuits from learned features in place of what they call "polysemantic and difficult-to-interpret units" such as neurons. Recent work finds more structure in neurons than that view expects. Arora et al. (2026) find that circuits are sparse in the neuron basis, and they call neurons "as sparse a feature basis as SAEs". They do not compare the neuron basis with a random rotation of the same layer. Shabalin and Piotrowski (2026) find that many transcoder features are neuron features, whose encoder and decoder both align with one neuron. They report that the other features move less from where training started. When they train a transcoder from a neuron start, the neuron-aligned features carry 95% of the activation mass, against 65% from a random start. Every model that they study uses a gated MLP, and GPT-2's MLP is GELU. Our study asks the same kind of question of a parameter decomposition: how much the result depends on the start, and whether the objective prefers the neurons.

## Method

**Terms.** A neuron in a transformer's MLP layer can carry a different meaning when it is strongly positive and when it is strongly negative. Following Cammarata (2026), we study one side at a time, and call it a *pole*.

**Sites.** Each MLP layer of GPT-2 small computes, for an input $x$ from the residual stream,

$$
h = \mathrm{GELU}(x W_{\mathrm{in}} + b_{\mathrm{in}}), \qquad y = h W_{\mathrm{out}} + b_{\mathrm{out}}
$$

Here $W_{\mathrm{in}}$ is the input projection, $W_{\mathrm{out}}$ is the down projection, and neuron $i$ is coordinate $i$ of $h$. Each of the two matrices in each of the 12 layers is a *site*, so there are 24 sites.

**Subcomponents.** SPD writes the matrix $W$ of each site as a sum of $C$ rank-one subcomponents,

$$
W = \sum_{c=1}^{C} \mathbf{v}_c \mathbf{u}_c^{\top}
$$

where $\mathbf{v}_c$ is the input direction of subcomponent $c$ and $\mathbf{u}_c$ is its output direction. On a token with centred input $\tilde{x}$, subcomponent $c$ writes $(\tilde{x} \cdot \mathbf{v}_c)\,\mathbf{u}_c$. The write of the mean input goes to the bias.

**Causal importance and masks.** A gate gives each subcomponent a causal importance $g_c \in [0, 1]$ on each token. The masked output of a site is

$$
\hat{y} = \sum_{c=1}^{C} m_c \, (\tilde{x} \cdot \mathbf{v}_c) \, \mathbf{u}_c
$$

with a mask $m_c$. In the *stochastic* mask, $m_c = g_c + (1 - g_c)\, r_c$, with $r_c$ drawn uniformly from $[0, 1]$. In the *CI-masked* output, $m_c = g_c$ exactly. A subcomponent is *active* on a token when $g_c > 0$. A subcomponent is *alive* when it is active on some held-out token.

**Losses.** SPD's losses ask for three things. The subcomponents sum to $W$, which is faithfulness. The model's output with stochastic masks stays close in KL to the model's own output. The importance loss keeps few subcomponents important. On one token it is

$$
L_{\mathrm{imp}} = \sum_{c=1}^{C} (g_c + \epsilon)^p
$$

with an exponent $p > 0$. The source fixes $p$ for each model. Our runs lower it during training (Method, *Training*), which is our choice. The *objective* is the sum of a run's weighted losses.

**Input projections.** The output loss and the fit are measured after GELU. A neuron that is off on a token can then be dropped at no cost, and a subcomponent that writes to many neurons cannot. That is the reason to expect a preference. It is our argument, not the source's.

**Starts.** A run starts either from random directions or from the neurons. From the neurons, on an input projection, subcomponent $i$ starts with $\mathbf{v}_i = W_{:,i}$ and $\mathbf{u}_i = \mathbf{e}_i$. On a down projection it starts with $\mathbf{v}_i = \mathbf{e}_i$ and $\mathbf{u}_i = W_{i,:}$. Here $\mathbf{e}_i$ is the unit vector of neuron $i$. A start from the neurons thus sums to $W$ exactly at step 0.

**Measures.** The *fit* of a site is the explained variance (EV) of its CI-masked output, the share of the output's variance over tokens that the masked output keeps. The *KL* is that of the model's output with every mask at its causal importance, from the model's own output. The *loss gap left* is the share of the loss rise from ablating every decomposed projection that the CI-masked model keeps,

$$
\text{loss gap left} = \frac{L_{\mathrm{CI}} - L_{\mathrm{model}}}{L_{\mathrm{ablated}} - L_{\mathrm{model}}}
$$

where $L$ is the language-model loss. For alignment, we read each subcomponent's direction in the neurons' space: $\mathbf{u}_c$ on an input projection and $\mathbf{v}_c$ on a down projection. Its *closest-neuron cosine* is

$$
\max_i \left| \cos(\mathbf{u}_c, \mathbf{e}_i) \right|
$$

on an input projection. On this measure a neuron scores 1 and a random direction about 0.07. The *cosine with start* is the cosine of the same direction with its value at the start.

**Neuron baselines.** On an input projection, each token keeps the $k$ neurons that move furthest from their ablated value. For this squared error, that is the best choice of $k$ neurons. On a down projection, the ranking is $|h_i - \bar{h}_i| \, \|W_{i,:}\|$, with $\bar{h}_i$ the mean of neuron $i$. That ranking ignores cancellation, so that baseline is easier to beat.

**Yardstick.** *Neurons per active* lets two runs at different counts share one scale. Let $k^{*}$ be the neurons per token that reach a run's fit, interpolated on the baseline's curve, and let $a$ be the run's active count. Then

$$
\text{neurons per active} = \frac{k^{*}}{a}
$$

Above 1, SPD beats the baseline. The yardstick assumes the curve is a fair exchange rate, which we did not test.

**Setup.**

- **Model.** GPT-2 small, with 12 layers (Radford et al., 2019, Table 2). Its released weights have 3,072 GELU neurons (Hendrycks & Gimpel, 2016) per MLP. Each layer has an input projection `c_fc` and a down projection `c_proj`, so there are 24 sites.
- **Decomposition.** SPD (Bushnaq et al., 2025), after APD (Braun et al., 2025). Each site has $C = 3{,}072$ subcomponents.
- **Our changes.** One gate per site reads the centred input. The importance loss adds $\epsilon = 10^{-3}$, and gate gradients are clipped to norm 1. Each site also has a loss on its CI-masked output. [The baseline write-up](../../docs/analyses/spd-baseline.md) gives the failed pilots behind each change.
- **Runs.** Run C draws each subcomponent at random, then runs a faithfulness warmup. Run D starts each one as a neuron. Runs A and B are the same pair on the down projections only. Run E continues run C for 10,000 steps at a constant learning rate. Run E2 continues run E from step 60,000 to step 200,000 at the same constant learning rate. Run F has $C = 12{,}288$ subcomponents per site, four noisy copies of each neuron (the section on splits defines it).
- **Training.** 50,000 steps on a Colab A100, 3.6 hours each, with 8 pieces of 128 tokens per batch. The exponent $p$ falls from 2 to 0.4 by step 5,000, and the learning rate follows a cosine from $3 \times 10^{-4}$ to $3 \times 10^{-5}$. Run E adds 10,000 steps and run E2 adds 140,000 more steps (about 10 hours on an A100) at a constant rate of $3 \times 10^{-4}$. Runs C and D ran with seeds 0, 1 and 2, and every other run with seed 0. A seed sets both the random start and the order of the batches. Tables 2–4, 6 and 7 and the figures give seed 0.
- **Data.** Training uses [`NeelNanda/pile-10k`](https://huggingface.co/datasets/NeelNanda/pile-10k) (commit `127bfedcd5047750df5ccf3a12979a47bfa0bafa`), the first 10,000 documents of the Pile (Gao et al., 2020), without the 518 documents of the scan corpus. That gives 113,546 pieces, with 1,096 held out. Its card gives the licence as `bigscience-bloom-rail-1.0`.
- **Evaluation.** The per-site tables read 64 held-out pieces (8,128 tokens). The KL, the loss gap and the training figure read the run's own 8 held-out pieces. The objective is averaged over the run's last 11 evaluations. Over seeds, each metric's interval on the gap between the starts is Welch's 95% t interval on the difference of the two starts' means, with three runs per start.
- **Code.** `scripts/train_spd_colab.ipynb` trains the runs, `scripts/spd_followups_colab.ipynb` gives the counts per site and trains runs E and E2, `scripts/spd_up_neurons.py` gives the neuron baseline of the input projections, and `scripts/spd_input_results.py` writes the results. `scripts/spd_splits.py` measures run F's splits. The Appendices give the commands.
- **Figures.** Figure 2 moves. Each input projection's dot follows its measured fit and active count from step 5,000 to the end of training, at every 2,000 steps.

## Does the start from the neurons fit better at equal sparsity?

The first question is whether the start from the neurons fits the model better when both starts keep about the same number of subcomponents active. If the losses were indifferent to the basis, two runs at the same total sparsity would end at about the same KL. Table 1 gives the four runs, and Figure 1 shows the KL of each through training.

![KL over training from each start, with both projections and with the down projections alone. The two starts end level only on the down projections](media/whole-model.svg)

**Figure 1.** The start from the neurons keeps its lead once the input projections are in. The KL of the model's output with every mask at its causal importance, on the run's held-out pieces, through 50,000 steps of training. The left panel is runs C and D, which decompose both projections. The right panel is runs A and B, which decompose the down projections alone. Lower is better.

| Run | Sites | Start | Active | KL | Loss gap left | Objective (SD) | Importance term | Output term |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A | down | random | 6,807 | 0.063 | 0.012 | 3.32 (0.09) | 2.57 | 0.66 |
| B | down | neurons | 4,538 | 0.064 | 0.010 | 2.90 (0.09) | 1.61 | 1.19 |
| C | both | random | 5,152 | 0.158 | 0.030 | 6.06 (0.20) | 2.27 | 3.51 |
| D | both | neurons | 5,186 | 0.093 | 0.011 | 4.40 (0.12) | 2.20 | 2.03 |
| C, 3 seeds | both | random | 5,149 (33) | 0.146 (0.018) | 0.028 (0.004) | 5.86 (0.18) | 2.21 | 3.38 |
| D, 3 seeds | both | neurons | 5,147 (50) | 0.091 (0.006) | 0.014 (0.003) | 4.28 (0.10) | 2.16 | 1.96 |
| D − C | | | −2 (−105 to 101) | −0.055 (−0.093 to −0.016) | −0.014 (−0.022 to −0.006) | −1.57 (−1.93 to −1.21) | −0.05 | −1.42 |

**Table 1.** The whole-model fit of each run after 50,000 steps. *Active* is the total of active subcomponents per token over the run's sites. The objective is the mean of the last 11 evaluations, with its SD over those evaluations. Active counts for A and B come from their last evaluation on 8 pieces. Those for C and D come from the 64 pieces of Tables 2 and 3. On 8 pieces C and D keep 5,119 and 5,159. Rows A to D are seed 0. The two "3 seeds" rows give the mean over seeds 0, 1 and 2, with the SD over seeds in brackets. The last row gives the difference of those means, with its 95% Welch interval in brackets.

With both projections, the start from the neurons fits better at about equal total sparsity. Runs D and C keep 5,186 and 5,152 subcomponents active across all 24 sites, 0.7% apart. Run D's KL is 0.093 against 0.158, and its share of the loss gap left is 0.011 against 0.030 (Table 1).

The lead holds over seeds. Over seeds 0, 1 and 2, the start from the neurons ends with a mean KL of 0.091 against 0.146 from random. The gap of 0.055 has a 95% interval of 0.016–0.093. The loss gap left is 0.014 against 0.028, and the objective is 4.28 against 5.86, a gap of 1.57 (1.21–1.93). No interval includes 0. In each seed, both starts keep about the same total active: 5,152 against 5,186 in seed 0, 5,114 against 5,090 in seed 1 and 5,181 against 5,165 in seed 2. Their difference in the means is 2 subcomponents. Run D has the lower KL in every seed, by 0.064, 0.041 and 0.058, and the lower objective, by 1.66, 1.54 and 1.52. With three runs per start, the intervals are wide.

The terms of the objective show where the lead comes from. With both projections, the importance terms are about level, and 1.48 of the objective's 1.66 gap is the output term. Over the three seeds, 1.42 of the mean gap of 1.57 is the output term. This is the like-for-like reading that the runs allow: the same price for sparsity, and a much better fit from the neurons. On the down projections the pattern differs. Run B's lead there is in sparsity, and its fit is lower.

The start from the neurons does not start ahead. At step 0 its KL is 5.34 against 4.56 from random. It leads by step 1,000 and stays ahead to the end (Figure 1). Seeds 1 and 2 give the same order: at step 0 the start from the neurons is behind (5.10 against 4.29, and 4.60 against 4.37), and by step 1,000 it is ahead (0.33 against 0.46, and 0.41 against 0.57). On the down projections alone, the two starts end level in KL, at 0.064 and 0.063.

The objective favoured the neurons without the input projections too, by less. From the neurons it is 27% lower with both projections (4.40 against 6.06), and 13% lower with the down projections alone (2.90 against 3.32). So we cannot credit all of the lead to GELU. The earlier reading of runs A and B, that SPD's losses do not choose a basis, holds for where each run ends in KL, but not for the value of the objective.

## How does each start fit the input projections, site by site?

The whole-model result could hide a trade between sites. The second question is how each run spends its budget of active subcomponents across the two kinds of projection, and how each input projection fits for its count. Figure 2 follows each input projection through training. Tables 2 and 3 give each site at the end, and Figure 3 puts both runs on the shared yardstick.

![Input projections move through training from each start. From the neurons they fit far better and keep more subcomponents active](media/training.svg)

**Figure 2.** From the neurons, input projections keep more active and fit far better. Each dot is one layer's input projection, moving through training from step 5,000 to the last step. The horizontal axis is the active subcomponents per token, and the vertical axis is the explained variance. Each faint line is the path of one dot. The dots rest on their last measured point.

The two runs spend their budget differently. Run D keeps more active on the input projections (2,456 against 1,706) and fewer on the down projections (2,730 against 3,445). So no input projection is compared at the same count. In Figure 2, each layer's input projection fits better in run D than in run C at every evaluation from step 5,000. In most of those evaluations it also keeps more subcomponents active.

![Neurons per token needed to reach each run's fit, per active subcomponent. Run D is above run C at every site](media/yardstick.svg)

**Figure 3.** At every site, an active subcomponent does more work from the neurons. Neurons per active subcomponent for each site and run. It is the neurons per token that reach a run's fit on the baseline's curve, divided by the run's active count. Above 1, SPD beats the neuron baseline. The input baseline picks the best neurons for this error. The down baseline ignores cancellation, so it is easier to beat.

| Layer | C: active | C: EV | D: active | D: EV | Best neurons, C's count | Best neurons, D's count | C: neurons per active | D: neurons per active |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 189 | 0.86 | 125 | 0.87 | 0.81 | 0.75 | 1.60 | 2.54 |
| 1 | 121 | 0.55 | 133 | 0.81 | 0.60 | 0.62 | 0.76 | 2.92 |
| 2 | 93 | 0.43 | 155 | 0.74 | 0.55 | 0.67 | 0.55 | 1.48 |
| 3 | 95 | 0.40 | 179 | 0.71 | 0.59 | 0.74 | 0.48 | 0.91 |
| 4 | 137 | 0.46 | 219 | 0.73 | 0.63 | 0.75 | 0.54 | 0.94 |
| 5 | 125 | 0.44 | 213 | 0.74 | 0.65 | 0.78 | 0.46 | 0.88 |
| 6 | 132 | 0.46 | 222 | 0.77 | 0.66 | 0.79 | 0.48 | 0.92 |
| 7 | 137 | 0.48 | 236 | 0.79 | 0.68 | 0.81 | 0.48 | 0.90 |
| 8 | 133 | 0.46 | 247 | 0.80 | 0.68 | 0.83 | 0.45 | 0.89 |
| 9 | 137 | 0.51 | 240 | 0.81 | 0.73 | 0.85 | 0.45 | 0.83 |
| 10 | 219 | 0.74 | 250 | 0.83 | 0.85 | 0.87 | 0.63 | 0.79 |
| 11 | 187 | 0.77 | 238 | 0.84 | 0.82 | 0.87 | 0.80 | 0.88 |

**Table 2.** The input projections of runs C and D, on 64 held-out pieces. *Active* is the active subcomponents per token, and *EV* is the fit after GELU. "Best neurons" is the fit of each token's best k neurons at that run's count.

| Layer | C: active | C: EV | D: active | D: EV | Neurons, C's count | Neurons, D's count | C: neurons per active | D: neurons per active |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 200 | 0.91 | 107 | 0.92 | 0.77 | 0.68 | 3.14 | 6.50 |
| 1 | 230 | 0.77 | 184 | 0.75 | 0.21 | 0.16 | 4.86 | 5.82 |
| 2 | 274 | 0.77 | 217 | 0.77 | 0.15 | 0.07 | 3.09 | 3.85 |
| 3 | 291 | 0.76 | 221 | 0.78 | 0.31 | 0.14 | 2.20 | 3.09 |
| 4 | 339 | 0.77 | 264 | 0.76 | 0.09 | -0.06 | 2.55 | 3.17 |
| 5 | 343 | 0.76 | 267 | 0.77 | 0.38 | 0.26 | 2.15 | 2.82 |
| 6 | 333 | 0.72 | 278 | 0.76 | 0.46 | 0.39 | 1.96 | 2.65 |
| 7 | 305 | 0.66 | 268 | 0.77 | 0.60 | 0.57 | 1.29 | 2.29 |
| 8 | 348 | 0.66 | 277 | 0.79 | 0.71 | 0.67 | 0.77 | 1.82 |
| 9 | 314 | 0.60 | 260 | 0.81 | 0.75 | 0.73 | 0.32 | 1.77 |
| 10 | 279 | 0.67 | 233 | 0.84 | 0.76 | 0.74 | 0.41 | 2.22 |
| 11 | 189 | 0.83 | 156 | 0.89 | 0.52 | 0.53 | 3.92 | 5.92 |

**Table 3.** The down projections of runs C and D, for comparison, on the same pieces. "Neurons" is the fit of each token's largest k neurons by the down projection's ranking, at that run's count.

On the shared neuron yardstick, run D is ahead at all 24 sites, by 1.10–5.51 times (Figure 3). Seeds 1 and 2 give the same: the start from the neurons is ahead at all 24 sites, by 1.08–5.59 and 1.06–5.70 times. At 10 sites run D has both the fewer active and the better fit, and run C has both at none. The yardstick is indirect, because it assumes that the baseline's curve is a fair exchange rate. A later section compares the runs at one count per site instead. On the down projections, run C's fit is higher in layers 1, 2 and 4, where it also keeps more active. Run D has the better fit and the lower count in the other nine layers (Table 3).

On most input projections, neither run beats the neurons themselves. At the same count, each token's best neurons fit better than run D in layers 3–11 and better than run C in layers 1–11 (Table 2). Run D beats its row's baseline only in layers 0–2, and run C only in layer 0. The soft gate gives SPD a lead on the down projections. But on most input projections it does not make up for the extra freedom of choosing neurons directly. On the down projections SPD is usually ahead, against a weaker baseline.

## Does a random start turn towards the neurons?

The third question is whether training from random directions finds the neurons. If the losses favour the neurons, a random start might rotate towards them. Figure 4 and Table 4 give the closest-neuron cosine of each run's subcomponents after 50,000 steps.

![Closest-neuron cosine per layer. Run D stays near 1 and run C stays near a random direction](media/alignment.svg)

**Figure 4.** Neither start crosses over: neurons stay neurons, random stays random. The median closest-neuron cosine of each layer's subcomponents after 50,000 steps, for the input projections and the down projections. The horizontal line is a random direction's 0.07.

| Layer | C: cosine | C: with start | C: alive | D: cosine | D: over 0.7 | D: alive |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0.10 | 0.47 | 2,985 | 0.96 | 0.989 | 2,732 |
| 1 | 0.08 | 0.47 | 2,853 | 0.89 | 0.973 | 2,751 |
| 2 | 0.09 | 0.50 | 2,788 | 0.92 | 0.981 | 2,645 |
| 3 | 0.07 | 0.50 | 2,607 | 0.94 | 0.988 | 2,488 |
| 4 | 0.07 | 0.49 | 2,428 | 0.93 | 0.979 | 2,560 |
| 5 | 0.07 | 0.51 | 2,232 | 0.94 | 0.988 | 2,553 |
| 6 | 0.07 | 0.50 | 2,264 | 0.94 | 0.982 | 2,674 |
| 7 | 0.08 | 0.48 | 2,464 | 0.94 | 0.995 | 2,814 |
| 8 | 0.07 | 0.49 | 2,400 | 0.95 | 0.994 | 2,861 |
| 9 | 0.08 | 0.48 | 2,566 | 0.96 | 0.996 | 2,886 |
| 10 | 0.08 | 0.43 | 2,954 | 0.96 | 0.997 | 2,946 |
| 11 | 0.08 | 0.47 | 2,935 | 0.96 | 0.996 | 3,013 |

**Table 4.** The alignment of the input projections, reading each subcomponent's output direction $\mathbf{u}_c$. *Cosine* is the median closest-neuron cosine, *with start* is the median cosine with the start, *over 0.7* is the share of subcomponents with a closest-neuron cosine above 0.7, and *alive* counts the subcomponents of 3,072 that stay alive. Run D's cosine with its start equals its closest-neuron cosine, so the table gives it once.

A random start does not find the neurons. Run C's input projections end at a median closest-neuron cosine of 0.07–0.10, and none has a cosine above 0.7 (Table 4). On this measure a neuron scores 1 and a random direction about 0.07. So run C's subcomponents end near chance.

Run C's subcomponents did move. Their cosine with their start fell to 0.43–0.51. Run C's input directions moved further from their start (0.43–0.51) than its down directions did (0.55–0.57), and still ended near chance. So staying random here is not only a failure to move. It does not show that no path to the neurons exists.

Started as neurons, they stay neurons. Run D's input projections end at 0.89–0.96, with 97.3–99.7% of subcomponents above 0.7 (Figure 4). Seeds 1 and 2 end in the same ranges: 0.07–0.10 from random, with a cosine with the start of 0.43–0.51, and 0.89–0.96 from the neurons. The losses therefore hold a decomposition at the neurons when it starts there, but they do not pull one towards the neurons from a random start.

## Do the starts differ at one count per site?

The per-site comparison so far rests on an indirect yardstick, because the two runs keep different numbers of subcomponents active at each site. The fourth question removes that difference. At each site we cut both runs to one count $k$, the lower of their two active counts. Each token keeps only its $k$ subcomponents of highest causal importance, with those importances as training left them. Figure 5 and Table 5 give the fits at that count.

![Fit of each site at one count per site. Run D is above run C at every input and down projection](media/counts.svg)

**Figure 5.** At one count per site, the start from the neurons fits better at all 24 sites. Explained variance when each token keeps its $k$ most important subcomponents, with $k$ the lower of the two runs' active counts at the site. Open rings are each token's best $k$ neurons on an input projection, and its largest $k$ neurons on a down projection. A negative fit is drawn at 0.

| Layer | One count | C: EV | D: EV | Best neurons | E: EV | E2: EV | D − C, 3 seeds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | 125 | 0.57 | 0.73 | 0.75 | 0.57 | 0.70 | 0.15 (0.13–0.16) |
| 1 | 121 | 0.54 | 0.80 | 0.60 | 0.55 | 0.61 | 0.25 (0.24–0.26) |
| 2 | 93 | 0.42 | 0.66 | 0.55 | 0.43 | 0.49 | 0.24 (0.23–0.24) |
| 3 | 95 | 0.40 | 0.61 | 0.59 | 0.41 | 0.47 | 0.21 (0.20–0.21) |
| 4 | 137 | 0.46 | 0.69 | 0.63 | 0.47 | 0.54 | 0.22 (0.22–0.23) |
| 5 | 125 | 0.44 | 0.69 | 0.65 | 0.45 | 0.51 | 0.26 (0.25–0.26) |
| 6 | 132 | 0.46 | 0.72 | 0.66 | 0.47 | 0.53 | 0.26 (0.25–0.26) |
| 7 | 137 | 0.48 | 0.71 | 0.68 | 0.48 | 0.55 | 0.23 (0.22–0.24) |
| 8 | 133 | 0.46 | 0.68 | 0.68 | 0.46 | 0.53 | 0.22 (0.21–0.23) |
| 9 | 137 | 0.51 | 0.68 | 0.73 | 0.52 | 0.58 | 0.18 (0.16–0.19) |
| 10 | 219 | 0.73 | 0.78 | 0.85 | 0.74 | 0.81 | 0.05 (0.04–0.06) |
| 11 | 187 | 0.75 | 0.79 | 0.82 | 0.76 | 0.83 | 0.04 (0.03–0.04) |

**Table 5.** The input projections at one count per site, on the 64 held-out pieces of Table 2. *One count* is the lower of runs C and D's active counts, and each fit keeps each token's $k$ most important subcomponents at that count. "Best neurons" is the fit of each token's best $k$ neurons. Runs E (60,000 steps) and E2 (200,000 steps) continue run C at a constant learning rate, as the next section describes. The other columns are seed 0. *D − C, 3 seeds* is run D's lead over run C at one count, as the mean over seeds 0, 1 and 2 with the range over the seeds in brackets. Each seed's count is the lower of that seed's two active counts.

At one count, run D fits better than run C at every site. Its lead is 0.04–0.26 on the input projections and 0.06–0.26 on the down projections (Figure 5). The lead is smallest on the input projections of layers 10 and 11, where both runs keep the most subcomponents active. Each of seeds 1 and 2 gives the same result: the start from the neurons fits better at all 24 sites. Over the three seeds, its lead is 0.03–0.26 on the input projections and 0.06–0.26 on the down projections. The range over seeds at one site is at most 0.03 (Table 5). This settles the question that the yardstick left open. The lead from the neurons does not come from a difference in where the runs spend their active subcomponents.

Against the neurons themselves, run D now beats each token's best neurons on the input projections of layers 1–7, and run C beats them on none (Table 5). In Table 2, at its own higher count, run D beat that baseline only in layers 0–2. So at the lower count the best neurons lose more fit than run D does. On the down projections, run D beats the largest neurons at all 12 sites, and run C at 8 of them.

The order of the runs depends on the count. Far below both runs' active counts, run C fits better: at 32 subcomponents per token it leads on 10 of the 12 input projections, layers 2–11. Run C thus puts more of its fit into its few most important subcomponents, and run D needs more of them to reach its higher fit. We compare at the lower of the two active counts because each run keeps about that many active on an average token, so neither run is cut far below its own sparsity.

## Does a constant learning rate close the gap?

The fifth question tests the caveat that the gap stopped closing only because the learning rate fell or because 50,000 steps were too few for a random start. In runs C and D the rate follows a cosine from $3 \times 10^{-4}$ to $3 \times 10^{-5}$ by step 50,000. Run E continues run C from its last checkpoint for 10,000 more steps at the peak rate, $3 \times 10^{-4}$, with every other setting unchanged. Run E2 continues run E from step 59,999 to step 200,000 (140,000 additional steps) at the same constant rate. Because checkpoints hold no optimizer state, each resume starts a fresh Adam optimizer: once at step 50,000 and once at step 60,000, with no mid-run interruptions during run E2. Figure 6 gives the KL and objective through training, and Table 6 gives the whole-model values.

![KL and training-batch objective from step 30,000 to step 200,000. Over 200,000 steps at peak rate, the random start's KL reaches run D's 3-seed band while its objective stays higher](media/continuation.svg)

**Figure 6.** Over 200,000 steps at peak rate, random KL catches up but the objective stays higher. KL on held-out text (left) and training-batch objective (right) from step 30,000 for run D and for the random-start chain C, E and E2. The shaded band is run D's 3-seed range at step 50,000, with a thin line at its mean. Vertical lines mark the two optimizer restarts at steps 50,000 and 60,000. Bold right lines show 11-evaluation trailing means over faint per-step values. Filled circles mark 50,000-step endpoints and open circles mark continuation endpoints. Lower is better.

| Run | Steps | Last learning rate | Active | KL | Loss gap left | Objective (SD) | Importance term | Output term |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C | 50,000 | $3 \times 10^{-5}$ | 5,119 | 0.158 | 0.030 | 6.06 (0.20) | 2.27 | 3.51 |
| E | 60,000 | $3 \times 10^{-4}$ | 5,098 | 0.162 | 0.032 | 6.11 (0.44) | 2.28 | 3.37 |
| E2 | 200,000 | $3 \times 10^{-4}$ | 4,957 | 0.095 | 0.015 | 5.08 (0.22) | 2.10 | 2.58 |
| D | 50,000 | $3 \times 10^{-5}$ | 5,159 | 0.093 | 0.011 | 4.40 (0.12) | 2.20 | 2.03 |
| D, 3 seeds | 50,000 | $3 \times 10^{-5}$ | 5,024 (333) | 0.091 (0.006) | 0.014 (0.003) | 4.28 (0.10) | 2.16 | 1.96 |

**Table 6.** The whole-model fit of run C, its constant-rate continuations E and E2, and run D, on each run's 8 held-out pieces. *Active* is the total of active subcomponents per token at the last evaluation. The objective of runs C, D and E2 is the mean of their last 11 evaluations (from steps 40,000 and 190,000). That of run E is the mean of its 10 evaluations from step 51,000, after the restart. The last row gives run D's mean over seeds 0, 1 and 2, with the SD over seeds in brackets.

Over 10,000 extra steps, the gap does not close. From step 51,000, run E's KL stays between 0.162 and 0.201, and it ends at 0.162, against run C's 0.158 at step 49,999 and run D's 0.093 (Table 6). Its loss gap left ends at 0.032, and its objective is 6.11, against 6.06 for run C and 4.40 for run D. Its total of active subcomponents stays about the same, at 5,098 against 5,119, and its fits rise by only 0.007–0.012 on input projections and 0.005–0.031 on down projections.

Over 200,000 steps, whole-model KL and loss recovery catch up to run D's 50,000-step level. At step 60,000, one step after run E2's restart, active subcomponents jump briefly to 7,828 (KL 0.171), and by step 61,000 they settle back to 5,071 (KL 0.164). From there, KL falls steadily to 0.095 at step 199,999, with a minimum of 0.094 at step 198,000 and a mean of 0.097 over its last 11 evaluations (Figure 6). That lands inside run D's 50,000-step 3-seed range of 0.084–0.097 (mean 0.091, 95% interval 0.076–0.107) and within 0.002 of run D seed 0's 0.093. The loss gap left falls from 0.030 to 0.015, also inside run D's 3-seed range of 0.011–0.017 (mean 0.014, 95% interval 0.008–0.021). Run E2 reaches these values with slightly fewer active subcomponents: 4,957 against 5,159 on 8 pieces, and 5,011 against 5,186 on the 64 held-out pieces.

Yet the SPD objective does not close. Run E2's objective falls from 6.06 (run C) and 6.11 (run E) to 5.08 (SD 0.22), but levels off near 5.1 (11-evaluation trailing means of 5.00–5.27 from step 150,000 onward, Figure 6). That remains 0.68 above run D seed 0 (4.40) and 0.80 above run D's 3-seed mean (4.28, range 4.22–4.40, 95% interval 4.04–4.53). Because run E2's importance term drops slightly below run D's (2.10 against 2.20 in seed 0 and 2.16 over three seeds), the remaining gap sits in the output term (2.58 against 2.03 and 1.96, Table 6).

Per-site fits show how run E2 closes KL while leaving the objective behind. On the 64 held-out pieces, run E2 still spends fewer active subcomponents on input projections (1,592 against run D's 2,456) and more on down projections (3,419 against 2,730). On down projections its raw explained variance climbs by 0.03–0.17 over run C, reaching a mean of 0.83 against run D's 0.80, although at one count per site run D still leads at all 12 down projections by 0.004–0.201. On input projections its raw explained variance climbs by 0.05–0.08 over run C to a mean of 0.62, still far below run D's 0.79. At one count per site (Table 5), run E2 overtakes run D on layers 10 and 11 (0.81 against 0.78 and 0.83 against 0.79) and nears it on layer 0 (0.70 against 0.73). Across all nine middle layers 1–9, it stays 0.10–0.19 below run D.

Even at 200,000 steps, the random start does not turn towards the neurons. Its subcomponents move far from their step-0 random start: median cosine with the start falls to 0.18–0.30 on input projections (down from 0.43–0.51 in run C and 0.40–0.49 in run E) and 0.27–0.46 on down projections. Yet median closest-neuron cosine stays at 0.08–0.11 on input projections (0.08–0.19 on down projections), near a random direction's 0.07. Across all 12 input projections, only a single subcomponent (0.03% in layer 11, and none in layers 0–10) exceeds 0.7. Thus the head-start caveat holds for whole-model KL and loss recovery, whereas the objective gap, the middle-layer input-projection gap and the lack of rotation towards neurons persist after four times the training steps.

## Does SPD split neurons when it has more subcomponents than neurons?

With as many subcomponents as neurons, SPD cannot split a neuron, so the runs above cannot show whether a neuron that answers to two unrelated contexts is two units of the model. Run F gives SPD four times as many subcomponents as neurons at every site, $C = 12{,}288$, and starts each neuron as $k = 4$ copies. Copy $j$ of neuron $i$ is subcomponent $4i + j$. Each copy has the neuron's direction on the neuron side. On the weight side it has a quarter of the neuron's weights, plus noise of 1% of that norm, and the noise of the four copies sums to zero. The copies therefore sum to the matrix exactly at step 0. Every other setting is run D's. The run trained for 50,000 steps on a Colab H100, with seed 0.

We say that a neuron *splits* when at least two of its copies stay alive and their weight sides point apart. For alive copies $a$ and $b$ of one neuron, with weight sides $\mathbf{w}_a$ and $\mathbf{w}_b$, the neuron splits when

$$
\min_{a \neq b} \cos(\mathbf{w}_a, \mathbf{w}_b) < 0.5 .
$$

The copies start at a cosine of about 1. Below 0.5 they are more than 60 degrees apart. A copy is *alive* when the run's export keeps it, because it is important on some held-out token. On the 64 held-out pieces of Table 2, we also read each alive copy's causal importance from the run's gate. For a neuron's two most different copies, we give the Jaccard overlap of the tokens on which each is important, that is, has an importance above 0.

**Table 7.** The whole-model fit of runs C, D and F after 50,000 steps, on each run's 8 held-out pieces. *Active* is the total of active subcomponents per token over the 24 sites. Run F's objective is left out, because its importance term sums over four times as many subcomponents.

| Run | Start | Subcomponents per site | Active | KL | Loss gap left |
| --- | --- | --- | --- | --- | --- |
| C | Random | 3,072 | 5,119 | 0.158 | 0.030 |
| D | Neurons | 3,072 | 5,159 | 0.093 | 0.011 |
| F | Four copies of each neuron | 12,288 | 4,359 | 0.100 | 0.010 |

Run F fits the whole model about as well as run D with 16% fewer active subcomponents (Table 7), but the two projections fare differently. On the down projections it matches run D: a mean explained variance of 0.774 against 0.800, with 2,657 active subcomponents against 2,730. On the input projections it fits no better than the random start, with a mean of 0.557 against 0.548 for run C and 0.788 for run D, at about run C's active count (1,730 against 1,706). Cut to run C's and run D's one count per site, run F is below run D at all 12 input projections, by 0.07 to 0.21. On the input projections, 12,596 of the 36,864 neurons, 34%, keep no alive copy at all.

![Share of each layer's neurons that run F splits. Down projections split often in the first six layers, and input projections almost never](media/splits.svg)

**Figure 7.** Run F splits many early down-projection neurons, and almost no input-projection ones. The share of each layer's 3,072 neurons with two alive copies whose weight sides have a cosine below 0.5, after 50,000 steps. Filled dots are down projections and open rings are input projections.

Run F splits almost no input-projection neuron. Only 213 of 36,864 split, 0.6%, and no layer has more than 2.0% (Figure 7). Half of the input-projection neurons keep two or more alive copies, but those copies stay together. On the down projections, 10,196 neurons split, 28%. The share is 47% in layer 0 and 64% in layer 1, and falls to under 1% from layer 9.

![Share of neurons that split by latest verdict, with 95% intervals. Rejected neurons split no more often than verified ones](media/split-standing.svg)

**Figure 8.** On the down projections, rejected neurons split no more often than verified ones. The share of GPT-2 neurons that run F splits, by the latest verdict on either of the neuron's poles, with 95% Wilson intervals (Wilson, 1927). Filled dots are down projections and open rings are input projections. A neuron with a verified pole counts as verified, then rejected, then needing revision.

The splits do not pick out the neurons whose explanations failed. If a failed explanation marked a neuron with two meanings, those neurons would split more often. On the down projections the order is the reverse: 22% of neurons with a rejected pole split, against 32% of neurons with a verified pole and 28% of neurons that were never studied (Figure 8). The intervals of rejected and verified neurons overlap only slightly. On the input projections, 3 of 249 rejected neurons split and none of 239 verified ones, too few to compare.

The tokens give no sign of two meanings either. For split neurons, the median overlap of the two most different copies' tokens is 0.00 to 0.11 per site. But the copies that stay together also share almost no tokens, with medians of 0.00 to 0.04. So the copies take turns on tokens whether or not their weights differ, which suggests that the importance loss, not the neuron, sets the turns. A low overlap therefore does not show that a neuron has two meanings.

So SPD with more subcomponents than neurons splits neurons only where the weights allow it at no cost. On the down projections, any set of copies that sums to a neuron's row reconstructs it exactly, and the copies divide its write among themselves. On the input projections, where GELU acts on each neuron, the copies stay together or die. Whether the split subcomponents explain better than their neurons is a question for audits, which the next section runs.

## Do split subcomponents pass audit more often than their neurons?

We audited a seeded sample of run F's down-projection subcomponents, 15 in each of two arms. The *split* arm takes subcomponents of split neurons whose pole failed the adversarial review, drawn from 56 such subcomponents. The *random* arm takes alive subcomponents at random from all 110,910. Each subcomponent is a latent of the `gpt2-spd-split4` dictionary, read with the sign of its parent pole. Each got one audit, as for a neuron, with 30 test prompts. One model, Claude Haiku 5.5 (`claude-haiku-5-5`), wrote each explanation, wrote its test prompts and scored it. So no audit had a second model. Five audits ran a second time after the session lost its result. For each of them we keep the first audit, because the second is a retry of the same audit, not a new draw. The 30 audits cost USD 2.99 in all.

**Table 8.** The audits of run F's subcomponents by arm, with 95% Wilson intervals on the share that passed the adversarial review. The parents of the split arm all failed it. For context, 64 of 209 audits of GPT-2's native neuron poles since 2026-11-20 passed, 0.31 (0.25–0.37), with test prompts from several models. *Partly* means the explanation passed some of the review's tests, not all. *Tests failed* counts each failed test over the arm's audits.

| Arm | Units | Passed | Partly | Failed | Share passed | Tests failed |
| --- | --- | --- | --- | --- | --- | --- |
| Split, from failed poles | 15 | 7 | 7 | 1 | 0.47 (0.25–0.70) | confound baseline 6, counterfactuals 4, specificity 3, sensitivity 1 |
| Random alive | 15 | 2 | 7 | 6 | 0.13 (0.04–0.38) | confound baseline 11, sensitivity 7, specificity 3, counterfactuals 2 |

Seven of the 15 split subcomponents passed, although each comes from a pole whose explanation failed (Table 8). Against their parents' 0 of 15, Fisher's exact test gives $p = 0.006$. Against the random arm's 2 of 15 it gives $p = 0.11$. So the split subcomponents pass more often than their parents. This test cannot tell whether they also pass more often than run F's subcomponents in general. The random arm failed mostly on the confound baseline (11 of 15) and on sensitivity (7 of 15). Its subcomponents were often too weak or too diffuse for a claim to beat the length and position baselines.

Two things limited that pilot. First, each arm had 15 units, so only a difference of about 0.4 in the share that passed was likely to be detected. Second, one model wrote both the explanation and the test prompts of every audit there, while other models wrote the parent poles' test prompts.

To remove both limits, we ran a larger three-arm audit with an independent second model. Each arm has 85 units (255 in all), enough to detect a 0.2 difference at 80% power. The *split* arm takes all 56 split subcomponents of poles that failed the adversarial review, plus a seeded draw of 29 split subcomponents of poles that passed some of the review's tests, not all. The *parent* arm re-audits those 85 matched native GPT-2 neuron poles under the same model pair. The *random* arm draws 85 alive subcomponents at random from all 110,910. Every audit used `deepseek/deepseek-flash` to write the explanation, `external/muse-spark-1.3` to write the test prompts and `typesafe/jev-latest` as judge. Five units hit protocol stops before review: four negative parent poles were default-on (53% to 79% active), and one random subcomponent (`L10/F2539`) was dead on the scan corpus. All 250 remaining units completed review.

**Table 9.** The 255-unit independently reviewed audit of run F by arm, with 95% Wilson intervals on the share that passed review. Stopped units count as not passed.

| Arm | Units | Passed | Partly | Failed | Stopped | Share passed | Tests failed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Split, from failed or partly passed poles | 85 | 21 | 39 | 25 | 0 | 0.25 (0.17–0.35) | confound baseline 58, sensitivity 40, specificity 13, counterfactuals 1 |
| Matched parent neuron poles | 85 | 10 | 44 | 27 | 4 | 0.12 (0.07–0.20) | specificity 62, confound baseline 53, sensitivity 20, hard negatives 2 |
| Random alive subcomponents | 85 | 20 | 21 | 43 | 1 | 0.24 (0.16–0.34) | confound baseline 59, sensitivity 54, specificity 10, counterfactuals 1, positive prompts 1 |

The pilot's 0.47 pass rate on split subcomponents did not hold under independent review (Table 9). Split subcomponents passed 21 of 85 times (0.25), matching random alive subcomponents at 20 of 85 (0.24, Fisher's $p = 1.00$). Both sit below GPT-2's native neuron pole pass rate of 0.31. Split subcomponents did pass roughly twice as often as their matched parent poles (21 of 85 against 10 of 85, Fisher's $p = 0.046$, paired McNemar 19 against 8, $p = 0.052$). Excluding the five stopped units gives the same result: 21 of 85 (0.25) against 10 of 81 parents (0.12, Fisher's $p = 0.048$) and 20 of 84 random subcomponents (0.24, $p = 1.00$). Within the 56 failed parents, split subcomponents passed 13 of 56 (0.23) against 5 of 56 parents (0.09, Fisher's $p = 0.070$, McNemar 12 against 4, $p = 0.077$). Within the 29 partly passed parents, split subcomponents passed 8 of 29 (0.28) against 5 of 29 parents (0.17, $p = 0.53$).

The failed tests show why. Parent poles failed mostly on specificity (62 of 81 audited) and the confound baseline (53), with only 20 failing sensitivity. Splitting reversed that balance: specificity failures fell from 62 to 13, while sensitivity failures doubled from 20 to 40. Random alive subcomponents showed the same profile (10 specificity failures, 54 sensitivity failures, 59 confound baseline failures). Thus splitting a failed down-projection neuron moves it back to run F's generic subcomponent pass rate (0.24), rather than producing a cleaner unit than random SPD latents or GPT-2's native neurons.

## Discussion

The first five experiments fit one picture, with an important refinement from the 200,000-step continuation. At an equal budget of 50,000 steps, SPD's losses favour GPT-2's neurons on every measure, and training does not find them from random. With both projections, the result holds over three seeds per start, and the 95% intervals on the gaps in KL and in the objective exclude 0. On the shared yardstick and at one count per site, the start from the neurons fits better at all 24 sites. Extending the random start to 200,000 steps at peak rate shows that a random basis can match run D's 50,000-step whole-model KL (0.095) and loss recovery (0.015), by improving the down projections and outer input layers. Yet the random start's objective plateaus at 5.08 (0.68 above run D seed 0 and 0.80 above its 3-seed mean), and layers 1–9 input projections remain 0.10–0.19 behind at one count. Its closest-neuron cosine stays at 0.08–0.11 even as subcomponents drift to cosine 0.18–0.30 from their start. So SPD's objective ranks the neuron basis above the random one, and gradient descent from random does not reach it even in 200,000 steps.

The input projection was meant to be the place where a preference could appear, because GELU acts on each neuron separately. The result agrees with that argument only in part. The lead from the neurons is larger with the input projections, 27% against 13% in the objective. But a lead remains on the down projections alone, where any rotation of the neurons sums to the matrix. There, run B's lead is in sparsity, and its fit is lower. So part of the preference comes from something other than GELU, and we did not test what causes that part.

These results do not show that the neurons are the best basis for GPT-2, or the global optimum of SPD's objective. They do not show that a neuron is a good unit of explanation. They also show that whole-model KL alone does not separate the two bases once the random start gets four times the steps, even though the per-site output loss and objective still do. The neuron basis is also not a fixed point that the runs share. Run D's subcomponents moved, and end near the neuron basis but not exactly on it.

Three other explanations need to be ruled out. First, the lead at 50,000 steps may be a head start, because neurons sum to the matrix exactly at step 0 and a random start must first reach that. Run E2 splits that explanation cleanly. Over 200,000 steps, whole-model KL and loss recovery catch up to run D's 50,000-step range, so slower convergence explains the 50,000-step KL gap. By contrast, the objective gap, middle-layer input-projection gap and lack of neuron alignment persist after 200,000 steps. Second, the runs differ in where they spend their budget. At one count per site, run D fits better at all 24 sites at 50,000 steps, and still leads all 12 down projections and layers 1–9 input projections against run E2 at 200,000 steps. Third, our changes to SPD could favour one start. The method reached this fit only after them, so another setup could rank the starts differently.

The result agrees with the idea of a privileged basis from Elhage et al. (2022). An activation function that acts on each neuron breaks the rotation symmetry, and SPD's objective does prefer the neurons where GELU acts. It also illustrates their caution that a privileged basis does not guarantee alignment. Here a privileged basis in the objective did not give alignment from a random start. Shabalin and Piotrowski (2026) also find that the start matters. Their transcoders from a random start still put 65% of the activation mass on neuron-aligned features, whereas runs C and E2 end near chance even after 200,000 steps. A transcoder and a parameter decomposition differ in what they train, and their models are gated, so the two results are not directly comparable.

The result also adds a check that Arora et al. (2026) did not run. They find circuits sparse in the neuron basis, but do not compare the neurons with a random rotation. Our runs make that comparison in the weights, for one objective: the random basis reaches a worse objective at the same total sparsity. An audit-based comparison on Qwen2.5-0.5B reaches the same conclusion from the reader's side ([native neurons against learned dictionaries](../native-vs-learned/README.md)). Against the view of Marks et al. (2025) that neurons are difficult units, our result says only that the objective prefers them, not that they are easy to explain. In our earlier runs, SPD started from the neurons treated the neurons whose explanations passed the adversarial review no differently from other studied neurons ([the baseline write-up](../../docs/analyses/spd-baseline.md)).

Run F extends this picture to a decomposition that could split a neuron. Where GELU acts on each neuron, it did not: the input projections kept their neurons whole or let them die, and fitted no better than the random start. Where any rotation sums to the matrix, it split freely, and the splits followed depth, not the verdicts on the neurons. This does not show that GPT-2's neurons have one meaning each. A split that the objective does not reward would not appear, and SPD's importance loss shares tokens out among copies whatever they mean. What it does show is that this objective, given the freedom to divide a neuron, does not single out the neurons whose explanations failed. The 255-unit independent audit settles the question of whether to add SPD for every model. On the input projections, SPD adds no new unit. On the down projections, split subcomponents pass at 0.25, no better than random alive subcomponents (0.24, $p = 1.00$) and below GPT-2's native neurons (0.31). Their lead over matched parent poles (0.25 against 0.12, $p = 0.046$) reflects regression to run F's generic subcomponent rate by trading specificity failures for sensitivity failures, at the cost of training a 50,000-step SPD per model. We therefore recommend not adding SPD as a routine unit kind in the audit process. Transcoders (Dunefsky et al., 2024) and SAEs remain the learned-basis baseline, while SPD stays a diagnostic tool for weight-space studies.

## Limitations

- **Three seeds, for runs C and D only.** The intervals on the gap between the starts come from three runs per start, so they are wide. A seed sets both the start and the order of the batches, so the two starts of one seed are not a matched pair. Runs A, B, E, E2 and F, Tables 2–4 and the figures have seed 0 only.
- **The 200,000-step continuation is asymmetric and seed 0 only.** Run E2 resolves the head-start caveat for whole-model KL (0.095) and loss recovery (0.015), which both reach run D's 50,000-step 3-seed range. It also shows that the objective (5.08 against 4.28), layers 1–9 input-projection fits (0.10–0.19 behind at one count) and basis alignment (0.08–0.11) remain open after 200,000 steps. Run D stopped at 50,000 steps rather than continuing to 200,000. Run E2 restarted its optimizer at steps 50,000 and 60,000 and ran on seed 0 only, and a cosine decay at the end could lower its objective further.
- **The one-count comparison cuts a trained run.** Each token keeps its $k$ most important subcomponents, at the importances that training set for the run's own count. A run trained to that count could fit better than the cut run.
- **Run D's subcomponents did move.** They end at 0.89–0.96 with their start on the input projections, so run D is near the neuron basis, not exactly on it.
- **Dead subcomponents.** Between 2,232 and 3,013 of 3,072 stay alive on the input projections, depending on the site. The runs differ here too, and we did not test how much of the fit this explains.
- **With C equal to the hidden width, SPD cannot split a neuron.** Run F lifts this limit with four copies of each neuron, but only for one $k$, one seed and one start.
- **One model pair in the independent audit.** The 255-unit comparison used `deepseek/deepseek-flash` to write each explanation, `external/muse-spark-1.3` to write the test prompts and `typesafe/jev-latest` as judge across all three arms. Five units stopped before review (four default-on negative parent poles and one dead random subcomponent). Another model pair could shift absolute pass rates, although all three arms shared the same pair.
- **Only down-projection splits were audited.** Almost no input-projection neuron splits, so the sample has none.
- **The split threshold is ours.** A cosine of 0.5 is a choice. The supplementary split data give each site's full histogram of the lowest cosine between alive copies.
- **Our changes matter.** The gate, the centring and the output loss are ours, and the method reached this fit only after them. Another setup could rank the starts differently.

## Conclusion

SPD's objective favours GPT-2's neurons, and training does not find them from a random start. With both MLP projections decomposed for 50,000 steps at equal active subcomponents, the start from the neurons ends with a mean KL of 0.091 against 0.146 over three seeds, a gap of 0.055 (95% interval 0.016–0.093). At one count per site, it fits better at all 24 sites in every seed. Continuing the random start to 200,000 steps at peak learning rate shows that slower convergence explains the 50,000-step KL gap: KL falls to 0.095 and loss gap left to 0.015, both inside run D's 50,000-step 3-seed range. Yet the random start's objective plateaus at 5.08 against run D's 4.28, and its input projections in layers 1–9 stay 0.10–0.19 behind at one count. Its closest-neuron cosine stays at 0.08–0.11 (near a random direction's 0.07) even as subcomponents drift to cosine 0.18–0.30 from their start. The objective favoured the neurons on the down projections alone too, by less, so GELU does not explain all of the lead. Given four copies of each neuron, SPD splits 28% of down-projection neurons and only 0.6% of input-projection neurons, and the neurons it splits are not those whose explanations failed. So the input projections, where GELU acts, keep their neurons whole. In an independently reviewed 255-unit audit (85 per arm), split subcomponents passed 21 of 85 times (0.25), matching random alive subcomponents (20 of 85, 0.24) and ahead of their matched parent poles (10 of 85, 0.12). SPD therefore does not outperform native neurons or warrant a routine unit kind in the audit process.

## References

- Arora, A., Wu, Z., Steinhardt, J., & Schwettmann, S. (2026). *Language model circuits are sparse in the neuron basis*. ICML 2026. [arXiv:2601.22594](https://arxiv.org/abs/2601.22594).
- Braun, D., Bushnaq, L., Heimersheim, S., Mendel, J., & Sharkey, L. (2025). *Interpretability in parameter space: Minimizing mechanistic description length with attribution-based parameter decomposition*. [arXiv:2501.14926](https://arxiv.org/abs/2501.14926).
- Bushnaq, L., Braun, D., & Sharkey, L. (2025). *Stochastic parameter decomposition*. [arXiv:2506.20790](https://arxiv.org/abs/2506.20790).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Dunefsky, J., Chlenski, P., & Nanda, N. (2024). *Transcoders find interpretable LLM feature circuits*. NeurIPS 2024. [arXiv:2406.11944](https://arxiv.org/abs/2406.11944).
- Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., Kravec, S., Hatfield-Dodds, Z., Lasenby, R., Drain, D., Chen, C., Grosse, R., McCandlish, S., Kaplan, J., Amodei, D., Wattenberg, M., & Olah, C. (2022). *Toy models of superposition*. Transformer Circuits Thread. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652).
- Gao, L., Biderman, S., Black, S., Golding, L., Hoppe, T., Foster, C., Phang, J., He, H., Thite, A., Nabeshima, N., Presser, S., & Leahy, C. (2020). *The Pile: An 800GB dataset of diverse text for language modeling*. [arXiv:2101.00027](https://arxiv.org/abs/2101.00027).
- Hendrycks, D., & Gimpel, K. (2016). *Gaussian error linear units (GELUs)*. [arXiv:1606.08415](https://arxiv.org/abs/1606.08415).
- Marks, S., Rager, C., Michaud, E. J., Belinkov, Y., Bau, D., & Mueller, A. (2025). *Sparse feature circuits: Discovering and editing interpretable causal graphs in language models*. ICLR 2025. [arXiv:2403.19647](https://arxiv.org/abs/2403.19647).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. [OpenAI](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Shabalin, S., & Piotrowski, M. (2026). *Comparing sparsified MLPs and transcoders: Many transcoder features are neurons in disguise*. NeurIPS 2026 workshop on interpretability as a science. [arXiv:2610.24521](https://arxiv.org/abs/2610.24521).
- Wilson, E. B. (1927). *Probable inference, the law of succession, and statistical inference*. Journal of the American Statistical Association, 22(158), 209–212. [doi:10.2307/2276774](https://doi.org/10.2307/2276774).

## Appendices

### Reproduce

Open `scripts/train_spd_colab.ipynb` on a Colab A100, with `corpus.jsonl` in `MyDrive/openinterpretability/`. Run it with `MATRICES = "both"` and `STEPS = 50_000`, once per start, with the default seed of 0. Each run writes `compare.json` and `train.log` to its Drive folder. Copy each run's `compare.json` into `docs/analyses/`, and each `train.log` to `exchange/spd-logs/` as `A.log` to `D.log`. For seeds 1 and 2 of runs C and D, run the notebook with `INIT = "random"` or `"neurons"` and `EXTRA = ["--seed", "1"]` or `["--seed", "2"]`. Copy each `compare.json` to `docs/analyses/spd-baseline-colab-both-random-seed1.json` and the matching names, and each `train.log` to `exchange/spd-logs/C-seed1.log`, `C-seed2.log`, `D-seed1.log` and `D-seed2.log`. The logs of runs A to D, with seeds 1 and 2 of runs C and D, are published: `uv run python scripts/exchange.py fetch spd-logs` downloads them. Then:

```bash
uv run python scripts/spd_up_neurons.py --device cpu \
    --compare docs/analyses/spd-baseline-colab-both-random.json \
    --compare docs/analyses/spd-baseline-colab-both-neurons.json \
    --out docs/analyses/spd-baseline-up-neurons.json
uv run python scripts/spd_input_results.py --logs exchange/spd-logs \
    --out papers/spd-input-projections/results.jsonl
uv run python scripts/paper_figures.py
```

For the one-count rows and run E, run `scripts/spd_followups_colab.ipynb` on the same Drive folders. It writes `compare-4104.json` beside runs C and D's checkpoints, and trains run E into `gpt2-spd-both-random-50k-constant-lr/` with its own `compare-4104.json` and `train.log`. Copy run C's and run D's files over `docs/analyses/spd-baseline-colab-both-random.json` and `docs/analyses/spd-baseline-colab-both-neurons.json`, which they extend with each site's `spd_curve`. Copy run E's file to `docs/analyses/spd-baseline-colab-both-random-constant-lr.json`, and its log to `exchange/spd-logs/C-constant.log`. For run E2 (#13305), run the same notebook with `MORE = 150_000` starting from run E's step-59,999 `checkpoint.pt` copied to `gpt2-spd-both-random-200k-constant-lr/start.pt`, then run `compare(CONT)`. Copy its `compare-4104.json` to `docs/analyses/spd-baseline-colab-both-random-200k-constant-lr.json` and its `train.log` to `exchange/spd-logs/C-constant-200k.log`. The `fetch` command above downloads both continuation logs too.

Run F is `scripts/train_spd_colab.ipynb` with `RUN = "gpt2-spd-both-split4-50k"`, `MATRICES = "both"`, `INIT = "split"`, `STEPS = 50_000` and `EXTRA = ["--components", "12288"]`, on a Colab H100. Copy its `compare.json` to `docs/analyses/spd-baseline-colab-both-split4.json` and its `train.log` to `exchange/spd-logs/F.log`. With the run's `layer_*.json` and `layer_*.safetensors` files in `exchange/gpt2-spd-both-split4-50k/`, run these before `spd_input_results.py`:

```bash
uv run python scripts/spd_splits.py measure --run exchange/gpt2-spd-both-split4-50k \
    --out docs/analyses/spd-splits.json
uv run python scripts/spd_splits.py sample --run exchange/gpt2-spd-both-split4-50k \
    --per-arm 15 --seed 0 --out docs/analyses/spd-split-audits.json
```

The first runs GPT-2 on the CPU. The second draws the audit sample, which the `gpt2-spd-split4` dictionary preset reads. Each unit then gets one audit, as `choose-next-experiment` describes, with `--dictionary gpt2-spd-split4 --layer <layer> --feature <feature> --selection manual`. This paper's audits ran as Claude Code sessions on `claude-haiku-5-5`. Then this command reads each unit's first record into the sample file:

```bash
uv run python scripts/spd_split_audits.py --sample docs/analyses/spd-split-audits.json
```

For the 255-unit independent audit (#9147), draw the three-arm sample (`split`, `parent`, `random`, 85 per arm), audit each unit with `deepseek/deepseek-flash` writing the explanation, `external/muse-spark-1.3` writing the test prompts and `typesafe/jev-latest` as judge, and aggregate:

```bash
uv run python scripts/spd_splits.py sample --run exchange/gpt2-spd-both-split4-50k \
    --per-arm 85 --seed 1 --include-needs-revision --with-parents \
    --out docs/analyses/spd-split-audits-independent.json
uv run python scripts/spd_split_audits.py \
    --sample docs/analyses/spd-split-audits-independent.json \
    --wiki wiki/experiments/openai-community--gpt2 \
    --stops wiki/stops/openai-community--gpt2 \
    --proposer deepseek/deepseek-flash \
    --reviewer external/muse-spark-1.3
```

The checkpoints and subcomponents are in the owner's Google Drive, and are not published. Run F's log is not published yet either.
