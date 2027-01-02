# Non-linear and jointly tuned copy-bonus gates sharpen discrimination yet still stall on WikiText-2

Can adding local-scope distance features, two-layer non-linear gates, or joint bonus-scale optimisation allow a frozen transformer's context gate to break past +2 net gain on fresh WikiText-2 without losing held-out LAMBADA gains? Earlier linear benefit-targeted gates beat rate-matched random gating on LAMBADA yet stalled between −5 and +2 on fresh WikiText-2, far below the +5 to +10 oracle ceiling. Here we evaluate 18 corpus-trained gate configurations per model across Pythia-70m, GPT-2, and Qwen2.5-0.5B with zero benchmark tuning. The 18 arms cross two benefit-targeted objectives (missed-copy classification and shifted next-token cross-entropy), three feature sets including six local-scope distance features, linear versus two-layer GELU MLP predictors, and fixed versus jointly optimised bonus scales. We found that two-layer MLPs over distribution and local-scope features consistently lift fresh WikiText-2 missed-copy AUROC (0.630 to 0.665 on Pythia-70m, 0.684 to 0.741 on GPT-2, and 0.695 to 0.761 on Qwen2.5-0.5B). Yet zero of 54 calibrated hard gates exceed +1 net gain on fresh WikiText-2 (range −5 to +1). Local-scope features yield the only breaks past +2, reaching +3 in soft mode on GPT-2 and +4 in post-hoc sweeps on Pythia-70m, while Qwen2.5-0.5B never exceeds +1. Bonus-scale sweeps show that doubling the bonus scale barely expands the WikiText-2 oracle ceiling while tripling non-copyable losses, so overcoming ordinary prose's 3:1 non-copyable majority requires token-selective copy mechanisms rather than uniform scalar context gating on frozen states.

**Status:** Published 2027-01-01. Changes since are in the addenda at the end.

## Introduction

Adding a single scalar copy bonus to the logits of *all* distinct prefix tokens recovers repeated words that a frozen language model misses. Across Pythia-70m, GPT-2, and Qwen2.5-0.5B, this unconditional rule adds +94, +98, and +58 net gain on held-out LAMBADA while keeping ARC-Easy within −7 to 0, as shown in our [confirmation study](../copy-bonus-confirmation/README.md). Here a gain is a previously wrong item that becomes right under the gated bonus, a loss is the reverse, and net gain is gains less losses. A copyable item has its first target token in the prefix, and all other items are non-copyable. On 1,000 fresh WikiText-2 passages, however, 74% of endings are non-copyable. Losses on those non-copyable endings erase the +5 to +10 copyable gains and leave net gain at 0, −2, and −14.

In our [benefit-targeted copy-gate study](../benefit-targeted-copy-gate/README.md), we trained linear corpus-only context gates—scalar multipliers $g_\theta(\phi(x)) \in [0, 1]$ applied to a positive bonus scale $\hat{b}_0$—on missed-copy labels and on shifted next-token cross-entropy. Here missed copies are positions whose true next token appears in the prefix yet misses the frozen model's greedy top-1 prediction. A hard gate applies $g(x) = \mathbf{1}[g_\theta(\phi(x)) \ge \tau]$ at a scalar threshold $\tau \in [0, 1]$, whereas a soft gate applies $g(x) = g_\theta(\phi(x))$ continuously. We call a hard gate calibrated when its threshold $\tau^*$ is chosen on corpus validation, and active when it has a non-zero benchmark open rate (the share of items with $g_\theta(\phi(x)) \ge \tau$). Replacing raw copyability with either benefit-targeted objective flipped the held-out LAMBADA ordering completely. Seventeen of 18 active calibrated hard gates beat their 100-seed rate-matched random-gate null (0 lost), where a random-gate null draws 100 independent Bernoulli masks matching a hard gate's exact benchmark open rate. Seventeen of 24 soft gates beat their mean-matched constant control while cutting corpus KL divergence (the mean next-token Kullback–Leibler divergence between the frozen model and the gated model on ordinary corpus text) by up to 96%. Here a mean-matched constant control applies the uniform scalar $\bar{g}_B \hat{b}_0$, where $\bar{g}_B$ is that soft gate's mean probability on benchmark $B$. Yet linear benefit-targeted gates still left fresh WikiText-2 net gain between −5 and +2 across every calibrated gate and never exceeded +2 across any of 24 thresholds.

Three structural hypotheses could explain that +2 WikiText-2 ceiling. First, the five frozen-distribution features omit prefix geometry: a recent, repeated leading prefix token ($v_{\text{in}}^* = \mathrm{argmax}_{v \in S} s(v)$) inside a compact prefix differs from a stale token buried in a long, diverse prefix. Second, linear gates cannot represent multiplicative interactions between uncertainty, proximity to the flip band ($-b_0 < \Delta_{\mathrm{io}} \le 0$, where a scalar bonus $b_0$ can flip the greedy top-1 token), and local recency. Third, holding the bonus scale fixed at each model's base bonus $b_0$ might prevent the gate from trading a sharper scale against a narrower open rate.

This study tests all three remedies across Pythia-70m, GPT-2, and Qwen2.5-0.5B with zero benchmark tuning, contributing to [question 2](../../docs/research-questions.md). Our contributions are:

- Six label-free local-scope distance features capturing leading-token recency, leading-token frequency, prefix vocabulary size, prefix type–token ratio, local-window prefix mass, and leading-token concentration, paired with frozen distribution and representation features.
- A controlled 54-gate comparison (18 arms per model) crossing linear and two-layer GELU MLP gates with fixed and jointly optimised bonus scales under both missed-copy classification and shifted next-token cross-entropy.
- A bonus-scale trajectory analysis from $0.25\times$ to $2.00\times b_0$ comparing ungated ($g = 1$) and oracle ($g^* = \mathbf{1}[y \in S]$) controls. It shows that the fresh WikiText-2 oracle ceiling saturates quickly while non-copyable losses triple, explaining why higher missed-copy AUROC and joint bonus-scale tuning still stall near zero on WikiText-2.

## Related work

Our [initial copy-bonus study](../copy-bonus/README.md) and [confirmation study](../copy-bonus-confirmation/README.md) established that one scalar copy bonus recovers missed copies on Pythia-70m (Biderman et al., 2023), GPT-2 (Radford et al., 2019), and Qwen2.5-0.5B (Yang et al., 2024). That fixed scalar parallels the fixed retrieval weight of nearest-neighbour language models (Khandelwal et al., 2019). Our [context-gated copy-bonus study](../context-gated-copy-bonus/README.md) then showed that raw copyability classifiers lose to rate-matched random-gate nulls on LAMBADA because high base prefix probability mass ($p(S) = \sum_{v \in S} p(v)$) marks easy copies already predicted at rank 1. Our [benefit-targeted copy-gate study](../benefit-targeted-copy-gate/README.md) resolved that target mismatch using missed-copy classification and shifted next-token cross-entropy, yet left fresh WikiText-2 at or below +2.

Pointer sentinel mixture models (Merity et al., 2016) cut WikiText-2 test perplexity from 96.3 to 80.8 by training the base recurrent network and the sentinel gate jointly through next-token cross-entropy. In frozen transformers, Olsson et al. (2022) showed that induction heads attend to repeated prefixes and promote the following token, while McDougall et al. (2023) identified copy-suppression heads in GPT-2 that write negative logits onto predicted prefix tokens. Khandelwal et al. (2019) further showed that post-layer-norm representations outperform raw model outputs as retrieval keys on WikiText-103 (16.06 against 17.07 perplexity). Here we test whether non-linear MLP gates, local-scope distance features, or joint bonus-scale optimisation can close the remaining gap to the WikiText-2 oracle while holding every transformer weight fixed. All evaluations reuse the exact benchmark splits of LAMBADA (Paperno et al., 2016), WikiText-2 (Merity et al., 2016), and ARC-Easy (Clark et al., 2018).

## Method

We evaluate Pythia-70m (Biderman et al., 2023), GPT-2 (Radford et al., 2019), and Qwen2.5-0.5B (Yang et al., 2024) in 32-bit precision on Apple MPS using zero-padding same-length batches.

### Gated logits, local-scope distance features, and gate families

At a prediction position with prefix $x_{1:t}$, base logits $s(v)$ over vocabulary $V$, and distinct prefix token set $S \subseteq V$, a context gate $g_\theta(\phi(x)) \in (0, 1)$ scales a positive bonus scale $\hat{b}_0$:

$$s'(v, x) = s(v) + g_\theta(\phi(x)) \, \hat{b}_0 \cdot \mathbf{1}[v \in S], \qquad p(v \mid x, g_\theta, \hat{b}_0) = \frac{\exp(s'(v, x))}{\sum_{u \in V} \exp(s'(u, x))}.$$

Fixed-scale arms hold $\hat{b}_0 = b_0$ at each model's base bonus from our [confirmation study](../copy-bonus-confirmation/README.md): $b_0 = 0.6444$ for Pythia-70m, $0.6144$ for GPT-2, and $0.5966$ for Qwen2.5-0.5B.

We build three feature sets from frozen model outputs and prefix token IDs. Let $H(p) = -\sum_{v \in V} p(v) \log p(v)$ be base entropy, $p_{\max} = \max_{v \in V} p(v)$ top-1 probability, $v_{\text{in}}^* = \mathrm{argmax}_{v \in S} s(v)$ the leading prefix token, and $\Delta_{\mathrm{io}} = s(v_{\text{in}}^*) - \max_{v \notin S} s(v)$ the prefix-outside margin. The five frozen-distribution features (`dist_features`) are $[\mathrm{logit}(p(S)), H(p), p_{\max}, \Delta_{\mathrm{io}}, \mathbf{1}[-b_0 < \Delta_{\mathrm{io}} \le 0]]$. To capture local prefix geometry, we define six label-free local-scope distance features:

1. Leading-token recency: $\log(1 + \Delta t_{\text{last}})$, where $\Delta t_{\text{last}} = (t - 1) - \max\{j : x_j = v_{\text{in}}^*\}$.
2. Leading-token frequency: $\log(1 + \mathrm{count}(v_{\text{in}}^* \in x_{1:t}))$.
3. Prefix vocabulary size: $\log(1 + |S|)$.
4. Prefix type–token ratio: $|S| / t$.
5. Local-window prefix mass: $\mathrm{logit}(p(S_{\text{local}}))$, where $S_{\text{local}}$ is the unique token set of the trailing 16 prefix tokens.
6. Leading-token concentration: $p(v_{\text{in}}^*) / \max(p(S), 10^{-6})$.

Concatenating these six features with `dist_features` gives `dist_scope` (11 features). Concatenating the post-final-norm residual vector $h_L(x) \in \mathbb{R}^d$, each attention head's direct logit push onto $v_{\text{in}}^*$ relative to the vocabulary mean $\bar{w}_U$,

$$\delta_{l,h}^*(x) = \bigl(W_O^{(l,h)} a_{l,h}(x)\bigr)^\top \bigl(W_U[v_{\text{in}}^*] - \bar{w}_U\bigr),$$

and `dist_scope` gives the combined scope classifier (`combined_scope`, $d + L H + 11$ features: 571 on Pythia-70m, 923 on GPT-2, and 1,243 on Qwen2.5-0.5B).

We standardise every feature vector on the corpus training split. We compare two predictor classes: a linear predictor $g_\theta(\tilde{\phi}) = \sigma(w^\top \tilde{\phi} + c)$ and a two-layer MLP predictor with GELU activations (Hendrycks & Gimpel, 2016),

$$g_\theta(\tilde{\phi}) = \sigma\!\Bigl(w_2^\top \, \mathrm{GELU}\bigl(W_1^\top \tilde{\phi} + b_1\bigr) + b_2\Bigr), \qquad W_1 \in \mathbb{R}^{F \times 32},$$

fitted deterministically (seed 16258) for 250 full-batch cosine-annealed Adam steps (initial learning rate 0.03), with weight decay $\lambda \in \{10^{-3}, 10^{-2}, 10^{-1}\}$ selected on corpus validation.

### Objectives, joint bonus-scale optimisation, and corpus calibration

All gates train strictly on the exact leakage-free `fineweb-edu` 80/20 split (revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, licence ODC-By, seed 16258, zero documents dropped) of our [previous study](../benefit-targeted-copy-gate/README.md). This split yields 13,611 / 3,471 (Pythia-70m), 13,689 / 3,510 (GPT-2), and 13,598 / 3,484 (Qwen2.5-0.5B) training and validation positions. We compare two benefit-targeted objectives:

1. **Missed-copy objective (`missed_copy`):** binary cross-entropy on the missed-copy label $y^{\mathrm{miss}} = \mathbf{1}[y \in S \land v_{\mathrm{top}} \neq y]$, where $v_{\mathrm{top}}$ is the greedy top-1 token under $s$. We select $C \in \{0.01, 0.1, 1.0\}$ (linear, L-BFGS) or $\lambda$ (MLP) by corpus-validation missed-copy AUROC.
2. **Shifted next-token cross-entropy objective (`shifted_nll`):** direct minimisation of the shifted NLL change relative to the frozen base model ($b_i = \hat{b}_0 \, g_\theta(\tilde{\phi}_i)$),

$$L_{\mathrm{NLL}}(\theta, \hat{b}_0) = \frac{1}{N} \sum_{i=1}^{N} \Bigl(\log\bigl(e^{b_i + A_i} + e^{B_i}\bigr) - \log\bigl(e^{A_i} + e^{B_i}\bigr) - b_i \, \mathbf{1}[y_i \in S_i]\Bigr) + R(\theta),$$

where $A_i = \log \sum_{v \in S_i} e^{s_i(v)}$, $B_i = \log \sum_{v \notin S_i} e^{s_i(v)}$, and $R(\theta)$ is the L2 penalty. Hyperparameters minimise corpus-validation shifted NLL change.

We cross predictor class and bonus-scale tuning into four families across `dist_scope` and `combined_scope` (plus the linear fixed-$b_0$ `dist_features` anchor, giving 18 arms per model):

- **Fixed linear (`linear_fixed`) and fixed MLP (`mlp_fixed`):** hold $\hat{b}_0 = b_0$ and select calibrated hard threshold $\tau^*$ maximising corpus-validation greedy net gain over the 24-point grid $\{0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, \dots, 1.00\}$ (ties break toward higher $\tau$).
- **Jointly scaled linear (`linear_joint`) and jointly scaled MLP (`mlp_joint`):** under `shifted_nll`, jointly optimise $\hat{b}_0 = \min(\mathrm{softplus}(\beta), 5.0)$ initialised at $b_0$ alongside $\theta$ through $L_{\mathrm{NLL}}(\theta, \hat{b}_0)$, then calibrate $\tau^*$ on corpus validation at $\hat{b}_0$. Under `missed_copy`, jointly choose $(\hat{b}_0, \tau^*)$ on corpus validation over the 6-point bonus-scale grid $\{0.25, 0.50, 0.75, 1.00, 1.50, 2.00\} \times b_0$ and all 24 thresholds (ties break toward smaller $\hat{b}_0$, then higher $\tau$).

Zero benchmark items enter training, hyperparameter selection, bonus-scale tuning, or threshold calibration.

### Benchmarks, controls, and measures

We evaluate every model on the exact four benchmark sets of our [confirmation study](../copy-bonus-confirmation/README.md). LAMBADA supplies held-out (4,122 items) and full (5,153 items) splits (`EleutherAI/lambada_openai`, revision `900124bf3b8235c6daf21033af9948b3f07346c4`, MIT licence, Paperno et al., 2016). Fresh WikiText-2 supplies 1,000 passages (`Salesforce/wikitext`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`, CC BY-SA 3.0, Merity et al., 2016). ARC-Easy supplies 2,376 multiple-choice questions (`allenai/ai2_arc`, revision `210d026faf9955653af8916fad021475a3f00453`, card header CC BY-SA 4.0, Clark et al., 2018). We compute exact corpus KL divergence on the same two 512-token corpus windows via

$$\mathrm{KL}\bigl(p \,\|\, p(\cdot \mid x, g, \hat{b}_0)\bigr) = \frac{1}{N} \sum_{i=1}^{N} \Bigl(\log\bigl(e^{b_i} p_i + 1 - p_i\bigr) - b_i \, p_i\Bigr), \qquad b_i = g(x_i) \, \hat{b}_0.$$

We pair every gate with a 100-seed rate-matched random-gate null (seeds 16258 to 16357) in hard mode and a mean-matched constant control in soft mode, both evaluated at that gate's exact bonus scale $\hat{b}_0$. We also record ungated ($g = 1$) and oracle ($g^* = \mathbf{1}[y \in S]$) trajectories across the full 6-point bonus-scale grid $\{0.25, 0.50, 0.75, 1.00, 1.50, 2.00\} \times b_0$.

## Do local-scope features and non-linear MLPs sharpen missed-copy discrimination?

Adding local-scope distance features and switching from a linear predictor to a two-layer GELU MLP consistently sharpens missed-copy discrimination across corpus validation and fresh WikiText-2 in all three models (Figure 1 and Table 1). Starting from the five-feature linear baseline (`linear_fixed:missed_copy:dist_features`), adding the six local-scope distance features raises corpus-validation missed-copy AUROC from 0.743 to 0.752 on Pythia-70m, 0.728 to 0.747 on GPT-2, and 0.791 to 0.795 on Qwen2.5-0.5B. Replacing the linear predictor with the two-layer MLP (`mlp_fixed:missed_copy:dist_scope`) delivers a much larger jump: corpus-validation missed-copy AUROC climbs by +0.048 to +0.052 over the baseline, reaching 0.795 on Pythia-70m, 0.776 on GPT-2, and 0.842 on Qwen2.5-0.5B.

![Missed-copy AUROC across corpus validation, LAMBADA, and WikiText-2](media/auroc_and_nll.svg)

**Figure 1.** Two-layer MLPs over local-scope features sharpen missed-copy AUROC on WikiText-2. Missed-copy AUROC on corpus validation (open square), held-out LAMBADA (open circle), and fresh WikiText-2 (filled circle) across five missed-copy gate architectures on Pythia-70m, GPT-2, and Qwen2.5-0.5B.

That non-linear improvement transfers cleanly to fresh WikiText-2 (Table 1). Under `mlp_fixed:missed_copy:dist_scope`, fresh WikiText-2 missed-copy AUROC rises from 0.630 to 0.665 on Pythia-70m (+0.035), from 0.684 to 0.741 on GPT-2 (+0.057), and from 0.695 to 0.761 on Qwen2.5-0.5B (+0.066). On held-out LAMBADA, `dist_scope` also raises linear missed-copy AUROC in every model (0.627 to 0.646, 0.683 to 0.689, and 0.733 to 0.747), and the MLP reaches 0.706 on GPT-2 and 0.738 on Qwen2.5-0.5B. By contrast, feeding the full high-dimensional combined scope classifier ($571$ to $1,243$ features) into the same 32-unit MLP degrades missed-copy AUROC below linear in every model. Corpus-validation AUROC falls from 0.715 to 0.657 on Pythia-70m, 0.728 to 0.689 on GPT-2, and 0.749 to 0.717 on Qwen2.5-0.5B, with matching drops on both benchmarks. Non-linear capacity helps on compact 11-feature uncertainty and prefix-geometry inputs, whereas it overfits high-dimensional frozen hidden states on 13,600 corpus positions.

| Model | Gate (`missed_copy`) | Params | Val $\Delta\mathrm{NLL}$ (nats) | Val miss AUROC | LAMBADA miss AUROC | WikiText-2 miss AUROC | Hard WT-2 | Soft WT-2 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | `linear_fixed:dist_features` | 6 | −0.00046 | 0.743 | 0.627 | 0.630 | 0 | −2 |
| Pythia-70m | `linear_fixed:dist_scope` | 12 | −0.00020 | 0.752 | 0.646 | 0.642 | 0 | −1 |
| Pythia-70m | `mlp_fixed:dist_scope` | 417 | −0.00016 | 0.795 | 0.640 | 0.665 | 0 | −3 |
| Pythia-70m | `linear_fixed:combined_scope` | 572 | −0.00085 | 0.715 | 0.611 | 0.602 | −1 | −2 |
| Pythia-70m | `mlp_fixed:combined_scope` | 18,337 | +0.00008 | 0.657 | 0.571 | 0.560 | −1 | −1 |
| GPT-2 | `linear_fixed:dist_features` | 6 | −0.00341 | 0.728 | 0.683 | 0.684 | −1 | 0 |
| GPT-2 | `linear_fixed:dist_scope` | 12 | −0.00354 | 0.747 | 0.689 | 0.701 | +1 | +3 |
| GPT-2 | `mlp_fixed:dist_scope` | 417 | −0.00433 | 0.776 | 0.706 | 0.741 | −1 | 0 |
| GPT-2 | `linear_fixed:combined_scope` | 924 | −0.00664 | 0.728 | 0.595 | 0.616 | −2 | −1 |
| GPT-2 | `mlp_fixed:combined_scope` | 29,601 | −0.00639 | 0.689 | 0.542 | 0.567 | −2 | 0 |
| Qwen2.5-0.5B | `linear_fixed:dist_features` | 6 | +0.00116 | 0.791 | 0.733 | 0.695 | 0 | −5 |
| Qwen2.5-0.5B | `linear_fixed:dist_scope` | 12 | +0.00108 | 0.795 | 0.747 | 0.713 | 0 | −5 |
| Qwen2.5-0.5B | `mlp_fixed:dist_scope` | 417 | +0.00122 | 0.842 | 0.738 | 0.761 | 0 | −5 |
| Qwen2.5-0.5B | `linear_fixed:combined_scope` | 1,244 | +0.00106 | 0.749 | 0.632 | 0.667 | −1 | −4 |
| Qwen2.5-0.5B | `mlp_fixed:combined_scope` | 39,841 | +0.00106 | 0.717 | 0.615 | 0.623 | 0 | −4 |

**Table 1.** Missed-copy AUROC, corpus-validation shifted NLL change, and fresh WikiText-2 net gain across linear and two-layer MLP missed-copy gates at fixed $b_0$. Non-linear MLPs on `dist_scope` lift WikiText-2 missed-copy AUROC to 0.665, 0.741, and 0.761, yet leave hard and soft WikiText-2 net gain at or below 0.

Inspecting the fitted standardised weights of `linear_fixed:dist_scope` reveals what prefix geometry adds. Under `missed_copy`, all three models put positive weight on local-window prefix mass (+0.15 to +0.24) and negative weight on leading-token concentration (−0.21 to −0.37). The gate therefore opens when probability mass sits in the recent 16-token window without already concentrating on the leading prefix token. Under `shifted_nll`, adding local-scope distance features flips Qwen2.5-0.5B's corpus-validation shifted NLL change negative for the first time (−0.00010 nats for `linear_fixed:shifted_nll:dist_scope` and −0.00111 nats for `linear_joint:shifted_nll:dist_scope`, against +0.00032 for `dist_features` and +0.01810 ungated). It also deepens GPT-2's corpus-validation shifted NLL change from −0.01384 to −0.01541 nats (and −0.02473 with joint bonus-scale tuning).

## Do non-linear or jointly tuned gates break past +2 on fresh WikiText-2?

Across all 54 calibrated hard gates (18 configurations across three models), **zero** break past +1 net gain on fresh WikiText-2 (Figure 2 and Table 2). Calibrated hard WikiText-2 net gain spans −5 to +1, with only two positive entries in the entire matrix (GPT-2 `linear_fixed:missed_copy:dist_scope` and `linear_joint:missed_copy:dist_scope`, which share $\hat{b}_0 = b_0$ and both land at +1 alongside +53 LAMBADA net gain against +18.0 random-gate null). Notably, `mlp_fixed:missed_copy:dist_scope`—despite achieving the highest WikiText-2 missed-copy AUROC in every model (0.665, 0.741, and 0.761)—finishes at 0, −1, and 0 in calibrated hard mode and −3, 0, and −5 in soft mode.

![Soft LAMBADA lift over mean-matched constant controls and fresh WikiText-2 net gain across 10 gate arms](media/wikitext_and_lambada.svg)

**Figure 2.** No hard gate exceeds +1 on WikiText-2, while soft scope gates reach +3 on GPT-2. Top row: soft held-out LAMBADA net gain minus mean-matched constant control. Bottom row: fresh WikiText-2 net gain in soft (filled circle) and calibrated hard (open square) modes against the +2 linear ceiling (solid), ungated (dashed), and oracle (dotted) controls.

The only breaks past +2 occur through **local-scope distance features**, not non-linear MLPs or joint bonus-scale tuning, and remain confined to one model per mode:

- **Soft mode on GPT-2 (+3):** Adding the six local-scope distance features lifts `linear_fixed:missed_copy:dist_scope` from 0 to +3 on fresh WikiText-2. Soft LAMBADA net gain also rises from +28 to +33 (against +21 mean-matched constant control, KL divergence 0.0023 nats, soft ARC-Easy −2, hard ARC-Easy +3). Likewise, `linear_fixed:shifted_nll:dist_scope` climbs from −1 to +3 on WikiText-2 while keeping +74 soft LAMBADA net gain (against +58 mean-matched constant control, KL divergence 0.0106 nats). The non-linear `mlp_fixed:shifted_nll:dist_scope` matches that exact +3 (+74 LAMBADA, KL divergence 0.0106 nats) without improving upon the linear `dist_scope` gate.
- **Post-hoc threshold sweeps on Pythia-70m (+3 to +4):** Sweeping all 24 thresholds on `dist_scope` under `shifted_nll` reaches +4 on fresh WikiText-2 for both `linear_fixed:shifted_nll:dist_scope` (+8 copyable / −4 non-copyable at $\tau = 0.04$, LAMBADA +95) and `mlp_fixed:shifted_nll:dist_scope` (+8/−4 at $\tau = 0.20$, LAMBADA +93). On `combined_scope`, `linear_fixed:shifted_nll:combined_scope` reaches +3 (+8/−5 at $\tau = 0.20$, LAMBADA +91). Corpus-validation calibration does not select those low thresholds, closing both `dist_scope` gates at $\tau^* = 1.00$ (0 on WikiText-2) and placing `combined_scope` at −1.
- **Qwen2.5-0.5B (ceiling 0 to +1):** Across all 18 arms on Qwen2.5-0.5B, zero calibrated hard gates exceed 0 (range −2 to 0) and zero soft gates exceed 0 (range −19 to 0). Only one gate reaches +1 across all 24 thresholds (`linear_fixed:shifted_nll:dist_scope` at $\tau = 0.45$). Even so, `linear_fixed:shifted_nll:dist_scope` more than doubles soft LAMBADA net gain over `dist_features` (+40 against +18 mean-matched constant control, versus +18 against +10) at KL divergence 0.0010 nats and WikiText-2 −1.

| Model | Gate | $\hat{b}_0 / b_0$ | Hard $\tau^*$ | Hard LAM (null) | Hard WT-2 | Best WT-2@$\tau$ | Soft LAM (const) | Soft WT-2 | Soft KL (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | Ungated / Oracle ($b_0$) | 1.00× | — | +94 / +102 | 0 / +9 | — | — | — | 0.0236 / 0.0065 |
| Pythia-70m | `linear_fixed:missed_copy:dist_scope` | 1.00× | 0.55 | 0 (0.0) | 0 | +2@0.15 | +30 (+21) | −1 | 0.0027 |
| Pythia-70m | `mlp_fixed:missed_copy:dist_scope` | 1.00× | 0.30 | +3 (+9.0) | 0 | +1@0.35 | +21 (+19) | −3 | 0.0013 |
| Pythia-70m | `linear_fixed:shifted_nll:dist_scope` | 1.00× | 1.00 | 0 (0.0) | 0 | +4@0.04 | +65 (+41) | −1 | 0.0067 |
| Pythia-70m | `mlp_fixed:shifted_nll:dist_scope` | 1.00× | 1.00 | 0 (0.0) | 0 | +4@0.20 | +56 (+41) | −1 | 0.0063 |
| Pythia-70m | `linear_joint:shifted_nll:dist_scope` | 1.32× | 1.00 | 0 (0.0) | 0 | +1@0.04 | +79 (+48) | −2 | 0.0093 |
| Pythia-70m | `mlp_joint:shifted_nll:dist_scope` | 1.74× | 0.45 | +63 (+28.0) | −5 | 0@0.70 | +70 (+48) | −1 | 0.0101 |
| GPT-2 | Ungated / Oracle ($b_0$) | 1.00× | — | +98 / +112 | −2 / +10 | — | — | — | 0.0215 / 0.0059 |
| GPT-2 | `linear_fixed:missed_copy:dist_scope` | 1.00× | 0.25 | +53 (+18.0) | +1 | +1@0.25 | +33 (+21) | +3 | 0.0023 |
| GPT-2 | `mlp_fixed:missed_copy:dist_scope` | 1.00× | 0.25 | +35 (+15.0) | −1 | 0@0.50 | +29 (+19) | 0 | 0.0007 |
| GPT-2 | `linear_fixed:shifted_nll:dist_scope` | 1.00× | 0.25 | +97 (+74.0) | −2 | +2@0.40 | +74 (+58) | +3 | 0.0106 |
| GPT-2 | `mlp_fixed:shifted_nll:dist_scope` | 1.00× | 0.30 | +95 (+72.0) | −1 | +2@0.40 | +74 (+58) | +3 | 0.0106 |
| GPT-2 | `linear_joint:shifted_nll:dist_scope` | 8.14× | 0.80 | 0 (+1.0) | 0 | 0@0.50 | +124 (+85) | +1 | 0.0448 |
| GPT-2 | `mlp_joint:shifted_nll:dist_scope` | 4.85× | 0.50 | +8 (+5.5) | −1 | 0@0.65 | +108 (+80) | +2 | 0.0324 |
| Qwen2.5-0.5B | Ungated / Oracle ($b_0$) | 1.00× | — | +58 / +103 | −14 / +5 | — | — | — | 0.0176 / 0.0049 |
| Qwen2.5-0.5B | `linear_fixed:missed_copy:dist_scope` | 1.00× | 1.00 | 0 (0.0) | 0 | 0@0.75 | +28 (+10) | −5 | 0.0020 |
| Qwen2.5-0.5B | `mlp_fixed:missed_copy:dist_scope` | 1.00× | 1.00 | 0 (0.0) | 0 | 0@0.60 | +26 (+14) | −5 | 0.0016 |
| Qwen2.5-0.5B | `linear_fixed:shifted_nll:dist_scope` | 1.00× | 0.90 | 0 (0.0) | 0 | +1@0.45 | +40 (+18) | −1 | 0.0010 |
| Qwen2.5-0.5B | `mlp_fixed:shifted_nll:dist_scope` | 1.00× | 1.00 | 0 (0.0) | 0 | 0@0.25 | +21 (+15) | −2 | 0.0005 |
| Qwen2.5-0.5B | `linear_joint:shifted_nll:dist_scope` | 8.38× | 1.00 | 0 (0.0) | 0 | 0@0.08 | +11 (+2) | −1 | 0.0005 |
| Qwen2.5-0.5B | `mlp_joint:missed_copy:dist_scope` | 0.25× | 0.60 | +2 (0.0) | 0 | 0@0.60 | +4 (+2) | −1 | 0.0001 |

**Table 2.** Held-out LAMBADA (LAM) and fresh WikiText-2 (WT-2) net gains across representative local-scope, non-linear, and jointly tuned arms. No calibrated hard gate exceeds +1 on fresh WikiText-2. Soft local-scope gates reach +3 on GPT-2 and post-hoc sweeps reach +4 on Pythia-70m, while Qwen2.5-0.5B remains at or below +1.

On held-out LAMBADA, linear fixed-scale gates remain the most reliable winners against matched controls. Across the 18 `linear_fixed` gates, 11 of 14 active calibrated hard gates strictly beat their random-gate null (3 tie at 0, 0 lose), and 17 of 18 soft gates beat their mean-matched constant control. Non-linear and jointly scaled arms are less consistent in hard mode. Specifically, `mlp_fixed` wins 3 of 7 active hard gates (2 tie, 2 lose, including Pythia-70m `mlp_fixed:missed_copy:dist_scope` at +3 against +9.0 null), `linear_joint` wins 6 of 8 (1 ties, 1 loses), and `mlp_joint` wins 5 of 8 (2 tie, 1 loses). On ARC-Easy, fixed `dist_scope` hard gates stay within −4 to +4 (matching or improving upon the −7 to 0 ungated range).

## Why does joint scale optimisation fail to unlock the WikiText-2 oracle ceiling?

The six-point bonus-scale control grid reveals a sharp geometric asymmetry that blocks joint bonus-scale optimisation on fresh WikiText-2 (Figure 3 and Table 3). As the uniform copy bonus scales from $0.25\times b_0$ to $2.00\times b_0$, the **oracle ceiling** on fresh WikiText-2 saturates rapidly. Pythia-70m rises from +2 ($0.25\times$) to +9 ($1.00\times$) and plateaus at +10 ($1.50\times$ and $2.00\times$). GPT-2 moves from +3 to +10 and edges to +11 and +13, while Qwen2.5-0.5B moves from +2 to +5 and reaches +8 and +9. Over that same interval, **ungated non-copyable losses** multiply sharply: Pythia-70m non-copyable losses triple from 9 ($1.00\times$) to 28 ($2.00\times$), GPT-2 losses grow from 12 to 28, and Qwen2.5-0.5B losses double from 19 to 39.

![Animated threshold sweep alongside oracle and ungated bonus-scale curves](media/scale_and_pareto.svg)

**Figure 3.** Bonus-scale sweeps saturate the WikiText-2 oracle while plunging ungated prose negative. Curves plot WikiText-2 net gain against held-out LAMBADA net gain across 24 thresholds $\tau = 0.00$ to $1.00$ for `dist_scope` linear shifted next-token cross-entropy (solid), MLP shifted next-token cross-entropy (dashed), and MLP missed-copy (dotted) gates. Oracle (squares) and ungated (thin) bonus-scale curves span $0.25\times$ to $2.00\times b_0$.

Continuous joint optimisation under `shifted_nll` exposes a second failure mode: **scale–gate trade-off inflation**. Because $b_i = \hat{b}_0 \, g_\theta(\tilde{\phi}_i)$ is a product, L-BFGS and Adam can lower corpus-train cross-entropy by driving $\hat{b}_0$ up toward the 5.0 cap ($4.85\times$ to $8.38\times b_0$ in 8 of 12 `shifted_nll` joint arms) while shrinking $g_\theta$ on ordinary tokens. On compact `dist_scope` features in soft mode, that trade-off yields a striking LAMBADA surprise on GPT-2. There `linear_joint:shifted_nll:dist_scope` ($\hat{b}_0 = 5.00$, $8.14\times b_0$) reaches **+124** soft LAMBADA net gain (against +85 mean-matched constant control and +98 fixed-$b_0$ ungated) while holding fresh WikiText-2 at +1 (KL divergence 0.0448 nats). Likewise, `mlp_joint:shifted_nll:dist_scope` ($\hat{b}_0 = 2.98$, $4.85\times b_0$) reaches **+108** (against +80 mean-matched constant control) with WikiText-2 +2 (KL divergence 0.0324 nats). On high-dimensional `combined_scope`, however, the same scale inflation overfits severely: soft WikiText-2 collapses to −10 and −17 on GPT-2 and −18 and −19 on Qwen2.5-0.5B, with KL divergence spiking to 0.1168 and 0.2855 nats. In hard mode, an inflated $\hat{b}_0$ makes every open position risky, so corpus calibration shuts the gate ($\tau^* = 0.80$ to $1.00$) or drops to −5 on WikiText-2. Conversely, the discrete 2D joint grid for `missed_copy` shrinks $\hat{b}_0$ to $0.25\times$–$0.50\times b_0$ on Pythia-70m `linear_joint:missed_copy:dist_scope` and all four Qwen2.5-0.5B `missed_copy` joint arms (while Pythia-70m `mlp_joint:missed_copy:dist_scope` stays at $1.00\times b_0$). That shrinkage keeps calibrated hard WikiText-2 net gain at −2 to 0 and KL divergence at 0.0001 to 0.0008 nats (soft WikiText-2 −5 to 0). However, it shrinks the oracle ceiling itself to +2–+3 and sacrifices LAMBADA gains (+4 to +17 soft).

| Model | Bonus scale | $b$ | Ungated LAM | Oracle LAM | Ungated WT-2 (cp / nc) | Oracle WT-2 | Ungated KL (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | 0.25× | 0.161 | +29 | +31 | −1 (+2 / −3) | +2 | 0.0015 |
| Pythia-70m | 0.50× | 0.322 | +49 | +54 | −2 (+3 / −5) | +3 | 0.0059 |
| Pythia-70m | 1.00× | 0.644 | +94 | +102 | 0 (+9 / −9) | +9 | 0.0236 |
| Pythia-70m | 1.50× | 0.967 | +125 | +136 | −9 (+10 / −19) | +10 | 0.0530 |
| Pythia-70m | 2.00× | 1.289 | +145 | +162 | −18 (+10 / −28) | +10 | 0.0935 |
| GPT-2 | 0.25× | 0.154 | +32 | +36 | 0 (+3 / −3) | +3 | 0.0013 |
| GPT-2 | 0.50× | 0.307 | +57 | +64 | +2 (+8 / −6) | +8 | 0.0054 |
| GPT-2 | 1.00× | 0.614 | +98 | +112 | −2 (+10 / −12) | +10 | 0.0215 |
| GPT-2 | 1.50× | 0.922 | +134 | +155 | −10 (+11 / −21) | +11 | 0.0483 |
| GPT-2 | 2.00× | 1.229 | +157 | +186 | −16 (+12 / −28) | +13 | 0.0855 |
| Qwen2.5-0.5B | 0.25× | 0.149 | +37 | +41 | −4 (+2 / −6) | +2 | 0.0011 |
| Qwen2.5-0.5B | 0.50× | 0.298 | +45 | +65 | −8 (+3 / −11) | +3 | 0.0044 |
| Qwen2.5-0.5B | 1.00× | 0.597 | +58 | +103 | −14 (+5 / −19) | +5 | 0.0176 |
| Qwen2.5-0.5B | 1.50× | 0.895 | +69 | +146 | −23 (+8 / −31) | +8 | 0.0395 |
| Qwen2.5-0.5B | 2.00× | 1.193 | +74 | +176 | −31 (+8 / −39) | +9 | 0.0699 |

**Table 3.** Ungated and oracle trajectories across bonus scales $0.25\times$ to $2.00\times b_0$, showing copyable (cp) and non-copyable (nc) fresh WikiText-2 net gains. Increasing the bonus scale past $1.00\times b_0$ barely raises the WikiText-2 oracle ceiling while rapidly multiplying non-copyable losses.

## Discussion

Together with our [context-gated copy-bonus](../context-gated-copy-bonus/README.md) and [benefit-targeted copy-gate](../benefit-targeted-copy-gate/README.md) studies, these experiments resolve whether more expressive gating over frozen states can solve ordinary prose. The answer is negative for calibrated hard gates and marginal at best (+3 soft on GPT-2) for soft gates. Even when a two-layer MLP over `dist_scope` boosts fresh WikiText-2 missed-copy AUROC to 0.741 on GPT-2 and 0.761 on Qwen2.5-0.5B, the base-rate math dominates. Only 5 to 10 of 1,000 WikiText-2 passages are recoverable missed copies inside the flip band, whereas roughly 740 are non-copyable. At a ~100:1 negative-to-recoverable ratio, a 0.76 AUROC classifier still opens on roughly one non-copyable error for every missed copy it recovers.

Comparing the three interventions isolates what helps and what hurts. Compact **`dist_scope`** (11 features combining frozen-distribution and local-scope distance features) is the only consistent win. It improves missed-copy AUROC in every model and flips Qwen2.5-0.5B's corpus-validation shifted NLL change negative for the first time (−0.00010 nats). It also lifts GPT-2 soft WikiText-2 to +3 while preserving +33 to +74 LAMBADA gains, and pushes Pythia-70m's post-hoc sweep ceiling to +4. **Non-linear MLPs** improve ranking on 11 features yet add no WikiText-2 net gain over linear `dist_scope`, and overfit on high-dimensional `combined_scope`. **Joint bonus-scale optimisation** helps soft LAMBADA on GPT-2 (+124 at $8.14\times b_0$) when paired with compact `dist_scope` features, yet destabilises high-dimensional gates (KL divergence up to 0.2855 nats) and cannot escape the saturating WikiText-2 oracle curve.

These findings sharpen the contrast with pointer sentinel mixture models (Merity et al., 2016) and nearest-neighbour language models (Khandelwal et al., 2019). Pointer sentinel models succeed on WikiText-2 by training the base network jointly with a **token-specific** pointer distribution over individual prefix positions, whereas nearest-neighbour language models succeed on WikiText-103 by interpolating a token-specific retrieval distribution over a training-corpus datastore. Neither method adds a uniform copy bonus to the entire prefix set $S$ at once, which forces every context gate to gamble on all $|S|$ prefix tokens simultaneously, including frequent function words that outscore non-copyable targets. Moving past the +2–+3 WikiText-2 barrier therefore points away from richer scalar context gates and toward **per-token** or attention-weighted copy bonuses that boost only the specific prefix token supported by local induction circuits (Olsson et al., 2022).

## Limitations

- **Single corpus and fixed training size:** Every gate trains on the same 500 `fineweb-edu` documents (~13,600 positions per model). Larger multi-domain corpora could reduce overfitting on high-dimensional `combined_scope` MLPs, though they cannot change the sub-1% WikiText-2 recoverable base rate.
- **Single MLP width and uniform prefix copy bonus:** We test a 32-unit two-layer GELU MLP scaling a uniform copy bonus across all prefix tokens $S$. Token-specific or recency-weighted shifts over individual prefix tokens remain untested.
- **Small model scale and WikiText-2 sample size:** We evaluate three models up to 0.5B parameters on 1,000 fresh WikiText-2 passages, where single-item swings represent 10% to 20% of the +5 to +10 oracle ceiling.

## Conclusion

Neither two-layer non-linear MLPs nor joint bonus-scale optimisation breaks calibrated hard gates past +1 net gain on fresh WikiText-2 across Pythia-70m, GPT-2, and Qwen2.5-0.5B (range −5 to +1 across 54 gates). Although non-linear MLPs over `dist_scope` raise fresh WikiText-2 missed-copy AUROC to 0.665, 0.741, and 0.761, only local-scope distance features nudge soft GPT-2 WikiText-2 to +3 (and Pythia-70m post-hoc sweeps to +4), while Qwen2.5-0.5B stays at or below +1. Because raising the bonus scale saturates the WikiText-2 oracle while tripling non-copyable losses, overcoming ordinary prose's 3:1 non-copyable majority requires token-selective copy mechanisms rather than richer scalar context gates on frozen states.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. Proceedings of the 40th International Conference on Machine Learning. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). *Think you have solved question answering? Try ARC, the AI2 Reasoning Challenge*. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457).
- Hendrycks, D., & Gimpel, K. (2016). *Gaussian error linear units (GELUs)*. [arXiv:1606.08415](https://arxiv.org/abs/1606.08415).
- Khandelwal, U., Levy, O., Jurafsky, D., Zettlemoyer, L., & Lewis, M. (2019). *Generalization through memorization: Nearest neighbor language models*. International Conference on Learning Representations (ICLR 2020). [arXiv:1911.00172](https://arxiv.org/abs/1911.00172).
- McDougall, C., Conmy, A., Rushing, C., McGrath, T., & Nanda, N. (2023). *Copy suppression: Comprehensively understanding an attention head*. [arXiv:2310.04625](https://arxiv.org/abs/2310.04625).
- Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2016). *Pointer sentinel mixture models*. International Conference on Learning Representations (ICLR 2017). [arXiv:1609.07843](https://arxiv.org/abs/1609.07843).
- Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., Drain, D., Ganguli, D., Hatfield-Dodds, Z., Hernandez, D., Johnston, S., Jones, A., Kernion, J., Lovitt, L., . . . Kaplan, J. (2022). *In-context learning and induction heads*. Transformer Circuits Thread. [arXiv:2209.11895](https://arxiv.org/abs/2209.11895).
- Paperno, D., Kruszewski, G., Lazaridou, A., Pham, Q. N., Bernardi, R., Pezzelle, S., Baroni, M., Boleda, G., & Fernández, R. (2016). *The LAMBADA dataset: Word prediction requiring a broad discourse context*. Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics. [arXiv:1606.06031](https://arxiv.org/abs/1606.06031).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. OpenAI technical report. [https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Yang, A., Yang, B., Hui, B., Zheng, B., Yu, B., Zhou, C., Li, C., Li, C., Liu, D., Huang, F., Dong, G., Wei, H., Lin, H., Tang, J., Wang, J., Yang, J., Tu, J., Zhang, J., Ma, J., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### Reproduce

We produced all 1,614 result rows in `papers/nonlinear-joint-copy-gate/results.jsonl` and all three figures on Apple MPS in 32-bit precision with zero benchmark tuning (split, MLP init, and random-gate null base seed 16258):

```bash
uv run python -m scripts.copy_bonus_nonlinear \
  --out papers/nonlinear-joint-copy-gate/results.jsonl \
  --corpus corpus.jsonl \
  --device mps
uv run python scripts/paper_figures.py
```

Antigravity (Claude / Gemini agentic workflow) ran the analysis, writing, and independent reviews under the maintainer's protocol. We list no model or agent as an author.
