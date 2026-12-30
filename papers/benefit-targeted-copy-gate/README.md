# Benefit-targeted copy-bonus gates beat random gating on LAMBADA, yet leave WikiText-2 near zero

Can replacing a raw copyability target with a benefit-targeted training objective allow a frozen transformer's context gate to beat random gating on LAMBADA while turning fresh WikiText-2 net gain positive? Earlier corpus-trained copyability classifiers separated repeated from unrepeated tokens yet lost to rate-matched random gates on LAMBADA because they fired highest on easy copies the frozen model already predicted at rank 1. Here we compare three corpus-only objectives across four feature sets on Pythia-70m, GPT-2, and Qwen2.5-0.5B: raw copyability, missed-copy classification, and direct next-token cross-entropy through frozen shifted logits. We compare every gate against ungated, oracle, 100-seed rate-matched random-gate, and mean-matched constant controls with zero benchmark tuning. We found that benefit targeting completely reverses the LAMBADA ordering. Across all three models, 17 of 18 active calibrated hard gates strictly beat their rate-matched random-gate null on held-out LAMBADA (1 ties at 0, 0 lose, against 0 of 12 for copyability). In soft mode, 17 of 24 gates beat their mean-matched constant control (0 of 12 for copyability). However, fresh WikiText-2 net gain stays between −5 and +2 across all calibrated benefit-targeted gates and never exceeds +2 across any of 24 thresholds, far below the +5 to +10 oracle ceiling. Linear benefit-targeted gates therefore resolve easy-copy miscalibration on copy-rich text but cannot overcome the 3:1 non-copyable majority of ordinary prose.

**Status:** Published 2026-12-30. Changes since are in the addenda at the end.

## Introduction

An unconditional copy bonus adds a single scalar to the logits of all distinct tokens already present in a prefix, recovering repeated words that a frozen language model misses. Across Pythia-70m, GPT-2, and Qwen2.5-0.5B, this one-parameter rule adds +94, +98, and +58 net gain on held-out LAMBADA while keeping ARC-Easy within −7 to 0, as established in our [confirmation study](../copy-bonus-confirmation/README.md). Here a gain is a previously wrong item that becomes right under the gated bonus, a loss is the reverse, and net gain is gains less losses. On 1,000 fresh WikiText-2 passages, however, the same scalar finishes at 0, −2, and −14 net gain. A copyable item has its first target token in the prefix, all other items are non-copyable, and 74% of WikiText-2 endings are non-copyable. Losses on those non-copyable endings erase the +5 to +10 gains on copyable endings.

In our [context-gated copy-bonus study](../context-gated-copy-bonus/README.md), we tested whether lightweight corpus-trained context gates—scalar multipliers $g(x) \in [0, 1]$ trained to predict whether the next token repeats a prefix token—could keep LAMBADA gains while avoiding WikiText-2 losses. A hard gate applies $g(x) = \mathbf{1}[g_\theta(\phi(x)) \ge \tau]$ at a scalar threshold $\tau \in [0, 1]$, whereas a soft gate applies $g(x) = g_\theta(\phi(x))$ continuously. Although those copyability classifiers achieved strong discrimination (corpus AUROC 0.715 to 0.921, benchmark AUROC 0.546 to 0.846), 11 of 12 corpus-calibrated hard gates scored strictly below a rate-matched random-gate null on held-out LAMBADA. Here a random-gate null draws 100 independent Bernoulli masks whose open probability matches a hard gate's exact benchmark open rate (the share of items with $g_\theta(\phi(x)) \ge \tau$). Copyability classifiers assign their highest scores to easy copies that the frozen model already predicts at rank 1. Raising $\tau$ therefore closes the gate on uncertain missed copies—positions whose true next token appears in the prefix yet misses the frozen model's greedy top-1 prediction—where the copy bonus creates gains.

That failure mechanism suggests a direct remedy: train the context gate to predict *where the copy bonus helps* rather than *where copying occurs*. Two natural corpus-only objectives implement benefit targeting without changing any model weight. The first trains a binary classifier on missed-copy labels. The second trains a soft gate directly through next-token cross-entropy on the frozen shifted logits. That objective weights each position by how much the copy bonus lowers or raises negative log-likelihood.

This study tests both benefit-targeted objectives against raw copyability across four feature sets and three frozen transformers, contributing to [question 2](../../docs/research-questions.md). Our contributions are:

- A symmetric $3 \times 4$ zero-benchmark-tuning comparison of three objectives (raw copyability, missed-copy classification, and shifted next-token cross-entropy) across four feature sets on Pythia-70m, GPT-2, and Qwen2.5-0.5B.
- A controlled evaluation pairing every calibrated hard gate with a 100-seed rate-matched random-gate null and every soft gate with a mean-matched constant control across held-out LAMBADA, fresh WikiText-2, ARC-Easy, and corpus distribution shift. Here a mean-matched constant control applies the uniform scalar $\bar{g}_B b_0$, where $\bar{g}_B$ is that soft gate's mean probability on benchmark $B$.
- A missed-copy AUROC, feature-weight, and 24-threshold Pareto analysis showing why benefit targeting flips LAMBADA from 0/12 to 17/18 active hard-gate wins (gates with non-zero LAMBADA open rate) yet still leaves fresh WikiText-2 near zero.

## Related work

Our [initial copy-bonus study](../copy-bonus/README.md) and [three-model confirmation](../copy-bonus-confirmation/README.md) showed that adding one copy bonus to prefix tokens recovers missed copies on Pythia-70m (Biderman et al., 2023), GPT-2 (Radford et al., 2019), and Qwen2.5-0.5B (Yang et al., 2024). That fixed scalar mirrors the fixed retrieval interpolation weight of nearest-neighbour language models (Khandelwal et al., 2019). Our [context-gated copy-bonus study](../context-gated-copy-bonus/README.md) then showed that gating on raw copyability loses to rate-matched random-gate nulls on LAMBADA. High base prefix probability mass ($p(S) = \sum_{v \in S} p(v)$) identifies already-right copies rather than uncertain missed copies.

Pointer sentinel mixture models (Merity et al., 2016) avoid the raw copyability trap by training their scalar sentinel gate $g \in [0, 1]$ jointly through next-token cross-entropy. That end-to-end training reduces WikiText-2 test perplexity from 96.3 (the strongest variational LSTM baseline in Table 3 of Merity et al., 2016) to 80.8. Our shifted next-token cross-entropy objective transfers that exact cross-entropy-driven gate training to frozen pretrained transformers while holding every model weight fixed. We also add the ungated, mean-matched constant control, and random-gate null absent from Merity et al. (2016).

At the mechanistic level, Olsson et al. (2022) identified induction heads that attend to repeated prefixes and promote the following token. McDougall et al. (2023) identified late copy-suppression heads in GPT-2 that write negative logits onto predicted prefix tokens to calibrate confidence. Khandelwal et al. (2019) found that the final layer's feedforward input after layer norm outperformed earlier sub-layers and the final model output as a retrieval key (16.06 against 17.07 perplexity). For direct comparability with our previous study, we evaluate the post-final-norm residual state alongside attention-head contributions to the leading prefix token and frozen output-distribution features. All evaluations use the exact benchmark splits of our earlier studies: LAMBADA (Paperno et al., 2016), WikiText-2 (Merity et al., 2016), and ARC-Easy (Clark et al., 2018).

## Method

We evaluate Pythia-70m (Biderman et al., 2023), GPT-2 (Radford et al., 2019), and Qwen2.5-0.5B (Yang et al., 2024) in 32-bit precision on Apple MPS using zero-padding same-length batches.

### Gated logits and three corpus-only objectives

At a prediction position with prefix $x$, base logits $s(v)$ over vocabulary $V$, and distinct prefix token set $S \subseteq V$, a copy bonus shifts every token in $S$ by a fixed scalar $b_0$. A context gate $g_\theta(x) \in [0, 1]$ scales that shift:

$$s'(v, x) = s(v) + g_\theta(x) \, b_0 \cdot \mathbf{1}[v \in S], \qquad p(v \mid x, g_\theta) = \frac{\exp(s'(v, x))}{\sum_{u \in V} \exp(s'(u, x))}.$$

We keep each model's exact missed-set base bonus $b_0$ from our [confirmation study](../copy-bonus-confirmation/README.md): $b_0 = 0.6444$ for Pythia-70m, $0.6144$ for GPT-2, and $0.5966$ for Qwen2.5-0.5B. Every gate uses a standardised linear predictor $g_\theta(\phi) = \sigma(w^\top \tilde{\phi} + c)$, where $\tilde{\phi}$ standardises feature vector $\phi$ on the corpus training split.

All gates train strictly on leakage-free passages from the explain corpus (`HuggingFaceFW/fineweb-edu`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, licence ODC-By). We use the exact 80/20 split (seed 16258, zero documents dropped) and position sampling ($12, 16, \dots, 60$ across up to three 64-token windows per document) of our [previous study](../context-gated-copy-bonus/README.md). This produces 13,611 / 3,471 (Pythia-70m), 13,689 / 3,510 (GPT-2), and 13,598 / 3,484 (Qwen2.5-0.5B) training and validation positions. Copyable targets account for 28.3% to 31.4% of corpus positions, whereas missed copies account for only 9.0% to 11.9%.

We compare three L2-regularised objectives fitted with deterministic 64-bit L-BFGS:

1. **Copyability objective (`copyability`):** binary cross-entropy on $\mathbf{1}[y \in S]$, with inverse regularisation $C \in \{0.01, 0.1, 1.0\}$ selected by corpus-validation copyability AUROC.
2. **Missed-copy objective (`missed_copy`):** binary cross-entropy on the missed-copy label,

$$y^{\mathrm{miss}} = \mathbf{1}\bigl[y \in S \land v_{\mathrm{top}} \neq y\bigr],$$

where $v_{\mathrm{top}}$ is the greedy top-1 token under $s$, with $C \in \{0.01, 0.1, 1.0\}$ selected by corpus-validation missed-copy AUROC.
3. **Shifted next-token cross-entropy objective (`shifted_nll`):** direct minimisation of the shifted NLL change relative to the frozen base model ($b_i = g_\theta(\phi_i) b_0$),

$$L_{\mathrm{NLL}}(w, c) = \frac{1}{N} \sum_{i=1}^{N} \Bigl(\log\bigl(e^{b_i + A_i} + e^{B_i}\bigr) - \log\bigl(e^{A_i} + e^{B_i}\bigr) - b_i \, \mathbf{1}[y_i \in S_i]\Bigr) + \frac{\|w\|_2^2}{2 C N},$$

where $A_i = \log \sum_{v \in S_i} e^{s_i(v)}$ and $B_i = \log \sum_{v \notin S_i} e^{s_i(v)}$. Its exact per-position gradient with respect to $b_i$ is $p(S_i \mid x_i, b_i) - \mathbf{1}[y_i \in S_i]$. That gradient shrinks toward zero on easy copies where $p(S_i) \approx 1$ and remains large on uncertain missed copies. We select $C \in \{0.01, 0.1, 1.0\}$ by minimum corpus-validation shifted NLL change.

### Four feature sets and corpus-only threshold calibration

Because base prefix probability mass alone is monotonic in model confidence and cannot isolate uncertain copies, we replace the single scalar feature of our previous study with five label-free frozen-distribution features. Let $p(S) = \sum_{v \in S} p(v)$ be base prefix probability mass, $H(p) = -\sum_{v \in V} p(v) \log p(v)$ base entropy, $p_{\max} = \max_{v \in V} p(v)$ top-1 probability, and $\Delta_{\mathrm{io}} = \max_{v \in S} s(v) - \max_{v \notin S} s(v)$ the prefix-outside margin. A scalar bonus $b_0$ can flip the greedy top-1 token only inside the flip band $-b_0 < \Delta_{\mathrm{io}} \le 0$. We evaluate four feature sets under every objective:

- **Distribution features (`dist_features`, 6 parameters):** $[\mathrm{logit}(p(S)), H(p), p_{\max}, \Delta_{\mathrm{io}}, \mathbf{1}[-b_0 < \Delta_{\mathrm{io}} \le 0]]$.
- **Hidden classifier (`hidden_probe`, $d + 1$ parameters):** the post-final-norm residual vector $h_L(x) \in \mathbb{R}^d$.
- **Head classifier (`head_probe`, $L H + 1$ parameters):** each attention head's direct logit push onto the leading prefix token $v_{\text{in}}^*$ relative to the vocabulary mean $\bar{w}_U$,

$$\delta_{l,h}^*(x) = \bigl(W_O^{(l,h)} a_{l,h}(x)\bigr)^\top \bigl(W_U[v_{\text{in}}^*] - \bar{w}_U\bigr).$$

- **Combined classifier (`combined_probe`, $d + L H + 6$ parameters):** the concatenation $[h_L(x), \delta^*(x), \text{distribution features}]$.

For each of the 12 gates per model, we select the calibrated hard threshold $\tau^*$ maximising corpus-validation greedy net gain over a 24-point grid $\{0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, \dots, 1.00\}$. Ties break toward higher $\tau$, which lowers interference. The finer low-threshold points accommodate the 9% to 12% missed-copy base rate. Zero benchmark items enter training, regularisation selection, or threshold calibration.

### Benchmarks, controls and measures

We evaluate every model on the exact four benchmark sets of our [confirmation study](../copy-bonus-confirmation/README.md). LAMBADA supplies held-out (4,122 items) and full (5,153 items) splits (`EleutherAI/lambada_openai`, revision `900124bf3b8235c6daf21033af9948b3f07346c4`, MIT licence, Paperno et al., 2016). Fresh WikiText-2 supplies 1,000 passages (`Salesforce/wikitext`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`, CC BY-SA 3.0, Merity et al., 2016). ARC-Easy supplies 2,376 multiple-choice questions (`allenai/ai2_arc`, revision `210d026faf9955653af8916fad021475a3f00453`, card header CC BY-SA 4.0, Clark et al., 2018).

On each greedy benchmark we measure copyability AUROC, missed-copy AUROC, and the open rate. We compute exact corpus KL divergence on the same two 512-token corpus windows via

$$\mathrm{KL}\bigl(p \,\|\, p(\cdot \mid x, g)\bigr) = \frac{1}{N} \sum_{i=1}^{N} \Bigl(\log\bigl(e^{b_i} p_i + 1 - p_i\bigr) - b_i \, p_i\Bigr), \qquad b_i = g(x_i) \, b_0.$$

Every model includes four controls: ungated ($g(x) = 1$), oracle ($g^*(x) = \mathbf{1}[y \in S]$), a 100-seed rate-matched random-gate null (seeds 16258 to 16357) for every calibrated hard gate, and a mean-matched constant control for every soft gate.

## Do benefit-targeted objectives rank missed copies above easy copies?

Switching from raw copyability to missed-copy classification lifts missed-copy AUROC above chance on 11 of 12 model–feature pairs on held-out LAMBADA (Figure 1 and Table 1). Only Pythia-70m `head_probe` remains slightly below chance at 0.479. Under raw copyability, distribution features rank missed copies strictly worse than random on held-out LAMBADA in every model (AUROC 0.454 on Pythia-70m, 0.470 on GPT-2, and 0.440 on Qwen2.5-0.5B). Training the exact same five distribution features on missed-copy labels raises held-out LAMBADA missed-copy AUROC by +0.173 to +0.293, reaching 0.627 on Pythia-70m, 0.683 on GPT-2, and 0.733 on Qwen2.5-0.5B. On corpus validation, missed-copy AUROC reaches 0.743, 0.728, and 0.791.

![Missed-copy AUROC on held-out LAMBADA across three objectives and four feature sets](media/missed_copy_auroc.svg)

**Figure 1.** Missed-copy training lifts LAMBADA missed-copy AUROC above chance. Held-out LAMBADA missed-copy AUROC for copyability (open square), shifted-NLL (open circle), and missed-copy (filled circle) objectives across four feature sets on Pythia-70m, GPT-2, and Qwen2.5-0.5B. Dashed vertical lines mark chance (0.50).

Inspecting the fitted standardised weights of `dist_features` explains how the three objectives separate (Table 1). Under raw copyability, the classifier places overwhelming positive weight on base prefix probability mass $\mathrm{logit}(p(S))$ (+2.61, +2.17, and +3.73) and positive or near-zero weight on $\Delta_{\mathrm{io}}$ (+0.39, +0.25, and −0.03). It therefore fires hardest when the frozen model is already confident in a prefix token. Under missed-copy classification, the classifier retains strong positive weight on $\mathrm{logit}(p(S))$ (+1.71, +2.80, and +3.48) while assigning large negative weights to top-1 probability $p_{\max}$ (−1.52, −1.27, and −1.57) and $\Delta_{\mathrm{io}}$ (−0.73, −1.85, and −2.40). It also places positive weight on the flip band (+0.09, +0.12, and +0.16), opening specifically when base prefix probability mass is substantial yet the model does not already predict a prefix token at rank 1.

| Model | Objective | $\mathrm{logit}(p(S))$ | $H(p)$ | $p_{\max}$ | $\Delta_{\mathrm{io}}$ | Flip band | Val $\Delta\mathrm{NLL}$ | LAMBADA miss AUROC | WikiText-2 miss AUROC |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | Copyability | +2.61 | +0.01 | −0.07 | +0.39 | −0.04 | +0.00260 | 0.454 | 0.587 |
| Pythia-70m | Missed-copy | +1.71 | −0.48 | −1.52 | −0.73 | +0.09 | −0.00046 | 0.627 | 0.630 |
| Pythia-70m | Shifted-NLL | −0.47 | +1.55 | −0.85 | −0.78 | −0.25 | −0.00207 | 0.535 | 0.485 |
| GPT-2 | Copyability | +2.17 | −0.06 | −0.08 | +0.25 | −0.04 | −0.00400 | 0.470 | 0.657 |
| GPT-2 | Missed-copy | +2.80 | −0.24 | −1.27 | −1.85 | +0.12 | −0.00341 | 0.683 | 0.684 |
| GPT-2 | Shifted-NLL | −1.32 | +1.31 | −0.23 | −0.51 | −0.26 | −0.01384 | 0.510 | 0.417 |
| Qwen2.5-0.5B | Copyability | +3.73 | +0.06 | +0.02 | −0.03 | +0.03 | +0.00508 | 0.440 | 0.689 |
| Qwen2.5-0.5B | Missed-copy | +3.48 | −0.37 | −1.57 | −2.40 | +0.16 | +0.00116 | 0.733 | 0.695 |
| Qwen2.5-0.5B | Shifted-NLL | −0.02 | +0.05 | −0.04 | −0.02 | +0.05 | +0.00032 | 0.646 | 0.485 |

**Table 1.** Fitted standardised weights for the five distribution features, corpus-validation shifted NLL change (nats), and benchmark missed-copy AUROC across models and objectives. Missed-copy classification places negative weight on top-1 probability and prefix-outside margin, lifting LAMBADA missed-copy AUROC by +0.17 to +0.29 over copyability.

Shifted next-token cross-entropy learns a distinct weighting pattern that follows its exact gradient $p(S \mid b) - \mathbf{1}[y \in S]$. On Pythia-70m and GPT-2, it flips the weight on $\mathrm{logit}(p(S))$ negative (−0.47 and −1.32) and places its largest positive weight on base entropy $H(p)$ (+1.55 and +1.31). That produces the largest corpus-validation shifted NLL change of any objective (−0.00207 nats on Pythia-70m and −0.01384 nats on GPT-2, versus +0.01383 and −0.00979 ungated). On Qwen2.5-0.5B, however, the frozen model is already well calibrated on corpus text. An ungated bonus worsens corpus-validation shifted NLL change by +0.01810 nats, and every soft gate still yields positive validation shifted NLL change (+0.00028 to +0.00508). Consequently, L-BFGS shrinks `shifted_nll:dist_features` weights near zero (intercept −1.98), keeping the gate nearly closed.

## Do benefit-targeted gates beat rate-matched random and constant controls?

Our baseline, ungated, and oracle controls replicate our [confirmation study](../copy-bonus-confirmation/README.md) exactly. Ungated bonuses yield +94, +98, and +58 net gain on held-out LAMBADA, 0, −2, and −14 on fresh WikiText-2, and −7, 0, and −2 on ARC-Easy. The oracle ceiling reaches +102, +112, and +103 on LAMBADA and +9, +10, and +5 on WikiText-2.

Replacing raw copyability with either benefit-targeted objective completely reverses the hard-gate comparison against the 100-seed rate-matched random-gate null on held-out LAMBADA (Figure 2 and Table 2). Under raw copyability, 0 of 12 calibrated hard gates beat their random-gate null median. Ten lose strictly, 1 ties at +85 against +85.0 on GPT-2 combined classifier, and 1 closes at $\tau^* = 1.00$ on Qwen2.5-0.5B. Under the two benefit-targeted objectives, **17 of 18** active calibrated hard gates strictly beat their random-gate null median, with 1 tie at 0 against 0.0 (`Pythia-70m` `missed_copy:dist_features`, 0.34% open rate) and zero defeats:

- **Pythia-70m:** All four `shifted_nll` hard gates beat their random-gate null. Specifically, `head_probe` hits +53 against +38.0 null at KL divergence 0.0011 (a 95% cut), `combined_probe` hits +24 against +10.0, `dist_features` hits +14 against +12.0, and `hidden_probe` hits +7 against +3.0. Both active `missed_copy` hard gates also beat their nulls (`hidden_probe` +21 against +16.0, `combined_probe` +19 against +9.0).
- **GPT-2:** All eight benefit-targeted hard gates beat their random-gate null. Notably, `missed_copy:dist_features` opens on only 12% of LAMBADA items yet yields +38 against a +9.0 random-gate null (4.2× null, ARC-Easy +4, KL divergence 0.0050). Meanwhile `missed_copy:combined_probe` reaches +96 against +73.0 and `shifted_nll:dist_features` reaches +98 against +76.0, matching the full ungated score.
- **Qwen2.5-0.5B:** Corpus-validation calibration conservatively closes 5 of 8 benefit-targeted hard gates ($\tau^* = 1.00$) because the frozen model already outperforms the bonus on corpus text. All three active benefit-targeted gates still beat their random-gate nulls: `shifted_nll:head_probe` reaches +29 against +22.0, `shifted_nll:combined_probe` reaches +13 against +4.0, and `missed_copy:combined_probe` reaches +3 against 0.0.

![Benefit-targeted hard gates vs random-gate nulls on LAMBADA and net gain on fresh WikiText-2](media/benefit_vs_controls.svg)

**Figure 2.** Benefit-targeted hard gates beat random-gate nulls on LAMBADA, yet leave WikiText-2 near zero. Top row: calibrated hard-gate LAMBADA net gain minus 100-seed rate-matched random-gate null median (horizontal whisker shows null 5th–95th percentile). Bottom row: fresh WikiText-2 net gain against ungated (dashed) and oracle (dotted) controls. Filled squares mark active copyability gates, filled circles mark active benefit-targeted gates, and open circles mark closed gates with zero open rate.

The same sign flip appears in soft gating when we compare each soft gate against its mean-matched constant control (Table 2). Under raw copyability, 0 of 12 soft gates beat their mean-matched constant control on held-out LAMBADA. All 12 lose strictly, for example +20 against +49 on Pythia-70m `dist_features` and +21 against +46 on Qwen2.5-0.5B `combined_probe`. Under benefit targeting, 17 of 24 soft gates strictly beat their mean-matched constant control (9 of 12 for `missed_copy` and 8 of 12 for `shifted_nll`). On Qwen2.5-0.5B, `missed_copy:dist_features` scores +29 in soft mode against only +8 for its mean-matched constant control (3.6×), while cutting corpus KL divergence from 0.0176 to 0.0008 nats (95% reduction).

| Model | Gate | Hard $\tau^*$ | Hard LAMBADA (null) | Hard WT-2 | Soft LAMBADA (const) | Soft WT-2 | Soft KL (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | Ungated / Oracle | — | +94 / +102 | 0 / +9 | — | — | 0.0236 / 0.0065 |
| Pythia-70m | `copyability:dist` | 0.30 | +4 (+55.5) | −2 | +20 (+49) | −3 | 0.0067 |
| Pythia-70m | `copyability:comb` | 0.25 | +12 (+58.0) | −1 | +22 (+48) | −1 | 0.0062 |
| Pythia-70m | `missed_copy:dist` | 0.35 | 0 (0.0) | 0 | +25 (+16) | −2 | 0.0008 |
| Pythia-70m | `missed_copy:comb` | 0.25 | +19 (+9.0) | −1 | +26 (+14) | −2 | 0.0014 |
| Pythia-70m | `shifted_nll:dist` | 0.70 | +14 (+12.0) | 0 | +46 (+32) | −1 | 0.0019 |
| Pythia-70m | `shifted_nll:head` | 0.25 | +53 (+38.0) | 0 | +32 (+29) | 0 | 0.0010 |
| Pythia-70m | `shifted_nll:comb` | 0.50 | +24 (+10.0) | −1 | +46 (+34) | −1 | 0.0032 |
| GPT-2 | Ungated / Oracle | — | +98 / +112 | −2 / +10 | — | — | 0.0215 / 0.0059 |
| GPT-2 | `copyability:dist` | 0.25 | +39 (+72.0) | −2 | +29 (+57) | −1 | 0.0056 |
| GPT-2 | `copyability:comb` | 0.15 | +85 (+85.0) | −3 | +43 (+62) | 0 | 0.0087 |
| GPT-2 | `missed_copy:dist` | 0.25 | +38 (+9.0) | −1 | +28 (+19) | 0 | 0.0009 |
| GPT-2 | `missed_copy:comb` | 0.04 | +96 (+73.0) | −1 | +44 (+25) | −2 | 0.0015 |
| GPT-2 | `shifted_nll:dist` | 0.10 | +98 (+76.0) | −2 | +76 (+58) | −1 | 0.0074 |
| GPT-2 | `shifted_nll:head` | 0.35 | +90 (+84.0) | +2 | +72 (+75) | +2 | 0.0127 |
| GPT-2 | `shifted_nll:comb` | 0.25 | +98 (+82.0) | −5 | +71 (+57) | −2 | 0.0085 |
| Qwen2.5-0.5B | Ungated / Oracle | — | +58 / +103 | −14 / +5 | — | — | 0.0176 / 0.0049 |
| Qwen2.5-0.5B | `copyability:dist` | 1.00 | 0 (0.0) | 0 | +33 (+47) | −5 | 0.0050 |
| Qwen2.5-0.5B | `copyability:comb` | 0.70 | +5 (+23.0) | −3 | +21 (+46) | −4 | 0.0052 |
| Qwen2.5-0.5B | `missed_copy:dist` | 1.00 | 0 (0.0) | 0 | +29 (+8) | −5 | 0.0008 |
| Qwen2.5-0.5B | `missed_copy:comb` | 0.95 | +3 (0.0) | 0 | +23 (+18) | −4 | 0.0022 |
| Qwen2.5-0.5B | `shifted_nll:dist` | 1.00 | 0 (0.0) | 0 | +18 (+10) | −2 | 0.0003 |
| Qwen2.5-0.5B | `shifted_nll:head` | 0.35 | +29 (+22.0) | −4 | +36 (+37) | −3 | 0.0018 |
| Qwen2.5-0.5B | `shifted_nll:comb` | 0.70 | +13 (+4.0) | −1 | +36 (+41) | −5 | 0.0025 |

**Table 2.** Held-out LAMBADA and fresh WikiText-2 net gains for representative gates and controls across all three models (`dist` = distribution features, `head` = head classifier, `comb` = combined classifier). Benefit-targeted hard gates beat their random-gate null in 17 of 18 active cases (1 ties at 0, 0 lose), and soft gates beat their mean-matched constant control in 17 of 24 cases, yet WikiText-2 remains near zero.

Despite this decisive win on LAMBADA, fresh WikiText-2 net gain fails to turn reliably positive. Across all 24 calibrated benefit-targeted hard gates, WikiText-2 net gain lies between −5 and +2, with only two positive entries (Pythia-70m `missed_copy:hidden_probe` at +1 and GPT-2 `shifted_nll:head_probe` at +2). Across all 24 benefit-targeted soft gates, only one entry is positive (GPT-2 `shifted_nll:head_probe` at +2), while the remaining 23 sit between −5 and 0. On ARC-Easy, calibrated benefit-targeted hard gates stay between −10 and +4, matching or narrowing the ungated range of −7 to 0.

## Can any threshold turn fresh WikiText-2 net gain positive?

Sweeping all 24 thresholds from $\tau = 0.00$ to $\tau = 1.00$ confirms that the WikiText-2 ceiling is not an artefact of corpus-validation threshold calibration (Figure 3). Across all three models and all 24 benefit-targeted gates (12 `missed_copy` and 12 `shifted_nll`), even post-hoc best-threshold selection never exceeds **+2** net gain on fresh WikiText-2. That peak is less than a quarter of the oracle ceiling on Pythia-70m (+9) and GPT-2 (+10), and at most two-fifths on Qwen2.5-0.5B (+5).

![Animated threshold sweep comparing missed-copy, shifted-NLL and copyability on the combined classifier](media/objective_pareto.svg)

**Figure 3.** No threshold sweep climbs toward the WikiText-2 oracle ceiling. WikiText-2 net gain against held-out LAMBADA net gain across 24 thresholds $\tau = 0.00$ to $1.00$ on the combined classifier for missed-copy (solid), shifted-NLL (dashed), and copyability (dotted), alongside the rate-matched random diagonal (thin) and oracle ceiling (filled square).

The operating curves reveal why a linear gate can beat random gating on LAMBADA yet stall near zero on WikiText-2. On fresh WikiText-2, only 26% of endings are copyable and only 5 to 10 items out of 1,000 are recoverable missed copies inside the flip band, whereas 74% of endings are non-copyable. Although `missed_copy:dist_features` reaches 0.630, 0.684, and 0.695 missed-copy AUROC on WikiText-2 (Table 1), a 0.63 to 0.70 classifier faces a 74% non-copyable majority against a sub-1% recoverable rate. It therefore opens on roughly one non-copyable error for every missed copy it recovers. On Pythia-70m, `missed_copy:dist_features` peaks at +2 (+8 gains / −6 losses at $\tau = 0.15$). On GPT-2, `shifted_nll:head_probe` peaks at +2 (+9/−7 at $\tau = 0.35$). On Qwen2.5-0.5B, 7 of 8 benefit-targeted gates peak at 0 across all 24 thresholds, with only `missed_copy:head_probe` reaching +2 (+3/−1 at $\tau = 0.25$).

## Discussion

Taken together with our [context-gated copy-bonus study](../context-gated-copy-bonus/README.md), these measurements separate two distinct bottlenecks in gating a frozen model's copy bonus. Benefit targeting solves the first bottleneck, *target mismatch*. Training a context gate on raw copyability ($\mathbf{1}[y \in S]$) fails on LAMBADA because base prefix probability mass is highest on easy copies that need no help. Replacing raw copyability with either missed-copy labels or shifted next-token cross-entropy reverses the gate's feature weights away from high-confidence copies and toward uncertain contexts. That shift turns 0/12 hard-gate wins over random-gate nulls into 17/18 active wins (zero defeats) and 0/12 soft-gate wins over mean-matched constant controls into 17/24 wins while slashing corpus KL divergence by up to 96%.

The second bottleneck—*precision under low copy base rate*—remains unsolved by linear frozen-representation gates. On held-out LAMBADA, 74.0% to 74.3% of targets are copyable (3,050, 3,063, and 3,058 of 4,122 items). Under that copy-rich distribution, moderate missed-copy discrimination (AUROC 0.53 to 0.73) beats random-gate nulls by large margins (+19 to +29 net gain over null on GPT-2 and +15 on Pythia-70m). On fresh WikiText-2, 74% of endings are non-copyable and fewer than 1% are recoverable missed copies, so the same 0.63 to 0.70 AUROC yields nearly equal gains and losses at every threshold.

The comparison across models also highlights a calibration ceiling on stronger transformers. On Pythia-70m and GPT-2, soft benefit-targeted gating lowers corpus-validation shifted NLL change (−0.00207 and −0.01555 nats). On Qwen2.5-0.5B, every soft gate increases corpus-validation shifted NLL change (+0.00028 to +0.00268 nats) and corpus calibration closes 5 of 8 hard gates. Qwen2.5-0.5B's frozen logits already leave little linear residual error in predicting whether to copy on ordinary corpus prose. That matches why pointer sentinel models (Merity et al., 2016) rely on end-to-end joint training of both the base model and the sentinel gate rather than a post-hoc linear gate on frozen states.

## Limitations

- **Linear gates only:** All 12 gates per model are linear predictors on standardised features. Non-linear gates or multi-layer routing could exploit interactions between hidden states, direct logit pushes, and distribution uncertainty that linear combinations miss.
- **Single corpus and fixed $b_0$:** Every gate trains on 500 `fineweb-edu` documents at each model's fixed missed-set bonus $b_0$. Jointly optimising $b_0$ with the gate or training on a larger multi-domain corpus could sharpen precision on expository prose.
- **Small model scale:** We evaluate three models up to 0.5B parameters. Larger transformers may exhibit even stronger base calibration than Qwen2.5-0.5B.
- **Sub-1% recoverable WikiText-2 base rate:** With only 5 to 10 oracle-recoverable items in 1,000 fresh WikiText-2 passages, single-item differences on WikiText-2 carry high sampling variance.

## Conclusion

Replacing raw copyability with either missed-copy classification or shifted next-token cross-entropy decisively reverses the LAMBADA gating inversion. Across all three models, 17 of 18 active calibrated hard gates strictly beat their 100-seed rate-matched random-gate null on held-out LAMBADA (1 ties at 0, 0 lose, against 0 of 12 for copyability). Seventeen of 24 soft gates also beat their mean-matched constant control while cutting corpus KL divergence by up to 96%. Yet linear benefit-targeted gates still leave fresh WikiText-2 net gain between −5 and +2 (and at most +2 across any threshold). Overcoming ordinary prose's 3:1 non-copyable majority therefore requires sharper, likely non-linear or jointly trained gating rather than a linear objective switch alone.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. Proceedings of the 40th International Conference on Machine Learning. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). *Think you have solved question answering? Try ARC, the AI2 Reasoning Challenge*. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457).
- Khandelwal, U., Levy, O., Jurafsky, D., Zettlemoyer, L., & Lewis, M. (2019). *Generalization through memorization: Nearest neighbor language models*. International Conference on Learning Representations (ICLR 2020). [arXiv:1911.00172](https://arxiv.org/abs/1911.00172).
- McDougall, C., Conmy, A., Rushing, C., McGrath, T., & Nanda, N. (2023). *Copy suppression: Comprehensively understanding an attention head*. [arXiv:2310.04625](https://arxiv.org/abs/2310.04625).
- Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2016). *Pointer sentinel mixture models*. International Conference on Learning Representations (ICLR 2017). [arXiv:1609.07843](https://arxiv.org/abs/1609.07843).
- Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., Drain, D., Ganguli, D., Hatfield-Dodds, Z., Hernandez, D., Johnston, S., Jones, A., Kernion, J., Lovitt, L., . . . Kaplan, J. (2022). *In-context learning and induction heads*. Transformer Circuits Thread. [arXiv:2209.11895](https://arxiv.org/abs/2209.11895).
- Paperno, D., Kruszewski, G., Lazaridou, A., Pham, Q. N., Bernardi, R., Pezzelle, S., Baroni, M., Boleda, G., & Fernández, R. (2016). *The LAMBADA dataset: Word prediction requiring a broad discourse context*. Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics. [arXiv:1606.06031](https://arxiv.org/abs/1606.06031).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. OpenAI technical report. [https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Yang, A., Yang, B., Hui, B., Zheng, B., Yu, B., Zhou, C., Li, C., Li, C., Liu, D., Huang, F., Dong, G., Wei, H., Lin, H., Tang, J., Wang, J., Yang, J., Tu, J., Zhang, J., Ma, J., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### Reproduce

We produced all 1,056 result rows in `papers/benefit-targeted-copy-gate/results.jsonl` and all three figures on Apple MPS in 32-bit precision with zero benchmark tuning (split and random-null base seed 16258):

```bash
uv run python -m scripts.copy_bonus_benefit \
  --out papers/benefit-targeted-copy-gate/results.jsonl \
  --corpus corpus.jsonl \
  --device mps
uv run python scripts/paper_figures.py
```

Antigravity (Claude / Gemini agentic workflow) ran the analysis, writing, and independent reviews under the maintainer's protocol. We list no model or agent as an author.
