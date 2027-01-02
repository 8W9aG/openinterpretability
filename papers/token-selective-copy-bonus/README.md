# Token-selective copy bonuses reach +4 on gated GPT-2 yet still stall on Pythia-70m and Qwen2.5-0.5B

Uniform prefix copy bonuses and scalar context gates stall near zero on fresh WikiText-2 because boosting every distinct prefix token at once triggers non-copyable errors that erase copyable gains. Across Pythia-70m, GPT-2, and Qwen2.5-0.5B with zero benchmark tuning, we evaluate 11 token-selective copy-bonus mechanisms. These mechanisms boost only the leading prefix token, exponentially recency-weighted prefix tokens, trailing 16-token windows, or prefix tokens weighted by corpus-discovered induction-head attention, across seven bonus scales ($0.25\times$ to $4.00\times b_0$), corpus-calibrated scales, and local-scope soft gates. We found that zero of 231 ungated mechanism–scale evaluations exceed +3 net gain on fresh WikiText-2 (ceilings +2, +3, and +1). Pairing a local-scope soft gate with peak-normalised induction-head attention breaks past +3 on GPT-2 (+4 net gain, +58 held-out LAMBADA, +3 ARC-Easy, 0.0035 nats KL divergence), yet Pythia-70m (+2 maximum) and Qwen2.5-0.5B (+1 maximum) never follow. Leading-token-only boosting matches uniform greedy predictions exactly while cutting gated KL divergence by 21%–42%, whereas recency weighting destroys LAMBADA net gain. Raw induction-head attention cuts KL divergence by 88%–97% yet matches a 20-seed random-head null on WikiText-2. Single-token target oracles reach +66 to +82 on WikiText-2 (five to six times the uniform oracle), showing that frozen heuristic weights cannot isolate the right prefix token and that closing the prose gap requires a learned token-level pointer distribution.

**Status:** Published 2027-01-02. Changes since are in the addenda at the end.

## Introduction

Adding a single scalar copy bonus uniformly to the logits of *all* distinct prefix tokens recovers repeated words that a frozen language model misses. Across Pythia-70m, GPT-2, and Qwen2.5-0.5B, this unconditional rule adds +94, +98, and +58 net gain on held-out LAMBADA while keeping ARC-Easy within −7 to 0, as shown in our [confirmation study](../copy-bonus-confirmation/README.md). Here a gain is a previously wrong item that becomes right under the bonus, a loss is the reverse, and net gain is gains less losses. A copyable item has its target token sequence inside the prefix, and all other items are non-copyable. On 1,000 fresh WikiText-2 passages, however, roughly 74% of endings are non-copyable. Non-copyable losses erase the +5 to +10 copyable gains and leave ungated net gain at 0, −2, and −14.

Scalar context gates—multipliers $g_\theta(\phi(x)) \in [0, 1]$ applied uniformly to all prefix tokens—did not solve that prose bottleneck. A hard gate thresholds $g_\theta(\phi(x))$ into a binary mask, whereas a soft gate applies $g_\theta(\phi(x))$ continuously. In our [benefit-targeted copy-gate study](../benefit-targeted-copy-gate/README.md), linear corpus-trained gates beat rate-matched random gating on held-out LAMBADA yet stayed between −5 and +2 on fresh WikiText-2. In our [non-linear and jointly tuned copy-gate study](../nonlinear-joint-copy-gate/README.md), six local-scope distance features and two-layer MLPs lifted fresh WikiText-2 area under the receiver operating characteristic curve (AUROC) on missed copies to 0.665, 0.741, and 0.761. Yet zero of 54 calibrated hard gates exceeded +1 on WikiText-2, and only the local-scope soft gate (`dist_scope`) on GPT-2 reached +3. Doubling the uniform bonus scale (the scalar multiplier $b \ge 0$ applied to copy weights $w(v, x)$ over the distinct prefix token set $S$) barely moved the uniform oracle ceiling (+10, +13, +9). Here the uniform oracle sets $w(v) = \mathbf{1}[y \in S \land v \in S]$ for target token $y$. At the same time, doubling $b$ tripled non-copyable losses (28, 28, and 39).

A uniform prefix copy bonus imposes two structural limits. First, it boosts every prefix token equally, so a frequent function word already leading the prefix under base logits $s(v)$ ($v_{\text{in}}^* = \mathrm{argmax}_{v \in S} s(v)$, the leading prefix token) receives the exact same shift as a rare content word. Second, any copyable target $y \in S$ that trails a rival prefix token cannot be recovered even by a uniform oracle. Replacing the uniform indicator $\mathbf{1}[v \in S]$ with a token-selective copy bonus (a per-token weight $w(v, x) \in [0, 1]$ supported on $S$) could overcome both limits. It can suppress stale or uninduced tokens while promoting the specific prefix token supported by local context.

This study tests whether frozen token-selective copy bonuses break cleanly past +3 on fresh WikiText-2 without sacrificing held-out LAMBADA net gain. It also tracks KL divergence (the mean next-token Kullback–Leibler divergence between the frozen model and the shifted model on ordinary corpus text), contributing to [question 2](../../docs/research-questions.md). Our contributions are:

- A mathematical proof and three-model empirical verification that boosting only the leading prefix token yields identical greedy predictions to uniform prefix boosting across every scale, while cutting gated KL divergence by 21%–42%.
- A zero-benchmark-tuning comparison of 11 token-selective mechanisms across Pythia-70m, GPT-2, and Qwen2.5-0.5B—spanning leading-token-only, exponential recency decay, trailing 16-token windows, and attention weights from corpus-discovered induction heads. We evaluate each across seven bonus scales ($0.25\times$ to $4.00\times$ each model's base bonus $b_0$), corpus-calibrated scales (chosen on corpus validation), and the local-scope soft gate.
- A comparison against 20-seed random-head nulls (each drawing four random heads per seed) and against both uniform oracles and single-token target oracles ($w^*(v) = \mathbf{1}[v = y \land y \in S]$). The single-token target oracle reaches +66 to +82 on WikiText-2, revealing five to six times more headroom than uniform boosting.

## Related work

Our earlier copy-bonus studies established the uniform scalar baseline across Pythia-70m (Biderman et al., 2023), GPT-2 (Radford et al., 2019), and Qwen2.5-0.5B (Yang et al., 2024) in [the initial study](../copy-bonus/README.md) and [confirmation study](../copy-bonus-confirmation/README.md). Our [context-gated](../context-gated-copy-bonus/README.md), [benefit-targeted](../benefit-targeted-copy-gate/README.md), and [non-linear joint-gate](../nonlinear-joint-copy-gate/README.md) studies then explored scalar context gating over frozen representations, peaking at +3 on GPT-2 fresh WikiText-2.

Outside work achieves large WikiText perplexity reductions with **token-specific** copy distributions rather than uniform prefix bonuses. Pointer sentinel mixture models (Merity et al., 2016) cut WikiText-2 test perplexity from 96.3 to 80.8 by training a recurrent language model jointly with a learned pointer distribution over individual prefix positions. Nearest-neighbour language models (Khandelwal et al., 2019) cut WikiText-103 perplexity by interpolating a token-specific datastore retrieval distribution with the base model. In frozen transformers, Olsson et al. (2022) showed that induction heads attend to the token following a prior occurrence of the current token and copy it forward. McDougall et al. (2023) identified copy-suppression heads that subtract logits from predicted prefix tokens. Xiao et al. (2023) further documented attention sinks, where heads dump resting attention onto the first few token positions when no salient key matches. Here we test whether frozen induction-head attention (excluding position-0 sinks) or recency weights can serve as a zero-training pointer bonus on LAMBADA (Paperno et al., 2016), WikiText-2 (Merity et al., 2016), and ARC-Easy (Clark et al., 2018).

## Method

We evaluate Pythia-70m (Biderman et al., 2023), GPT-2 (Radford et al., 2019), and Qwen2.5-0.5B (Yang et al., 2024) in 32-bit precision on Apple MPS with eager attention so every layer returns exact causal attention weights.

### Token-selective copy bonuses and exact measures

At a prediction position with prefix $x_{0:t-1}$, distinct prefix token set $S \subseteq V$, and base logits $s(v)$ over vocabulary $V$, a token-selective copy bonus assigns a weight $w(v, x) \in [0, 1]$ to each $v \in S$. All tokens $v \notin S$ receive $w(v, x) = 0$. It then shifts the logits by a bonus scale $b \ge 0$:

$$s'(v, x) = s(v) + b \cdot w(v, x), \qquad p'(v \mid x, b, w) = \frac{\exp(s'(v, x))}{\sum_{u \in V} \exp(s'(u, x))}.$$

When paired with a soft gate $g_\theta(\phi(x)) \in (0, 1)$, each position uses effective scalar $b_i = g_\theta(\phi(x_i)) \, b$. Every model anchors on its base bonus $b_0$ from our [confirmation study](../copy-bonus-confirmation/README.md): $b_0 = 0.6444$ (Pythia-70m), $0.6144$ (GPT-2), and $0.5966$ (Qwen2.5-0.5B).

For any per-token weight vector $w$, the exact shifted log-normaliser is $Z'(b) = \log(\sum_{v \notin S} e^{s(v)} + \sum_{v \in S} e^{s(v) + b w(v)})$. Exact shifted negative log-likelihood change (shifted NLL change) relative to the base model and exact KL divergence at position $i$ are:

$$\Delta\mathrm{NLL}_i = \bigl(Z'_i(b_i) - Z_{i,0}\bigr) - b_i \, w_i(y_i) \, \mathbf{1}[y_i \in S_i],$$

$$\mathrm{KL}\bigl(p_i \,\|\, p'_i\bigr) = \log\!\left(1 - p_i(S_i) + \sum_{v \in S_i} p_i(v) e^{b_i w_i(v)}\right) - b_i \sum_{v \in S_i} p_i(v) w_i(v),$$

where $p_i(S_i) = \sum_{v \in S_i} p_i(v)$ is base prefix probability mass.

### Eleven token-selective mechanisms and corpus-only induction discovery

We compare 11 label-free mechanisms built strictly from base logits, prefix positions, and corpus-discovered attention heads:

1. **Uniform prefix (`uniform`):** $w(v) = \mathbf{1}[v \in S]$, the baseline from earlier studies.
2. **Leading prefix token only (`leading_only`):** $w(v) = \mathbf{1}[v = v_{\text{in}}^*]$, where $v_{\text{in}}^* = \mathrm{argmax}_{v \in S} s(v)$. Because uniform boosting preserves the ordering inside $S$, $\mathrm{argmax}_{v \in V}(s(v) + b \mathbf{1}[v \in S])$ equals $\mathrm{argmax}_{v \in V}(s(v) + b \mathbf{1}[v = v_{\text{in}}^*])$ for every $b \ge 0$. Leading-token-only boosting therefore cannot change greedy predictions, yet it reduces KL divergence and changes log-probability scoring.
3. **Recency-weighted prefix tokens:** Let $\Delta t(v) = (t - 1) - \max\{j : x_j = v\}$ be the distance from the final prefix token to the last occurrence of $v$. We test exponential decay $w(v) = 2^{-\Delta t(v) / H}$ at half-lives $H \in \{8, 16, 32\}$ (`recency_exp_8`, `recency_exp_16`, `recency_exp_32`) and a hard trailing window `local_window_16` ($w(v) = \mathbf{1}[\Delta t(v) < 16]$).
4. **Induction-head attention:** Adapting the prefix-matching induction score of Olsson et al. (2022) from synthetic repeated random sequences to natural text, we score every head strictly on the leakage-free `fineweb-edu` corpus-train split (revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, licence ODC-By, seed 16258, zero documents dropped). At each query position $q \ge 2$ whose token $x_q$ occurred earlier at $k \le q - 2$, we sum attention $\alpha^{(l,h)}_{q, k+1}$ onto the following token. We average that sum across all repeating positions (16,535 on Pythia-70m, 17,119 on GPT-2, and 15,838 on Qwen2.5-0.5B). Selecting the top-4 and top-8 heads strictly on corpus-train, we aggregate query-row attention to each prefix token $v \in S$ while excluding key position 0 to prevent attention-sink dumping (Xiao et al., 2023):

$$a_{\mathcal{H}}(v, x) = \frac{1}{|\mathcal{H}|} \sum_{(l,h) \in \mathcal{H}} \sum_{j \ge 1 : x_j = v} \alpha^{(l,h)}_{t-1, j}.$$

Because an induction target $k + 1$ always satisfies $k + 1 \ge 1$, excluding position 0 follows the definition of induction and lets idle heads that park attention on position 0 turn the copy bonus off. We test raw top-4 (`induction_top4_raw`) and top-8 (`induction_top8_raw`) induction-head attention weights, peak-normalised top-4 induction-head attention $a(v) / \max_{u \in S} a(u)$ (`induction_top4_norm`), top-1 induction-attended token $\mathbf{1}[v = \mathrm{argmax}_{u \in S} a(u)]$ (`induction_top4_top1`), and an all-head mean-attention control (`all_attn_raw`).

### Calibration, controls, and oracles

We evaluate every mechanism across a seven-point bonus-scale grid $\{0.25, 0.50, 0.75, 1.00, 1.50, 2.00, 4.00\} \times b_0$. A corpus-calibrated scale $\hat{b}^*$ selects the multiplier in $\{0.00, 0.25, \dots, 4.00\} \times b_0$ minimising shifted NLL change on the corpus validation split (zero benchmark tuning). We also pair every mechanism with the corpus-trained linear local-scope soft gate (`dist_scope`) from our [previous study](../nonlinear-joint-copy-gate/README.md) fitted under shifted next-token cross-entropy on the exact same corpus split.

To isolate induction heads from generic attention, we evaluate a 20-seed random-head null drawing four random heads per seed (seed 16413) at $1.00\times$, $2.00\times$, and $4.00\times b_0$. To measure theoretical headroom, we compare the uniform oracle against the single-token target oracle, which boosts only the true target token when present in the prefix. We reuse the exact benchmark splits of LAMBADA held-out (4,122 items, `EleutherAI/lambada_openai`, revision `900124bf3b8235c6daf21033af9948b3f07346c4`, MIT licence, Paperno et al., 2016) and fresh WikiText-2 (1,000 passages, `Salesforce/wikitext`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`, CC BY-SA 3.0, Merity et al., 2016). We also reuse ARC-Easy (2,376 items, `allenai/ai2_arc`, revision `210d026faf9955653af8916fad021475a3f00453`, card header CC BY-SA 4.0, Clark et al., 2018) and the two 512-token KL-divergence windows.

## Do token-selective copy bonuses break past +3 on fresh WikiText-2?

Across all 231 ungated mechanism–scale evaluations (11 mechanisms across 7 scales and 3 models), **zero** exceed +3 net gain on fresh WikiText-2 (Figure 1 and Table 1). At fixed $1.00\times b_0$, ungated WikiText-2 net gain spans −10 to 0 on Pythia-70m, −5 to +2 on GPT-2, and −14 to +1 on Qwen2.5-0.5B. Across all seven scales, the highest ungated WikiText-2 net gain is +2 on Pythia-70m (`recency_exp_32` at $0.75\times b_0$ and `local_window_16` at $0.25\times b_0$). GPT-2 peaks at +3 (`induction_top4_norm` at $0.50\times b_0$: +46 LAMBADA, +6 copyable / −3 non-copyable, KL divergence 0.0019 nats). Qwen2.5-0.5B peaks at +1 (`induction_top4_raw` at $0.75\times$, `induction_top8_raw` at $1.00\times$, and `induction_top4_norm` at $0.75\times$). At each mechanism's corpus-calibrated scale, no mechanism exceeds +2 on any model (ceilings 0, +2, and +1).

![Held-out LAMBADA and fresh WikiText-2 net gain across 9 token-selective mechanisms](media/selective_tradeoff.svg)

**Figure 1.** Token-selective copy bonuses reach +4 on gated GPT-2 yet stall on two other models. Top row: held-out LAMBADA net gain at $1.00\times b_0$ for ungated (filled circle) and local-scope soft gated (open square) arms. Bottom row: fresh WikiText-2 net gain against the +3 target (solid) and uniform oracle (dotted).

Pairing the local-scope soft gate with top-4 induction-head attention breaks past +3 on **GPT-2 alone**, reaching **+4** net gain in three configurations (Table 1):

- **Gated `induction_top4_norm` at $1.00\times b_0$:** +4 on fresh WikiText-2 (+6 copyable / −2 non-copyable), +58 on held-out LAMBADA, +3 on ARC-Easy, and 0.0035 nats KL divergence. That cuts KL divergence by 84% from ungated uniform (0.0215 nats) and 70% from gated uniform (0.0117 nats).
- **Gated `induction_top4_norm` at corpus-calibrated $0.75\times b_0$:** +4 on fresh WikiText-2 (+5 / −1), +41 on LAMBADA, +2 on ARC-Easy, and 0.0019 nats KL divergence.
- **Gated `induction_top4_top1` at corpus-calibrated $0.75\times b_0$:** +4 on fresh WikiText-2 (+4 / 0, zero non-copyable losses), +24 on LAMBADA, +3 on ARC-Easy, and 0.0016 nats KL divergence.

That GPT-2 break does not generalise to the other two models. On Pythia-70m, gated `induction_top4_norm` drops to −4 on WikiText-2 (−2 copyable / −2 non-copyable), and the best gated arm (`recency_exp_32` at $1.00\times b_0$) reaches +2 (+4 / −2) while cutting LAMBADA from +63 to +27. On Qwen2.5-0.5B, the local-scope soft gate closes nearly completely (KL divergence $< 0.0001$ nats), leaving every gated arm between −1 and 0 on WikiText-2. Ungated `induction_top4_norm` on Qwen2.5-0.5B still improves sharply over uniform boosting. At $1.00\times b_0$ it retains 90% of LAMBADA net gain (+52 against +58) while cutting non-copyable WikiText-2 losses by 68% (−6 against −19). That lifts WikiText-2 from −14 to 0 (+6 / −6, ARC-Easy +1, KL divergence 0.0068 nats). At $0.75\times b_0$ it reaches +1 (+5 / −4, +45 LAMBADA, ARC-Easy +2, KL divergence 0.0038 nats), yet it never exceeds +1.

| Model | Mechanism | Scale | Mode | LAMBADA | WikiText-2 (cp / nc) | ARC-Easy | KL divergence (nats) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | `uniform` | 1.00× | Ungated | +94 | 0 (+9 / −9) | −7 | 0.0236 |
| Pythia-70m | `leading_only` | 1.00× | Ungated | +94 | 0 (+9 / −9) | −6 | 0.0213 |
| Pythia-70m | `recency_exp_32` | 1.00× | Gated | +27 | +2 (+4 / −2) | −4 | 0.0015 |
| Pythia-70m | `local_window_16` | 1.00× | Ungated | −23 | −6 (−2 / −4) | 0 | 0.0129 |
| Pythia-70m | `induction_top8_raw` | 1.00× | Ungated | +40 | −1 (0 / −1) | −1 | 0.0020 |
| Pythia-70m | `induction_top4_norm` | 1.00× | Ungated | +34 | −10 (−6 / −4) | +2 | 0.0069 |
| GPT-2 | `uniform` | 1.00× | Ungated | +98 | −2 (+10 / −12) | 0 | 0.0215 |
| GPT-2 | `leading_only` | 1.00× | Gated | +77 | +3 (+9 / −6) | 0 | 0.0092 |
| GPT-2 | `recency_exp_32` | 1.00× | Ungated | +21 | −2 (+5 / −7) | 0 | 0.0090 |
| GPT-2 | `local_window_16` | 1.00× | Ungated | −40 | −5 (−1 / −4) | −2 | 0.0113 |
| GPT-2 | `induction_top4_norm` | 1.00× | Ungated | +74 | +2 (+6 / −4) | −1 | 0.0076 |
| GPT-2 | `induction_top4_norm` | 0.50× | Ungated | +46 | +3 (+6 / −3) | −3 | 0.0019 |
| GPT-2 | `induction_top4_norm` | 1.00× | Gated | +58 | +4 (+6 / −2) | +3 | 0.0035 |
| GPT-2 | `induction_top4_top1` | 0.75× | Gated | +24 | +4 (+4 / 0) | +3 | 0.0016 |
| Qwen2.5-0.5B | `uniform` | 1.00× | Ungated | +58 | −14 (+5 / −19) | −2 | 0.0176 |
| Qwen2.5-0.5B | `leading_only` | 1.00× | Ungated | +58 | −14 (+5 / −19) | −6 | 0.0175 |
| Qwen2.5-0.5B | `recency_exp_32` | 1.00× | Ungated | +20 | −7 (+4 / −11) | 0 | 0.0077 |
| Qwen2.5-0.5B | `local_window_16` | 1.00× | Ungated | −51 | −9 (−1 / −8) | −8 | 0.0099 |
| Qwen2.5-0.5B | `induction_top4_raw` | 0.75× | Calibrated | +3 | +1 (+1 / 0) | 0 | 0.0004 |
| Qwen2.5-0.5B | `induction_top4_norm` | 1.00× | Ungated | +52 | 0 (+6 / −6) | +1 | 0.0068 |
| Qwen2.5-0.5B | `induction_top4_norm` | 0.75× | Ungated | +45 | +1 (+5 / −4) | +2 | 0.0038 |

**Table 1.** Held-out LAMBADA, fresh WikiText-2 (overall, copyable cp, and non-copyable nc), ARC-Easy net gain, and exact KL divergence across representative mechanisms. Only gated induction-head arms on GPT-2 exceed +3 (+4), while Pythia-70m stays at most +2 and Qwen2.5-0.5B stays at most +1.

## How do leading-token, recency, and induction-head bonuses behave against controls?

Each of the three mechanism families reveals a distinct operational trade-off against matched controls (Figure 2 and Table 2).

First, **leading-token-only boosting (`leading_only`)** verifies our greedy equivalence proof with zero discrepancies across all 42 model–scale–benchmark greedy cells (3 models across 7 scales and 2 benchmarks). It matches `uniform` identically on LAMBADA (+94, +98, +58 at $1.00\times b_0$) and WikiText-2 (0, −2, −14). Its benefit lies strictly in KL divergence. Ungated KL divergence drops slightly (0.0236 to 0.0213 on Pythia-70m, 0.0215 to 0.0199 on GPT-2, and 0.0176 to 0.0175 on Qwen2.5-0.5B). Under the local-scope soft gate, KL divergence drops by 42% on Pythia-70m (0.0053 to 0.0031 nats) and 21% on GPT-2 (0.0117 to 0.0092 nats, keeping +77 LAMBADA, +3 WikiText-2, and lifting ARC-Easy from −2 to 0). However, dropping the boost on non-leading prefix tokens worsens corpus-validation shifted NLL change on Pythia-70m (+0.02298 against +0.01675) and GPT-2 (+0.01191 against −0.00332), because non-leading copyable tokens pay the shifted log-normaliser increase without receiving any logit boost.

Second, **recency weighting** consistently harms long-range copying without rescuing prose. At $1.00\times b_0$, `local_window_16` plunges held-out LAMBADA net gain to −23 (Pythia-70m), −40 (GPT-2), and −51 (Qwen2.5-0.5B), and even exponential decay with $H = 8$ produces negative LAMBADA net gain in every model (−4, −25, and −21). On LAMBADA, the true target word frequently appears early in the discourse context, so boosting only recent tokens causes wrong recent words to overwrite already-right distant copies. That mechanism also produces negative copyable net gain on WikiText-2 under `local_window_16` (−2, −1, and −1).

![KL divergence across mechanisms and induction heads against 20-seed random-head nulls](media/induction_and_recency.svg)

**Figure 2.** Induction-head attention cuts KL divergence 88%–97% yet matches random-head nulls. Top row: exact KL divergence at $1.00\times b_0$ in ungated (filled circle) and local-scope soft gated (open square) modes. Bottom row: top-4 induction heads (filled circle) against the 20-seed random-head null range (open bar min–max, bold tick median) at $1.00\times$, $2.00\times$, and $4.00\times b_0$ on fresh WikiText-2.

Third, **corpus-only induction-head discovery** cleanly identifies strong induction heads in every model with zero benchmark leakage. Pythia-70m selects `L3H6` (0.399), `L3H5` (0.326), `L3H0` (0.268), and `L4H2` (0.251) against a 48-head mean of 0.0923. GPT-2 selects `L5H5` (0.334), `L6H9` (0.240), `L7H10` (0.229), and `L5H1` (0.218) against a 144-head mean of 0.0613. Qwen2.5-0.5B selects `L9H13` (0.464), `L11H12` (0.318), `L16H2` (0.293), and `L11H10` (0.248) against a 336-head mean of 0.0423. Because raw induction-head attention weights leave idle attention on the excluded position-0 sink, `induction_top4_raw` and `induction_top8_raw` cut KL divergence by **88%–97%** at $1.00\times b_0$ (to 0.0006–0.0029 nats). They are also the only mechanisms besides `all_attn_raw` to achieve negative corpus-validation shifted NLL change in all three models (−0.00026 to −0.00530 nats).

Comparing `induction_top4_raw` against the 20-seed random-head null separates long-range copying from ordinary prose (Table 2). On held-out LAMBADA, top-4 induction heads beat the random-head null median at every scale in every model. At $1.00\times b_0$ they reach +16 against +3.5, +10 against +4.5, and +9 against +4.5, rising to +72 against +14.5, +33 against +18.0, and +41 against +24.5 at $4.00\times b_0$. On fresh WikiText-2, however, top-4 induction heads sit inside or below the random-head null range at every scale. At $1.00\times b_0$ they score −2 against [−2, +2], 0 against [−1, +2], and 0 against [−2, +1], and at $4.00\times b_0$ Pythia-70m drops to −11 against [−5, +1]. Induction heads therefore carry genuine long-range copy signal on LAMBADA yet do not separate copyable from non-copyable tokens reliably enough to beat random-head nulls on ordinary prose.

| Model | Scale | Ind. top-4 LAM | Rand-4 LAM med [min, max] | Ind. top-4 WT-2 | Rand-4 WT-2 med [min, max] | Ind. KL divergence | Rand-4 KL divergence med |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | 1.00× | +16 | +3.5 [−2, +65] | −2 | 0.0 [−2, +2] | 0.0029 | 0.0005 |
| Pythia-70m | 2.00× | +34 | +5.0 [−5, +112] | −4 | 0.0 [−4, +2] | 0.0117 | 0.0022 |
| Pythia-70m | 4.00× | +72 | +14.5 [−9, +232] | −11 | −2.0 [−5, +1] | 0.0482 | 0.0094 |
| GPT-2 | 1.00× | +10 | +4.5 [−3, +21] | 0 | 0.0 [−1, +2] | 0.0011 | 0.0001 |
| GPT-2 | 2.00× | +17 | +8.5 [−3, +36] | +1 | +0.5 [−1, +2] | 0.0041 | 0.0006 |
| GPT-2 | 4.00× | +33 | +18.0 [−7, +70] | −2 | 0.0 [−3, +3] | 0.0155 | 0.0023 |
| Qwen2.5-0.5B | 1.00× | +9 | +4.5 [−2, +23] | 0 | −1.0 [−2, +1] | 0.0008 | 0.0000 |
| Qwen2.5-0.5B | 2.00× | +17 | +9.0 [−4, +47] | +1 | 0.0 [−2, +1] | 0.0030 | 0.0002 |
| Qwen2.5-0.5B | 4.00× | +41 | +24.5 [−7, +88] | −1 | 0.0 [−3, +3] | 0.0115 | 0.0007 |

**Table 2.** Top-4 induction heads (`induction_top4_raw`) versus 20-seed random-head nulls across $1.00\times$, $2.00\times$, and $4.00\times b_0$. Induction heads consistently beat the random-head null median on LAMBADA yet remain inside or below the random-head null spread on fresh WikiText-2.

## How much headroom does a single-token target oracle unlock?

Comparing the uniform oracle against the single-token target oracle across bonus scales $0.25\times$ to $4.00\times b_0$ reveals why token selection matters in principle—and how far frozen heuristics remain from it (Figure 3 and Table 3). Under the uniform oracle, fresh WikiText-2 net gain saturates quickly: Pythia-70m moves from +9 ($1.00\times$) to +10 ($2.00\times$) and +11 ($4.00\times$), GPT-2 moves from +10 to +13 and +16, and Qwen2.5-0.5B moves from +5 to +9 and +13. Under the **single-token target oracle**, fresh WikiText-2 net gain climbs steeply without saturating. Pythia-70m reaches **+19** ($1.00\times$), **+42** ($2.00\times$), and **+66** ($4.00\times$). GPT-2 reaches **+31**, **+44**, and **+82**, and Qwen2.5-0.5B reaches **+19**, **+40**, and **+76**.

![Animated bonus-scale trajectory from 0.25x to 4.00x b0 comparing single-token target and uniform oracles with frozen heuristics](media/scale_trajectory.svg)

**Figure 3.** Single-token target oracles reach +66–+82 on WikiText-2 while every frozen heuristic stalls. Fresh WikiText-2 net gain across seven measured bonus scales ($0.25\times$ to $4.00\times b_0$) for the single-token target oracle (bold), uniform oracle (dashed), `induction_top4_norm` (solid), `recency_exp_32` (dotted), and `uniform` (thin). Moving markers step through the seven measured scales.

The same fivefold gap appears on held-out LAMBADA (Table 3). At $4.00\times b_0$, the uniform oracle plateaus at +221 (Pythia-70m), +241 (GPT-2), and +235 (Qwen2.5-0.5B), whereas the single-token target oracle reaches **+1,021**, **+1,130**, and **+842**. The geometric reason is straightforward. Whenever a copyable target token $y \in S$ trails another prefix token $v_{\text{in}}^* \neq y$ under the frozen model's base logits, uniform boosting shifts both tokens by $+b$ and can never let $y$ overtake $v_{\text{in}}^*$. A token-selective shift breaks that tie and unlocks five to six times more recoverable prose items. Yet frozen recency and induction-head weights capture at most 4 of GPT-2's 31 single-token target oracle items at $1.00\times b_0$ (and 1 of Qwen2.5-0.5B's 19). When an induction head misfires on a syntax or function token, it actively penalises copyable items—dropping Pythia-70m's copyable WikiText-2 net gain to −6 under `induction_top4_norm`.

| Model | Scale | Uniform oracle WT-2 | Single-token target oracle WT-2 | Uniform oracle LAM | Single-token target oracle LAM | Uniform WT-2 | Ind. norm WT-2 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | 0.50× | +3 | +7 | +54 | +111 | −2 | −5 |
| Pythia-70m | 1.00× | +9 | +19 | +102 | +249 | 0 | −10 |
| Pythia-70m | 2.00× | +10 | +42 | +162 | +489 | −18 | −15 |
| Pythia-70m | 4.00× | +11 | +66 | +221 | +1,021 | −40 | −36 |
| GPT-2 | 0.50× | +8 | +20 | +64 | +158 | +2 | +3 |
| GPT-2 | 1.00× | +10 | +31 | +112 | +304 | −2 | +2 |
| GPT-2 | 2.00× | +13 | +44 | +186 | +613 | −16 | −5 |
| GPT-2 | 4.00× | +16 | +82 | +241 | +1,130 | −43 | −18 |
| Qwen2.5-0.5B | 0.50× | +3 | +12 | +65 | +163 | −8 | −1 |
| Qwen2.5-0.5B | 1.00× | +5 | +19 | +103 | +294 | −14 | 0 |
| Qwen2.5-0.5B | 2.00× | +9 | +40 | +176 | +517 | −31 | −12 |
| Qwen2.5-0.5B | 4.00× | +13 | +76 | +235 | +842 | −59 | −31 |

**Table 3.** Uniform oracle versus single-token target oracle across bonus scales $0.50\times$ to $4.00\times b_0$, alongside ungated `uniform` and `induction_top4_norm` on fresh WikiText-2. Single-token target oracles unlock five to six times more prose net gain than uniform oracles, yet frozen induction-head attention still declines above $1.00\times b_0$.

## Discussion

Taken together, our five studies on copy bonuses draw a sharp boundary between what frozen inference-time rules can and cannot do on ordinary prose. Uniform prefix boosting recovers +58 to +98 LAMBADA answers at the cost of 0 to −14 on fresh WikiText-2. Scalar context gates over frozen representations lift LAMBADA over random-gate nulls and reach +3 on GPT-2 WikiText-2, while stalling on Pythia-70m and Qwen2.5-0.5B. Replacing the uniform prefix mask with token-selective weights shows that moving past +3 on WikiText-2 demands two separate ingredients. The rule needs both a context gate that suppresses non-copyable positions and an accurate token-level pointer distribution that separates the target token from rival prefix tokens.

Frozen induction-head attention partially supplies that second ingredient on GPT-2 and Qwen2.5-0.5B. Peak-normalised top-4 induction-head attention combined with the local-scope soft gate pushes GPT-2 to +4 on WikiText-2 (+58 LAMBADA, +3 ARC-Easy, 0.0035 nats KL divergence). On Qwen2.5-0.5B, ungated `induction_top4_norm` eliminates the −14 WikiText-2 net gain of uniform boosting while keeping 90% of LAMBADA net gain. Yet two failure modes stop frozen induction-head attention from unlocking the +19 to +82 single-token target oracle ceiling. First, in smaller 6-layer models such as Pythia-70m, induction heads are noisy enough that peak-normalised selection hurts copyable items (−6 copyable net gain). Second, across all three models, the literal prefix-matching criterion used here selects heads tuned to exact `[A][B] … [A] → [B]` repeats (Olsson et al., 2022) without supervision over semantic fit. That leaves raw induction-head attention inside the 20-seed random-head null on WikiText-2.

This resolves the contrast with pointer sentinel mixture models (Merity et al., 2016) and nearest-neighbour language models (Khandelwal et al., 2019). Both succeed on WikiText because their token-level pointer or retrieval probabilities are **learned or key-matched in semantic hidden space**, not read off raw position-based recency or unsupervised induction-head weights. Breaking cleanly past +3 across all three models therefore points beyond frozen heuristic weights. The natural next step is a lightweight trained pointer head over frozen residual states—analogous to a frozen-backbone pointer sentinel—that learns both *when* to copy and *which* prefix token to promote.

## Limitations

- **Unweighted head averages and fixed head counts:** We average attention uniformly across top-4 and top-8 corpus-discovered induction heads rather than learning per-head weights on corpus cross-entropy, which could down-weight noisy heads on Pythia-70m.
- **Frozen heuristic weights only:** We evaluate zero-training token weights (leading prefix token, recency, and raw or peak-normalised induction-head attention). A trained bilinear or cross-attention pointer head over frozen hidden states remains untested.
- **Small model scale and 1,000-passage WikiText-2 sample:** Single-item flips on 1,000 WikiText-2 passages represent large relative swings near the +1 to +4 range, and larger models with sharper induction circuits could exhibit higher attention-selected net gain.

## Conclusion

Token-selective copy bonuses based on frozen heuristics do not break cleanly past +3 net gain on fresh WikiText-2 across Pythia-70m, GPT-2, and Qwen2.5-0.5B. Zero of 231 ungated mechanism–scale evaluations exceed +3 (ceilings +2, +3, and +1). Although pairing the local-scope soft gate with peak-normalised induction-head attention reaches +4 on GPT-2 (+58 LAMBADA, +3 ARC-Easy, 0.0035 nats KL divergence), Pythia-70m stays at most +2 and Qwen2.5-0.5B stays at most +1. Leading-token-only boosting proves greedy-equivalent to uniform boosting while trimming gated KL divergence by 21%–42%, recency weighting destroys LAMBADA net gain, and raw induction-head attention cuts KL divergence by 88%–97% while matching a 20-seed random-head null on WikiText-2. Because single-token target oracles reach +66 to +82 on WikiText-2 (five to six times the uniform oracle), overcoming ordinary prose's bottleneck requires a trained token-level pointer distribution rather than frozen recency or induction-head heuristics.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. Proceedings of the 40th International Conference on Machine Learning. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). *Think you have solved question answering? Try ARC, the AI2 Reasoning Challenge*. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457).
- Khandelwal, U., Levy, O., Jurafsky, D., Zettlemoyer, L., & Lewis, M. (2019). *Generalization through memorization: Nearest neighbor language models*. International Conference on Learning Representations (ICLR 2020). [arXiv:1911.00172](https://arxiv.org/abs/1911.00172).
- McDougall, C., Conmy, A., Rushing, C., McGrath, T., & Nanda, N. (2023). *Copy suppression: Comprehensively understanding an attention head*. [arXiv:2310.04625](https://arxiv.org/abs/2310.04625).
- Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2016). *Pointer sentinel mixture models*. International Conference on Learning Representations (ICLR 2017). [arXiv:1609.07843](https://arxiv.org/abs/1609.07843).
- Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., Drain, D., Ganguli, D., Hatfield-Dodds, Z., Hernandez, D., Johnston, S., Jones, A., Kernion, J., Lovitt, L., . . . Olah, C. (2022). *In-context learning and induction heads*. Transformer Circuits Thread. [arXiv:2209.11895](https://arxiv.org/abs/2209.11895).
- Paperno, D., Kruszewski, G., Lazaridou, A., Pham, Q. N., Bernardi, R., Pezzelle, S., Baroni, M., Boleda, G., & Fernández, R. (2016). *The LAMBADA dataset: Word prediction requiring a broad discourse context*. Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics. [arXiv:1606.06031](https://arxiv.org/abs/1606.06031).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. OpenAI technical report. [https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2023). *Efficient streaming language models with attention sinks*. International Conference on Learning Representations (ICLR 2024). [arXiv:2309.17453](https://arxiv.org/abs/2309.17453).
- Yang, A., Yang, B., Hui, B., Zheng, B., Yu, B., Zhou, C., Li, C., Li, C., Liu, D., Huang, F., Dong, G., Wei, H., Lin, H., Tang, J., Wang, J., Yang, J., Tu, J., Zhang, J., Ma, J., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### Reproduce

We produced all 1,425 result rows in `papers/token-selective-copy-bonus/results.jsonl` and all three figures on Apple MPS in 32-bit precision with eager attention and zero benchmark tuning (corpus split seed 16258, random-head null seed 16413):

```bash
uv run python -m scripts.copy_bonus_selective \
  --out papers/token-selective-copy-bonus/results.jsonl \
  --corpus corpus.jsonl \
  --device mps
uv run python scripts/paper_figures.py
```

Antigravity (Gemini agentic workflow) ran the analysis, writing, and independent reviews under the maintainer's protocol. We list no model or agent as an author.
