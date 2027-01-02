# Lightweight token-level pointer heads over frozen residual states stall at or below zero on fresh WikiText-2

Frozen heuristic copy bonuses stall near zero on fresh WikiText-2 even though single-token target oracles reach +66 to +82 net gain. That gap leaves open whether a learned token-level pointer head over frozen residual states can close the prose deficit. Across Pythia-70m, GPT-2, and Qwen2.5-0.5B with zero benchmark tuning, we train five lightweight low-rank ($r = 64$, 66K–173K parameters) pointer heads on leakage-free corpus text. The heads span preceding-state, current-state, dual-state, and no-distance pointer sentinel mixtures plus an end-to-end additive logit-shift head. We evaluate them across three seeds, six strength multipliers, five-seed shuffled-key ablations, and five-seed KL-matched random-initialisation nulls. We found that zero of 15 primary architecture runs (−6 to 0) and zero of 36 strength-sweep runs (−9 to 0) exceed 0 net gain on fresh WikiText-2. Only one of nine seed-stability runs reaches +1, and held-out LAMBADA net gain drops to −17 to +6. Pointer sentinel mixtures cut GPT-2 validation NLL change to −0.125 nats yet inflate KL divergence to 0.082–0.640 nats. Sentinel copy mass separates copyable tokens near chance (0.473–0.570 AUROC) and top-1 pointer accuracy stays at 0.3%–10.5%. Closing ordinary prose's copy gap requires richer multi-layer or jointly trained representations rather than a shallow pointer head over frozen final-layer states.

**Status:** Published 2027-01-02. Changes since are in the addenda at the end.

## Introduction

Uniform prefix copy bonuses—adding a single scalar shift to the logits of every distinct prefix token—recover +58 to +98 missed words on held-out LAMBADA across Pythia-70m, GPT-2, and Qwen2.5-0.5B, as shown in our [confirmation study](../copy-bonus-confirmation/README.md). Here a gain is a previously wrong item that becomes right under the intervention, a loss is the reverse, and net gain is gains less losses. A copyable item has its target token sequence inside the prefix, and all other items are non-copyable. On 1,000 fresh WikiText-2 passages, however, roughly 74% of endings are non-copyable, so uniform prefix copy bonuses stall at 0, −2, and −14 net gain.

Subsequent inference-time studies narrowed that prose bottleneck to token selection. Scalar context gates trained on corpus features reached +3 net gain on fresh WikiText-2 only on GPT-2 in our [non-linear joint-gate study](../nonlinear-joint-copy-gate/README.md). Replacing the uniform prefix mask with 11 frozen token-selective mechanisms in our [token-selective study](../token-selective-copy-bonus/README.md) reached +4 on gated GPT-2 (+58 LAMBADA, 0.0035 nats KL divergence), yet stalled at +2 on Pythia-70m and +1 on Qwen2.5-0.5B. Here KL divergence is the mean next-token Kullback–Leibler divergence between the frozen model and the shifted model on ordinary corpus text. Crucially, single-token target oracles ($w^*(v) = \mathbf{1}[v = y \land y \in S]$ for target token $y$ and distinct prefix token set $S$) reached +66, +82, and +76 on fresh WikiText-2. That is five to six times the ceiling of the uniform oracle ($w(v) = \mathbf{1}[y \in S \land v \in S]$).

That fivefold gap suggested a direct hypothesis. Frozen recency and induction-head heuristics fail because they do not learn *when* to copy or *which* prefix token to promote in semantic hidden space. In contrast, Merity et al. (2016) cut WikiText-2 test perplexity from the 96.3 Variational LSTM baseline (100.9 for their own base LSTM) to 80.8 with a Pointer Sentinel Mixture Model that learns a query–key pointer distribution and a sentinel gate over recent hidden states. This study tests whether a lightweight corpus-trained token-level pointer head (a low-rank query–key attention module with a learned sentinel gate over frozen post-final-norm residual states) breaks cleanly past +4 net gain on fresh WikiText-2 across all three models. We require that gain without losing held-out LAMBADA net gain or raising KL divergence. It contributes to [question 2](../../docs/research-questions.md). Our contributions are:

- A zero-benchmark-tuning comparison of five corpus-trained token-level pointer heads ($r = 64$, 66K–173K trainable parameters, under 0.25% of Pythia-70m) across Pythia-70m, GPT-2, and Qwen2.5-0.5B. The five heads cover preceding-state, current-state, dual-state, and no-distance pointer sentinel mixtures plus an end-to-end additive logit-shift head.
- A three-seed stability check for the dual-state mixture, a six-point strength sweep ($0.25\times$ to $2.00\times$), and matched five-seed permutation and untrained random controls.
- A diagnostic breakdown of gate discrimination (area under the receiver operating characteristic curve, AUROC) and token-selection accuracy. That breakdown explains why a shallow head over frozen final-layer states lowers GPT-2 validation NLL change (validation cross-entropy change relative to the frozen model) to −0.125 nats while stalling at or below zero on greedy prose accuracy.

## Related work

Our earlier studies established the uniform copy-bonus baseline across Pythia-70m (Biderman et al., 2023), GPT-2 (Radford et al., 2019), and Qwen2.5-0.5B (Yang et al., 2024) in [the initial](../copy-bonus/README.md) and [confirmation](../copy-bonus-confirmation/README.md) studies. We then tested scalar context gating in our [context-gated](../context-gated-copy-bonus/README.md), [benefit-targeted](../benefit-targeted-copy-gate/README.md), and [non-linear joint-gate](../nonlinear-joint-copy-gate/README.md) studies, followed by frozen recency and induction-head weights in our [token-selective study](../token-selective-copy-bonus/README.md).

Outside work achieves large WikiText perplexity reductions with learned or retrieved token-level copy distributions. Merity et al. (2016) introduced the Pointer Sentinel Mixture Model. It projects a recurrent hidden state into a query, scores inner products against recent hidden states plus a learned sentinel vector, and interpolates the pointer distribution with the vocabulary softmax. Unlike our frozen-backbone setting, Merity et al. (2016) trained the recurrent backbone and pointer head jointly by truncated backpropagation through time over 100 steps. Khandelwal et al. (2019) achieved large WikiText-103 perplexity reductions over a frozen transformer by interpolating next-token probabilities with a nearest-neighbour datastore indexed by context hidden states ($k$NN-LM). That method relies on 103 million stored WikiText-103 keys (and up to 2.87 billion on Wiki-3B) rather than a short in-context prefix. In frozen transformers, Olsson et al. (2022) showed that induction heads match preceding token context to copy repeated subsequences, whereas McDougall et al. (2023) identified late-layer copy-suppression heads that subtract logits from predicted prefix tokens. Here we test whether a shallow token-level pointer head over frozen post-final-norm residual states recovers pointer-sentinel improvements on LAMBADA (Paperno et al., 2016), WikiText-2 (Merity et al., 2016), and ARC-Easy (Clark et al., 2018).

## Method

We evaluate Pythia-70m (Biderman et al., 2023), GPT-2 (Radford et al., 2019), and Qwen2.5-0.5B (Yang et al., 2024) in 32-bit precision on Apple MPS with frozen weights and zero benchmark tuning.

### Length-normalised pointer sentinel head and integration modes

At prediction position $t$ we observe prefix $x_{0:t}$, distinct prefix token set $S_t \subseteq V$, base logits $s_t(v)$, base probabilities $p_{\text{base}}(v \mid x_{0:t})$, and frozen post-final-norm residual states $h_0, \dots, h_t \in \mathbb{R}^d$. We standardise each hidden state using corpus-train mean and standard deviation: $\tilde{h}_j = (h_j - \mu) / \sigma$. A low-rank query projection $q_t = W_q \tilde{h}_t + b_q \in \mathbb{R}^r$ ($r = 64$) scores each valid prefix key $k_j = W_k u_j + b_k \in \mathbb{R}^r$ with scaled dot-product attention and an optional two-parameter relative-distance bias:

$$a_{t, j} = \frac{q_t^\top k_j}{\sqrt{r}} + c_1 \log(1 + t - j) + c_2 \mathbf{1}[t = j].$$

A linear sentinel scorer produces $z_{\text{sent}, t} = w_s^\top \tilde{h}_t + b_s$. An unnormalised softmax denominator $\sum_{j} e^{a_{t,j}}$ grows linearly with prefix length $n_{\text{keys}, t}$ (from 64 tokens during corpus training to 512 tokens during KL-divergence evaluation). We therefore add $\log n_{\text{keys}, t}$ to the sentinel logit so that the resting sentinel probability $g_t \in (0, 1)$ stays invariant to prefix length:

$$\alpha_{t, j} = \frac{\exp(a_{t, j})}{\exp(z_{\text{sent}, t} + \log n_{\text{keys}, t}) + \sum_{j'} \exp(a_{t, j'})}, \qquad g_t = 1 - \sum_{j} \alpha_{t, j}.$$

Here $1 - g_t$ is the sentinel copy mass. Summing pointer probabilities over repeated occurrences of each token $v \in S_t$ gives the token-level pointer mass $p_{\text{ptr}}(v \mid x_{0:t}) = \sum_{j : x_j = v} \alpha_{t, j}$. We compare two integration modes:

- **Pointer sentinel mixture (`mixture`):** Directly following Merity et al. (2016), we interpolate the base distribution with the token-level pointer mass:

$$p_{\text{mix}}(v \mid x_{0:t}) = g_t \, p_{\text{base}}(v \mid x_{0:t}) + p_{\text{ptr}}(v \mid x_{0:t}).$$

- **Additive logit-shift head (`logit_bonus`):** We use the identical token-level pointer mass $p_{\text{ptr}}(v \mid x_{0:t})$ with a learned positive scale $b = \mathrm{softplus}(\beta)$ to shift prefix logits: $s'_t(v) = s_t(v) + b \cdot p_{\text{ptr}}(v \mid x_{0:t})$. We initialise $b$ at each model's base bonus $b_0$ from our [confirmation study](../copy-bonus-confirmation/README.md) ($0.6444$, $0.6144$, and $0.5966$).

We also evaluate a non-negative strength multiplier $\lambda \ge 0$ that scales pointer odds at inference time. Shifting the sentinel logit by $-\log \lambda$ yields $g_t(\lambda) = g_t / (g_t + \lambda (1 - g_t))$ and $p_{\text{ptr}}^{(\lambda)}(v) = \lambda \, p_{\text{ptr}}(v) / (g_t + \lambda (1 - g_t))$ in mixture mode, and effective scale $\lambda b$ in logit-shift mode. Setting $\lambda = 0$ recovers the frozen base model identically. We compute exact KL divergence in mixture mode in closed form without materialising full-vocabulary modified probabilities:

$$\mathrm{KL}\bigl(p_{\text{base}} \,\|\, p_{\text{mix}}\bigr) = -(1 - p_{\text{base}}(S_t)) \log g_t(\lambda) + \sum_{v \in S_t} p_{\text{base}}(v) \log \frac{p_{\text{base}}(v)}{g_t(\lambda) p_{\text{base}}(v) + p_{\text{ptr}}^{(\lambda)}(v)}.$$

### Five architectures, corpus-only training, controls, and diagnostics

We train all five architectures strictly on the leakage-free `fineweb-edu` corpus split (revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, licence ODC-By, seed 16258, zero documents dropped). That split gives 1,046–1,053 training windows and 267–270 validation windows of length 64 tokens, supervising every position $t \in [4, 62]$:

1. **Preceding-state sentinel (`ptr_sentinel_prev`):** Mixture head with key $u_j = \tilde{h}_{j-1}$ for $j \ge 1$ (induction-aligned context key predicting $x_j$, 66K–116K parameters).
2. **Current-state sentinel (`ptr_sentinel_curr`):** Mixture head with key $u_j = \tilde{h}_j$ for $j \ge 0$ (Merity et al., 2016 state key, 66K–116K parameters).
3. **Dual-state sentinel (`ptr_sentinel_dual`):** Mixture head with concatenated key $u_j = [\tilde{h}_{j-1}, \tilde{h}_j]$ for $j \ge 1$ plus relative-distance bias (99K–173K parameters), trained across three seeds (16465, 16466, 16467).
4. **No-distance dual sentinel (`ptr_sentinel_nodist`):** Ablation of `ptr_sentinel_dual` removing $c_1$ and $c_2$ to isolate semantic hidden-state matching from recency.
5. **Additive logit-shift dual head (`ptr_logit_dual`):** Dual-key pointer head trained end-to-end under exact shifted next-token cross-entropy in logit space.

Each head trains with AdamW (Loshchilov & Hutter, 2019) at learning rate $3 \times 10^{-3}$, weight decay $10^{-2}$ on 2D weights and $0$ on biases and scalars, cosine decay over 30 epochs, batch size 64, and gradient clip norm 1.0. We initialise sentinel bias at $+3.0$ so $g_t \approx 0.953$. We keep the checkpoint with lowest exact validation NLL change on corpus validation, with zero benchmark peeking.

To separate learned key matching from generic pointer mixing, we run two five-seed controls (seeds 16501–16505) per model. The **shuffled-key ablation** permutes prefix keys within each prefix while keeping `ptr_sentinel_dual`'s trained sentinel gate intact. The **KL-matched random-initialisation null** uses untrained random pointer heads and sets each head's strength multiplier $\lambda$ by binary search to match `ptr_sentinel_dual`'s exact KL divergence. We also record three per-position diagnostics on each greedy benchmark's first target token. **Copyability AUROC** is the AUROC of sentinel copy mass $1 - g_t$ separating copyable items from non-copyable items, and **missed-copy AUROC** separates missed copyable items from all other items. **Top-1 pointer accuracy** is the fraction of copyable items, or missed copyable items, where $\mathrm{argmax}_{v \in S_t} p_{\text{ptr}}(v \mid x_{0:t})$ equals the true target $y$.

We evaluate on the exact benchmark splits of held-out LAMBADA (4,122 items, `EleutherAI/lambada_openai`, revision `900124bf3b8235c6daf21033af9948b3f07346c4`, MIT licence, Paperno et al., 2016) and fresh WikiText-2 (1,000 passages, `Salesforce/wikitext`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`, CC BY-SA 3.0, Merity et al., 2016). We also evaluate ARC-Easy (2,376 items, `allenai/ai2_arc`, revision `210d026faf9955653af8916fad021475a3f00453`, card header CC BY-SA 4.0, Clark et al., 2018) and the two 512-token KL-divergence windows.

## Do corpus-trained pointer heads break past +4 on fresh WikiText-2?

Across all 15 primary architecture runs (five architectures across three models), **zero** exceed 0 net gain on fresh WikiText-2 (Figure 1 and Table 1). Fresh WikiText-2 net gain spans −5 to 0 on Pythia-70m, −6 to 0 on GPT-2, and 0 across every architecture on Qwen2.5-0.5B. Across all nine seed-stability runs of `ptr_sentinel_dual`, only one single run (Pythia-70m seed 16466) reaches +1 (+1 copyable / 0 non-copyable, +10 LAMBADA, 0.0744 nats KL divergence), while the other eight runs range from −4 to 0.

![Held-out LAMBADA and fresh WikiText-2 net gain across five corpus-trained pointer heads](media/pointer_tradeoff.svg)

**Figure 1.** Corpus-trained pointer heads stall at or below zero on fresh WikiText-2. Top row: held-out LAMBADA net gain for seed 16465 (filled circle) and the 3-seed range of `ptr_sentinel_dual` (open bar). Bottom row: fresh WikiText-2 net gain against the 0 baseline (solid) and +4 target (dashed).

Simultaneously, corpus-trained token-level pointer heads lose almost all of the long-range copying benefit that uniform and induction-head copy bonuses achieved on held-out LAMBADA. Across the 15 primary runs, held-out LAMBADA net gain spans −5 to +6 on Pythia-70m (against +94 for the uniform copy bonus) and −17 to 0 on GPT-2 (against +98 uniform and +58 gated induction-head copy bonus). On Qwen2.5-0.5B it spans −2 to +2 (against +58 uniform). Even where a head achieves small positive ARC-Easy shifts (+4 to +6 on Pythia-70m mixtures, +2 to +4 on GPT-2 mixtures, and +6 on GPT-2 `ptr_logit_dual`), it does so without recovering missed prose copies on WikiText-2 or discourse copies on LAMBADA.

| Model | Architecture | Params | Validation NLL change | KL divergence (nats) | LAMBADA | WikiText-2 (cp / nc) | ARC-Easy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | `ptr_sentinel_prev` | 66,179 | +0.00272 | 0.0333 | +6 | 0 (0 / 0) | +6 |
| Pythia-70m | `ptr_sentinel_curr` | 66,179 | +0.00612 | 0.0363 | +1 | 0 (0 / 0) | +5 |
| Pythia-70m | `ptr_sentinel_dual` | 98,947 | +0.01531 | 0.1354 | −4 | −2 (0 / −2) | +4 |
| Pythia-70m | `ptr_sentinel_nodist` | 98,945 | +0.01692 | 0.1889 | −5 | −5 (−1 / −4) | +5 |
| Pythia-70m | `ptr_logit_dual` | 98,948 | −0.00084 | 0.0002 | 0 | 0 (0 / 0) | 0 |
| GPT-2 | `ptr_sentinel_prev` | 99,203 | −0.12026 | 0.0823 | 0 | 0 (0 / 0) | +2 |
| GPT-2 | `ptr_sentinel_curr` | 99,203 | −0.12468 | 0.1387 | −17 | −1 (0 / −1) | +2 |
| GPT-2 | `ptr_sentinel_dual` | 148,355 | −0.09480 | 0.6403 | −9 | −2 (−1 / −1) | −5 |
| GPT-2 | `ptr_sentinel_nodist` | 148,353 | −0.07493 | 0.5881 | −3 | 0 (0 / 0) | +4 |
| GPT-2 | `ptr_logit_dual` | 148,356 | −0.01421 | 0.0092 | −10 | −6 (−2 / −4) | +6 |
| Qwen2.5-0.5B | `ptr_sentinel_prev` | 115,715 | +0.00829 | 0.0252 | −2 | 0 (0 / 0) | −5 |
| Qwen2.5-0.5B | `ptr_sentinel_curr` | 115,715 | +0.00652 | 0.0236 | +2 | 0 (0 / 0) | −3 |
| Qwen2.5-0.5B | `ptr_sentinel_dual` | 173,059 | +0.00928 | 0.0944 | −2 | 0 (0 / 0) | +2 |
| Qwen2.5-0.5B | `ptr_sentinel_nodist` | 173,057 | +0.01011 | 0.1142 | −1 | 0 (0 / 0) | 0 |
| Qwen2.5-0.5B | `ptr_logit_dual` | 173,060 | 0.00000 | 0.0000 | −1 | 0 (0 / 0) | 0 |

**Table 1.** Primary architecture comparison (seed 16465) across all three models, showing overall, copyable (cp), and non-copyable (nc) fresh WikiText-2 net gain. Zero of 15 runs exceed 0 net gain on fresh WikiText-2, and pointer sentinel mixtures incur large KL divergence even when GPT-2 validation NLL change is strongly negative.

The validation NLL change column reveals a striking divergence between log-likelihood and greedy accuracy. On Pythia-70m and Qwen2.5-0.5B, none of the four mixture heads beat the frozen base model on validation NLL change (+0.00272 to +0.01692 nats on Pythia-70m, and +0.00652 to +0.01011 nats on Qwen2.5-0.5B, selecting epoch 1 in every Qwen2.5-0.5B mixture run). On GPT-2, however, every pointer head lowers validation NLL change substantially—down to **−0.12468 nats** for `ptr_sentinel_curr` and **−0.12026 nats** for `ptr_sentinel_prev` (and −0.09155 to −0.10291 nats across all three seeds of `ptr_sentinel_dual`). Yet those large cross-entropy reductions translate into **−17 to 0** on LAMBADA and **−6 to 0** on WikiText-2. Cross-entropy rewards hedging probability mass onto prefix tokens to smooth tail surprises in GPT-2's older distribution, even when the pointer's top choice fails to overtake the wrong argmax.

## How do mixture and logit-shift heads compare on KL divergence and controls?

Comparing probability-space mixtures against additive logit shifts—and testing trained heads against five-seed shuffled-key ablations and KL-matched random-initialisation nulls—exposes the cost of mixture interpolation (Figure 2 and Table 2).

First, **pointer sentinel mixtures inflate KL divergence by one to two orders of magnitude** relative to both `ptr_logit_dual` and our earlier gated induction-head baseline (0.0035 nats on GPT-2). On the two 512-token KL-divergence windows, `ptr_sentinel_dual` reaches **0.1354 nats** on Pythia-70m (3-seed range 0.0617–0.1354), **0.6403 nats** on GPT-2 (3-seed range 0.1558–0.6403), and **0.0944 nats** on Qwen2.5-0.5B (3-seed range 0.0152–0.0944). Removing the relative-distance bias (`ptr_sentinel_nodist`) raises KL divergence further on Pythia-70m (0.1889 nats) and Qwen2.5-0.5B (0.1142 nats). In contrast, `ptr_logit_dual` keeps KL divergence at **0.0002 nats** (Pythia-70m), **0.0092 nats** (GPT-2), and **0.0000 nats** (Qwen2.5-0.5B) while matching or improving validation NLL change on all three models (−0.00084, −0.01421, and 0.00000 nats). The geometric reason is direct: in a mixture $g_t p_{\text{base}} + p_{\text{ptr}}$, every non-prefix token pays a multiplicative penalty $-\log g_t$, so even moderate sentinel opening drives steep KL divergence when the pointer disagrees with the base model.

![KL divergence across architectures and five-seed shuffled-key ablations and KL-matched random-initialisation nulls](media/pointer_kl_and_ablation.svg)

**Figure 2.** Pointer mixtures inflate KL divergence while matching shuffled-key ablations. Top row: exact KL divergence (nats) across all five architectures (`ptr_logit_dual` as open square, mixtures as filled circle). Bottom row: trained `ptr_sentinel_dual` (filled circle) against five-seed shuffled-key ablations and KL-matched random-initialisation nulls (open bar min–max, bold tick median) on fresh WikiText-2.

Second, **matched five-seed controls show that learned key matching prevents catastrophic damage on GPT-2 yet never creates a positive prose net gain** (Table 2). On GPT-2, the KL-matched random-initialisation null at 0.6403 nats KL divergence collapses to a median of **−90** [−104, −86] on LAMBADA and **−9** [−10, −7] on WikiText-2, whereas trained `ptr_sentinel_dual` limits the damage to −9 LAMBADA and −2 WikiText-2. The shuffled-key ablation gives −7 [−8, −5] on LAMBADA and −2 [−2, −1] on WikiText-2—indistinguishable from the unshuffled trained head on WikiText-2. On Pythia-70m, the KL-matched random-initialisation null actually beats `ptr_sentinel_dual` on LAMBADA (+10 [+9, +10] against −4) and ties it on WikiText-2 (−1 [−2, +1] against −2), because a near-uniform random pointer over prefix tokens behaves like a weak uniform copy bonus. On Qwen2.5-0.5B, trained `ptr_sentinel_dual`, the shuffled-key ablation, and the KL-matched random-initialisation null all cluster within −6 to +1 on LAMBADA and −1 to 0 on WikiText-2.

| Model | Arm | LAMBADA med [min, max] | WikiText-2 med [min, max] | ARC-Easy med [min, max] | KL divergence (nats) |
| --- | --- | --- | --- | --- | --- |
| Pythia-70m | `ptr_sentinel_dual` (trained) | −4 | −2 | +4 | 0.1354 |
| Pythia-70m | Shuffled-key ablation (5 seeds) | −11.0 [−13, −7] | −2.0 [−2, −1] | +3.0 [−2, +5] | 0.1380 |
| Pythia-70m | KL-matched random-init null (5 seeds) | +10.0 [+9, +10] | −1.0 [−2, +1] | +5.0 [+1, +5] | 0.1354 |
| GPT-2 | `ptr_sentinel_dual` (trained) | −9 | −2 | −5 | 0.6403 |
| GPT-2 | Shuffled-key ablation (5 seeds) | −7.0 [−8, −5] | −2.0 [−2, −1] | −11.0 [−19, +3] | 0.5827 |
| GPT-2 | KL-matched random-init null (5 seeds) | −90.0 [−104, −86] | −9.0 [−10, −7] | −6.0 [−8, −6] | 0.6403 |
| Qwen2.5-0.5B | `ptr_sentinel_dual` (trained) | −2 | 0 | +2 | 0.0944 |
| Qwen2.5-0.5B | Shuffled-key ablation (5 seeds) | −5.0 [−6, −4] | 0.0 [0, 0] | −3.0 [−6, −1] | 0.0951 |
| Qwen2.5-0.5B | KL-matched random-init null (5 seeds) | 0.0 [0, +1] | −1.0 [−1, −1] | +2.0 [−1, +4] | 0.0944 |

**Table 2.** Trained `ptr_sentinel_dual` against five-seed shuffled-key ablations and five-seed KL-matched random-initialisation nulls across all three models. On GPT-2, training avoids the −90 LAMBADA and −9 WikiText-2 collapse of random mixing, yet never improves on the base model.

## Why do strength sweeps and diagnostics rule out a shallow final-layer pointer?

Sweeping the strength multiplier $\lambda \in \{0.25, 0.50, 0.75, 1.00, 1.50, 2.00\}$ shows that the failure is not a calibration artefact (Figure 3). Across all 36 strength-sweep runs (two dual-key heads across six strength multipliers and three models), fresh WikiText-2 net gain never exceeds **0**. Pythia-70m stays at −2 to −1 under `ptr_sentinel_dual` and 0 under `ptr_logit_dual`. GPT-2 stays at −2 to 0 under `ptr_sentinel_dual` and drops from 0 to −9 under `ptr_logit_dual`, while Qwen2.5-0.5B stays at 0 across all 12 runs. On held-out LAMBADA, raising $\lambda$ to $2.00\times$ pushes GPT-2 down to −19 (`ptr_sentinel_dual`, 0.7118 nats KL divergence) and −17 (`ptr_logit_dual`, 0.0398 nats KL divergence), while Pythia-70m reaches at most +2 (`ptr_logit_dual` at $1.50\times$).

![Animated strength sweep from 0.25x to 2.00x comparing Sentinel dual and Logit dual on fresh WikiText-2](media/pointer_frontier.svg)

**Figure 3.** Strength sweeps keep fresh WikiText-2 at or below zero across both heads. Fresh WikiText-2 net gain across six measured strength multipliers ($\lambda = 0.25$ to $2.00$) for `ptr_sentinel_dual` (bold) and `ptr_logit_dual` (dashed) against the +4 target (dotted). Moving markers step through the six measured strength multipliers.

Per-position diagnostics on both benchmarks pinpoint the exact two failures behind that ceiling (Table 3). First, **sentinel copy mass ($1 - g_t$) separates copyable from non-copyable positions near chance**. Across all five architectures and all three models, copyability AUROC spans **0.473 to 0.570** (and missed-copy AUROC spans **0.468 to 0.562**)—far below the 0.665, 0.741, and 0.761 missed-copy AUROCs achieved by the six-feature local-scope gate in our [non-linear joint-gate study](../nonlinear-joint-copy-gate/README.md). On fresh WikiText-2, mean sentinel copy mass is nearly identical on copyable and non-copyable items (0.028 against 0.025 on Pythia-70m `ptr_sentinel_dual`, 0.019 against 0.015 on GPT-2, and 0.008 against 0.009 on Qwen2.5-0.5B).

| Model | Architecture | Benchmark | Mean sentinel copy mass (cp / nc) | Copyability AUROC | Missed-copy AUROC | Top-1 pointer accuracy (cp / missed) |
| --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | `ptr_sentinel_prev` | WikiText-2 | 0.025 / 0.021 | 0.504 | 0.499 | 10.5% / 4.9% |
| Pythia-70m | `ptr_sentinel_dual` | WikiText-2 | 0.028 / 0.025 | 0.521 | 0.532 | 8.1% / 7.0% |
| Pythia-70m | `ptr_sentinel_dual` | LAMBADA | 0.026 / 0.021 | 0.570 | 0.530 | 10.5% / 9.0% |
| Pythia-70m | `ptr_logit_dual` | WikiText-2 | 0.187 / 0.187 | 0.517 | 0.507 | 9.3% / 3.5% |
| GPT-2 | `ptr_sentinel_prev` | WikiText-2 | 0.015 / 0.015 | 0.496 | 0.476 | 9.8% / 3.7% |
| GPT-2 | `ptr_sentinel_dual` | WikiText-2 | 0.019 / 0.015 | 0.552 | 0.562 | 10.5% / 5.2% |
| GPT-2 | `ptr_sentinel_dual` | LAMBADA | 0.015 / 0.013 | 0.535 | 0.502 | 5.1% / 4.3% |
| GPT-2 | `ptr_logit_dual` | WikiText-2 | 0.967 / 0.956 | 0.560 | 0.527 | 7.4% / 3.0% |
| Qwen2.5-0.5B | `ptr_sentinel_prev` | WikiText-2 | 0.009 / 0.010 | 0.473 | 0.488 | 4.2% / 3.3% |
| Qwen2.5-0.5B | `ptr_sentinel_dual` | WikiText-2 | 0.008 / 0.009 | 0.498 | 0.515 | 3.9% / 2.4% |
| Qwen2.5-0.5B | `ptr_sentinel_dual` | LAMBADA | 0.011 / 0.012 | 0.489 | 0.503 | 2.1% / 2.1% |
| Qwen2.5-0.5B | `ptr_logit_dual` | WikiText-2 | 0.049 / 0.049 | 0.473 | 0.468 | 9.7% / 4.1% |

**Table 3.** Sentinel gate separation and top-1 pointer accuracy diagnostics across representative heads, split by copyable (cp), non-copyable (nc), and missed copyable items. Across every model and architecture, sentinel copy mass separates copyable tokens near chance (0.473–0.570 AUROC) and top-1 pointer accuracy on missed copies stays at 2.1%–9.0%.

Second, **top-1 pointer accuracy on copyable items reaches at most 10.5%**, and on *missed* copyable items it stays at **1.4%–7.0%** on fresh WikiText-2 and **0.3%–9.0%** on held-out LAMBADA. In other words, on more than 90% of missed copies, the learned query–key attention over frozen post-final-norm states places its highest weight on the *wrong* prefix token. Without accurate token selection, raising the strength multiplier $\lambda$ cannot recover missed copies and only degrades base predictions.

## Discussion

Together with our five preceding copy-bonus studies, these results complete a clean negative arc for post-hoc final-layer copy interventions on ordinary prose. The uniform copy bonus recovers +58 to +98 LAMBADA answers yet stalls at 0 to −14 on WikiText-2. Scalar context gates reach +3 on GPT-2 WikiText-2, and pairing a local-scope soft gate with peak-normalised induction-head attention reaches +4 on GPT-2 while stalling at +2 on Pythia-70m and +1 on Qwen2.5-0.5B. Replacing frozen heuristics with a corpus-trained token-level pointer head over frozen final-norm residual states does not break past +4 on any model. Instead, every primary architecture stays at or below 0 on WikiText-2 and loses the LAMBADA net gain.

Why did Merity et al. (2016) cut WikiText-2 test perplexity by 15.5 points over the Variational LSTM baseline (20.1 points over their own base LSTM) while our frozen-backbone pointer sentinel stalled at or below zero? Three structural differences separate the two regimes. First, **joint training versus frozen final-layer states:** a jointly trained recurrent backbone adapts its hidden states to act as discriminative pointer keys. In contrast, a frozen transformer's post-final-norm residual state $h_t$ already aligns with vocabulary unembedding directions, downstream of induction heads (Olsson et al., 2022) and late-layer copy-suppression heads (McDougall et al., 2023). That aligns with Khandelwal et al. (2019), who found that keying on the final feed-forward input after layer normalisation outperformed keying on the model output (16.06 against 17.07 WikiText-103 validation perplexity). Second, **cross-entropy tail smoothing versus greedy argmax:** on GPT-2, our pointer sentinel mixtures lowered validation NLL change to −0.125 nats, echoing perplexity reductions without improving greedy accuracy. Placing 1%–3% probability mass on prefix tokens reduces negative log-likelihood on rare surprises while failing to overturn wrong argmax predictions. Third, **corpus sample size and parameter count:** fitting 66K–173K query–key parameters on ~1,050 64-token `fineweb-edu` windows (~60,000 supervised positions) overfits quickly on Pythia-70m and Qwen2.5-0.5B, where validation NLL change never beats base and peaks at epoch 1 on Qwen2.5-0.5B.

This also explains why `ptr_logit_dual` behaves so differently from `ptr_sentinel_dual`. Additive logit shifts preserve base calibration when weights are small (0.0000–0.0092 nats KL divergence) and avoid the $-\log g_t$ penalty that drives mixture KL divergence to 0.09–0.64 nats. Yet neither integration mode overcomes the 1.4%–7.0% top-1 pointer accuracy ceiling on missed copies. Breaking cleanly past +4 across all three models therefore points beyond shallow final-layer pointer heads. Future work should test multi-layer intermediate key extraction paired with a larger corpus, or lightweight backbone adaptation such as LoRA (Hu et al., 2021) trained jointly with a pointer head.

## Limitations

- **Final-layer residual states only:** We read queries and keys exclusively from frozen post-final-norm residual states, excluding intermediate-layer residual streams and mid-layer induction-head outputs where prefix-matching features are strongest.
- **Modest corpus size and 64-token training windows:** Training 66K–173K parameters on ~1,050 64-token `fineweb-edu` windows (~60,000 positions) keeps zero benchmark leakage and matches our earlier corpus split, yet leaves high-dimensional bilinear heads prone to rapid overfitting on Pythia-70m and Qwen2.5-0.5B.
- **Small backbones and 1,000-passage WikiText-2 sample:** Larger models with sharper residual geometry or larger training corpora could yield higher pointer accuracy than the 70M–500M models tested here.

## Conclusion

Lightweight corpus-trained token-level pointer heads over frozen post-final-norm residual states do not break past +4 net gain on fresh WikiText-2 across Pythia-70m, GPT-2, and Qwen2.5-0.5B. Zero of 15 primary architecture runs (−6 to 0) and zero of 36 strength-sweep runs (−9 to 0) exceed 0 net gain on fresh WikiText-2. Only one of nine seed-stability runs reaches +1, and held-out LAMBADA net gain drops to −17 to +6. Although pointer sentinel mixtures cut GPT-2 validation NLL change to −0.125 nats, they inflate KL divergence to 0.082–0.640 nats while matching shuffled-key ablations on prose accuracy. Near-chance sentinel separation (0.473–0.570 AUROC) and low top-1 pointer accuracy on missed copies (1.4%–7.0% on WikiText-2) show that closing ordinary prose's copy gap requires richer mid-layer or jointly adapted representations rather than a shallow pointer head over frozen final-layer states.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. Proceedings of the 40th International Conference on Machine Learning. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). *Think you have solved question answering? Try ARC, the AI2 Reasoning Challenge*. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457).
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2021). *LoRA: Low-rank adaptation of large language models*. International Conference on Learning Representations (ICLR 2022). [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
- Khandelwal, U., Levy, O., Jurafsky, D., Zettlemoyer, L., & Lewis, M. (2019). *Generalization through memorization: Nearest neighbor language models*. International Conference on Learning Representations (ICLR 2020). [arXiv:1911.00172](https://arxiv.org/abs/1911.00172).
- Loshchilov, I., & Hutter, F. (2019). *Decoupled weight decay regularization*. International Conference on Learning Representations (ICLR 2019). [arXiv:1711.05101](https://arxiv.org/abs/1711.05101).
- McDougall, C., Conmy, A., Rushing, C., McGrath, T., & Nanda, N. (2023). *Copy suppression: Comprehensively understanding an attention head*. [arXiv:2310.04625](https://arxiv.org/abs/2310.04625).
- Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2016). *Pointer sentinel mixture models*. International Conference on Learning Representations (ICLR 2017). [arXiv:1609.07843](https://arxiv.org/abs/1609.07843).
- Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., Drain, D., Ganguli, D., Hatfield-Dodds, Z., Hernandez, D., Johnston, S., Jones, A., Kernion, J., Lovitt, L., . . . Olah, C. (2022). *In-context learning and induction heads*. Transformer Circuits Thread. [arXiv:2209.11895](https://arxiv.org/abs/2209.11895).
- Paperno, D., Kruszewski, G., Lazaridou, A., Pham, Q. N., Bernardi, R., Pezzelle, S., Baroni, M., Boleda, G., & Fernández, R. (2016). *The LAMBADA dataset: Word prediction requiring a broad discourse context*. Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics. [arXiv:1606.06031](https://arxiv.org/abs/1606.06031).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. OpenAI technical report. [https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Yang, A., Yang, B., Hui, B., Zheng, B., Yu, B., Zhou, C., Li, C., Li, C., Liu, D., Huang, F., Dong, G., Wei, H., Lin, H., Tang, J., Wang, J., Yang, J., Tu, J., Zhang, J., Ma, J., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### Reproduce

We produced all 252 result rows in `papers/pointer-head-copy-bonus/results.jsonl` and all three figures on Apple MPS in 32-bit precision with zero benchmark tuning (corpus split seed 16258, primary training seeds 16465–16467, control seeds 16501–16505):

```bash
uv run python -m scripts.copy_bonus_pointer \
  --out papers/pointer-head-copy-bonus/results.jsonl \
  --corpus corpus.jsonl \
  --device mps
uv run python scripts/paper_figures.py
```

Antigravity (Gemini agentic workflow) ran the analysis, writing, and independent reviews under the maintainer's protocol. We list no model or agent as an author.
