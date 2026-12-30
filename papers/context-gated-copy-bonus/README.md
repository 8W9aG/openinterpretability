# Copyability gates lose to random gating on LAMBADA because they select against missed copies

Can a context gate trained to predict when the next token repeats a prefix token retain the LAMBADA gains of a one-parameter copy bonus while avoiding losses on ordinary prose? An unconditional copy bonus raises held-out LAMBADA accuracy across Pythia-70m (+94), GPT-2 (+98), and Qwen2.5-0.5B (+58), yet finishes at 0, −2, and −14 net gain on 1,000 fresh WikiText-2 passages because 74% of those endings are non-copyable. We tested four zero-benchmark-tuning context gates trained on corpus text across all three models: base prefix probability mass, a post-final-norm hidden-state linear classifier, an attention-head direct-logit-push classifier, and their combination. We compared all four against ungated, 100-seed rate-matched random-gate, and oracle controls. We found that all four gates separate copyable from non-copyable tokens (corpus AUROC 0.715 to 0.921, benchmark AUROC 0.546 to 0.846). Yet 11 of 12 corpus-calibrated hard gates score strictly below their rate-matched random-gate null on LAMBADA (−1 to +73 against +6 to +85). Soft gating cuts corpus KL divergence by 55% to 91% but retains only 23% to 59% of ungated LAMBADA net gain while leaving WikiText-2 at −6 to +3. Gating a frozen model's copy bonus therefore requires targeting missed-copy benefit rather than raw copyability.

**Status:** Published 2026-12-30. Changes since are in the addenda at the end.

## Introduction

An unconditional copy bonus adds a single scalar to the logits of all distinct tokens already present in a prefix, recovering words that a language model misses despite their earlier appearance. In our [confirmation study](../copy-bonus-confirmation/README.md), this rule produced large improvements on held-out LAMBADA across Pythia-70m (+94), GPT-2 (+98), and Qwen2.5-0.5B (+58) while keeping ARC-Easy near baseline. On 1,000 fresh WikiText-2 passages, every model still improved on repeated endings (+5 to +10) yet finished at 0, −2, and −14 overall. Errors on fresh endings outweighed those improvements when only 26% of endings repeated an earlier token.

That trade-off raised a natural question: can a lightweight context gate—a scalar multiplier $g(x) \in [0, 1]$ computed from the prefix—turn the copy bonus on when the next token repeats an earlier word and leave it off otherwise? Pointer sentinel models (Merity et al., 2016) solve the analogous trade-off during end-to-end training by learning a scalar sentinel gate from the top recurrent hidden state. Inside frozen pretrained transformers, however, a context gate must separate repeated from unrepeated positions without retraining model weights and without tuning on the evaluation benchmarks.

This study tests whether four corpus-trained context gates solve the LAMBADA–WikiText-2 trade-off on Pythia-70m, GPT-2, and Qwen2.5-0.5B, contributing to [question 2](../../docs/research-questions.md). Our contributions are:

- A zero-benchmark-tuning comparison of four context gates across three frozen transformers: base prefix probability mass, a post-final-norm hidden-state linear classifier, an attention-head direct-logit-push linear classifier, and a combined linear classifier.
- A controlled evaluation against ungated copy bonuses, 100-seed rate-matched random-gate controls, and an oracle ceiling across held-out LAMBADA, fresh WikiText-2, ARC-Easy, and corpus distribution shift, reporting how often each gate opens on unrepeated endings.
- A 21-point threshold sweep and mechanistic head-weight analysis explaining why high-AUROC copyability classifiers lose to rate-matched random gating on LAMBADA.

## Related work

Our [earlier confirmation paper](../copy-bonus-confirmation/README.md) replicated the one-parameter copy bonus of our [initial study](../copy-bonus/README.md) across Pythia-70m (Biderman et al., 2023), GPT-2 (Radford et al., 2019), and Qwen2.5-0.5B (Yang et al., 2024). It showed that an unconditional scalar trades improvements on repeated targets against errors on unrepeated targets, matching the fixed retrieval weight of nearest-neighbour language models (Khandelwal et al., 2019).

Merity et al. (2016) introduced the pointer sentinel mixture model, which computes a scalar sentinel gate $g \in [0, 1]$ via a softmax over inner products with the last $L = 100$ hidden states plus a learned sentinel vector. It weights the vocabulary distribution by $g$ and the pointer distribution by $1 - g$. That model lowers WikiText-2 test perplexity from 96.3 to 80.8 when trained end to end, but the paper reports no ungated-pointer ablation, no random-gate control, and no aggregate error rate for $g$. Here we evaluate context gates on frozen transformers and include all three missing controls.

Inside pretrained transformers, dedicated attention heads regulate copying. Olsson et al. (2022) showed that induction heads attend back to repeated prefixes and write positive logits onto the following token, whereas McDougall et al. (2023) showed that late copy-suppression heads in GPT-2 attend to predicted prefix tokens and write negative logits onto them to calibrate confidence. Khandelwal et al. (2019) also found that late post-norm representations (specifically the final layer's feedforward input after layer norm) outperform earlier layers as retrieval keys. Drawing on these findings, we train linear classifiers on the post-final-norm hidden state right before the unembedding and on each head's write onto the leading prefix token.

We evaluate on the same three benchmarks as our [confirmation study](../copy-bonus-confirmation/README.md). LAMBADA (Paperno et al., 2016) tests high-copy narrative passages, WikiText-2 (Merity et al., 2016) supplies fresh expository passages with few repeated endings, and ARC-Easy (Clark et al., 2018) tests for unintended interference on multiple-choice science questions.

## Method

We evaluate Pythia-70m (Biderman et al., 2023), GPT-2 (Radford et al., 2019), and Qwen2.5-0.5B (Yang et al., 2024) in 32-bit precision on Apple MPS with zero-padding same-length batches.

### The context-gated copy bonus

At a prediction position with prefix sequence $x$ and distinct prefix token set $S \subseteq V$, a copy bonus adds a scalar shift to the logits of all tokens in $S$ before softmax normalisation. We set each model's base copy bonus $b_0$ to its missed-set value from our [confirmation study](../copy-bonus-confirmation/README.md): $b_0 = 0.6444$ for Pythia-70m, $0.6144$ for GPT-2, and $0.5966$ for Qwen2.5-0.5B. A context gate maps the prefix representation to $g(x) \in [0, 1]$ and shifts logits by

$$s'(v, x) = s(v) + g(x) \, b_0 \cdot \mathbf{1}[v \in S], \qquad p(v \mid x, g) = \frac{\exp(s'(v, x))}{\sum_{u \in V} \exp(s'(u, x))}.$$

We test two operating rules from each classifier's predicted copyability probability $q(x) \in (0, 1)$. A soft gate sets $g(x) = q(x)$, scaling the copy bonus smoothly by predicted copyability. A hard gate sets $g(x) = \mathbf{1}[q(x) \ge \tau]$ for a scalar threshold $\tau \in [0, 1]$.

### Four context gates and corpus-only calibration

All gates train strictly on passages from the explain corpus (`HuggingFaceFW/fineweb-edu`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, licence ODC-By). We first remove any corpus document whose normalised text contains any benchmark context (zero documents dropped across all three models). We then split the 500 documents 80/20 (seed 16258) into a corpus training split and a corpus validation split, slice up to three non-overlapping 64-token windows per document, and sample positions $12, 16, \dots, 60$. That yields 13,611 / 3,471 (Pythia-70m), 13,689 / 3,510 (GPT-2), and 13,598 / 3,484 (Qwen2.5-0.5B) training and validation positions, where 28.3% to 31.4% of next tokens repeat a prefix token.

At each position, the binary target is $\mathbf{1}[y \in S]$, indicating whether the true next token $y$ appears in the prefix. Let $p(S) = \sum_{v \in S} p(v)$ be the base model's prefix probability mass, $h_L(x) \in \mathbb{R}^{d}$ the post-final-norm residual state, and $v_{\text{in}}^*$ the highest-logit token in $S$ (the leading prefix token). For every attention head $(l, h)$ with pre-projection activation $a_{l,h}(x) \in \mathbb{R}^{d_h}$ and output projection slice $W_O^{(l,h)} \in \mathbb{R}^{d \times d_h}$, its direct logit push onto the leading prefix token relative to the vocabulary mean $\bar{w}_U$ is

$$\delta_{l,h}^*(x) = \bigl(W_O^{(l,h)} a_{l,h}(x)\bigr)^\top \bigl(W_U[v_{\text{in}}^*] - \bar{w}_U\bigr).$$

Positive values mean the head promotes $v_{\text{in}}^*$, whereas negative values mean it suppresses $v_{\text{in}}^*$ as in copy suppression (McDougall et al., 2023). We fit four L2-regularised logistic classifiers on the standardised corpus training split:

- **Prefix mass (`p_in`, 2 parameters):** $\mathrm{logit}(p(S))$, testing whether the base distribution already carries copyability.
- **Hidden classifier (`hidden_probe`, $d + 1$ parameters):** the post-final-norm residual vector $h_L(x)$ (513, 769, and 897 parameters).
- **Head classifier (`head_probe`, $L H + 1$ parameters):** the vector $\delta^*(x)$ across all attention heads (49, 145, and 337 parameters).
- **Combined classifier (`combined_probe`, $d + L H + 2$ parameters):** the concatenation $[h_L(x), \delta^*(x), \mathrm{logit}(p(S))]$.

For each gate we select the L2 inverse regularisation strength $C \in \{0.01, 0.1, 1.0\}$ that maximises corpus validation AUROC. We then select the calibrated hard threshold $\tau^* \in \{0.00, 0.05, \dots, 1.00\}$ that maximises greedy next-token accuracy improvement on the corpus validation split at $b_0$, breaking ties toward higher $\tau$. Zero benchmark items enter training or calibration.

### Benchmarks, controls and measures

We evaluate every model on the exact four item sets of our [confirmation study](../copy-bonus-confirmation/README.md):

- **LAMBADA held-out (4,122 items) and full (5,153 items):** `EleutherAI/lambada_openai` (`data/lambada_test.jsonl`, revision `900124bf3b8235c6daf21033af9948b3f07346c4`, MIT licence, Paperno et al., 2016).
- **WikiText-2 fresh passages (1,000 items):** `Salesforce/wikitext` (`wikitext-2-raw-v1/test-00000-of-00001.parquet`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`, CC BY-SA 3.0, Merity et al., 2016).
- **ARC-Easy (2,376 items):** `allenai/ai2_arc` (`ARC-Easy/test-00000-of-00001.parquet`, revision `210d026faf9955653af8916fad021475a3f00453`, card header CC BY-SA 4.0, Clark et al., 2018).

A gain is a previously wrong item that becomes right under the gated bonus, a loss is the reverse, and net gain is gains less losses. For greedy sets, a copyable item has its first target token in the prefix, all other items are non-copyable, and the copy base rate is the share of copyable items. On each greedy dataset we also measure gate discrimination by AUROC and average precision (AP), plus the open rate (share of items with $q(x) \ge \tau$) and the false-copy rate (share of non-copyable items with $q(x) \ge \tau$). We compute exact corpus KL divergence on the same two 512-token corpus windows via

$$\mathrm{KL}\bigl(p \,\|\, p(\cdot \mid x, g)\bigr) = \frac{1}{N} \sum_{i=1}^{N} \Bigl(\log\bigl(e^{b_i} p_i + 1 - p_i\bigr) - b_i \, p_i\Bigr), \qquad b_i = g(x_i) \, b_0.$$

We compare every gate against three controls: the ungated copy bonus ($g(x) = 1$), an oracle gate ($g^*(x) = \mathbf{1}[y \in S]$), and a rate-matched random-gate null. For each calibrated hard gate and benchmark, the random-gate null draws 100 independent Bernoulli masks (seeds 16258 to 16357) whose open probability equals that gate's exact open rate on that benchmark.

## Do context gates predict next-token copyability out of distribution?

All four gates separate copyable from non-copyable next tokens well above chance on the held-out corpus validation split and transfer above chance to both fresh WikiText-2 and held-out LAMBADA (Figure 1 and Table 1). On corpus validation, the two-parameter prefix mass gate leads every model with AUROC 0.898 (Pythia-70m), 0.886 (GPT-2), and 0.921 (Qwen2.5-0.5B). Combining internal activations with prefix mass adds no discrimination on corpus validation (AUROC 0.884, 0.875, and 0.900), showing that the base model's own prefix probability mass already captures almost all linear copyability signal available in the final layer.

![Copyability AUROC across corpus-val, WikiText-2 and LAMBADA](media/gate_auroc_calibration.svg)

**Figure 1.** Copyability AUROC reaches 0.92, yet stays lower on benchmarks. AUROC for predicting whether the next token appears in the prefix across corpus validation (filled circle), fresh WikiText-2 (open circle), and held-out LAMBADA (square) for four context gates on Pythia-70m, GPT-2, and Qwen2.5-0.5B. Dashed vertical lines mark chance (0.50).

Between the two purely internal linear classifiers, the attention-head classifier consistently outperforms the post-final-norm hidden-state classifier despite using far fewer parameters (49 to 337 against 513 to 897). On corpus validation, the head classifier beats the hidden classifier on all three models (0.718 against 0.715 on Pythia-70m, 0.799 against 0.776 on GPT-2, and 0.794 against 0.726 on Qwen2.5-0.5B). The same ordering holds on held-out LAMBADA across every model (0.604 against 0.546, 0.617 against 0.592, and 0.667 against 0.594).

| Model | Gate | Params | Corpus $\tau^*$ | Corpus-val AUROC (AP) | WikiText-2 AUROC (FCR) | LAMBADA AUROC (FCR) |
| --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | Prefix mass | 2 | 0.40 | 0.898 (0.813) | 0.733 (0.21) | 0.614 (0.21) |
| Pythia-70m | Hidden classifier | 513 | 0.55 | 0.715 (0.539) | 0.615 (0.02) | 0.546 (0.02) |
| Pythia-70m | Head classifier | 49 | 0.35 | 0.718 (0.549) | 0.593 (0.35) | 0.604 (0.18) |
| Pythia-70m | Combined | 562 | 0.25 | 0.884 (0.789) | 0.702 (0.42) | 0.631 (0.40) |
| GPT-2 | Prefix mass | 2 | 0.30 | 0.886 (0.779) | 0.810 (0.38) | 0.705 (0.39) |
| GPT-2 | Hidden classifier | 769 | 0.15 | 0.776 (0.655) | 0.689 (0.53) | 0.592 (0.72) |
| GPT-2 | Head classifier | 145 | 0.25 | 0.799 (0.664) | 0.683 (0.53) | 0.617 (0.60) |
| GPT-2 | Combined | 914 | 0.15 | 0.875 (0.777) | 0.765 (0.58) | 0.676 (0.70) |
| Qwen2.5-0.5B | Prefix mass | 2 | 0.50 | 0.921 (0.855) | 0.846 (0.11) | 0.824 (0.10) |
| Qwen2.5-0.5B | Hidden classifier | 897 | 0.65 | 0.726 (0.539) | 0.658 (0.05) | 0.594 (0.05) |
| Qwen2.5-0.5B | Head classifier | 337 | 0.80 | 0.794 (0.655) | 0.694 (0.02) | 0.667 (0.01) |
| Qwen2.5-0.5B | Combined | 1,234 | 0.75 | 0.900 (0.814) | 0.804 (0.06) | 0.759 (0.04) |

**Table 1.** Prefix mass achieves the highest copyability AUROC across models and datasets, while the head classifier outperforms the hidden classifier on corpus validation and LAMBADA. We compute the false-copy rate (FCR) at each gate's corpus-calibrated threshold $\tau^*$.

Transfer to the benchmarks lowers AUROC on every model, and the drop is largest on LAMBADA because LAMBADA's final words require long-range narrative context rather than local n-gram repetition. Even so, Qwen2.5-0.5B's prefix mass gate still reaches 0.846 AUROC on fresh WikiText-2 and 0.824 on held-out LAMBADA with a false-copy rate of only 10% to 11% at $\tau^* = 0.50$. By classification metrics alone, these gates appear accurate enough to separate copyable from non-copyable contexts.

## Do calibrated copyability gates beat rate-matched random gates?

Our baseline and ungated controls replicate our [confirmation study](../copy-bonus-confirmation/README.md) exactly across all three models. Ungated missed-set copy bonuses yield +94, +98, and +58 net gain on held-out LAMBADA, 0, −2, and −14 on fresh WikiText-2, and −7, 0, and −2 on ARC-Easy (Table 2). The oracle ceiling shows what an ideal gate at $b_0$ can reach: +102, +112, and +103 on held-out LAMBADA, +9, +10, and +5 on fresh WikiText-2, and −1, +4, and +2 on ARC-Easy.

![Calibrated hard gates and soft gates vs rate-matched random-gate nulls](media/gate_comparison.svg)

**Figure 2.** Calibrated copyability gates lose to random gates on LAMBADA. Net gain on held-out LAMBADA (top row) and fresh WikiText-2 (bottom row) for corpus-calibrated hard gates (filled square), soft gates (open circle), and 100-seed rate-matched random-gate nulls (horizontal 5th–95th percentile whisker with median tick). Vertical dashed and dotted lines mark ungated and oracle controls.

Despite strong copyability AUROC, corpus-calibrated hard gates fail dramatically on held-out LAMBADA and lose to a rate-matched random-gate null (Figure 2 and Table 2). Across 11 of 12 model–gate pairs, the calibrated hard gate scores strictly below the median of its own 100-seed rate-matched random-gate null on held-out LAMBADA. The gap is largest for the highest-AUROC gate, prefix mass:

- On Pythia-70m, prefix mass at $\tau^* = 0.40$ opens on 32% of LAMBADA items yet yields **−1** net gain (+0/−1), whereas a rate-matched random gate at the same 32% open rate yields **+44.0** (5th–95th percentile +34.9 to +52.0).
- On GPT-2, prefix mass at $\tau^* = 0.30$ opens on 61% of LAMBADA items and yields **+35**, whereas its rate-matched random gate yields **+66.0** (+56.0 to +75.0).
- On Qwen2.5-0.5B, prefix mass at $\tau^* = 0.50$ opens on 37% of LAMBADA items and yields **+1** (+2/−1), whereas its rate-matched random gate yields **+27.0** (+17.9 to +37.0).

Only one of the 12 hard gates exceeds its random-gate null median on LAMBADA: GPT-2's combined classifier at $\tau^* = 0.15$ (+90 against null +85.0). It achieves that score only by staying open on 86% of LAMBADA items and 66% of WikiText-2 items, where it still finishes at −3 net gain. On fresh WikiText-2, calibrated hard gates raise Qwen2.5-0.5B's ungated WikiText-2 net gain from −14 to between −2 and +1 by closing on 77% to 95% of items. That same closure removes 95% to 98% of Qwen2.5-0.5B's LAMBADA net gain (+1 to +3 against +58 ungated).

| Model | Gate / Control | LAMBADA-4122 (null [p05, p95]) | WikiText-2 (null [p05, p95]) | ARC-Easy | KL (nats) |
| --- | --- | --- | --- | --- | --- |
| Pythia-70m | Ungated ($b_0=0.644$) | +94 (+102/−8) | 0 (+9/−9) | −7 | 0.0236 |
| Pythia-70m | Oracle ceiling | +102 (+102/−0) | +9 (+9/−0) | −1 | 0.0065 |
| Pythia-70m | Prefix mass hard ($\tau^*=0.40$) | −1 (+44.0 [+34.9, +52.0]) | 0 (+0.0 [−3.0, +3.0]) | −11 | 0.0143 |
| Pythia-70m | Head classifier hard ($\tau^*=0.35$) | +23 (+40.0 [+30.0, +48.0]) | −4 (+0.0 [−4.0, +4.0]) | −9 | 0.0075 |
| Pythia-70m | Combined hard ($\tau^*=0.25$) | +18 (+59.0 [+52.0, +67.0]) | −1 (+0.0 [−4.0, +3.0]) | −7 | 0.0187 |
| Pythia-70m | Head classifier soft | +35 (+38/−3) | 0 (+2/−2) | −5 | 0.0034 |
| GPT-2 | Ungated ($b_0=0.614$) | +98 (+112/−14) | −2 (+10/−12) | 0 | 0.0215 |
| GPT-2 | Oracle ceiling | +112 (+112/−0) | +10 (+10/−0) | +4 | 0.0059 |
| GPT-2 | Prefix mass hard ($\tau^*=0.30$) | +35 (+66.0 [+56.0, +75.0]) | −2 (−1.0 [−6.0, +3.0]) | +4 | 0.0173 |
| GPT-2 | Head classifier hard ($\tau^*=0.25$) | +56 (+76.0 [+67.0, +83.0]) | +1 (−1.0 [−6.0, +3.0]) | +2 | 0.0176 |
| GPT-2 | Combined hard ($\tau^*=0.15$) | +90 (+85.0 [+78.0, +91.0]) | −3 (−1.0 [−5.0, +2.0]) | −4 | 0.0197 |
| GPT-2 | Head classifier soft | +39 (+47/−8) | +3 (+6/−3) | −2 | 0.0063 |
| Qwen2.5-0.5B | Ungated ($b_0=0.597$) | +58 (+103/−45) | −14 (+5/−19) | −2 | 0.0176 |
| Qwen2.5-0.5B | Oracle ceiling | +103 (+103/−0) | +5 (+5/−0) | +2 | 0.0049 |
| Qwen2.5-0.5B | Prefix mass hard ($\tau^*=0.50$) | +1 (+27.0 [+17.9, +37.0]) | +1 (−4.0 [−7.0, 0.0]) | +2 | 0.0064 |
| Qwen2.5-0.5B | Head classifier hard ($\tau^*=0.80$) | +2 (+9.0 [+2.0, +17.0]) | 0 (−1.0 [−3.0, +1.0]) | +1 | 0.0010 |
| Qwen2.5-0.5B | Combined hard ($\tau^*=0.75$) | +3 (+18.0 [+8.9, +28.0]) | −1 (−2.0 [−5.0, 0.0]) | +3 | 0.0031 |
| Qwen2.5-0.5B | Head classifier soft | +34 (+41/−7) | −5 (+3/−8) | −1 | 0.0032 |

**Table 2.** Corpus-calibrated hard copyability gates fall below rate-matched random-gate nulls on LAMBADA, whereas soft head-classifier gating retains the best balance while still losing over half of ungated LAMBADA net gain. Hidden-classifier hard rows follow the same pattern (Pythia-70m: 0 against null +10.0, GPT-2: +73 against +80.5, and Qwen2.5-0.5B: +2 against +6.0).

Soft gating avoids the sharp threshold collapse and lowers corpus KL divergence by 55% to 91% relative to ungated (for example, from 0.0236 to 0.0034 nats on Pythia-70m and from 0.0176 to 0.0032 nats on Qwen2.5-0.5B under the head classifier). Yet soft gating still retains only 23% to 59% of ungated LAMBADA net gain (+22 to +35 on Pythia-70m, +36 to +46 on GPT-2, and +16 to +34 on Qwen2.5-0.5B). It also leaves Qwen2.5-0.5B at −6 to −4 net gain on fresh WikiText-2. Notably, the soft head classifier delivers the strongest LAMBADA–WikiText-2 balance on every model (+35 / 0 on Pythia-70m, +39 / +3 on GPT-2, and +34 / −5 on Qwen2.5-0.5B), outperforming prefix mass on LAMBADA despite having 0.01 to 0.16 lower copyability AUROC.

## Can any threshold retain LAMBADA gains while avoiding WikiText-2 losses?

To check whether corpus calibration merely chose a poor threshold $\tau^*$, we swept all 21 thresholds $\tau \in \{0.00, 0.05, \dots, 1.00\}$ across all four gates and three models (Figure 3 and Table 3). In the plane of LAMBADA net gain against WikiText-2 net gain, a rate-matched random gate traces the straight diagonal from the ungated point down to the baseline origin $(0, 0)$. Any useful context gate must bow above and to the right of that diagonal, approaching the oracle ceiling square.

![Animated operating curve sweeping threshold tau from 0.00 to 1.00](media/threshold_pareto.svg)

**Figure 3.** Raising the gate threshold collapses LAMBADA faster than random gating. Operating curves across 21 measured thresholds $\tau = 0.00$ to $1.00$ for prefix mass (solid), head classifier (dashed), and combined classifier (dotted) on Pythia-70m, GPT-2, and Qwen2.5-0.5B, alongside the straight random-gate diagonal and the oracle ceiling (square). Moving dots step through each measured threshold while the counter shows $\tau$.

The full threshold sweep rules out a calibration accident. On Pythia-70m, prefix mass drops from +94 to +28 on LAMBADA by $\tau = 0.20$ (still open on 67% of LAMBADA items) while WikiText-2 slips to −2. By $\tau = 0.40$, LAMBADA hits −1 while WikiText-2 sits at 0. On GPT-2, prefix mass drops to +5 on LAMBADA by $\tau = 0.40$ (40% open) while WikiText-2 stays at −2. On Qwen2.5-0.5B, prefix mass drops to +6 on LAMBADA by $\tau = 0.40$ (51% open) while WikiText-2 is still −2, and reaches +1 on WikiText-2 only at $\tau = 0.50$ where LAMBADA collapses to +1.

| Model | Gate | $\tau = 0.10$ (LAM / WT) | $\tau = 0.20$ (LAM / WT) | $\tau = 0.30$ (LAM / WT) | $\tau = 0.50$ (LAM / WT) | Best WT net ($\tau$, LAM) |
| --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | Prefix mass | +77 / −1 | +28 / −2 | +7 / −1 | 0 / 0 | 0 ($\tau=0.00$, +94) |
| Pythia-70m | Head classifier | +93 / 0 | +72 / +1 | +32 / −4 | +7 / −2 | +1 ($\tau=0.20$, +72) |
| Pythia-70m | Combined | +76 / 0 | +29 / −2 | +13 / −3 | +1 / 0 | 0 ($\tau=0.00$, +94) |
| GPT-2 | Prefix mass | +97 / −2 | +68 / −2 | +35 / −2 | 0 / 0 | 0 ($\tau=0.35$, +16) |
| GPT-2 | Head classifier | +94 / −1 | +73 / +1 | +49 / +1 | +4 / +3 | +4 ($\tau=0.45$, +15) |
| GPT-2 | Combined | +94 / −3 | +82 / −1 | +59 / −4 | +27 / −1 | +1 ($\tau=0.65$, +14) |
| Qwen2.5-0.5B | Prefix mass | +56 / −14 | +44 / −13 | +28 / −10 | +1 / +1 | +1 ($\tau=0.50$, +1) |
| Qwen2.5-0.5B | Head classifier | +55 / −14 | +37 / −11 | +28 / −4 | +11 / −3 | 0 ($\tau=0.80$, +2) |
| Qwen2.5-0.5B | Combined | +35 / −13 | +23 / −11 | +18 / −8 | +18 / −3 | 0 ($\tau=0.90$, 0) |

**Table 3.** Across all 21 thresholds, only the head classifier on Pythia-70m and GPT-2 briefly bends above the random-gate diagonal, whereas Qwen2.5-0.5B never achieves positive WikiText-2 net gain without removing LAMBADA gains.

The head classifier is the lone family that bends slightly above the random-gate diagonal at low thresholds on Pythia-70m ($\tau = 0.20$: +72 LAMBADA, +1 WikiText-2) and GPT-2 ($\tau = 0.20$: +73 LAMBADA, +1 WikiText-2, and $\tau = 0.45$: +15 LAMBADA, +4 WikiText-2). On Qwen2.5-0.5B, however, even the head classifier sits at −4 on WikiText-2 when LAMBADA falls by half to +28 ($\tau = 0.30$), and never reaches positive WikiText-2 net gain at any threshold.

Inspecting the largest logistic weights of the head classifier (Appendix Table 4) shows that copyability cues sit in middle-to-late attention heads across all three models. On Pythia-70m, layers 3 to 5 lead, headed by `L3/H5` (+0.241) and `L4/H1` (+0.225, the head previously flagged for weak copy suppression in our [copy-suppression review](../../docs/literature/copy-suppression-head.md)). On GPT-2, layers 7 and 9 lead (`L7/H10` at +0.327, one of the five canonical induction heads of Olsson et al., 2022, and `L9/H9` at +0.199), rather than the layer 10–11 copy-suppression heads `L10/H7` and `L11/H10` of McDougall et al. (2023). On Qwen2.5-0.5B, layer 16 leads (`L16/H12` at +0.300 and `L16/H3` at +0.258), opposed by `L19/H8` (−0.272).

## Discussion

The sharp divergence between high copyability AUROC and worse-than-random LAMBADA net gain stems from a simple target-selection mismatch. A classifier trained to predict $\mathbf{1}[y \in S]$ assigns its highest probabilities to positions where the frozen model already puts substantial probability mass on a prefix token. At those positions, the model is almost always rank-1 right before we apply any copy bonus, so opening the gate yields zero gains. By contrast, the missed copies where $b_0$ actually flips a wrong answer to a right answer are by definition positions where the frozen model under-weighted the prefix token, giving them lower $p(S)$ than already-right copies.

Raising a threshold $\tau$ on predicted copyability therefore acts as an anti-selector for missed copies. On Pythia-70m, opening the prefix mass gate on the top 32% of LAMBADA items catches already-right copies and misses all 102 potential gains (+0 gains, −1 loss). Opening on a random 32% of items recovers a median of +44 net gain. The same mechanism explains why the head classifier beats prefix mass on LAMBADA under soft gating (+35 against +23 on Pythia-70m, +39 against +37 on GPT-2, and +34 against +32 on Qwen2.5-0.5B) despite having much lower copyability AUROC. Because the head classifier depends less tightly on the model's final output confidence $p(S)$, it retains more probability mass on uncertain missed copies.

This finding also clarifies the difference between Merity et al. (2016)'s end-to-end pointer sentinel model and post-hoc gating on a frozen transformer. When a pointer sentinel LSTM trains end to end, the sentinel gate receives direct cross-entropy gradients from tokens where the vocabulary head fails and the pointer succeeds. That signal teaches the gate *when the base model needs copying help* rather than *when the next token is copyable*. Our results show that a frozen-model gate cannot substitute raw copyability for marginal benefit. Including a rate-matched random-gate null exposed this failure immediately. Without that control, a gate that moves WikiText-2 net gain from −14 to −1 by staying closed 85% of the time could easily appear to work as a context gate.

Future work should replace the copyability target $\mathbf{1}[y \in S]$ with a benefit-targeted objective. One option is training a gate directly via next-token cross-entropy through the frozen shifted logits $s(v) + g_\theta(x) b_0 \mathbf{1}[v \in S]$. Another is classifying missed copies specifically, targeting positions where $y \in S$ and the top-ranked token differs from $y$.

## Limitations

- All four gates are linear logistic classifiers trained on a single copyability target $\mathbf{1}[y \in S]$ with base copy bonus $b_0$ from our [confirmation study](../copy-bonus-confirmation/README.md). Nonlinear gates or end-to-end cross-entropy training of $g_\theta(x)$ on frozen logits were not tested here.
- Our attention-head classifier reads each head's direct logit push onto the single leading prefix token $v_{\text{in}}^*$ rather than full attention patterns over all prefix positions.
- Corpus training and validation used 500 documents from `fineweb-edu` (~13,600 training positions per model). Larger or multi-domain corpora could improve calibration, though they would not remove the target-selection mismatch between copyability and missed-copy benefit.
- We evaluated models up to 494 million parameters. Larger models with stronger baseline copying accuracy have fewer missed copies and even smaller oracle ceilings on WikiText-2.

## Conclusion

Across Pythia-70m, GPT-2, and Qwen2.5-0.5B, corpus-trained context gates predict whether the next token appears in the prefix with AUROC up to 0.921 on corpus text and 0.846 on benchmarks, yet fail to solve the LAMBADA–WikiText-2 trade-off. Eleven of twelve corpus-calibrated hard gates score strictly below a 100-seed rate-matched random-gate null on held-out LAMBADA. Sweeping all 21 thresholds shows that no threshold on Qwen2.5-0.5B turns fresh WikiText-2 positive without removing LAMBADA gains. Copyability classifiers open preferentially on easy copies that the frozen model already predicts right and close on the uncertain missed copies where the copy bonus creates gains, showing that post-hoc gating must target missed-copy benefit rather than copyability.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. In Proceedings of the 40th International Conference on Machine Learning (PMLR 202, pp. 2397–2430). [PMLR](https://proceedings.mlr.press/v202/biderman23a.html).
- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). *Think you have solved question answering? Try ARC, the AI2 Reasoning Challenge*. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457).
- Khandelwal, U., Levy, O., Jurafsky, D., Zettlemoyer, L., & Lewis, M. (2019). *Generalization through memorization: Nearest neighbor language models*. [arXiv:1911.00172](https://arxiv.org/abs/1911.00172).
- McDougall, C., Conmy, A., Rushing, C., McGrath, T., & Nanda, N. (2023). *Copy suppression: Comprehensively understanding an attention head*. [arXiv:2310.04625](https://arxiv.org/abs/2310.04625).
- Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2016). *Pointer sentinel mixture models*. [arXiv:1609.07843](https://arxiv.org/abs/1609.07843).
- Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., Drain, D., Ganguli, D., Hatfield-Dodds, Z., Hernandez, D., Johnston, S., Jones, A., Kernion, J., Lovitt, L., . . . Olah, C. (2022). *In-context learning and induction heads*. Transformer Circuits Thread. [arXiv:2209.11895](https://arxiv.org/abs/2209.11895).
- Paperno, D., Kruszewski, G., Lazaridou, A., Pham, Q. N., Bernardi, R., Pezzelle, S., Baroni, M., Boleda, G., & Fernández, R. (2016). *The LAMBADA dataset: Word prediction requiring a broad discourse context*. In Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (pp. 1525–1534). [arXiv:1606.06031](https://arxiv.org/abs/1606.06031).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutawika, L. (2019). *Language models are unsupervised multitask learners*. OpenAI technical report. [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### Reproduce

Antigravity (Gemini) implemented the gate experiment, generated the figures, and drafted this paper. Pythia-70m, GPT-2, and Qwen2.5-0.5B supplied all predictions in 32-bit precision on Apple MPS. No language model graded benchmark answers. Run from the repository root with the explain corpus available as `corpus.jsonl`:

```sh
uv sync --frozen
uv run python scripts/copy_bonus_gate.py --device mps \
  --corpus corpus.jsonl \
  --out papers/context-gated-copy-bonus/results.jsonl
uv run python scripts/paper_figures.py
```

The [results file](results.jsonl) holds all corpus gate fits, head classifier weights, control evaluations, 100-seed rate-matched random-gate nulls, and 21-point threshold sweeps.

### Head classifier weights

Table 4 lists the five largest positive and five largest negative standardised logistic weights of the attention-head direct-logit-push classifier for each model.

| Model | Top five positive heads (weight) | Top five negative heads (weight) |
| --- | --- | --- |
| Pythia-70m | `L3/H5` (+0.241), `L4/H1` (+0.225), `L3/H0` (+0.217), `L3/H6` (+0.204), `L5/H5` (+0.182) | `L5/H1` (−0.140), `L2/H3` (−0.114), `L4/H6` (−0.101), `L1/H3` (−0.093), `L1/H0` (−0.089) |
| GPT-2 | `L7/H10` (+0.327), `L9/H9` (+0.199), `L7/H11` (+0.194), `L7/H4` (+0.181), `L9/H11` (+0.178) | `L6/H6` (−0.155), `L9/H5` (−0.147), `L11/H5` (−0.138), `L7/H8` (−0.136), `L9/H3` (−0.114) |
| Qwen2.5-0.5B | `L16/H12` (+0.300), `L16/H3` (+0.258), `L0/H1` (+0.203), `L16/H2` (+0.175), `L22/H4` (+0.167) | `L19/H8` (−0.272), `L0/H2` (−0.198), `L23/H12` (−0.140), `L3/H1` (−0.116), `L6/H5` (−0.106) |

**Table 4.** Standardised logistic weights of the attention-head direct-logit-push classifier trained on corpus training splits.
