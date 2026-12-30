# A one-parameter copy bonus generalises across models on LAMBADA, but loses on fresh WikiText-2 passages

Can a single copy bonus for previously seen tokens reliably improve language model predictions outside the exploratory setting where authors first tried it? An earlier study on Pythia-70m found that a copy bonus fitted on 20 ablation-matched passages gave a net gain of +99 on held-out LAMBADA, matching a single random draw item for item. Because that rule was exploratory and tested on one model and one random draw, it remained unknown whether the net gain survives repeated random draws, generalises to stronger models, or transfers to fresh passages. We tested the same one-parameter copy bonus across 100 random draws on Pythia-70m, on GPT-2 and Qwen2.5-0.5B, and on 1,000 fresh passages from WikiText-2. We found that 100 random draws on Pythia-70m reach a median net gain of +94 on LAMBADA (+93 without overlap). On held-out LAMBADA, the missed-set copy bonus gives a net gain of +98 on GPT-2 and +58 on Qwen2.5-0.5B, with small ARC-Easy net gains (−7 to 0). On fresh WikiText-2 passages, every model still gains on copyable words (+5 to +10) yet finishes at 0, −2, and −14 net gain. An unconditional copy bonus therefore transfers across models when copyable targets dominate, but fails on ordinary prose with a low copy base rate.

**Status:** Published 2026-12-29. Changes since are in the addenda at the end.

## Introduction

A simple decoding rule that raises the logit of every distinct token already present in the prefix by a shared scalar, the copy bonus, can recover words a model misses despite their earlier appearance without changing any model weights. In our [earlier study](../copy-bonus/README.md), this one-parameter copy bonus corrected 108 held-out LAMBADA errors on Pythia-70m while losing only nine correct answers. The authors designed that rule after weight updates on the same 4,122 held-out items failed, so its score was exploratory. Two further questions stayed open. First, the earlier study compared 20 passages selected by attention-head ablations against a single sample of 20 other passages, leaving the variation across samples unknown. Second, it tested only Pythia-70m on LAMBADA and ARC-Easy, leaving open whether the improvement transfers to larger models or to fresh passages where fewer final words repeat an earlier token.

This study addresses those questions directly and contributes to [question 2](../../docs/research-questions.md) by separating genuine cross-model behaviour improvements from benchmark-specific base rates. Our contributions are:

- A 100-sample distribution on Pythia-70m, both from all 148 corpus passages that the model mispredicts and from the 128 passages disjoint from the ablation-selected 20.
- A replication of the one-parameter copy bonus on two additional configured models, GPT-2 and Qwen2.5-0.5B, using each model's own corpus examples with zero benchmark tuning.
- A pre-specified test on 1,000 fresh last-word passages from the WikiText-2 test split, decomposed by whether the target appears in the prefix alongside a sweep of the copy bonus from 0.0 to 2.0.

## Related work

Our [earlier paper](../copy-bonus/README.md) introduced the one-parameter copy bonus on Pythia-70m (Biderman et al., 2023) after rank-one weight updates and added layers degraded held-out LAMBADA accuracy. Here we keep the exact rule unchanged and test whether its behaviour holds on GPT-2 (Radford et al., 2019) and Qwen2.5-0.5B (Yang et al., 2024).

Applying an ungated scalar at every token position resembles nearest-neighbour language models (Khandelwal et al., 2019), which mix a frozen model's distribution with retrieved tokens using a constant scalar weight at every step. By contrast, pointer sentinel mixture models (Merity et al., 2016) learn a context-dependent sentinel gate that blends a prefix pointer distribution with the vocabulary distribution only when copying is appropriate. Inside pretrained transformers, dedicated attention heads also regulate copying, including late copy-suppression heads that suppress prefix tokens to calibrate confidence (McDougall et al., 2023).

The evaluation spans three established language datasets with distinct copying structure. LAMBADA (Paperno et al., 2016) collects book passages chosen so that human readers need the wider context to predict the final word, which creates a high share of prefix-present words. WikiText-2 (Merity et al., 2016) consists of full Wikipedia articles used for standard language modelling, where most final words in arbitrary passage slices do not appear earlier in the slice. ARC-Easy (Clark et al., 2018) tests multiple-choice science knowledge rather than long-range copying, providing a check for unintended interference.

## Method

We evaluate three causal language models in 32-bit precision on Apple MPS: Pythia-70m (Biderman et al., 2023), GPT-2 (Radford et al., 2019), and Qwen2.5-0.5B (Yang et al., 2024). All forward passes use zero-padding same-length batches so that padding tokens never enter the prefix set.

### The one-parameter copy bonus

At a prediction position with prefix token sequence $x$, let $S \subseteq V$ denote the set of distinct token identifiers appearing in $x$, where $V$ is the model vocabulary. The rule adds the copy bonus $b \in \mathbb{R}$ to the logit of every token in $S$ before normalisation:

$$s'(v, b) = s(v) + b \cdot \mathbf{1}[v \in S], \qquad p(v, b) = \frac{\exp(s'(v, b))}{\sum_{u \in V} \exp(s'(u, b))}.$$

Repeated appearances of a token in the prefix add no further shift, and no internal activation of the model changes. A proxy is a passage of 12 to 64 tokens from the explain corpus (`HuggingFaceFW/fineweb-edu`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, licence ODC-By) whose next token already appears earlier in the passage. For a single proxy with target token $y$ and base distribution $p$, let $p(S) = \sum_{v \in S} p(v)$ be the prefix probability mass. The derivative of next-token cross entropy with respect to $b$ at $b = 0$ is $p(S) - \mathbf{1}[y \in S]$. One gradient step of size one from $b = 0$ on a proxy set $D$ therefore yields the fitted value

$$\hat{b}(D) = \frac{1}{|D|} \sum_{(x, y) \in D} \bigl(\mathbf{1}[y \in S] - p(S)\bigr).$$

When every example in $D$ has $y \in S$, $\hat{b}(D)$ is simply the mean probability mass outside the prefix, bounded in $[0, 1]$. No benchmark item enters this estimate.

### Proxy selection and repeated sampling

A missed copy is a proxy for which the model ranks the next token between 2 and 30 inclusive. For any model, the missed set contains all extracted missed copies (capped at 200), and the surface set contains an equal-sized sample of proxies drawn without rank filtering. For Pythia-70m we reuse the stored proxy file from the [earlier study](../copy-bonus/README.md). That file holds a missed set of 148 proxies, 20 proxies that passed the attention-head ablation test (the matched set), 128 missed copies outside that match (the unmatched set), and a surface set of 148 proxies. For GPT-2 and Qwen2.5-0.5B we extract each model's own missed set and surface set from the same corpus with the identical 499-proxy sampling rule. We check every extracted proxy for zero leakage against all benchmark contexts.

To measure variation across subsets, a random draw selects 20 proxies without replacement from a pool and computes $\hat{b}$ on those 20 examples. We run 100 independent random draws (seeds 16208 through 16307) from each model's missed set. For Pythia-70m we also run 100 disjoint draws from the 128-example unmatched set so that no disjoint draw shares any passage with the matched set.

### Benchmarks, fresh passages and exact evaluation

We evaluate every model on four item sets:

- **LAMBADA held-out (4,122 items):** the non-diagnosis split of `EleutherAI/lambada_openai` (`data/lambada_test.jsonl`, revision `900124bf3b8235c6daf21033af9948b3f07346c4`, MIT licence, Paperno et al., 2016), matching the split of our [earlier study](../copy-bonus/README.md). We also report the full 5,153-item set because GPT-2 and Qwen2.5-0.5B used no diagnosis split.
- **ARC-Easy (2,376 items):** the test split of `allenai/ai2_arc` (`ARC-Easy/test-00000-of-00001.parquet`, revision `210d026faf9955653af8916fad021475a3f00453`, card header CC BY-SA 4.0 while the source paper notes non-commercial research terms on most questions, Clark et al., 2018), scored by highest total option log-probability.
- **WikiText-2 fresh passages (1,000 items):** pre-specified passages extracted deterministically from the test split of `Salesforce/wikitext` (`wikitext-2-raw-v1/test-00000-of-00001.parquet`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`, SHA-256 `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91`, CC BY-SA 3.0, Merity et al., 2016). We skip headings and lines shorter than 40 words, slice non-overlapping windows of up to 80 words, and trim trailing non-alphabetic tokens until the final word matches `[A-Za-z]{3,}`. We keep slices with at least 40 words and take the first 1,000 passages. Each passage is split at its last space and scored by the exact greedy rule of LAMBADA.

A gain is a previously wrong item that becomes correct under $b$, a loss is the reverse, and net gain is gains less losses. For greedy sets, a copyable item is one whose first target token appears in the prefix. All other items are non-copyable. The copy base rate is the share of copyable items in a greedy dataset. We also measure KL divergence as the mean token Kullback–Leibler divergence from $p$ to $p(\cdot, b)$ on two 512-token corpus windows, using the exact identity

$$\mathrm{KL}\bigl(p \,\|\, p(\cdot, b)\bigr) = \log\bigl(e^b p(S) + 1 - p(S)\bigr) - b\,p(S).$$

Because $b$ shifts all tokens in $S$ equally, we store each position's within-partition rank, cross-partition margin, and log-sum-exp values over $S$ and $V \setminus S$. Those statistics allow exact evaluation of all 100 random draws and a 21-point bonus sweep $b \in \{0.0, 0.1, \dots, 2.0\}$ from one forward pass per model and dataset.

## Do repeated random draws match the ablation-selected bonus?

Our Pythia-70m baseline replicates the [earlier study](../copy-bonus/README.md) exactly: 915 of 4,122 correct on held-out LAMBADA (22.20%) and 893 of 2,376 on ARC-Easy (37.58%). The matched set ($b = 0.700$) again produces 108 gains and nine losses (+99 net gain) on held-out LAMBADA, and 22 gains and 27 losses (−5 net gain) on ARC-Easy, with KL divergence 0.0279 nats.

![Pythia-70m 100-draw random distribution vs matched set](media/draw_distribution.svg)

**Figure 1.** Random missed-copy draws span +80 to +107 net gain on LAMBADA. Left: fitted copy bonus against held-out LAMBADA net gain across 100 random draws from all 148 missed copies (filled circles) and 100 disjoint draws from the 128 unmatched copies (open circles). A filled square marks the matched set and a ringed dark circle marks the missed set. Right: horizontal dashed min–max range, solid 5th–95th percentile segment, interquartile range box, and median bar for both pools against the matched set line (+99).

Across 100 random draws of 20 from all 148 missed copies, the fitted copy bonus has a median of 0.647 (5th–95th percentile 0.568 to 0.717, range 0.521 to 0.747, Figure 1 and Table 1). Held-out LAMBADA net gain has a median of +94.0 (5th–95th percentile +86.8 to +100.0, range +80 to +107). Sixteen of 100 random draws match or exceed the matched set's +99 net gain, and eight strictly exceed it. Removing the 20 matched proxies entirely yields 100 disjoint draws with a median copy bonus of 0.641 and a median LAMBADA net gain of +93.0 (5th–95th percentile +84.0 to +99.0, range +80 to +100). Eight of 100 disjoint draws still reach at least +99 net gain.

| Selection pool | Fitted $b$ (median [p05, p95]) | LAMBADA-4122 net gain | ARC-Easy net gain | WikiText-2 net gain | KL divergence (nats) |
| --- | --- | --- | --- | --- | --- |
| Matched set ($n=20$) | 0.700 | +99 (+108/−9) | −5 (+22/−27) | −2 (+9/−11) | 0.0279 |
| Missed set ($n=148$) | 0.644 | +94 (+102/−8) | −7 (+19/−26) | 0 (+9/−9) | 0.0236 |
| Unmatched set ($n=128$) | 0.636 | +91 (+99/−8) | −8 (+18/−26) | 0 (+9/−9) | 0.0230 |
| Surface set ($n=148$) | 0.422 | +64 (+69/−5) | −9 (+12/−21) | −1 (+6/−7) | 0.0101 |
| Random draws, all (100 of 20) | 0.647 [0.568, 0.717] | +94.0 [+86.8, +100.0] | −8.0 [−10.0, −5.0] | −1.0 [−3.0, 0.0] | 0.0238 |
| Disjoint draws (100 of 20) | 0.641 [0.561, 0.692] | +93.0 [+84.0, +99.0] | −8.0 [−10.0, −6.0] | −1.0 [−2.0, 0.0] | 0.0234 |

**Table 1.** Repeated random draws on Pythia-70m capture 94% of the matched set's LAMBADA net gain without ablation selection. Point rows show exact paired gains and losses. Draw rows show medians and 5th–95th percentiles across 100 draws.

These distributions explain why the single random draw in the [earlier study](../copy-bonus/README.md) ($b = 0.702$) matched the matched set item for item. That draw happened to land near the 90th percentile of the random pool. The matched set has a slightly lower mean prefix probability mass than the unmatched set (mean $1 - p(S)$ of 0.700 versus 0.636). That difference shifts $b$ upward by 0.064 logit units and adds five to six net gain on LAMBADA over the typical random draw. That modest shift lies well within the variation of random sampling and disappears as a unique mechanism signal once we inspect the bonus sweep directly.

## Does the copy bonus generalise to GPT-2 and Qwen2.5-0.5B?

From the same 499 corpus proxies (zero dropped by the leakage guard), GPT-2 yields a missed set of 159 proxies and Qwen2.5-0.5B yields 162. Their missed-set copy bonuses are close to Pythia-70m's 0.644: $b = 0.614$ for GPT-2 and $b = 0.597$ for Qwen2.5-0.5B (Table 2). Their surface-set copy bonuses are likewise smaller ($0.437$ and $0.359$) because the surface set includes many proxies that each model already predicts at rank 1.

| Model | Proxy set | $b$ | LAMBADA-4122 net gain | LAMBADA-5153 net gain | ARC-Easy net gain | KL divergence (nats) |
| --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | Missed set ($n=148$) | 0.644 | +94 (+102/−8) | +114 (+124/−10) | −7 (+19/−26) | 0.0236 |
| Pythia-70m | Surface set ($n=148$) | 0.422 | +64 (+69/−5) | +78 (+85/−7) | −9 (+12/−21) | 0.0101 |
| Pythia-70m | Random draws (100 of 20) | 0.647 | +94.0 [+86.8, +100.0] | +114.0 [+103.8, +125.0] | −8.0 [−10.0, −5.0] | 0.0238 |
| GPT-2 | Missed set ($n=159$) | 0.614 | +98 (+112/−14) | +121 (+139/−18) | 0 (+18/−18) | 0.0215 |
| GPT-2 | Surface set ($n=159$) | 0.437 | +77 (+88/−11) | +100 (+114/−14) | −3 (+8/−11) | 0.0109 |
| GPT-2 | Random draws (100 of 20) | 0.618 | +100.5 [+84.9, +109.0] | +123.5 [+108.9, +132.0] | −1.0 [−4.0, +1.0] | 0.0218 |
| Qwen2.5-0.5B | Missed set ($n=162$) | 0.597 | +58 (+103/−45) | +81 (+135/−54) | −2 (+11/−13) | 0.0176 |
| Qwen2.5-0.5B | Surface set ($n=162$) | 0.359 | +46 (+71/−25) | +63 (+94/−31) | −2 (+5/−7) | 0.0063 |
| Qwen2.5-0.5B | Random draws (100 of 20) | 0.604 | +60.5 [+55.0, +64.0] | +84.0 [+75.9, +88.0] | −1.0 [−2.0, +1.0] | 0.0180 |

**Table 2.** The one-parameter copy bonus improves LAMBADA on all three models while keeping ARC-Easy within seven items of baseline. Baseline scores are 915 / 1,171 / 893 (Pythia-70m), 1,340 / 1,678 / 1,041 (GPT-2), and 2,164 / 2,706 / 1,535 (Qwen2.5-0.5B) on LAMBADA-4122, LAMBADA-5153, and ARC-Easy respectively.

The LAMBADA improvement transfers cleanly beyond Pythia-70m. On GPT-2 (baseline 32.51% on LAMBADA-4122), the missed-set copy bonus produces 112 gains and 14 losses (+98 net gain, +2.38 percentage points, +121 net gain on full LAMBADA-5153). It gives 0 net gain on ARC-Easy (+18 gains, −18 losses) and keeps KL divergence at 0.0215 nats. Across 100 random draws of 20 missed copies on GPT-2, every single draw yields a positive net gain on LAMBADA-4122 (range +82 to +111, median +100.5). On Qwen2.5-0.5B (baseline 52.50% on LAMBADA-4122), the missed-set copy bonus produces 103 gains, nearly identical to Pythia-70m's 102 and GPT-2's 112, but 45 losses (+58 net gain, +1.41 percentage points, +81 net gain on LAMBADA-5153). Its ARC-Easy net gain is −2 (+11/−13) and its KL divergence stays at 0.0176 nats. Every one of Qwen2.5-0.5B's 100 random draws yields a positive net gain on LAMBADA-4122 (range +46 to +65, median +60.5).

![Paired gains and losses across three models and three benchmarks](media/cross_model_summary.svg)

**Figure 2.** Gains hold across all three models, while non-copyable losses grow with strength. Diverging bars show total paired gains (filled, right) and losses (open, left) at each model's fitted missed-set copy bonus on held-out LAMBADA (4,122 items), fresh WikiText-2 (1,000 items), and ARC-Easy (2,376 items).

Baseline accuracy on non-copyable items accounts for the gap between GPT-2 (+98 net gain) and Qwen2.5-0.5B (+58 net gain, Figure 2). Across all three models, the copy base rate on held-out LAMBADA is about 74.0% (3,050 copyable items for Pythia-70m, 3,063 for GPT-2, and 3,058 for Qwen2.5-0.5B). On the remaining ~1,065 non-copyable items, Pythia-70m answers only 30 correctly at baseline (2.8%), GPT-2 answers 89 (8.4%), and Qwen2.5-0.5B answers 311 (29.2%). A positive copy bonus can only help copyable tokens and can only hurt non-copyable tokens. A stronger model therefore places ten times as many non-copyable correct answers at risk, raising non-copyable losses from −7 (Pythia-70m) to −14 (GPT-2) to −44 (Qwen2.5-0.5B).

## Does the copy bonus help on fresh WikiText-2 passages?

The 1,000 fresh WikiText-2 passages reverse the copy base rate of LAMBADA. The copy base rate on WikiText-2 is only 25.6% to 25.9% (258 copyable items for Pythia-70m, 256 for GPT-2, and 259 for Qwen2.5-0.5B), while 74.1% to 74.4% are non-copyable (Table 3). Moreover, all three models already answer 12.0% to 25.8% of non-copyable WikiText-2 items correctly at baseline (89, 140, and 191 items respectively).

| Model | Base total | Copyable base (net gain) | Non-copyable base (net gain) | Fresh WikiText-2 net gain (missed set) | Random draws (100 of 20) net gain [p05, p95] |
| --- | --- | --- | --- | --- | --- |
| Pythia-70m | 203/1,000 | 114/258 (+9) | 89/742 (−9) | 0 (+9/−9) | −1.0 [−3.0, 0.0] |
| GPT-2 | 261/1,000 | 121/256 (+10) | 140/744 (−12) | −2 (+10/−12) | −2.0 [−6.0, −1.0] |
| Qwen2.5-0.5B | 326/1,000 | 135/259 (+5) | 191/741 (−19) | −14 (+5/−19) | −14.5 [−16.0, −12.0] |

**Table 3.** On fresh WikiText-2 passages, copyable targets gain on every model, but non-copyable losses match or exceed those gains. The table reports net gain at each model's fitted missed-set copy bonus ($0.644$, $0.614$, and $0.597$).

At every model's fitted missed-set copy bonus, the copyable slice of fresh WikiText-2 still gains (+9 on Pythia-70m, +10 on GPT-2, and +5 on Qwen2.5-0.5B), showing that the copying mechanism itself is not an artifact of LAMBADA. Yet because nearly three-quarters of fresh WikiText-2 endings are non-copyable, losses on those items (−9, −12, and −19) erase the gains, leaving net gain at 0, −2, and −14 respectively. Across all 100 random draws of 20 proxies, no draw produces a positive net gain on WikiText-2 for any model (maximum net gain 0 on Pythia-70m and GPT-2, and −11 on Qwen2.5-0.5B).

![Animated bonus sweep across models and datasets](media/bonus_curves.svg)

**Figure 3.** Higher copy bonuses gain on LAMBADA while losing on fresh WikiText-2. Net gain across 21 measured bonus values from $b = 0.0$ to $2.0$ on held-out LAMBADA (solid), fresh WikiText-2 (dashed), and ARC-Easy (dotted) for Pythia-70m, GPT-2, and Qwen2.5-0.5B. Vertical dotted lines mark each model's fitted missed-set copy bonus. Moving dots step through each measured bonus.

The full bonus sweep from $b = 0.0$ to $2.0$ (Figure 3) makes the divergence stark. On held-out LAMBADA, net gain keeps climbing past the fitted copy bonus on every model. It reaches +184 at $b = 2.0$ on Pythia-70m, +180 at $b = 2.0$ on GPT-2, and peaks at +81 at $b = 1.4$ on Qwen2.5-0.5B before non-copyable losses pull it down. On fresh WikiText-2, net gain turns steadily negative as $b$ rises, reaching −35 on Pythia-70m, −31 on GPT-2, and −49 on Qwen2.5-0.5B at $b = 2.0$ (with only a tiny +2 bump at $b = 0.3$ on GPT-2). ARC-Easy net gain stays within +3 to −25 across the entire sweep.

## Discussion

Together, the three experiments clarify both the strength and the exact boundary of the one-parameter copy bonus. First, the repeated random draws support the negative ablation-matching result of our [earlier study](../copy-bonus/README.md) with a much firmer baseline. Drawing 20 missed copies at random from ordinary text recovers 94% of the matched set's LAMBADA net gain on Pythia-70m even with zero overlap, and 16% of random draws match or beat the matched set outright. Behaviour-level filtering (prefix copy with rank 2 to 30) accounts for nearly the entire parameter estimate across all three models, producing remarkably consistent copy bonuses ($0.644$, $0.614$, and $0.597$).

Second, the cross-model and fresh-passage results resolve why the rule works so well on LAMBADA yet fails on WikiText-2. An unconditional copy bonus trades gains on copyable tokens against losses on non-copyable tokens, just as a constant retrieval weight in nearest-neighbour language models changes every prediction regardless of whether retrieval helps (Khandelwal et al., 2019). Two quantities that vary sharply across benchmarks and models govern its net gain. Those quantities are the task's copy base rate (74% on LAMBADA versus 26% on WikiText-2) and the model's baseline accuracy on non-copyable targets (2.8% on Pythia-70m versus 29.2% on Qwen2.5-0.5B on LAMBADA). When a benchmark has a high copy base rate and the base model rarely predicts non-copyable endings correctly, an unconditional copy bonus yields large net gain across architectures. On general prose with a low copy base rate, or on stronger models with more non-copyable answers at stake, the same unconditional copy bonus becomes net negative.

This trade-off suggests a concrete next step. Rather than adding the copy bonus at every token position, future work should gate it by context. A gate inspired by pointer sentinel models (Merity et al., 2016) or internal copy and copy-suppression attention heads (McDougall et al., 2023) could apply the shift only when the context predicts a copyable next token.

## Limitations

- Our fresh passages come from one expository corpus (WikiText-2 test split) with a 40–80 word slicing rule. Fresh narrative passages with a higher copy base rate would sit between WikiText-2 and LAMBADA.
- We tested three models up to 494 million parameters. Larger models with higher baseline copying accuracy may show even smaller LAMBADA net gain and larger non-copyable losses.
- We did not re-run attention-head ablation matching for GPT-2 or Qwen2.5-0.5B, because the repeated random draw test on Pythia-70m already showed that behaviour-selected missed copies capture almost all of the one-parameter copy bonus.
- We measured KL divergence on two 512-token windows from the explain corpus rather than a separate held-out text distribution.

## Conclusion

Across 100 repeated random draws on Pythia-70m, behaviour-selected missed copies capture 94% of the matched set's LAMBADA net gain without ablation cost. The same one-parameter copy bonus generalises to GPT-2 (+98 net gain) and Qwen2.5-0.5B (+58 net gain) on held-out LAMBADA while keeping ARC-Easy near baseline. On 1,000 fresh WikiText-2 passages, however, every model gains on copyable endings (+5 to +10) but finishes at 0, −2, and −14 net gain because non-copyable losses outweigh gains under a 26% copy base rate. An unconditional copy bonus is therefore a genuine cross-model copying lever whose net gain depends on the task's copy base rate and the model's non-copyable accuracy.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. In Proceedings of the 40th International Conference on Machine Learning (PMLR 202, pp. 2397–2430). [PMLR](https://proceedings.mlr.press/v202/biderman23a.html).
- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). *Think you have solved question answering? Try ARC, the AI2 Reasoning Challenge*. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457).
- Khandelwal, U., Levy, O., Jurafsky, D., Zettlemoyer, L., & Lewis, M. (2019). *Generalization through memorization: Nearest neighbor language models*. [arXiv:1911.00172](https://arxiv.org/abs/1911.00172).
- McDougall, C., Conmy, A., Rushing, C., McGrath, T., & Nanda, N. (2023). *Copy suppression: Comprehensively understanding an attention head*. [arXiv:2310.04625](https://arxiv.org/abs/2310.04625).
- Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2016). *Pointer sentinel mixture models*. [arXiv:1609.07843](https://arxiv.org/abs/1609.07843).
- Paperno, D., Kruszewski, G., Lazaridou, A., Pham, Q. N., Bernardi, R., Pezzelle, S., Baroni, M., Boleda, G., & Fernández, R. (2016). *The LAMBADA dataset: Word prediction requiring a broad discourse context*. In Proceedings of the 54th Annual Meeting of the Association for Computational Linguistics (pp. 1525–1534). [arXiv:1606.06031](https://arxiv.org/abs/1606.06031).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. OpenAI technical report. [PDF](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).

## Appendices

### Reproduce

Antigravity (Gemini) implemented the experiment runner, generated the figures, and drafted this paper. Pythia-70m, GPT-2, and Qwen2.5-0.5B supplied all predictions in 32-bit precision on Apple MPS. No language model graded benchmark answers. Run from the repository root with the explain corpus available as `corpus.jsonl`:

```sh
uv sync --frozen
uv run python scripts/copy_bonus_confirm.py --device mps \
  --out papers/copy-bonus-confirmation/results.jsonl
uv run python scripts/paper_figures.py
```

The [results file](results.jsonl) holds all raw bitstrings, 100-draw summaries, individual draw outcomes, and 21-point bonus sweeps.

### Sweep highlights

Table 4 lists the held-out LAMBADA, fresh WikiText-2, and ARC-Easy net gain at selected points along the bonus sweep $b \in [0.0, 2.0]$ for all three models.

| Model | $b = 0.3$ (LAM / WT / ARC) | $b = 0.6$ (LAM / WT / ARC) | $b = 1.0$ (LAM / WT / ARC) | $b = 1.5$ (LAM / WT / ARC) | $b = 2.0$ (LAM / WT / ARC) |
| --- | --- | --- | --- | --- | --- |
| Pythia-70m | +48 / −3 / −5 | +88 / −1 / −10 | +129 / −9 / −5 | +158 / −21 / −10 | +184 / −35 / −17 |
| GPT-2 | +57 / +2 / −3 | +98 / −2 / −1 | +139 / −10 / +3 | +166 / −20 / −4 | +180 / −31 / −15 |
| Qwen2.5-0.5B | +45 / −8 / 0 | +58 / −14 / −2 | +74 / −26 / −3 | +77 / −39 / −16 | +66 / −49 / −25 |

**Table 4.** Net gain across selected bonus values on held-out LAMBADA (4,122 items), fresh WikiText-2 (1,000 items), and ARC-Easy (2,376 items).
