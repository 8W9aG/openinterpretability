# Are Darkness Visible's layer-11 neurons entropy neurons?

Run on 2026-12-17 for issue #13728, with `scripts/entropy_neurons.py`. The rows are in `darkness-visible-entropy.jsonl`. Balogh (2026) names 27 "routing" neurons in the layer-11 MLP of GPT-2 Small ([literature page](../literature/darkness-visible.md)). Stolfo et al. (2024) describe entropy neurons ([literature page](../literature/confidence-regulation-neurons.md)). These neurons write into the null space of the unembedding and act through the final LayerNorm. So they change the model's confidence, and not which token wins. This page runs their test on the 27 neurons.

**Answer.** 12 of the 27 act mostly through the final LayerNorm: more than half of their effect on entropy goes that way. These are four of the five Core neurons, four of the seven Consensus neurons, N584 and N2378 (the "suppression pair"), and N2173 and N2462. The five Specialists do not. A weight statistic predicts which neurons do, but only when it reads the unembedding that the model applies, with the final LayerNorm's gain folded in.

- **The LayerNorm share.** Mean-ablate one neuron, and measure the mean absolute change in next-token entropy. Do it twice: once as the model runs (*total*), and once with the final LayerNorm's divisor frozen at the clean value (*direct*). The LayerNorm share is `1 − direct/total`. For 30 random layer-11 neurons, the median share is −0.02 and the largest is 0.33.
- **By tier.** The median shares are: Core 0.72 (N2123 0.57, N1611 0.80, N2910 0.72, N2044 0.74, N740 0.30), Consensus 0.59, Differentiators 0.11 and Specialists 0.00. N584 has the largest share of all, 0.93. Its direct effect on entropy is 0.0035 nats a token, and its total effect is 0.051.
- **The folded weight screen predicts the share.** Take the 27 neurons and three controls. The Spearman correlation between the folded null-space share and the LayerNorm share is 0.82 for entropy and 0.93 for loss. With the raw share it is −0.20 and −0.05.
- **The named neurons are rare in the layer.** 34 of the layer's 3,072 neurons have a folded null-space share of 0.75 or more. 16 of the 27 named neurons are among them, against 0.3 by chance (hypergeometric p ≈ 9×10⁻²⁷). Of the 18 measured neurons above that line, the median LayerNorm share is 0.65. Of the other 12 of the 30, the median share is 0.00 and the largest is 0.30.
- **The literature page's screen read the wrong unembedding.** It took `lm_head.weight` as it is. This run's raw shares give the same top six as that screen, with larger values (N611 0.95 against 0.91). That screen named N611, N2600, N2921, N2378 and N3066. Of these, only N2378 (0.51) has a LayerNorm share above the random neurons' largest. N3066 and N2921 act almost wholly on the direct path (−0.05 and −0.04). The `neuron-family-triage` skill had the same error, and this PR fixes it there.

So "candidate suppression" and "vocabulary reset" are, for most of the Core and two of the Differentiators, a change of confidence through the final LayerNorm. This is the effect that Stolfo et al. describe. It also fits the source's own results. Zero-ablation of N2123 changes perplexity by less than 0.1% in the source, and here its mean change in loss is −0.0008 nats. The Core holds 54% of the "exception path's" output norm in the source but has a small effect on perplexity. A large output norm in the null space can do that.

## Method

- **Model.** `openai-community/gpt2` at revision 607a30d7, float32.
- **Sample.** The default 200,000-token sample of `corpus.jsonl` (seed 0, sha256 `a046b0c73677…`). It is cut into 128-token windows, as `scripts/default_on_poles_helpers.py` cuts it. The first 200 test windows give 25,400 tokens with a next token. The first token of each window is kept, and the last is left out.
- **No model rerun.** Layer 11 is the last layer, so after its MLP only the final LayerNorm and the unembedding are left. The script reads, for each token, the LayerNorm's input `x` and the MLP's post-GELU activations `a`. Ablating neuron `i` gives `x + (m_i − a_i) w_out[i]`. Here `m_i` is the neuron's mean activation over the sample. The script then applies the LayerNorm and the unembedding to that sum. The logits of the clean pass match the model's own to 2×10⁻⁴. A test checks a zero ablation against a rerun of a small model.
- **Direct route.** The LayerNorm centres the sum, divides it by the clean token's divisor `sqrt(var(x) + ε)` and applies the gain and bias.
- **Measures.** The mean signed and mean absolute change in next-token entropy and in loss, both routes, in nats. The LayerNorm share uses the mean absolute change, so that changes of opposite sign on different tokens do not cancel. Each row also has the total change under zero ablation, which the source uses for perplexity.
- **Null-space share.** Each neuron's share of output weight norm in the bottom 12 right singular directions of an unembedding. *Raw* uses `lm_head.weight`. *Folded* uses the unembedding that the model applies. The final LayerNorm's gain is folded into it, it is centred over the vocabulary, and `w_out` is centred over `d_model`. TransformerLens and Stolfo et al. fold the weights in the same way.
- **Neurons.** The 27 named neurons, three controls that are not on the source's list, and 30 random layer-11 neurons (seed 0) drawn from the other neurons. The controls are N2720, sixth on the raw screen, and N2870 and N1927, in the top eight of the folded screen. In the JSONL, a named neuron in the raw screen's top six has the group `null_space` and not its tier.

## The 30 neurons, by tier

Shares are rounded to two places. Abs. ΔH is the mean absolute change in entropy, in nats a token.

| Neuron | Tier | Folded null share | Raw null share | Abs. ΔH, total | Abs. ΔH, direct | LayerNorm share, entropy | LayerNorm share, loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| N2123 | Core | 0.98 | 0.29 | 0.024 | 0.010 | 0.57 | 0.51 |
| N1611 | Core | 0.96 | 0.32 | 0.036 | 0.007 | 0.80 | 0.60 |
| N2910 | Core | 0.95 | 0.27 | 0.035 | 0.010 | 0.72 | 0.55 |
| N2044 | Core | 0.93 | 0.22 | 0.027 | 0.007 | 0.74 | 0.47 |
| N740 | Core | 0.63 | 0.49 | 0.006 | 0.004 | 0.30 | 0.07 |
| N584 | Differentiator | 0.99 | 0.40 | 0.051 | 0.004 | 0.93 | 0.78 |
| N2378 | Differentiator | 0.94 | 0.72 | 0.039 | 0.019 | 0.51 | 0.75 |
| N2173 | Differentiator | 0.91 | 0.34 | 0.029 | 0.007 | 0.75 | 0.39 |
| N2462 | Differentiator | 0.89 | 0.31 | 0.035 | 0.012 | 0.65 | 0.31 |
| N1800 | Differentiator | 0.57 | 0.39 | 0.005 | 0.005 | 0.10 | 0.05 |
| N1715 | Differentiator | 0.38 | 0.16 | 0.006 | 0.006 | −0.01 | −0.01 |
| N611 | Differentiator | 0.20 | 0.95 | 0.033 | 0.029 | 0.12 | −0.02 |
| N3066 | Differentiator | 0.17 | 0.63 | 0.058 | 0.061 | −0.05 | 0.02 |
| N2379 | Differentiator | 0.15 | 0.32 | 0.018 | 0.018 | −0.01 | −0.01 |
| N1602 | Differentiator | 0.13 | 0.15 | 0.029 | 0.029 | −0.01 | 0.00 |
| N2921 | Specialist | 0.87 | 0.78 | 0.020 | 0.021 | −0.04 | 0.17 |
| N2709 | Specialist | 0.21 | 0.18 | 0.040 | 0.037 | 0.07 | 0.00 |
| N737 | Specialist | 0.17 | 0.30 | 0.033 | 0.035 | −0.05 | 0.00 |
| N2679 | Specialist | 0.14 | 0.20 | 0.077 | 0.077 | 0.00 | 0.01 |
| N971 | Specialist | 0.12 | 0.36 | 0.020 | 0.020 | 0.00 | −0.02 |
| N2600 | Consensus | 0.90 | 0.85 | 0.013 | 0.009 | 0.31 | 0.10 |
| N1245 | Consensus | 0.86 | 0.18 | 0.016 | 0.005 | 0.70 | 0.33 |
| N2460 | Consensus | 0.84 | 0.08 | 0.012 | 0.005 | 0.61 | 0.29 |
| N2928 | Consensus | 0.84 | 0.20 | 0.014 | 0.006 | 0.59 | 0.30 |
| N2361 | Consensus | 0.80 | 0.16 | 0.013 | 0.008 | 0.39 | 0.23 |
| N1831 | Consensus | 0.78 | 0.23 | 0.015 | 0.005 | 0.66 | 0.27 |
| N2 | Consensus | 0.76 | 0.25 | 0.033 | 0.024 | 0.28 | 0.00 |
| N2870 | Control | 0.97 | 0.12 | 0.026 | 0.005 | 0.81 | 0.58 |
| N1927 | Control | 0.93 | 0.28 | 0.021 | 0.007 | 0.66 | 0.45 |
| N2720 | Control | 0.66 | 0.64 | 0.007 | 0.006 | 0.11 | 0.03 |

The 30 random neurons have a median total abs. ΔH of 0.0025 nats, a median folded share of 0.18 and a median LayerNorm share of −0.02.

## Limits

- **One sample, one model.** The sample is 25,400 tokens of the registry's corpus, not the source's WikiText-103. The shares of the small-effect neurons, such as N740 and N1800, are less certain than those of the large-effect neurons. The page gives no intervals.
- **Mean ablation.** The test sets a neuron to its mean, as Stolfo et al. do. The source zero-ablates, so the JSONL also has the total effect under zero ablation.
- **A share of the effect, not of the function.** A neuron with a LayerNorm share of 0.7 still has a direct effect. N2378's direct path carries a quarter of its effect on loss. So the result does not say that these neurons do nothing else. The audits in #13728 test what each pole fires on.
- **N2921 is an exception.** It has a folded share of 0.87 but acts on the direct path. Its effect is small, and its direct and total effects have the same sign.
