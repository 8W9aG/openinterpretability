# Which MLP neurons carry the base-to-instruct difference?

Instruction tuning changes what a language model writes. We asked how much of that change runs through the neurons whose explanations passed our adversarial review. In Qwen2.5-0.5B and its instruct model, we patched each layer's passing poles from one model into the other on 128 chat conversations. Then we measured how close the output came to the instruct model's. Wholly at its base activation, one layer raises the KL from the instruct model by a median 0.0193 nats per response token, against 0.181 for the whole base model. Inside that one layer, the passing poles close a median 0.2% of the gap, and 1.2% at most, at layer 21. As many random poles close 0.14%. So the passing poles carry about their share by number, and not the change. Their instruct activations are nonetheless specific to the prompt. The same poles' activations from another conversation make the output worse at 22 of 24 layers. The explained neurons look like parts that instruction tuning keeps, not the parts that it changes. Qwen2.5-1.5B gives the same answer, with a median 0.004%. On the chat template's tokens alone, the passing poles close a median of at most 0.24%, with one exception: 34 poles in layer 21 of the 0.5B model close 86%, whatever the prompt.

**Status:** Published 2026-12-23. Changes since are in the addenda at the end.

## Introduction

A neuron explanation in our set of tested explanations says what a pole of an MLP neuron responds to in one model. Following Cammarata (2026), a pole is one sign of a neuron's activation. Instruction tuning turns a base model into a chat model, and it changes the model's outputs a great deal. An earlier analysis found that most explanations survive it. In Qwen2.5-0.5B, 252 of 311 passing explanations still pass their test prompts on the instruct model (`docs/analyses/base-instruct.md`). That leaves a question. If the explained neurons keep their function, where does the change happen, and do the explained neurons carry any of it?

Minder et al. (2025) asked the same question of crosscoder latents in Gemma 2 2B. They patched the chat model's latents into the base model's activation and measured the KL divergence from the chat model. We ask it of native neuron poles, with the poles whose explanations passed the review as the units. We call them *passing* poles. The paper bears on research question 4, *Do explanations carry across models?* ([research questions](../../docs/research-questions.md)).

The contributions are these:

1. **A measurement at every layer of Qwen2.5-0.5B** of how much of the base-to-instruct KL its passing poles carry. Two designs are used: patching into the instruct model, as Minder et al. (2025) do, and patching into the base model, as the issue asked (Tables 1 and 2). *Limit:* one pair of models, and one layer at a time.
2. **A random-pole null of the same size at each layer.** The passing poles beat it at 7 layers, fall below it at 3, and match it at the rest (Figure 1). *Limit:* five random draws per layer.
3. **The control that Prakash et al. (2024) lack:** the same poles' instruct activations from another conversation. It shows that the poles' activations carry information about the prompt, not a general shift. *Limit:* the two conversations are aligned by position.

These results do not show that the explanations are wrong. They show that the passing poles are not where instruction tuning changes Qwen2.5-0.5B's outputs.

## Related work

Minder et al. (2025) train crosscoders on Gemma 2 2B and its chat model. They add the chat decoder's part of a set of latents to the base activation at layer 13, run the rest of the chat model, and read the KL divergence from the true chat model. Replacing the activation with both crosscoders' reconstructions cuts the KL by 59% over full responses and by 78% over the first 9 tokens (`docs/literature/crosscoder-chat-tuning.md`). Our first design follows theirs, with neuron poles in place of latents and the base activation of the whole layer in place of one residual site.

Prakash et al. (2024) patch activations from a fine-tuned model into its base model to find which components carry an improvement in entity tracking. Their review notes that they report no null for this cross-model patching (`docs/literature/fine-tuning-enhances-entity-tracking.md`). So we add two: random poles, and the same poles from another prompt.

## Method

**Models.** Qwen2.5-0.5B and Qwen2.5-0.5B-Instruct (Yang et al., 2024), in float32. They share an architecture and a tokenizer, so neuron *i* of layer *l* is at the same place in both.

**Poles.** Every MLP neuron pole of Qwen2.5-0.5B whose newest record in our set of tested explanations passed the review, on 2026-11-24. There are 350 records, for 348 distinct poles, in all 24 layers, 10 to 25 per layer.

**Conversations.** 128 first user turns from UltraChat 200k's `test_sft` split, at commit `8049631c`, drawn with seed 0. Its card gives the MIT licence, and it cites UltraChat (Ding et al., 2023), the dataset that Minder et al. (2025) also use. For each user turn, the instruct model writes a greedy response of up to 64 tokens. Each conversation is the instruct model's chat template with the user turn and that response.

**Patching a pole.** A pole is one sign of a neuron's activation. Patching a positive pole gives the neuron the source's positive part and keeps its own negative part, and a negative pole the reverse (`hooks.replace_pole`). So the patch changes the unit that the explanation describes, and no more.

**Two designs.**

- **Into the instruct model.** The instruct model runs. At layer $l$, its MLP activation is the base model's activation for the same conversation, except the patched poles, which keep their instruct activation. With every pole patched, this is the instruct model itself. With none, the layer is wholly at its base activation, the reference. The share of that one layer's gap that the poles close is well defined.
- **Into the base model.** The base model runs, and at layer $l$ the patched poles take the instruct activation. The reference is the base model alone. Here we also patch every neuron of the layer.

**Conditions.** At each layer: the layer's passing poles, as many random poles of the same layer drawn five times without the passing ones, and the passing poles with the instruct activations of another conversation. That other conversation is the next one at least as long, and the two are aligned by position.

**The measure.** At each response token, the KL divergence from the instruct model's next-token distribution to the patched model's. It is averaged over every response token, and over response tokens 2 to 10, as Minder et al. (2025, §3.2) do over the first tokens. A condition's *share* is $1 - \overline{KL}_c / \overline{KL}_{ref}$, pooled over the conversations, with a 95% interval from 1,000 bootstrap resamples of the conversations. A random condition's share is the mean of its five draws.

The KL is computed in float32 on the device, over the response positions only. On a two-conversation trial, it matched a float64 computation to within $3 \times 10^{-7}$.

## Results

![Each layer's passing poles carry little of the base-to-instruct difference](media/layers.svg)

**Figure 1.** Each layer's passing poles carry little of the base-to-instruct difference. The share of the KL that patching each layer's poles removes, over every response token. Left: into the instruct model. Right: into the base model. The band is the passing poles' 95% interval. The panels' scales differ.

### Into the instruct model

| Layer | Passing poles | KL with the layer at base | Passing poles | Random poles | Other prompt | Passing, tokens 2 to 10 |
| ---: | ---: | ---: | --- | ---: | ---: | ---: |
| 0 | 25 | 0.0066 | +0.60 (+0.37 to +0.90) | +0.13 | -14.41 | +0.76 |
| 1 | 14 | 0.0103 | +0.65 (+0.52 to +0.78) | +0.20 | -0.82 | +0.70 |
| 2 | 13 | 0.0099 | +0.70 (+0.51 to +0.90) | +0.08 | -0.21 | +0.51 |
| 3 | 13 | 0.0176 | -1.66 (-2.31 to -1.08) | +0.13 | -2.39 | -1.03 |
| 4 | 21 | 0.0179 | -0.04 (-0.22 to +0.14) | +0.13 | -0.43 | -0.03 |
| 5 | 15 | 0.0190 | +0.21 (-0.01 to +0.41) | +0.19 | -3.26 | +0.45 |
| 6 | 15 | 0.0219 | +0.20 (-0.05 to +0.45) | +0.03 | -0.90 | +0.22 |
| 7 | 10 | 0.0203 | +0.07 (-0.24 to +0.35) | +0.14 | -1.97 | +0.30 |
| 8 | 12 | 0.0267 | +0.43 (+0.17 to +0.67) | +0.30 | -0.94 | +0.77 |
| 9 | 14 | 0.0342 | -0.64 (-0.82 to -0.46) | +0.23 | -1.33 | -0.77 |
| 10 | 10 | 0.0270 | -0.24 (-0.42 to -0.07) | -0.08 | -0.95 | +0.06 |
| 11 | 11 | 0.0403 | +0.64 (+0.45 to +0.83) | +0.20 | +0.04 | +0.54 |
| 12 | 12 | 0.0316 | +0.17 (+0.02 to +0.34) | +0.20 | +0.03 | +0.07 |
| 13 | 16 | 0.0277 | +0.26 (+0.06 to +0.46) | +0.76 | -0.52 | +0.11 |
| 14 | 12 | 0.0190 | +0.27 (-0.00 to +0.52) | +0.13 | -1.02 | +0.11 |
| 15 | 12 | 0.0256 | +0.14 (+0.03 to +0.25) | +0.11 | -0.23 | +0.24 |
| 16 | 21 | 0.0209 | +0.24 (+0.08 to +0.40) | +0.35 | -1.17 | +0.21 |
| 17 | 13 | 0.0135 | +0.16 (+0.05 to +0.27) | +0.19 | -1.07 | +0.15 |
| 18 | 13 | 0.0118 | +0.10 (-0.08 to +0.25) | +0.04 | -2.08 | +0.21 |
| 19 | 13 | 0.0195 | +0.08 (-0.00 to +0.17) | +0.18 | -0.77 | +0.34 |
| 20 | 15 | 0.0167 | +0.19 (+0.07 to +0.32) | +0.14 | -2.40 | +0.28 |
| 21 | 22 | 0.0101 | +1.17 (+0.60 to +1.81) | +0.27 | -4.66 | +1.73 |
| 22 | 14 | 0.0142 | +0.25 (+0.12 to +0.37) | +0.05 | -2.53 | +0.41 |
| 23 | 12 | 0.0901 | +0.19 (+0.12 to +0.25) | +0.04 | -0.31 | +0.17 |

**Table 1.** Into the instruct model, by layer: the layer's passing poles, the mean KL with the layer wholly at its base activation (nats per response token), and the share of it that each condition closes, in percent. The passing poles' share has its 95% interval. Random poles are the mean of five draws.

A single layer at its base activation is a small part of the whole difference. The base model's KL from the instruct model is 0.181 nats per response token. One layer at its base activation gives a median of 0.0193, from 0.0066 at layer 0 to 0.0901 at layer 23.

The passing poles close a median of 0.20% of their layer's gap, and random poles of the same number close 0.14%. A layer has $2 \times 4864 = 9728$ poles, and its passing poles are 10 to 25 of them, about 0.1% to 0.3%. So both close about their share by number. The passing poles' interval lies wholly above the random poles' interval at layers 0, 1, 2, 11, 21, 22 and 23, and wholly below it at layers 3, 9 and 13. The largest share is 1.17% at layer 21.

The other-prompt control closes a negative share at 22 of 24 layers. Giving the passing poles another conversation's instruct activations makes the output further from the instruct model than leaving them at their base activation. So the poles' activations are specific to the prompt, in both models, and the base activation is close to the instruct one.

### Into the base model

| Layer | Passing poles | Random poles | Other prompt | Whole layer |
| ---: | --- | ---: | ---: | ---: |
| 0 | +0.16 (+0.11 to +0.21) | +0.04 | -0.04 | +16.41 (+12.75 to +19.63) |
| 1 | +0.01 (-0.02 to +0.05) | -0.02 | -0.05 | +15.45 (+11.55 to +19.55) |
| 2 | -0.07 (-0.12 to -0.02) | -0.05 | -0.10 | +9.81 (+7.76 to +12.01) |
| 3 | -0.01 (-0.12 to +0.08) | -0.05 | -0.12 | +9.93 (+6.74 to +12.95) |
| 4 | +0.05 (-0.05 to +0.16) | +0.03 | -0.26 | +11.63 (+9.16 to +13.75) |
| 5 | +0.01 (-0.09 to +0.11) | +0.19 | -0.36 | -13.06 (-16.10 to -9.85) |
| 6 | +0.28 (+0.11 to +0.44) | +0.00 | +0.14 | +2.14 (-0.38 to +4.83) |
| 7 | -0.06 (-0.12 to +0.00) | +0.06 | -0.40 | +3.69 (+0.31 to +7.39) |
| 8 | +0.02 (-0.08 to +0.11) | -0.03 | -0.13 | -10.05 (-14.13 to -6.73) |
| 9 | -0.14 (-0.31 to -0.02) | -0.05 | -0.16 | +0.76 (-3.01 to +4.03) |
| 10 | -0.06 (-0.14 to +0.01) | +0.03 | -0.13 | -10.64 (-16.36 to -5.47) |
| 11 | +0.07 (+0.00 to +0.13) | +0.11 | -0.07 | -2.36 (-5.48 to +0.91) |
| 12 | +0.21 (+0.13 to +0.29) | +0.06 | +0.00 | -3.04 (-6.36 to -0.10) |
| 13 | +0.12 (+0.02 to +0.22) | +0.04 | -0.07 | +11.11 (+8.54 to +13.65) |
| 14 | -0.05 (-0.12 to +0.01) | +0.01 | +0.12 | +0.79 (-1.04 to +2.70) |
| 15 | +0.09 (+0.01 to +0.16) | -0.06 | -0.03 | +18.36 (+15.53 to +20.82) |
| 16 | +0.00 (-0.04 to +0.04) | +0.01 | -0.19 | +18.04 (+15.79 to +20.31) |
| 17 | +0.04 (+0.01 to +0.06) | +0.00 | -0.07 | +13.34 (+11.65 to +14.91) |
| 18 | +0.00 (-0.02 to +0.02) | +0.01 | -0.07 | +12.92 (+11.24 to +14.69) |
| 19 | +0.02 (-0.01 to +0.05) | +0.05 | -0.08 | +23.42 (+19.30 to +28.01) |
| 20 | -0.10 (-0.17 to -0.03) | +0.03 | -0.16 | +23.06 (+19.14 to +27.15) |
| 21 | +0.05 (+0.01 to +0.11) | +0.01 | -0.32 | +5.12 (+3.39 to +6.99) |
| 22 | +0.02 (+0.00 to +0.04) | +0.01 | -0.13 | +5.09 (+3.72 to +6.35) |
| 23 | -0.01 (-0.07 to +0.03) | -0.11 | -0.14 | -65.96 (-83.36 to -50.88) |

**Table 2.** Into the base model, by layer: the share of the base model's KL that each condition removes, in percent, with 95% intervals for the passing poles and the whole layer.

With the base model downstream, the passing poles remove a median of 0.02% of the KL, and random poles 0.01%. Even the whole layer removes at most 23.4%, at layer 19, and a median 7.5%. At six layers it makes the KL larger, and at layer 23 by 66.0%. The base model's later layers were not tuned to use the instruct model's activations, so this design measures less cleanly than the first one.

### The 1.5B pair, and the chat template's tokens

Two tests remain from the first version (#6606). One repeats the test on Qwen2.5-1.5B and its instruct model. The other reads and patches only the chat template's tokens: the `<|im_start|>` and `<|im_end|>` tokens, the role word after `<|im_start|>`, and the newline after the role word and after `<|im_end|>`. Minder et al. (2025) find the chat difference there. Both use the pole sets of the day of the run, so the 0.5B poles are 492 here, not the 348 of Tables 1 and 2, and the 1.5B model has 129. We reran the 0.5B whole-conversation test on the 492 poles as well, so that the three runs compare with one another. The first two tables above keep their 348 poles.

**Table 3.** The share of the layer's gap that the passing poles close, in percent, in each run. "Random" is the median over layers of the random poles' shares. Layers +/−: the layers where the passing poles' interval lies wholly above (+) or below (−) the random poles' interval.

| Run | Poles | Into the instruct model: passing, median | Random, median | Largest passing | Other prompt below zero | Layers + / − | Into the base model: passing, median | Whole layer, median |
| --- | ---: | ---: | ---: | --- | ---: | --- | ---: | ---: |
| 0.5B, whole conversation | 492 | 0.27 | 0.20 | 1.60 (layer 21) | 22 of 24 | 8 / 6 | 0.04 | 7.5 |
| 1.5B, whole conversation | 129 | 0.004 | 0.014 | 1.29 (layer 25) | 21 of 28 | 7 / 10 | 0.002 | 12.3 |
| 0.5B, template tokens | 492 | 0.24 | 0.24 | 86.3 (layer 21) | 11 of 24 | 12 / 11 | 0.05 | 7.1 |
| 1.5B, template tokens | 129 | -0.06 | -0.01 | 3.80 (layer 11) | 18 of 28 | 12 / 13 | 0.004 | 4.6 |

The per-layer tables are in `tables/`: `current-poles.md`, `1.5b.md`, `template.md` and `template-1.5b.md`. Each has Table 1's and Table 2's columns.

**The 1.5B pair gives the first answer.** The base model's KL from the instruct model is 0.249 nats per response token, and one layer at base gives a median of 0.0158. The passing poles close a median of 0.004% of the layer's gap, random poles 0.014%, and the largest share is 1.29% at layer 25, with an interval from -0.05 to +2.93. The other-prompt control is negative at 21 of 28 layers. In the base model, a whole layer closes a median 12.3% of the KL, at most 22.6% (layer 0), and makes it larger at layers 11, 13, 14, 15 and 27 (by 95% at layer 27).

**On the template's tokens, the gap is large and one layer holds it.** The KL at the template's positions is 4.34 nats for the 0.5B pair, and 0.43 for the 1.5B pair, against 0.18 and 0.25 over a whole response. So the models differ most at these tokens. The passing poles still close a median 0.24% in the 0.5B model, the same as random poles, and a median of -0.06% in the 1.5B model, where random poles close -0.01%. The exception is layer 21 of the 0.5B model. Its 34 passing poles close 86.3% of the layer's gap. The other-prompt control, with another conversation's activations at the same positions, closes 86.29%. So what these poles carry at the template's tokens does not depend on the prompt. It is likely a fixed value at fixed positions, such as the first token's activation, and not a reading of the chat. We have not checked that, and #6606's follow-up asks what these poles do. In the 1.5B model, the largest share is 3.80% at layer 11, and there the other-prompt control closes -0.55%, so those eight poles do carry prompt-specific information. Nothing in the 1.5B model comes near the 0.5B model's layer 21.

## Discussion

The passing poles of Qwen2.5-0.5B are not where instruction tuning changes its outputs. In the cleaner design, they close a share of their layer's gap close to what as many random poles close, and the gap of one layer is itself about a tenth of the whole. This agrees with the earlier finding that most of these explanations keep on the instruct model (`docs/analyses/base-instruct.md`). If a pole computes the same thing in both models, its base and instruct activations agree, and patching it changes little.

The other-prompt control says that the agreement is real and not an accident of small activations. A pole's activation from the wrong conversation makes the output worse, so the activations carry information that the downstream layers use. That information is the same in both models.

Minder et al. (2025) find the chat difference concentrated in a few crosscoder latents, many on the chat template's tokens. Our units are a fixed set of explained neurons, not latents chosen for being chat-specific. So the two results are not in conflict. They suggest that the change lives in directions or neurons that we have not explained. The template's tokens are where the two models differ most, and there too the passing poles close about as much as random poles do, except for the 34 poles of layer 21 in the 0.5B model. Their share does not depend on the prompt, so they look like a constant that the instruct model sets at those positions, not a reading of the conversation.

The 1.5B pair agrees with the 0.5B pair. A model three times the size, with fewer passing poles, gave a median of 0.004%.

## Limitations

- **Two pairs of models.** Qwen2.5-0.5B and 1.5B only, both from one family. The 1.5B pair has 129 passing poles, the 0.5B pair 492 (348 in Tables 1 and 2).
- **Pole sets of different days.** The first two tables use the 348 poles of the first run. The addendum uses the poles that were passing on the day of each run. The VERIFIED records change over time, so a rerun gives other counts.
- **The layer-21 effect is not explained.** We know that it does not depend on the prompt. We do not know what it is.
- **One layer at a time.** Each condition patches one layer. Poles in several layers might carry more of the difference together than the sum of their layers.
- **The poles are ours, not a sample.** Passing poles were drawn by the planner and kept by a review, so they may favour stable, easy-to-explain neurons.
- **Five random draws.** The random null at each layer is the mean of five draws, so its own spread is coarse.
- **Greedy responses of up to 64 tokens.** Longer or sampled responses might move the share. The KL is read on the instruct model's own responses, as in Minder et al. (2025).
- **Position alignment.** The other-prompt control aligns two conversations by position, so its tokens differ in kind as well as in content. It shows that wrong activations hurt, not which information they lack.

## Conclusion

Patching Qwen2.5-0.5B's passing poles from one model into the other closes a share of the base-to-instruct gap about as large as their number, and as large as random poles of the same number close. The poles carry prompt-specific information that both models share. The explained neurons are what instruction tuning keeps, and its change lies elsewhere. Qwen2.5-1.5B gives the same result, and so do the chat template's tokens alone, apart from one layer of the 0.5B model whose 34 poles close 86% of the gap there, whatever the prompt.

## References

- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Ding, N., Chen, Y., Xu, B., Qin, Y., Zheng, Z., Hu, S., Liu, Z., Sun, M., & Zhou, B. (2023). *Enhancing chat language models by scaling high-quality instructional conversations*. Preprint. [arXiv:2305.14233](https://arxiv.org/abs/2305.14233).
- Minder, J., Dumas, C., Juang, C., Chughtai, B., & Nanda, N. (2025). *Overcoming sparsity artifacts in crosscoders to interpret chat-tuning*. NeurIPS 2025. [arXiv:2504.02922](https://arxiv.org/abs/2504.02922).
- Prakash, N., Rott Shaham, T., Haklay, T., Belinkov, Y., & Bau, D. (2024). *Fine-tuning enhances existing mechanisms: A case study on entity tracking*. ICLR 2024. [arXiv:2402.14811](https://arxiv.org/abs/2402.14811).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. Preprint. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### Reproduce

```bash
uv run python scripts/base_instruct_patch.py --out papers/instruct-difference/results.jsonl
uv run python scripts/paper_figures.py
```

The addendum's runs take `--device cuda`, `--positions all|template`, `--base` and `--instruct`:

```bash
uv run python scripts/base_instruct_patch.py --device cuda --out papers/instruct-difference/results-current-poles.jsonl
uv run python scripts/base_instruct_patch.py --device cuda --positions template --out papers/instruct-difference/results-template.jsonl
uv run python scripts/base_instruct_patch.py --device cuda --base Qwen/Qwen2.5-1.5B --instruct Qwen/Qwen2.5-1.5B-Instruct --out papers/instruct-difference/results-1.5b.jsonl
uv run python scripts/base_instruct_patch.py --device cuda --positions template --base Qwen/Qwen2.5-1.5B --instruct Qwen/Qwen2.5-1.5B-Instruct --out papers/instruct-difference/results-template-1.5b.jsonl
cd scripts && uv run python figures_instruct_difference.py ../papers/instruct-difference/results-1.5b.jsonl
```

The last command prints Tables 1 and 2 for a results file, and the numbers of Table 3. The runs were on an RTX 4070 Ti with 12 GB, in float32. The two models take turns on the device, and layers go in groups of seven, so a run writes its rows after each group and goes on from them if it stops. A 1.5B run takes about two hours. The whole-layer column of Table 2 and the `into_base` `all` rows of `results.jsonl` come from a rerun after a fix: the first version of `patch_poles` lost the positive pole of a neuron that has both poles, so the whole-layer patch was incomplete. The first version's 18 of 24 layers with a negative other-prompt control was a miscount of Table 1, which has 22.

It downloads both models and UltraChat 200k's `test_sft` file. It ran on an M1 Max's GPU (MPS) in about two hours, on a busy machine. The conversation draw uses seed 0, the random poles seed $1000 l + d$ for layer $l$ and draw $d$, and the bootstrap seed 0.

## Addenda

### 2026-12-23: all layers at once (#6693)

The tests above patch one layer at a time. Poles in several layers might carry more together than the sum of their layers (#6693). So we patched the 492 passing poles of all 24 layers of Qwen2.5-0.5B at once, on the same 128 conversations, in both designs (`scripts/base_instruct_joint.py`, results in `addendum-joint.jsonl`). The random poles are the five draws of the single-layer run, layer by layer, so each random condition has as many poles in each layer as the passing poles. Into the instruct model, the reference is every layer at its base activation (mean KL 0.219 nats). Into the base model, the reference is the base model alone (0.181 nats). The sum column adds the 24 single-layer shares of the 492-pole run in Table 3's first row.

**Table A1.** The share of the reference KL that each condition removes with the poles of all layers patched at once, in percent, with 95% intervals over conversations. "Sum of layers" adds the single-layer shares. Into the instruct model each layer's share has its own reference, the layer's gap, so the sum is not a share of the joint reference. The last two columns compare the KL that is removed, in nats, which has one scale.

| Design | Condition | All at once | Sum of layers | Nats, all at once | Nats, sum of layers |
| --- | --- | --- | ---: | ---: | ---: |
| Into the instruct model | Passing poles | -1.04 [-1.61, -0.44] | 6.30 | -0.0023 | 0.0010 |
| Into the instruct model | Random poles | 0.11 [0.01, 0.21] | 3.10 | 0.0003 | 0.0005 |
| Into the instruct model | Other prompt | -14.81 [-17.81, -11.86] | | | |
| Into the base model | Passing poles | 1.36 [0.79, 2.00] | 1.48 | 0.0025 | 0.0027 |
| Into the base model | Random poles | 0.74 [0.35, 1.14] | 0.75 | 0.0013 | 0.0014 |
| Into the base model | Other prompt | -14.18 [-19.66, -9.11] | | | |

**Together, the passing poles carry no more than the sum of their layers.** Into the base model, the joint share is 1.36%, and the single-layer shares add to 1.48%. The same holds for random poles (0.74% against 0.75%). So the layers' effects add, and no pole needs another layer's pole to act. The passing poles close about twice what the random poles do, but at 1.4% of the base model's KL this is small, and their interval (0.79 to 2.00) overlaps the random poles' (0.35 to 1.14). Into the instruct model, the passing poles of all layers close no part of the gap. The KL is 1.04% higher than with every layer at its base activation (interval wholly below zero). One layer at a time, the layers add to a gain of 0.0010 nats. So patching all layers at once is not better than one at a time there, it is slightly worse. The sum of shares in that row (6.30%) is large only because each layer's gap is small, about a tenth of the whole. The nats are the fair comparison. The other-prompt control still harms the output with all layers patched (-14.8% and -14.2%), as it did layer by layer. So the poles' activations are specific to the prompt when many layers are patched at once.

The Limitations above say that each condition patches one layer. This addendum tests all layers together, on the 0.5B pair and the whole conversation only. A subset of layers, and the 1.5B pair, are not tested.

The addendum's run is `uv run python scripts/base_instruct_joint.py --device cuda --out papers/instruct-difference/addendum-joint.jsonl`, about 9 minutes. Table A1 is `cd scripts && uv run python figures_instruct_difference.py ../papers/instruct-difference/results-current-poles.jsonl ../papers/instruct-difference/addendum-joint.jsonl`.

### 2026-12-24: layer 21 at the chat template's tokens (#15427)

In Table 3's third row, patching the 34 passing poles of Qwen2.5-0.5B's layer 21 on the chat template's tokens closes 86.3% of the layer's base-to-instruct KL gap, and another conversation's activations close 86.29%. Issue #15427 asked whether this is a fixed value at fixed positions, such as an attention-sink token's activation, or something else. We tested the same 128 conversations and the same 34 passing poles of layer 21 in `scripts/base_instruct_layer21.py` (`addendum-layer21.jsonl`). We partitioned the chat template's positions into six disjoint token types: the opening `<|im_start|>` at position 0, later `<|im_start|>` tokens, role words, newlines after roles, `<|im_end|>`, and newlines after `<|im_end|>`. We patched with constants, one token type at a time, and one pole at a time.

**Table A2.** Into the instruct model at layer 21 on the chat template's tokens: share of the layer's KL gap closed (percent, with 95% intervals over 128 conversations), mean KL over all template tokens, and mean KL at position 0 alone (nats). The reference is layer 21 at its base activation on all template tokens (mean KL 0.6691 nats, of which position 0 is 7.1487 nats and every later token type is 0.0056 to 0.1647 nats).

| Condition | Share closed (%) | Mean KL (nats) | KL at position 0 (nats) |
| --- | --- | ---: | ---: |
| All 34 poles, all template tokens | +86.32 (+85.96 to +86.68) | 0.0916 | 0.0200 |
| All 34 poles, other conversation | +86.29 (+85.93 to +86.66) | 0.0917 | 0.0200 |
| All 34 poles, flat template mean | -904.65 (-910.65 to -899.09) | 6.7223 | 8.5249 |
| All 34 poles, per-token-type mean | +86.25 (+85.90 to +86.61) | 0.0920 | 0.0200 |
| All 34 poles, position 0 (`<|im_start|>`) only | +86.31 (+85.96 to +86.68) | 0.0916 | 0.0200 |
| All 34 poles, constant at position 0 only | +86.31 (+85.96 to +86.68) | 0.0916 | 0.0200 |
| All 34 poles, all template tokens except position 0 | +0.05 (+0.04 to +0.06) | 0.6688 | 7.1487 |
| Neuron 567 negative pole alone, position 0 only | +86.33 (+85.97 to +86.69) | 0.0915 | 0.0188 |
| Neuron 567 negative pole, constant at position 0 | +86.33 (+85.97 to +86.69) | 0.0915 | 0.0188 |
| Other 33 poles, all template tokens | -0.04 (-0.05 to -0.03) | 0.6694 | 7.1561 |

**One pole at position 0 accounts for the entire effect.** In our set of tested explanations, the negative pole of neuron 567 in layer 21 (`L21/N567-negative`) is already described as a sequence-initial residual-state unit that fires on the first token of any text regardless of token identity. Because every conversation opens with `<|im_start|>` at position 0, its activation there is a fixed constant. Its magnitude is 1,730.130 (standard deviation 0.0002) in the instruct model against 1,313.862 in the base model, a shift of +416.268. At every later template position, it is 0.0000. Patching that one pole at position 0 with the single scalar constant -1,730.130 closes 86.33% of the layer's KL gap, matching all 34 poles on all template tokens (+86.32%). Removing neuron 567 leaves the other 33 poles at -0.04% across all template tokens, and every single one of those 33 poles individually sits between -0.13% and +0.05%.

**No later template token type carries the gap, and a flat constant across positions fails.** Patching all 34 poles at every template token except position 0 closes only +0.05%. Each later token type alone stays within 0.08 points of zero: later `<|im_start|>` +0.08%, role +0.02%, newline after role +0.03%, `<|im_end|>` -0.01%, and newline after `<|im_end|>` -0.08%. Replacing each pole with one flat mean across all template positions makes the KL ten times worse (-904.65%, 6.7223 nats), because it smears neuron 567's large position-0 magnitude onto every later template token where the neuron is silent. Replacing each pole with its mean per token type restores +86.25%.

**Position 0 also drives the downstream template KL and the base-model outlier.** Restoring neuron 567 at position 0 cuts position-0 KL from 7.1487 to 0.0188 nats. It also lowers KL at later template tokens: later `<|im_start|>` falls from 0.1482 to 0.0784 nats, role from 0.1647 to 0.1050 nats, and newline after `<|im_end|>` from 0.1493 to 0.1142 nats. That pattern matches layers 22 and 23 attending to position 0 as an attention sink. Into the base model (reference KL 4.3421 nats), the same single pole at position 0 accounts for the entire -7.14% outlier in `tables/template.md`. Neuron 567 alone at position 0 gives -7.15% (-7.25 to -7.07), while the other 33 poles across all template tokens give +0.09% (+0.08 to +0.09). A second pole in the 34-pole set, neuron 3435 negative, also has a large position-0 magnitude (423.954 instruct against 425.402 base), but instruction tuning shifted it by only -1.448 and its individual share is -0.03%. Thus layer 21 is not a counterexample to the paper's main finding: the 86.3% share is a single sequence-initial constant shift on neuron 567 at position 0, not a chat-reading mechanism.

The addendum's run is `uv run python scripts/base_instruct_layer21.py --device mps --out papers/instruct-difference/addendum-layer21.jsonl`, about 88 minutes on an M1 Max (MPS) on a busy machine.
