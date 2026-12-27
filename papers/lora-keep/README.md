# Do neuron explanations keep after a merged LoRA adapter?

Low-rank adaptation (LoRA) trains a small change on top of frozen weights, and studies of its forgetting measure benchmark scores only. Whether a merged adapter keeps what single neurons do is a separate question, and it may depend on where the adapter sits. We trained rank-8 adapters on SST-2 with Qwen2.5-0.5B, on the attention layers, on the MLP layers and on all linear layers, with three seeds each. Then we merged each adapter and re-ran the test prompts of 475 neuron explanations that had passed an adversarial review. We found that an adapter keeps 90.9% to 93.3% of the explanations when it sits on all layers, 95.8% to 96.8% on the MLP and 96.0% to 96.8% on the attention. A full fine-tune on the same task keeps 81.8%, and a random low-rank change with the same norm keeps 97.1% to 99.2%. The adapters flip more explanations than the random change in seven of nine seeds (paired McNemar $p < 0.02$), and fewer than the full fine-tune ($p < 0.001$). Most flips lie among explanations already near a gate. So a low-rank adapter keeps more of the explanations than a full fine-tune does, and it is not random noise of its size, which makes the place of the adapter a choice with a cost.

**Status:** Preprint. Work left: #15565 (the LoReFT arm).

## Introduction

A language model's neuron can be explained by a sentence that says when it fires. When the model is fine-tuned, the sentence can stop being true. Low-rank adaptation (LoRA) is the usual way to fine-tune a model cheaply (Hu et al., 2022). It freezes each weight matrix $W$ and trains a product $BA$ of two thin matrices, so the adapted weight is $W + \frac{\alpha}{r} BA$ for rank $r$ and scale $\alpha$. After training, the product merges into $W$ and the adapter disappears.

The literature on what LoRA keeps measures benchmarks. Biderman et al. (2024) find that LoRA learns less than full fine-tuning, and that it also forgets less of the base model's skills at a matched step, although not at a matched amount learned. Schulman (2025) find that attention-only LoRA does worse than MLP-only LoRA, and that adding attention to the MLP adds nothing. The MLP layers hold the neurons that our explanations describe. Shuttleworth et al. (2025) find that LoRA adds new high-ranking directions to the weights, which they call intruder dimensions, and that these relate to forgetting. None of the three tests whether the explanation of a single unit still holds. The question matters for any work that explains a fine-tuned model with the explanations of its base model.

Earlier papers in this repository measured that share for other changes. Instruction tuning keeps about four in five explanations of Qwen2.5-0.5B, and a random change of the same norm keeps as many ([`papers/random-change-keep/`](../random-change-keep/README.md)). A sequence of narrow full fine-tunes breaks more with each stage ([`papers/sequential-tuning/`](../sequential-tuning/README.md)). No paper here has tested whether a trained adapter keeps explanations. The nearest, [`papers/lora-units/`](../lora-units/README.md), audits the directions of a rank-1 adapter as new units. The contributions of this paper are these:

- A keep test of 475 passing explanations of Qwen2.5-0.5B on merged rank-8 adapters in three places, with three seeds each.
- A random low-rank change with each adapter's rank and norm in every matrix, as a null for each run.
- A paired comparison with the full fine-tune of the sequential-tuning paper, on the same task and the same prompts.
- Tests of where the flips lie: by margin, by layer, and by how far the adapter changes the neuron's own weights.

The paper bears on research question 4, how far an explanation carries to a changed model ([research questions](../../docs/research-questions.md)). We did not run the fourth arm that the question named, a representation intervention (LoReFT), because it is not a weight change. Issue #15565 holds it.

## Related work

**Forgetting under LoRA.** Biderman et al. (2024) fine-tune Llama-2-7B on code and mathematics, and score the model on other benchmarks. LoRA forgets less than full fine-tuning at a matched training step, although not at a matched amount learned. They also find that full fine-tuning learns weight changes of a rank 10 to 100 times higher than usual LoRA ranks. Our test is at the level of single explanations, not benchmarks, and our task is much narrower.

**Where the adapter sits.** Schulman (2025) reports that an adapter on the attention layers alone does worse than one on the MLP layers alone, and that the MLP adapter is similar to one on both. Hu et al. (2022) adapted the attention weights only. Our three arms compare these places by what they do to explanations. Hayou et al. (2024) show that the two matrices of an adapter should have different learning rates in wide models. We use one rate for both, and record it.

**Intruder dimensions.** Shuttleworth et al. (2025) find that LoRA adds singular vectors that the pre-trained weights do not have, and that full fine-tuning does not. They relate these directions to forgetting. We do not measure singular vectors, but our random low-rank null asks the neighbouring question of whether any low-rank change of the same norm would break as many explanations.

**Changes of known size in this repository.** The random-change paper adds Gaussian noise with the norm of the instruct change in every matrix. On Qwen2.5-0.5B, such noise flips as many explanations as instruction tuning does. A low-rank random change breaks about as many too. The present paper uses a low-rank null that matches each adapter's own rank and norm in each matrix.

## Method

**Model and units.** The model is Qwen2.5-0.5B (Yang et al., 2024), in float32. Following Cammarata (2026), a *pole* is one sign of an MLP neuron's activation, positive or negative. An explanation is one sentence that says when the pole fires. It is *passing* when it passed our adversarial review, in which a second model wrote test prompts to break it. These are hard negatives, which look like the explanation but should not fire the pole, and positive test prompts, which the explanation says should fire it. A pole's *reading* on a prompt is its peak activation, and the pole fires when the reading reaches a firing line at a quarter of its maximum on a scan of 20,000 tokens. The explanation needs a specificity of at least 0.80 on the hard negatives and a sensitivity of at least 0.60 on the positives. We call these two limits the *gates*, and a pole's *margin* is how far its readings sit above the nearer gate.

**The keep test.** Each pole's test prompts run on the base model and on the changed model. On the changed model, the firing line is the record's firing line times the ratio of the pole's maximum after the change to its maximum before. An explanation *reproduces* when it passes on the base model, and it *keeps* when it passes on the changed model too. A pole *flips* when it reproduces and does not keep. Of 477 passing poles, 475 reproduce in this run. The keep share has a 95% Wilson interval. The paired comparison of two changes is the exact McNemar test on the poles that flip under one and not the other.

**The adapters.** The adapter of a linear layer with weight $W$ adds $\frac{\alpha}{r} B A x$ to the output, with $A \in \mathbb{R}^{r \times d}$ initialised uniformly in $[-d^{-1/2}, d^{-1/2}]$ and $B$ at zero. The rank is $r = 8$ and the scale is $\alpha = 16$. The three arms place adapters on the attention weights (query, key, value and output), on the MLP weights (gate, up and down), or on all seven. Each trains on 2,000 pairs of SST-2 sentences with their labels, for two epochs, with AdamW at a learning rate of $2 \times 10^{-4}$, one rate for $A$ and $B$, and eight pairs for each step. This is the task and the held-out pairs of the sequential-tuning paper. The seed sets both the initial $A$ and the order of the pairs. After training, the merged change is

$$
\Delta W = \frac{\alpha}{r} B A
$$

for each adapted matrix, and the keep test runs on the base weights plus $\Delta W$. All three arms use one training budget: the same data, steps, epochs and learning rate. We did not tune them to one held-out loss, so each run's loss is reported (Table 1).

**The null.** For each adapter, the random change has in each adapted matrix a rank-8 matrix $U V^\top$, with standard Gaussian $U$ and $V$, scaled to the Frobenius norm of the adapter's $\Delta W$ in that matrix. It has the adapter's rank, norm and places, and no structure from the task.

**The full fine-tune.** The reference is the first stage of the sequential-tuning paper: all weights trained on the same SST-2 pairs, at a learning rate of $2 \times 10^{-5}$. We read its flips from that paper's results. It tests the 362 poles that our set held then, so each paired comparison with it reads only the 354 poles that both tests reproduce.

**Touch.** For a pole, the *touch* of an adapter is the norm of the change of the neuron's row of the gate-projection and up-projection weights. We add the norm of the change of its column of the down-projection weight. Each is a share of the weight's own norm. We split the poles at the median touch. The attention arm has no touch, because it leaves the MLP weights alone.

**Motion.** Figure 2 steps through the three arms at seed 0, one frame each, and shows the poles that flip. It shows no state between two arms.

## Does an explanation keep after a merged adapter?

Most do, and fewer when the adapter sits on more layers. Of the 475 explanations that reproduce, the attention adapters keep 456 to 460 (96.0% to 96.8%) and the MLP adapters keep 455 to 460 (95.8% to 96.8%). The adapters on all layers keep 432 to 443 (90.9% to 93.3%) (Figure 1, Table 1). The full fine-tune keeps 296 of 362 (81.8%), so every adapter keeps more than it does. A random low-rank change with the adapter's norm keeps more than the adapter in every run, 97.1% to 99.2%.

![A merged LoRA adapter keeps most explanations, and fewer than a random low-rank change of the same size.](media/keep.svg)

**Figure 1.** A merged LoRA adapter keeps most explanations, and fewer than a random low-rank change of the same size. Each row is one place of the adapter. Circles are the three seeds of the adapter and triangles are the three seeds of its random change, each with a 95% Wilson interval, over the 475 poles that reproduce on the base model.

**Table 1.** The explanations that keep under each adapter, out of the 475 that reproduce, with the norm of the merged change and the held-out SST-2 loss after training (2.311 before). Each cell gives the range over three seeds. The null is the random change with the adapter's rank and norm.

| Place | Norm | Held-out loss | Adapter keeps | Share | Null keeps | Share |
| --- | --- | --- | --- | --- | --- | --- |
| attention | 1.23–1.29 | 0.241–0.285 | 456–460 | 96.0–96.8% | 469–471 | 98.7–99.2% |
| MLP | 3.42–4.14 | 0.227–0.343 | 455–460 | 95.8–96.8% | 465–468 | 97.9–98.5% |
| all layers | 4.24–4.70 | 0.155–0.259 | 432–443 | 90.9–93.3% | 461–462 | 97.1–97.3% |
| full fine-tune | – | 0.201 | 296 of 362 | 81.8% | – | – |

The adapters reach a held-out loss near that of the full fine-tune, 0.201, but not the same loss. The adapters on all layers end below it, in 0.155 to 0.259, and the other two arms end above it in most seeds, up to 0.343. A comparison at one loss would need a stopping rule for each arm, which would trade the number of steps against the place. So the comparison with the full fine-tune is at one training budget, and a reader should take the shares as a ranking of arms and not as a price for one unit of task loss.

## Is an adapter gentler than a random change of its size?

Not in this model. The adapter flips more explanations than the random low-rank change with its norm, in every seed of the attention and all-layer arms and in one seed of the MLP arm (Table 2). The attention adapters flip 15 to 19 poles against 4 to 6 for the null, the all-layer adapters flip 32 to 43 against 13 to 14, and the MLP adapters flip 15 to 20 against 7 to 10. The paired McNemar test gives $p < 0.02$ for the attention and all-layer seeds. For the MLP arm, it gives $p = 0.24$ and 0.26 for two seeds and $p = 0.007$ for the third. So the structure of an adapter, the part that the task put into it, flips explanations that a random change of its size and rank does not. For the MLP arm, the evidence is weaker.

**Table 2.** The poles that flip under each adapter and under its random change, and the paired tests. *Only adapter* and *only null* are the poles that flip under one and not the other. The last three columns compare the adapter with the full fine-tune on the 354 poles that both tests reproduce.

| Place | Seed | Adapter flips | Null flips | Only adapter | Only null | McNemar $p$ | Only adapter vs. full | Only full | McNemar $p$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| attention | 0 | 19 | 6 | 18 | 5 | 0.011 | 6 | 54 | $< 10^{-4}$ |
| attention | 1 | 15 | 4 | 12 | 1 | 0.003 | 5 | 57 | $< 10^{-4}$ |
| attention | 2 | 16 | 6 | 12 | 2 | 0.013 | 4 | 54 | $< 10^{-4}$ |
| MLP | 0 | 15 | 9 | 12 | 6 | 0.24 | 6 | 58 | $< 10^{-4}$ |
| MLP | 1 | 16 | 10 | 13 | 7 | 0.26 | 4 | 58 | $< 10^{-4}$ |
| MLP | 2 | 20 | 7 | 17 | 4 | 0.007 | 7 | 56 | $< 10^{-4}$ |
| all layers | 0 | 35 | 13 | 32 | 10 | 0.001 | 5 | 44 | $< 10^{-4}$ |
| all layers | 1 | 43 | 14 | 34 | 5 | $< 10^{-4}$ | 15 | 44 | $2 \times 10^{-4}$ |
| all layers | 2 | 32 | 13 | 27 | 8 | 0.002 | 8 | 48 | $< 10^{-4}$ |

The full fine-tune is much harsher. It flips 63 of the 354 shared poles, and each adapter flips between 4 and 15 poles that the full fine-tune keeps, against 44 to 58 that only the full fine-tune flips. This agrees with the finding of Biderman et al. (2024) that LoRA forgets less than full fine-tuning, now at the level of single explanations.

## Which poles flip?

Mostly the poles near a gate, as under every other change in this repository. Cut into quarters of 118 or 119 poles by margin, the attention adapters flip 29, 11 and 10 poles over three seeds in the nearest three quarters and none in the furthest. The MLP adapters flip 31, 10 and 8, and 2 in the furthest. The all-layer adapters flip 54, 37 and 18, and 1 in the furthest (Figure 2). So 80% or more of the flips of every arm lie in the nearest half of the poles. The null flips are also near a gate, but they are fewer.

![Adapters flip mostly the poles near a gate, and the adapter on all linear layers flips the most.](media/flips.svg)

**Figure 2.** Adapters flip mostly the poles near a gate, and the adapter on all linear layers flips the most. Each cell is one of the 475 poles that reproduce on the base model, in order of how far its readings sit above the nearer gate, nearest first. A filled cell is a pole that flips under the seed-0 adapter that the frame names. Each frame is one measured run.

By layer, the flips of the attention adapters spread over the three thirds of the layers (13, 25 and 12 of 50, for thirds of 170, 125 and 180 poles). Those of the MLP adapters grow with depth (7, 18 and 26 of 51), and those of the all-layer adapters lie mostly in the last two thirds (22, 44 and 44 of 110). The attention and MLP arms differ in how the flips are spread, although they flip about the same number of poles in total.

## Does a pole flip more when the adapter changes its own weights?

No. For the MLP and all-layer arms, we split the poles at the median touch. The all-layer adapters flip 54 of the poles with more touch and 56 of those with less. The MLP adapters flip 20 and 31. So an explanation does not flip more often when the adapter changes the neuron's own weights, and it flips if anything less often. The flips come from the effect of the whole change on the activations that reach a neuron, which is also how the other changes of this repository behave. A neuron's own weights are a poor guide to its fate.

## Discussion

A merged LoRA adapter is gentler on explanations than a full fine-tune of the same task, and harsher than a random low-rank change of its own norm. The first result supports at the level of single units what Biderman et al. (2024) report for benchmarks. The second says that the adapter's loss of explanations is not only the effect of its size: it is partly a result of what the task put into it. The place matters in one way that the benchmark literature does not predict. An adapter on all layers has the largest norm and flips the most, 7% to 9% of the explanations, whereas adapters on the attention layers alone, with a norm a third as large, flip 3% to 4%.

The prediction that we wrote down beforehand was that the MLP and all-layer arms flip more poles than the attention arm, because Schulman (2025) find that adapting the MLP matters for learning. The data support it for the all-layer arm only. The MLP arm flips 15 to 20 poles, about as many as the attention arm, with a norm that is three times as large. We do not know why. One reading is that the MLP adapters spend their norm in directions that the explained neurons do not read. The null of the MLP arm gives some support: its random change flips more poles than the attention null, 7 to 10 against 4 to 6. So the extra norm is not free of cost. The prediction that most flips lie near a gate holds for all arms.

## Limitations

- **One model and one task.** The model is Qwen2.5-0.5B and the task is SST-2. A task that needs more capacity, such as mathematics, may need a larger adapter and flip more.
- **One rank and one learning rate.** We used rank 8 and the same rate for $A$ and $B$. Hayou et al. (2024) suggest that a ratio of the two rates changes what an adapter learns, and we did not vary it.
- **No matched loss.** The arms share a training budget and end at different held-out losses, from 0.155 to 0.343. The comparison with the full fine-tune is at about its loss, not at its loss.
- **The full fine-tune is read from another paper.** It used a smaller set of explanations, 362 poles against 477, and a different learning rate, which suits full training. We compare only the 354 poles that both runs reproduce, and we do not rerun it.
- **No representation intervention.** The LoReFT arm of the question is not here (#15565).
- **Three seeds.** The seeds differ in both the initial adapter and the order of the pairs, and the MLP arm's tests against the null differ between seeds. More seeds could settle that arm.

## Conclusion

A merged rank-8 adapter keeps most of the passing explanations of Qwen2.5-0.5B, 91% to 97%, and more than a full fine-tune on the same task does, which keeps 82%. It keeps fewer than a random low-rank change of its own norm, so what the task put into the adapter, and not only its size, flips explanations. An adapter on all layers flips the most, an adapter on the attention layers alone flips the fewest, and the MLP adapter is between them or equal to the attention one. The explanations that flip are mostly those that were already near a gate. A researcher who explains a fine-tuned model with the explanations of its base model should expect to lose a few percent for an adapter and a fifth for a full fine-tune. The neurons that were near a gate are the first to check.

## References

- Biderman, D., Portes, J., Gonzalez Ortiz, J. J., Paul, M., Greengard, P., Jennings, C., King, D., Havens, S., Chiley, V., Frankle, J., Blakeney, C., & Cunningham, J. P. (2024). *LoRA learns less and forgets less*. Transactions on Machine Learning Research. [arXiv:2405.09673](https://arxiv.org/abs/2405.09673).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Hayou, S., Ghosh, N., & Yu, B. (2024). *LoRA+: Efficient low rank adaptation of large models*. ICML 2024. [arXiv:2402.12354](https://arxiv.org/abs/2402.12354).
- Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., & Chen, W. (2022). *LoRA: Low-rank adaptation of large language models*. ICLR 2022. [arXiv:2106.09685](https://arxiv.org/abs/2106.09685).
- Schulman, J. (2025). *LoRA without regret*. Thinking Machines Lab: Connectionism (blog post with Thinking Machines Lab). [doi:10.64434/tml.20250929](https://doi.org/10.64434/tml.20250929).
- Shuttleworth, R., Andreas, J., Torralba, A., & Sharma, P. (2025). *LoRA vs full fine-tuning: An illusion of equivalence*. NeurIPS 2025. [arXiv:2410.21228](https://arxiv.org/abs/2410.21228).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### A. Reproduce

Each run reads every passing pole of the model from `wiki/`, with errata applied, and loads the model in float32 on the GPU. One run is one arm and one seed, with its null. A run took about 20 to 45 minutes on one GPU with 12 GB. The attention arm needs `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to fit in that memory.

    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    for arm in lora_attn lora_mlp lora_all; do for seed in 0 1 2; do
        uv run python scripts/lora_keep.py --device cuda --arm $arm --seeds 1 \
            --first-seed $seed --out run-$arm-$seed.jsonl
    done; done
    # each file repeats the base rows: keep the first copy of each pole's base row
    cat run-*.jsonl > papers/lora-keep/results.jsonl
    uv run python scripts/lora_keep_stats.py papers/lora-keep/results.jsonl
    uv run python scripts/paper_figures.py

`results.jsonl` holds a `base` row for each pole, with its readings on the base model. It holds a `summary` row for each arm, null and seed, with the keep share, its interval, the poles that flip, the norm of the change and the held-out loss. Each `pole` row gives a pole's readings under one run, whether it keeps, and its touch.

### B. Who did the work

A model, Claude Sonnet 5.5 in Claude Code, wrote the plan, the code, the analysis and the text. The agents of this repository wrote and reviewed the explanations and their test prompts.
