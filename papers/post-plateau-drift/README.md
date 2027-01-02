# Why Pythia-70m's neurons keep changing after the loss plateaus

Training loss for Pythia-70m is within 1% of its final value by step 16,000, yet the activations of its neurons keep changing through step 143,000. We ask whether this late change is hidden learning on rare tokens, productive circuit consolidation, or movement along directions the loss does not constrain. We measured the loss on each of 85 positive poles' top 1% tokens, the share of active tokens, adjacent-checkpoint pole movement, and downstream benchmark scores. We repeated the measurements on OLMo 2 1B and compared nine PolyPythias runs. We found that per-pole tail loss falls with the mean loss until step 32,000 and then does not fall further, while pole movement continues and tracks the integrated learning rate, which falls to 0.71 from 4.74 over the late-grid intervals. Movement barely predicts changes in tail loss or active share, and no seed pole matches the same neuron index in another run. The late change is therefore mostly neutral drift or landscape sharpening, with limited circuit consolidation, so training signals aimed at neurons must match features rather than indices.

**Status:** Preprint. Work left: #16478 (the series paper combines this study with Studies 2 to 4).

## Introduction

A neuron explanation is written for one set of weights. It does not say how long the explained neuron has had that function or when it will keep it. Our earlier study of Pythia-70m followed 86 explanations that had passed an adversarial review through 20 public training checkpoints ([`papers/neuron-development`](../neuron-development/README.md)). It found that the training loss settles by step 16,000, yet the median correlation of a pole's peak activations with its final form is only 0.62 at that step, and explanations continue to fail and return through step 143,000. The neurons keep changing for most of training after the loss curve looks flat.

What drives that late change decides what could shorten it. One possibility is that a pole fires on rare tokens whose mean loss contribution is too small to move the corpus average. Its own tokens could still be getting easier. A second is productive consolidation: redundant neurons drop out, circuits shrink, and selectivity improves even while the corpus loss stays flat. A third is neutral movement: weights wander along flat directions, or the minimum sharpens, without improving held-out capabilities. We call the last two neutral in loss terms, although consolidation can be useful for interpretability, because the corpus loss does not reward them. The answer bears on research questions 0 and 7 in [`docs/research-questions.md`](../../docs/research-questions.md), and on whether a training signal can target fixed neurons or features (see also #5632).

Our contributions are these:

1. **The loss on each pole's top tokens stops falling with the mean loss.** On the 300 fixed windows, the corpus mean loss falls from 3.619 at step 16,000 to 3.588 at step 143,000. The median loss on each pole's final top-1% tokens falls from 3.698 to 3.625. The drop is concentrated in the first interval after the plateau. From step 16,000 to 32,000 the median loss on those tokens falls by 0.054 nats. From step 32,000 to 64,000 it falls by 0.001, and from step 64,000 to 128,000 it rises slightly. *Limit:* the final top-1% tokens are chosen on the same windows, which if anything flatters the final checkpoint. The checkpoint-own masks give weaker movement associations (Table 2).
2. **Change between adjacent checkpoints tracks the learning rate summed over each interval but keeps a floor.** Across the 10 late-grid intervals, the median change falls from 0.078 to 0.050 while the learning rate summed over the interval falls from 4.74 to 0.71, with Spearman $\rho = 0.88$ ($p = 0.00081$). Explanation failure rate and the agreement circuit size fall with the cumulative sum from step 0 as well. *Limit:* movement does not vanish with the learning rate, so the schedule explains the decline better than it explains the residual floor of about 0.05 per 8,000 steps.
3. **Movement barely predicts consolidation or downstream gains.** Across the 83 positive late-grid poles, total movement correlates at $\rho = 0.21$ ($p = 0.055$) with the total drop in loss on each pole's final top tokens on per-pole totals, and at $\rho = 0.013$ ($p = 0.70$) across pooled pole-intervals. The drop in the share of tokens at 0.25 of the maximum correlates at $\rho = -0.21$ per pole with movement. The share of tokens at 0.25 of each pole's maximum falls from 0.0312 to 0.0246 and the agreement circuit shrinks from 21 neurons to 2, but movement does not track either gain. LAMBADA and ARC-Easy fall slightly after step 32,000 while movement continues. *Limit:* the agreement circuit data come from the earlier study and give full rankings only in the top 20.
4. **Independent runs do not share a neuron basis.** For 145 poles that passed review in PolyPythias seeds 1 to 9, none matches the same layer and neuron index of the original run. Same-index correlations over every neuron of every layer have a median of 0.0029 to 0.0080 across seeds (90th percentile 0.147 to 0.179). Yet 134 of the 145 best matches exceed the largest correlation with a Haar-random rotation of their layer. Many features recur, but at different indices and often at different layers. *Limit:* the test compares only Pythia-70m seeds and a sample of poles per run.
5. **A small exceptional circuit consolidates early.** Among the 86 tracked poles, L0/N780+ is the only one in the final 50% agreement circuit. It is already rank 1 at step 16,000, moves little (0.006 to 0.028 per interval), and the loss on its top tokens falls from 3.294 to 3.198. Productive consolidation is real in this circuit, but it does not describe the other 84 positive poles.

## Related work

Biderman et al. (2023) released Pythia with checkpoints across training, which makes a single training run observable at many steps. The PolyPythias runs of van der Wal et al. (2025) trained nine additional seeds of Pythia-70m, which lets us compare independently trained neuron bases. Walsh et al. (2025) released OLMo 2 with public Stage 1 and Stage 2 checkpoints, including a 1B model whose Stage 2 anneal is a single run. Our earlier study ([`papers/neuron-development`](../neuron-development/README.md)) established that Pythia-70m's reviewed pole explanations settle long after the loss curve does, at steps that differ across poles and across runs. It measured the local learning coefficient on the same checkpoints and found a twelvefold rise after step 16,000, with interval changes that do not line up with individual changes between checkpoints.

Hoogland et al. (2025) detect developmental stages invisible in the loss using the local learning coefficient of Lau et al. (2023), and they interpret those stages as changes in the degeneracy of the loss landscape. We use the same idea to separate loss-improving change from movement the loss does not reward. Cammarata (2026) studies one pole of a neuron at a time. We follow that definition of a pole. Gurnee et al. (2024) match neurons across seeds by maximum Pearson correlation against a Haar-random rotation of a layer, and they report that 1 to 5% of neurons in their models are universal. We apply their matching idea to Pythia-70m seeds and to the same-index comparison, which asks whether the basis itself is shared. We add a measure of loss on each pole's top tokens and an explicit learning-rate schedule to these studies. These studies still lack a causal test of what late training changes.

## Method

**Terms.** A neuron in a transformer's MLP layer can carry one meaning when it is strongly active and another when it is strongly negative. Following Cammarata (2026), we call one side of a neuron a *pole*. We write L5/N655+ for the positive pole of neuron 655 in layer 5. For a pole's strength on a token we use the non-negative part on its side: $\max(a, 0)$ for the positive pole and $\max(-a, 0)$ for the negative pole, where $a$ is the MLP intermediate activation. The *review threshold* of a pole at a checkpoint is 0.25 of its maximum strength over the evaluation tokens.

We measure four quantities. The correlation with the checkpoint before, $r_{\text{prev}}$, is the Pearson correlation between a pole's peak activations on the 300 fixed windows at a checkpoint and at the previous checkpoint in the grid. We define *pole movement* on an interval as $1 - r_{\text{prev}}$, so larger values mean the pole changed more between the two checkpoints. The *active share* of a pole is the share of tokens whose strength reaches 0.25 of the pole's maximum at that checkpoint. The *tail loss* of a pole at a checkpoint is the mean next-token cross-entropy on a chosen token set:

$$
\mathrm{tail\ loss} = -\frac{1}{|M|} \sum_{t \in M} \log p(x_{t+1} \mid x_{1:t}),
$$

where $M$ is the chosen set of positions. For a token at position $t$, the MLP activation predicts token $t+1$, so we pair the activation at $t$ with the loss of the next token. A pole with a first-token floor leaves out position 0, as the window peak does.

We report two token sets for each pole. The primary set uses the pole's activations at the final checkpoint: its top 1% of tokens and, separately, its tokens at or above 0.25 of its final maximum. A second set chooses the same masks from each checkpoint's own activations as a sensitivity check. The primary fixed-at-final masks cannot gain by selection at earlier checkpoints. The checkpoint-own masks can lose or gain by changing which tokens are counted.

The *integrated learning rate* over an interval is the sum of the learning rate at each optimiser step in the interval. For Pythia-70m we read the official 70M model configuration (EleutherAI/pythia, `models/70M/pythia-70m.yml`): a linear warmup from 0 to $10^{-3}$ over 1,430 steps, then a cosine decay to $10^{-4}$ over 143,000 steps. For OLMo 2 1B we read the official 0425 configurations. Stage 1 warms up over 8,388,608,000 tokens (4,000 steps of 512 sequences of 4,096 tokens) to $4 \times 10^{-4}$. It then follows a cosine schedule with floor $4 \times 10^{-5}$ over $5 \times 10^{12}$ tokens. Stage 2 starts at $7.4487 \times 10^{-5}$ and decays linearly to zero over 50 billion tokens.

**Models and checkpoints.** We read Pythia-70m ($\texttt{EleutherAI/pythia-70m}$, Biderman et al., 2023) at its 20 main checkpoints in float32: steps 0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1,000, 2,000, 4,000, 8,000, 16,000, 32,000, 64,000, 128,000 and 143,000. We add an 8,000-step late grid at steps 64,000, 72,000, 80,000, 88,000, 96,000, 104,000, 112,000, 120,000, 128,000, 136,000 and 143,000. The main run has 86 poles whose newest record passed review on 2026-11-19: 85 positive poles and one negative pole, L3/N866−, whose activations sit at GELU's minimum. It is left out of the correlations as in the earlier study. The late grid has 84 poles, 83 of them positive. We also read OLMo 2 1B ($\texttt{allenai/OLMo-2-0425-1B}$, Walsh et al., 2025) at its 14 public Stage 1 and Stage 2 revisions, with 10 positive poles that passed review. The checkpoint revisions, windows and poles follow the earlier study so that results are comparable.

**Windows and goals.** We use the same 300 windows of up to 64 tokens from the last 200 documents of `corpus.jsonl` as the earlier study. The mean loss is the next-token cross-entropy over all windows. The tail loss is measured on the same windows and token positions.

**Capability benchmarks.** We score the post-plateau Pythia-70m checkpoints on the pinned LAMBADA (OpenAI version, 5,153 items) and ARC-Easy (2,376 items) test sets with the existing capability runner and its scoring rules. The final checkpoint reproduces the stored base scores to one item: 1,171 against 1,170 right on LAMBADA (0.22725 against 0.2271) and 893 against 892 on ARC-Easy (0.37584 against 0.3754). We attribute the one-item difference to float32 MPS evaluation. The earlier stored runs report a different device mix. We do not run these benchmarks on OLMo or on the late-grid checkpoints other than the unique steps they share with the main grid.

**Agreement circuit.** We reuse the earlier study's subject–verb agreement circuit measured on the same Pythia-70m checkpoints. It ranks MLP neurons by integrated gradients, defines the minimal 50% circuit size $k_{50}$ as the smallest top-$k$ set whose faithfulness and necessity both pass 0.50, and records held-out accuracy and the agreement gap across four syntactic templates. We use its $k_{50}$ values, its agreement gap and held-out accuracy, and its stored top-20 attribution ranks. We do not recompute the attribution ranking. Full rankings beyond top 20 are not available in the stored results.

**Cross-seed matching.** We compare the 145 poles that passed review in PolyPythias seeds 1 to 9 (44, 10, 10, 14, 16, 9, 18, 11 and 13 poles) with the original run at step 143,000. Each seed pole's activation series over the 300 windows is correlated with every pole of every layer of the original run. The best match is the highest Pearson correlation. The *rotated reference* is the largest correlation between that pole and any unit of a Haar-random rotation of the matched layer. A match above it is a correlation not explained by the layer's activation geometry alone. A match is mutual when its own best partner in the seed run is the starting pole. Separately, a *same-index correlation* is the Pearson correlation between a neuron's signed activation series in a seed run and that of the same layer and index in the original run, over every neuron in every layer. We use the repository's existing rotation and paired-token implementation.

## Does per-pole tail loss keep falling after the loss plateaus?

Table 1 and Figure 1 put the mean loss and the tail loss side by side on the main grid. The mean loss is 3.619 at step 16,000, 3.570 at step 64,000 and 3.588 at step 143,000. The median tail loss on final top-1% tokens is 3.698, 3.612 and 3.625 at the same steps. The tail loss stays 0.037 to 0.079 nats above the mean loss and follows its shape: it falls when the mean falls and rises when the mean rises.

| Step | Mean loss | Median tail loss | Median movement | Failure rate | Active share | $k_{50}$ | LAMBADA | ARC-Easy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16,000 | 3.619 | 3.698 | 0.213 | 0.407 | 0.0312 | 21 | 0.253 | 0.396 |
| 32,000 | 3.577 | 3.671 | 0.219 | 0.395 | 0.0288 | 5 | 0.261 | 0.404 |
| 64,000 | 3.570 | 3.612 | 0.221 | 0.279 | 0.0275 | 4 | 0.223 | 0.389 |
| 128,000 | 3.573 | 3.604 | 0.182 | 0.105 | 0.0251 | 2 | 0.220 | 0.373 |
| 143,000 | 3.588 | 3.625 | 0.058 | 0.000 | 0.0246 | 2 | 0.227 | 0.376 |

**Table 1.** Pythia-70m after the loss settles. Mean loss and median tail loss are in nats. Median movement is $1 - r_{\text{prev}}$ over the 85 positive poles. Failure rate is the 86 explanations that do not pass at that step, as a share. Active share and $k_{50}$ are medians and sizes over the same poles. LAMBADA and ARC-Easy are accuracy. The movement at step 128,000 covers the interval from 64,000, and at 143,000 the interval from 128,000. `results.jsonl` holds every row.

![Mean and per-pole tail loss flatten while poles keep moving](media/tail.svg)

**Figure 1.** Mean and per-pole tail loss both flatten after step 16,000, while poles keep moving. Left: next-token loss on the 300 fixed windows. Solid is the mean, dashed is the median over 85 positive Pythia-70m poles of the tail loss on each pole's top 1% tokens. Right: the median pole movement over the same 85 poles between adjacent checkpoints. Points step through the 20 main checkpoints.

The drop in tail loss is concentrated in the first interval after step 16,000. Across the 85 positive poles, the median tail loss drop is 0.054 nats from step 16,000 to 32,000, and 79% of poles fall. It is 0.001 from 32,000 to 64,000, 0.010 from 64,000 to 128,000 and −0.020 from 128,000 to 143,000. The drop from step 16,000 to 32,000 is close to the mean-loss drop over the same interval (3.619 to 3.577), so it does not separate hidden tail learning from general learning. After step 32,000 the tail loss does not keep falling while movement stays substantial: the median movement is 0.221 from 32,000 to 64,000, 0.182 from 64,000 to 128,000 and 0.058 from 128,000 to 143,000. Checkpoint-own masks show the same qualitative pattern with weaker associations between movement and tail loss drop (Table 2).

The OLMo 2 1B replication points the same way. From the end of Stage 1 to the end of Stage 2, the mean loss goes from 3.229 to 3.153 and the median tail loss falls from 2.710 to 2.596. The tail loss is below the mean loss throughout OLMo training (by 0.519 and 0.557 nats at the two ends). Thus the top-1% tokens are easier than average for its poles. Both losses fall together during the 51B-token anneal rather than the tail loss moving alone. In Stage 1 late checkpoints the mean and tail losses also fall in parallel. We find no evidence in either model that rare-token learning continues to improve after the corpus loss plateaus.

## Does pole movement follow the learning rate?

Figure 2 plots movement against the integrated learning rate rather than the training step. On the 10 intervals of the 8,000-step late grid, the median movement declines smoothly from 0.078 (steps 64,000 to 72,000) to 0.050 (steps 136,000 to 143,000) while the integrated learning rate falls from 4.74 to 0.71. The rank correlation across the 10 intervals is $\rho = 0.88$ ($p = 0.00081$). Across all 19 intervals of the main grid, movement correlates at $\rho = 0.754$ ($p = 0.00019$) with the mean learning rate over the interval, against $\rho = 0.582$ ($p = 0.00887$) with the summed rate and $\rho = 0.529$ with the raw previous step.

![Pole movement, explanation failures and circuit size fall with the integrated learning rate](media/lr.svg)

**Figure 2.** Pole movement, explanation failures and circuit size fall as the integrated learning rate falls. Left: median movement of the 83 positive late-grid poles between adjacent checkpoints against the learning rate summed over the interval. Points follow the late grid in order. Middle: the share of the 84 late explanations that fail at each step against the integrated learning rate from step 0, for the main grid. Right: the minimal 50% agreement circuit size $k_{50}$ against the integrated learning rate from step 0, steps 512 to 143,000, on a log scale.

The learning-rate schedule explains the decline of movement better than it explains the residual. On the late grid, the integrated learning rate falls by a factor of 6.6 from the first interval to the last, while median movement falls only from 0.078 to 0.050, leaving a floor near 0.05 per 8,000 steps. The same pattern appears for the other late quantities. The explanation failure rate of the 84 late explanations falls from 0.274 at step 64,000 to 0 at step 143,000, and over the main grid it correlates at $\rho = -0.906$ with the integrated learning rate from step 0 ($p < 0.001$). The agreement circuit size $k_{50}$ falls from 21 at step 16,000 to 2 at steps 128,000 and 143,000. Over steps 512 to 143,000 it correlates at $\rho = -0.997$ with the integrated learning rate ($p < 0.001$). The agreement gap and held-out accuracy rise with it ($\rho = 0.830$ and $\rho = 0.881$). Because the schedule is monotone, these state-level correlations are similar to those with the raw step. The interval-level movement correlation is the one that separates the two schedules. The residual movement at the smallest learning rate means that a decaying step size accounts for much of the slowdown, not for all movement between checkpoints.

## Is late movement productive consolidation or neutral drift?

Table 2 and Figure 3 show the associations between pole movement and the two productive changes we measured. Movement and tail loss drop have a weak positive association when all post-16,000 intervals are pooled on the main grid ($\rho = 0.213$, $p < 0.001$). The per-pole association on both grids is also weak ($\rho = 0.230$, $p = 0.034$ on the main grid, and $\rho = 0.212$, $p = 0.055$ on the late grid). On the late grid, where there are 10 intervals per pole, the pooled association is essentially zero ($\rho = 0.013$, $p = 0.70$). Movement does not positively predict active share gain: the pooled late association is $\rho = -0.049$ ($p = 0.16$) and the per-pole late association is $\rho = -0.206$ ($p = 0.062$). On the main grid the pooled and per-pole associations are 0.072 and −0.013. The checkpoint-own tail masks give even weaker associations (main per-pole $\rho = -0.013$, late per-pole $\rho = 0.147$).

| Comparison | Grid and scope | $n$ | $\rho$ | $p$ |
| --- | --- | --- | --- | --- |
| Movement vs tail loss drop (final top 1%) | Main, post-16,000 pooled | 340 | 0.213 | < 0.001 |
| Movement vs tail loss drop (final top 1%) | Main, post-16,000 per-pole | 85 | 0.230 | 0.034 |
| Movement vs tail loss drop (final top 1%) | Late, pooled | 830 | 0.013 | 0.70 |
| Movement vs tail loss drop (final top 1%) | Late, per-pole | 83 | 0.212 | 0.055 |
| Movement vs active share gain | Late, pooled | 830 | −0.049 | 0.16 |
| Movement vs active share gain | Late, per-pole | 83 | −0.206 | 0.062 |
| Movement vs LAMBADA gain | Late, intervals | 10 | 0.115 | 0.75 |
| Movement vs ARC-Easy gain | Late, intervals | 10 | −0.139 | 0.70 |
| Movement vs mean learning rate | Main, all intervals | 19 | 0.754 | < 0.001 |
| Movement vs integrated learning rate | Late, intervals | 10 | 0.879 | 0.001 |

**Table 2.** Rank correlations of pole movement with productive changes, benchmark changes and the learning rate. Per-pole scopes sum each pole's movement and outcome over its intervals. Pooled scopes treat each pole-interval as one observation. `results.jsonl` holds every correlation and its exact $p$-value.

![Late pole movement barely tracks tail loss or active share changes](media/decomposition.svg)

**Figure 3.** Late pole movement barely tracks tail loss or active share changes. Left: each of the 83 positive late-grid poles, by its total movement over the 10 intervals from step 64,000 to 143,000 and its total drop in tail loss on its final top-1% tokens. Right: the same movement against its total drop in active share. Each point is one pole.

Active share and the agreement circuit do change in the productive direction, though movement does not predict them. The median active share over the 85 positive poles falls from 0.0312 at step 16,000 to 0.0246 at step 143,000, and the proportion of poles whose active share falls is 0.66 to 0.68 in each late interval. The agreement circuit shrinks from 21 neurons at step 16,000 to 2 at the final checkpoints. Held-out accuracy rises from 0.919 to 0.956 and the agreement gap from 3.433 to 3.486 nats. These are genuine consolidations at the circuit and population level. Yet only one of the 85 positive poles, L0/N780+, enters the final circuit. Its movement is below the median throughout (0.006 to 0.028 per interval), its attribution rank is 1 at every post-16,000 checkpoint, and the loss on its top tokens falls from 3.294 to 3.198. Most movement therefore does not belong to this consolidation.

The downstream benchmarks do not reward late movement either. LAMBADA peaks at 0.261 at step 32,000 and falls to 0.227 by step 143,000. ARC-Easy peaks at 0.404 at step 32,000 and falls to 0.376 by step 143,000. Across the late-grid intervals, interval movement has $\rho = 0.115$ ($p = 0.75$) with LAMBADA gain and $\rho = -0.139$ ($p = 0.70$) with ARC-Easy gain. On the main grid, movement has $\rho = -0.2$ with both agreement-gap gain and held-out-accuracy gain ($p = 0.8$), with only four post-16,000 intervals. The loss does not reward the continued movement, and the benchmarks we can compare on the late grid do not show a gain that tracks it.

Together with the earlier local learning coefficient result—a twelvefold rise after step 16,000 while dataset loss stays flat—this points to neutral movement along flat directions or to sharpening of the minimum as the dominant late change. These data cannot separate pure flat-direction drift from landscape sharpening, because both leave the corpus loss flat. What they do establish is that late pole movement is not explained by hidden tail learning or by measurable productive consolidation for most poles.

## Do independent runs share a neuron basis?

Table 3 and Figure 4 report the cross-seed comparison at step 143,000. Across 145 poles from PolyPythias seeds 1 to 9, none matches the same layer, neuron index and pole sign of the original run. Same-index correlations over all 6 layers and all neurons are centered near zero: per-seed medians are 0.0029 to 0.0080 and 90th percentiles are 0.147 to 0.179. The largest share of neurons with $|r| > 0.5$ in any seed is 0.0005. Thus the neuron basis is not aligned by index across separately trained runs, even when the loss and data are the same.

| Seed | Poles | Above rotated | Mutual | Same index | Median best match | Median rotated | Same-index median | Same-index 90th pct. |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 44 | 39 | 5 | 0 | 0.294 | 0.210 | 0.005 | 0.147 |
| 2 | 10 | 10 | 3 | 0 | 0.342 | 0.197 | 0.007 | 0.162 |
| 3 | 10 | 9 | 1 | 0 | 0.343 | 0.200 | 0.006 | 0.171 |
| 4 | 14 | 13 | 1 | 0 | 0.349 | 0.217 | 0.005 | 0.165 |
| 5 | 16 | 15 | 2 | 0 | 0.405 | 0.231 | 0.005 | 0.179 |
| 6 | 9 | 9 | 2 | 0 | 0.406 | 0.247 | 0.008 | 0.172 |
| 7 | 18 | 17 | 4 | 0 | 0.421 | 0.283 | 0.006 | 0.169 |
| 8 | 11 | 9 | 2 | 0 | 0.341 | 0.273 | 0.003 | 0.172 |
| 9 | 13 | 13 | 1 | 0 | 0.367 | 0.228 | 0.005 | 0.166 |
| All | 145 | 134 | 21 | 0 | 0.343 | 0.219 | 0.005 | — |

**Table 3.** PolyPythias seed poles matched to the original Pythia-70m run at step 143,000. A match is mutual when the matched pole's own best partner in the seed run is the starting pole. Rotated is the rotated reference of the best match's layer. Same-index median and 90th percentile summarize signed activation correlations over every neuron of the seed's six layers. `results.jsonl` holds every pole row.

![Independent runs reach different neuron bases, though many poles have a matching neuron](media/seeds.svg)

**Figure 4.** Independent runs reach different neuron bases, though many poles have a matching neuron. Left: each of the 145 poles from seeds 1 to 9, by the rotated reference of its best match's layer (x) and its best Pearson correlation with any pole of the original run (y). Filled points are above the reference (134 of 145). Right: same-index correlation over all neurons of each seed's six layers. The filled dot is the median and the open dot the 90th percentile.

Some features do recur across runs, but not at fixed indices. Of the 145 seed poles, 134 have a best-match correlation above the rotated reference, with a median best match of 0.343 against a median rotated reference of 0.219. Twenty-one are mutual best matches. Of those 145 best matches, 72 lie in a different layer and 73 in the same layer at a different neuron. None lands on the same index. This agrees with Gurnee et al. (2024), who found a small share of universal neurons across GPT-2 seeds by maximum correlation. It also shows why a training signal that fixes specific neuron indices cannot target the same units in another run. The units that correspond to a feature are not the same coordinates.

## Discussion

The three candidate explanations fare differently. Hidden rare-token learning is the weakest. On Pythia-70m, tail loss on each pole's top tokens tracks the mean loss and stops falling after step 32,000 while pole movement continues. The gap between tail and mean loss shrinks rather than grows. The checkpoint-own masks give even weaker associations. On OLMo 2 1B, tail and mean loss fall together through Stage 1 and the Stage 2 anneal. If rare-token learning were the main late signal, the tail loss should keep improving when the mean loss has stopped, and it does not.

Productive consolidation is real but localized. Active share falls across most poles, and the subject–verb agreement circuit shrinks from 21 neurons to 2 while its held-out accuracy rises. Those changes happen after the loss plateaus, so they are a genuine return on continued training for interpretability. They do not explain most movement: movement has weak or negative rank correlations with active share gain, and the one tracked pole in the final agreement circuit is among the most stable rather than among the moving poles. The benchmarks on the late grid do not improve with movement.

Neutral movement is therefore the largest remaining class. The movement follows the integrated learning rate across the late-grid intervals. The residual floor near 0.05 persists at the smallest learning rate. The earlier study's twelvefold rise in the local learning coefficient after step 16,000 shows the loss landscape changing while the loss stays flat. We cannot tell from these measurements how much of that is flat-direction wandering and how much is sharpening. Both are neutral for the corpus loss.

For the next training experiments, these results suggest four controls and choices. First, evaluate late training on tail loss and active share as well as corpus loss. Use fixed final masks plus own masks, because the mean loss hides neither a persistent tail-learning gain nor a consolidation gain if they are absent. Second, compare at least two seeds and match neurons by activation correlation rather than index, because indices are not shared across runs. A distillation target should be matched dynamically or stated in terms of features or populations. Third, include a measure of circuit consolidation, such as agreement-circuit size and selectivity, beside loss, because it can improve while corpus loss and downstream scores stay flat. Fourth, for the loss families in Studies 2 and 3a–3c, token weighting (Study 3a) is unlikely to shorten the late phase after step 32,000 because there is no remaining tail loss signal to weight. Explicit sparsity, modularity or weight-sparsity penalties (Study 3b) aim at the consolidation that does occur and should be tested against the active share and circuit-size controls. Sharpness-aware, StableMax or slow-gradient objectives (Study 3c) test the neutral-movement class because they change the loss geometry without adding a token-weighting term. A training signal that targets named neurons of a finished earlier run will only be meaningful if its target is invariant to the arbitrary neuron basis.

## Limitations

Our measurements use one 300-window slice of `corpus.jsonl`, 85 positive Pythia-70m poles from one training run and 83 on the late grid, and 10 OLMo 2 1B poles. The tail loss masks are chosen from the final checkpoint on the same windows used to score earlier checkpoints. This can favor the final checkpoint and therefore overstate, not understate, late tail learning. The checkpoint-own masks avoid that selection but change the token set at each step. Both agree that tail loss does not keep falling after step 32,000. We measure loss on the same 300 windows used for pole activations, so the tail loss is a proxy for rare-token learning on these windows, not a held-out capability measure.

The agreement-circuit values and top-20 ranks are reused from the earlier study. We did not rerun the attribution sweep, and full per-neuron ranks beyond top 20 are unavailable. Only one of our 85 positive poles is in the final circuit, so the circuit evidence is a case study rather than a population test. The late grid has no agreement-circuit measurements, and the capability benchmarks cover the post-plateau Pythia-70m checkpoints only. Cross-seed matching uses a sample of reviewed poles per seed, not all verified or all neurons, and signed same-index correlations on one corpus slice. A small recurrent feature could be missed by both the sample and the threshold. Finally, none of these measurements is causal: we measure associations between movement, loss and consolidation, and the causal effect of a loss change on late interpretability remains for the training studies.

## Conclusion

After Pythia-70m's loss plateaus at step 16,000, its poles keep changing for the rest of training. The change is not mostly hidden rare-token learning or measurable productive consolidation. Per-pole tail loss stops falling by step 32,000. Active share falls only modestly and independently of movement. The subject–verb agreement circuit consolidates within a small set of stable neurons. Movement tracks the decaying integrated learning rate with a residual floor, while downstream scores do not improve. Independent runs do not share a neuron basis by index, although many poles have a matching neuron at another coordinate. Late neuron movement is therefore mostly neutral for the loss: drift or sharpening. Training signals meant to bring neurons to a useful form sooner should target matched features or basis-invariant properties. They should be evaluated with tail loss, active share and circuit measures beside corpus loss.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. In Proceedings of the 40th International Conference on Machine Learning (PMLR 202, pp. 2397–2430). [PMLR](https://proceedings.mlr.press/v202/biderman23a.html).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Gurnee, W., Horsley, T., Guo, Z. C., Kheirkhah, T. R., Sun, Q., Hathaway, W., Nanda, N., & Bertsimas, D. (2024). *Universal neurons in GPT2 language models*. Transactions on Machine Learning Research. [arXiv:2401.12181](https://arxiv.org/abs/2401.12181).
- Hoogland, J., Wang, G., Farrugia-Roberts, M., Carroll, L., Wei, S., & Murfet, D. (2025). *Loss landscape degeneracy and stagewise development in transformers*. Transactions on Machine Learning Research. [OpenReview](https://openreview.net/forum?id=45qJyBG8Oj).
- Lau, E., Furman, Z., Wang, G., Murfet, D., & Wei, S. (2023). *The local learning coefficient: A singularity-aware complexity measure*. Preprint. [arXiv:2308.12108](https://arxiv.org/abs/2308.12108).
- van der Wal, O., Lesci, P., Müller-Eberstein, M., Saphra, N., Schoelkopf, H., Zuidema, W., & Biderman, S. (2025). *PolyPythias: Stability and outliers across fifty language model pre-training runs*. ICLR 2025. [arXiv:2503.09543](https://arxiv.org/abs/2503.09543).
- Walsh, P., Soldaini, L., Groeneveld, D., Lo, K., Arora, S., Bhagia, A., Gu, Y., Huang, S., Jordan, M., Lambert, N., Schwenk, D., Tafjord, O., Anderson, T., Atkinson, D., Brahman, F., Clark, C., Dasigi, P., Dziri, N., Ettinger, A., . . . Hajishirzi, H. (2025). *2 OLMo 2 Furious*. Preprint (v3; shorter version at COLM 2025). [arXiv:2501.00656](https://arxiv.org/abs/2501.00656).

## Appendices

### Reproduce

The measurement scripts read the cached checkpoints of Pythia-70m, PolyPythias seeds and OLMo 2 1B, and the existing results of `papers/neuron-development/`:

```bash
# Per-pole tail loss and active share, Pythia-70m main grid
uv run python scripts/development_tail.py --run pythia-main --device mps \
  --out papers/post-plateau-drift/results.tail.main.jsonl \
  $(for s in 0 1 2 4 8 16 32 64 128 256 512 1000 2000 4000 8000 16000 32000 64000 128000 143000; do echo --step $s; done)
# Late grid
uv run python scripts/development_tail.py --run pythia-late --device mps \
  --selection papers/neuron-development/results.late.jsonl \
  --out papers/post-plateau-drift/results.tail.late.jsonl \
  $(for s in 64000 72000 80000 88000 96000 104000 112000 120000 128000 136000 143000; do echo --step $s; done)
# OLMo 2 1B
uv run python scripts/development_tail.py --run olmo2 --device mps \
  --model allenai/OLMo-2-0425-1B \
  --wiki-dir papers/neuron-development/olmo2 \
  --selection papers/neuron-development/results.olmo2.jsonl \
  --out papers/post-plateau-drift/results.tail.olmo2.jsonl \
  --revision 0=stage1-step0-tokens0B --revision 300=stage1-step300-tokens1B \
  --revision 10000=stage1-step10000-tokens21B --revision 20000=stage1-step20000-tokens42B \
  --revision 40000=stage1-step40000-tokens84B --revision 80000=stage1-step80000-tokens168B \
  --revision 160000=stage1-step160000-tokens336B --revision 320000=stage1-step320000-tokens672B \
  --revision 640000=stage1-step640000-tokens1343B --revision 960000=stage1-step960000-tokens2014B \
  --revision 1280000=stage1-step1280000-tokens2685B --revision 1600000=stage1-step1600000-tokens3356B \
  --revision 1907359=stage1-step1907359-tokens4001B \
  --revision 1931211=stage2-ingredient3-step23852-tokens51B
cat papers/post-plateau-drift/results.tail.main.jsonl \
    papers/post-plateau-drift/results.tail.late.jsonl \
    papers/post-plateau-drift/results.tail.olmo2.jsonl > papers/post-plateau-drift/results.tail.jsonl
# Capability benchmarks on the 13 unique post-16,000 checkpoints
uv run python scripts/development_benchmarks.py --device mps \
  --out papers/post-plateau-drift/results.benchmarks.jsonl \
  $(for s in 16000 32000 64000 72000 80000 88000 96000 104000 112000 120000 128000 136000 143000; do echo --step $s; done)
# Cross-seed matching, seeds 1 to 9
uv run python scripts/development_seeds_match.py --device mps \
  --out papers/post-plateau-drift/results.seeds.jsonl
# Derived rows, correlations and summaries
uv run python scripts/development_drift.py
# Figures and checks
uv run python scripts/paper_figures.py
```

The tail measurement uses a window length of 64 tokens and 300 windows. The token positions pair activation at position $t$ with the loss of token $t+1$. The permutation-free rank correlations use the t approximation with average ranks for ties. `scripts/development_drift.py` holds the derived rows and correlations, and `papers/post-plateau-drift/results.jsonl` is the combined output read by the figures.
