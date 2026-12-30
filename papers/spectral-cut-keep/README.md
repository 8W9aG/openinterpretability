# Does a spectral cut of the instruct change bring back the explanations it breaks?

Instruction tuning breaks a fraction of single-neuron explanations in a language model, and averaging base and instruct weights brings back only about half of those failures. It remains unknown whether a post-hoc singular-value threshold that keeps large singular directions and removes the low-amplitude bulk can restore broken explanations without losing instruction-tuned behaviour. We apply the Gavish–Donoho optimal hard singular-value threshold (DG-Hard) to all 197 two-dimensional weight matrices of Qwen2.5-1.5B's base-to-instruct weight change. We test all 120 base-passing explanations against the full instruct change, the equal weight average, the dropped bulk alone, and random cuts across three seeds. We found that DG-Hard still breaks 8 of 120 explanations, against 11 for instruct (3 recovered, 0 newly broken, McNemar $p = 0.25$) and 7 for the weight average ($p = 1.0$). Keeping 12.7% of singular directions retains 78.4% of the change's Frobenius norm and stays close to instruct corpus behaviour (KL divergence 0.0059 nats from instruct, 95.8% top-1 agreement). By contrast, the dropped bulk alone breaks 2 ($p = 0.012$ against instruct), and random cuts break 1 to 3 (3 to 5 for norm-matched random cuts). Both instruction-tuned behaviour and explanation damage reside in the large singular directions rather than in the spectral bulk, so hard singular-value thresholding does not separate useful tuning from explanation loss.

**Status:** Published 2026-12-30. Changes since are in the addenda at the end.

## Introduction

Fine-tuning a language model changes how some of its neurons behave. Explanations that accurately describe those neurons on the base model can stop passing their tests after tuning. Earlier work in this project measured this loss directly on single neurons of Qwen2.5-1.5B and its instruct variant (Yang et al., 2024). On 80 base-passing explanations, full instruction tuning breaks 11. Linearly averaging the base and instruct weights halfway ($\alpha = 0.5$ along $\theta_0 + \alpha \Delta$, where $\theta_0$ is the base weights and $\Delta$ is the instruct change) follows WiSE-FT (Wortsman et al., 2022). That average still breaks 7 explanations and brings back only 5 of the 11 (`papers/weight-average-keep/`). Uniform scaling shrinks both the behavioural change and the damage together, so linear weight interpolation offers no sharp recovery point.

A singular-value threshold offers a structurally different post-hoc intervention. Abro and Tahir (2026) model a fine-tuning weight update as a low-rank task signal embedded in noise-like bulk directions. They apply the Gavish–Donoho optimal hard singular-value threshold, which they call *DG-Hard* (Gavish & Donoho, 2014), to each weight matrix's update without retraining or calibration data. Across 14 single-task fine-tunes of 3B and 4B models, they report that DG-Hard heals 80.9% of held-out benchmark damage while keeping 73.1% of held-out benchmark gains (and 97.3% of on-task accuracy). In the same setting, WiSE-FT heals 76.3% of damage and keeps 55.8% of held-out benchmark gains (97.5% on-task). Because DG-Hard preserves the largest singular directions in full and removes the rest, it raises a direct question. Does removing the low-amplitude singular spectrum of an instruction-tuning update restore the single-neuron explanations that the full update breaks?

Testing that claim requires controls that separate direction selection from norm reduction. Removing most singular values shrinks a matrix's Frobenius norm. Earlier work on Qwen2.5 models showed that explanation failure counts track how far a weight change moves neuron activations rather than only its direction (`papers/random-change-keep/`). If DG-Hard brings back explanations only because it shrinks the update, then keeping the complementary low-amplitude directions or keeping an equal number of randomly chosen singular directions should restore at least as many explanations. Conversely, if explanation damage comes specifically from noisy low-amplitude directions while instruct behaviour lives in the top singular directions, then DG-Hard should beat both controls while staying close to the instruct model's next-token distribution.

Our contributions are these:

- Paired tests of all 120 standing base-passing explanations under six condition groups. These are full instruction tuning, the equal weight average ($\alpha = 0.5$), DG-Hard, the complementary low-amplitude directions alone, three seeds of matched-rank random singular directions, and three seeds rescaled to DG-Hard's per-matrix Frobenius norm.
- A per-matrix and per-layer spectral profile of DG-Hard on the base-to-instruct weight change of Qwen2.5-1.5B across all 197 two-dimensional weight matrices with at least 1,024 entries.
- Corpus next-token distribution divergence and top-1 agreement relative to both the base and instruct models for every condition, placing explanation keeping and behavioural preservation on one frontier.
- Failure attribution for every failing explanation and a paired check on the 79 standing explanations shared with the original 80-explanation run of `papers/weight-average-keep/`.

This study belongs to research question 4 of `docs/research-questions.md`, which asks when a neuron explanation survives a change to the model.

## Related work

**Optimal singular-value hard thresholding.** Gavish and Donoho (2014) study recovering a fixed-rank signal matrix from additive white noise under squared Frobenius error. When the noise level is unknown, they estimate it from the median singular value and the median of the Marchenko–Pastur law for the matrix's aspect ratio $\beta$. That estimator yields an asymptotically optimal hard threshold $\hat{\tau} = \omega(\beta) \operatorname{median}(s)$, which approaches $2.858 \operatorname{median}(s)$ for square matrices. Crucially, their proof optimises Frobenius reconstruction under white noise rather than downstream behaviour. It also discards real signal spikes between the Marchenko–Pastur bulk edge $1 + \sqrt{\beta}$ and the higher threshold $\lambda_*(\beta)$ (15–40% higher), because noisy rotation of weak singular vectors hurts Frobenius mean squared error (`docs/literature/gavish-donoho-hard-threshold.md`).

**Post-hoc spectral editing, rank, and weight averaging.** Abro and Tahir (2026) apply this unknown-noise singular-value threshold as DG-Hard to every weight matrix with at least 1,024 entries in 14 single-task fine-tunes of Qwen3.5-4B and Llama-3.2-3B-Instruct. They leave biases and normalisation scales at their fine-tuned values (`docs/literature/spectral-unforgetting.md`). They compare DG-Hard with WiSE-FT (Wortsman et al., 2022), which linearly averages zero-shot and fine-tuned weights at $\alpha = 0.5$ to improve accuracy under image distribution shift (`docs/literature/wise-ft.md`). Gargiulo et al. (2025) truncate per-layer task updates to their top singular vectors and orthogonalise them across tasks to reduce merging interference in vision transformers (`docs/literature/task-singular-vectors.md`). Qiu et al. (2025) similarly treat a task matrix's singular vectors as task features, reporting that removing up to 80% of the smallest singular vectors has minimal impact while removing 5% of the largest degrades task performance (`docs/literature/superpose-task-features.md`). Biderman et al. (2024) show that full fine-tuning produces weight updates of 10 to 100 times typical LoRA rank and forgets more of the base domain than low-rank adaptation (`docs/literature/lora-learns-less-forgets-less.md`). Shuttleworth et al. (2025) trace LoRA forgetting to new high-ranking "intruder" singular vectors that full fine-tuning almost never introduces (`docs/literature/lora-illusion-of-equivalence.md`). Kallel et al. (2026) apply Gavish and Donoho's median noise estimator to trained weight matrices rather than updates. They find that out-of-bulk spectral edge modes carry learned task representations and that projecting later updates off those modes reduces forgetting (`docs/literature/spectral-catastrophic-forgetting.md`). None of these works inspects single neurons or unit explanations, and Abro and Tahir (2026) include no random-direction or complementary-bulk control.

**Neuron-level explanation stability.** Prior studies in this repository measure explanation keeping directly on native multilayer perceptron (MLP) neurons. On Qwen2.5-1.5B, linear interpolation between base and instruct weights breaks explanations gradually from $\alpha = 0.2$ onward, with no sharp cutoff. The equal weight average keeps 73 of 80 explanations (or 113 of 120 on the updated base set) against 69 of 80 (109 of 120) for the instruct model (`papers/weight-average-keep/`). On Qwen2.5-0.5B, dense random changes across all weights, as well as low-rank and spectrum-matched random changes on MLP weights alone, break about as many explanations as instruction tuning at matched Frobenius norm. On Qwen2.5-1.5B, a random change scaled by 3.4 to match the median correlation of neuron activations breaks 6 to 10 explanations against 11 for instruct and no longer differs significantly from instruction tuning ($p = 0.27$ to $1.0$, `papers/random-change-keep/`). Across both models, the explanations that flip sit close to the specificity or sensitivity cutoffs on the base model. The present study tests whether decomposing Qwen2.5-1.5B's instruct update with DG-Hard separates behaviour from explanation loss.

## Method

**Model and units.** We evaluate Qwen2.5-1.5B and Qwen2.5-1.5B-Instruct (Yang et al., 2024) in float32 on Apple Metal Performance Shaders (MPS), computing thin singular value decompositions (SVDs) on CPU. Following Cammarata (2026), we define a *pole* as one sign of an MLP neuron's activation, positive or negative (written `L<layer>/N<index>+` or `L<layer>/N<index>-`). Each pole carries a natural-language explanation that passed an earlier adversarial review in our dataset of tested explanations (`wiki/experiments/`). In that review, a second model wrote hard negatives (near-miss prompts that should not fire the pole) and positive test prompts (new prompts that should fire the pole). A pole fires on a prompt when its peak activation reaches its *firing threshold*, defined as a quarter of its maximum activation on its original corpus scan. An explanation passes when its specificity on hard negatives is at least 0.80 and its sensitivity on positive test prompts is at least 0.60. We call 0.80 and 0.60 the *review thresholds*. After post-review corrections, 120 neuron poles remain in the Qwen2.5-1.5B dataset, and all 120 pass both review thresholds on the base model here. We also report every outcome on the 79 standing poles shared with the original 80-pole run of `papers/weight-average-keep/`. One pole from that earlier set (`L26/N3326+`) no longer stands, and two earlier failures (`L23/N2474+` and `L23/N873+`) now carry updated standing records that pass on the instruct model.

**Base-to-instruct weight change and DG-Hard.** Let $\theta_0$ be the base model's parameters and $\theta_1$ the instruct model's parameters. For every named parameter $W$, the weight change is

$$
\Delta_W = W_1 - W_0 .
$$

Qwen2.5-1.5B ties its input and output embedding weights (Yang et al., 2024, Table 1). Because the model lists `model.embed_tokens.weight` once, each condition modifies it once. Following Abro and Tahir (2026), every two-dimensional weight matrix with at least 1,024 entries is in scope for spectral thresholding. That yields 197 matrices: 1 tied embedding matrix and 7 projections per block across 28 layers. The remaining 141 one-dimensional parameters (attention biases and root mean square normalisation, or RMSNorm, scales, with pooled Frobenius norm 0.0590) take their full instruct values in every spectral condition, matching Abro and Tahir (2026).

For each in-scope matrix $\Delta_W \in \mathbb{R}^{m \times n}$ with thin SVD $\Delta_W = U \operatorname{diag}(s) V^\top$ and aspect ratio $\beta = \min(m, n) / \max(m, n) \in (0, 1]$, we compute the exact Gavish–Donoho optimal hard-threshold multiplier (Gavish & Donoho, 2014):

$$
\lambda_*(\beta) = \sqrt{2(\beta + 1) + \frac{8\beta}{(\beta + 1) + \sqrt{\beta^2 + 14\beta + 1}}}, \qquad \omega(\beta) = \frac{\lambda_*(\beta)}{\sqrt{\mu_\beta}},
$$

where $\mu_\beta$ is the median of the Marchenko–Pastur distribution with parameter $\beta$, computed numerically by Simpson quadrature and 60 bisection steps. We use the exact $\omega(\beta)$ rather than the cubic polynomial fit of Gavish and Donoho (2014, Eq. 5), because the polynomial drifts slightly at extreme aspect ratios such as `embed_tokens` ($\beta = 0.0101$, where exact $\omega = 1.4374$). The matrix's singular-value threshold is

$$
\hat{\tau}_W = \omega(\beta) \, \operatorname{median}(s) .
$$

Let $K_W = \{i : s_i > \hat{\tau}_W\}$ be the set of $k_W = |K_W|$ singular indices strictly above the singular-value threshold. DG-Hard keeps only those top singular directions, and the *dropped bulk* is its orthogonal complement on each in-scope matrix:

$$
\Delta_W^{\mathrm{DG}} = \sum_{i \in K_W} s_i u_i v_i^\top, \qquad \Delta_W^{\mathrm{bulk}} = \Delta_W - \Delta_W^{\mathrm{DG}} = \sum_{i \notin K_W} s_i u_i v_i^\top .
$$

We accumulate all Frobenius norms in float64 to avoid float32 summation drift on large tensors such as `embed_tokens` (233.4 million entries). For any group of in-scope matrices, the *kept rank share* is $\sum k_W / \sum \min(m, n)$. The *Frobenius norm share* is $\sqrt{\sum \lVert \Delta_W^{\mathrm{DG}} \rVert_F^2 / \sum \lVert \Delta_W \rVert_F^2}$, and its square is the *energy share*.

**Experimental conditions.** We evaluate six condition groups (ten runs in total) added to $\theta_0$:

- *Instruct*: full $\Delta_W$ on every parameter ($\alpha = 1.0$).
- *Weight average*: $0.5 \, \Delta_W$ on every parameter ($\alpha = 0.5$, matching WiSE-FT, Wortsman et al., 2022).
- *DG-Hard*: $\Delta_W^{\mathrm{DG}}$ on all 197 in-scope matrices, and full $\Delta_W$ on biases and normalisation scales.
- *Dropped bulk*: $\Delta_W^{\mathrm{bulk}}$ on all 197 in-scope matrices, and full $\Delta_W$ on biases and normalisation scales.
- *Random cut* (3 seeds: 0, 1, 2): on each in-scope matrix, a subset $R_W$ of size $k_W$ drawn uniformly without replacement from $\{1, \dots, \min(m, n)\}$, giving $\Delta_W^R = \sum_{i \in R_W} s_i u_i v_i^\top$, plus instruct biases and normalisation scales.
- *Norm-matched random cut* (3 seeds: 0, 1, 2): the same random subset $R_W$ per matrix rescaled to match DG-Hard's Frobenius norm on that matrix, $(\lVert \Delta_W^{\mathrm{DG}} \rVert_F / \lVert \Delta_W^R \rVert_F) \Delta_W^R$, plus instruct biases and normalisation scales.

The random cut tests whether keeping any $k_W$ singular directions behaves like keeping the top $k_W$. Because a random subset of $k_W$ singular values carries less Frobenius norm than the top $k_W$, the norm-matched random cut isolates direction selection from matrix-level norm reduction.

**Keep test and behavioural measures.** Our *keep test* follows `papers/random-change-keep/` and `papers/weight-average-keep/`. For each condition, we read activations across a fixed 20,000-token sample (39 windows of 512 tokens, excluding each window's first token) of the repository scan corpus (`corpus.jsonl`, a local plain-text sample with no separate licence card beyond the repository's licence). For each pole, we compute its *activation correlation*, defined as Pearson's $r$ between its base and changed activations over that sample. We rescale its firing threshold by the ratio of its maximum corpus activation after the change to its maximum before. We then evaluate the pole's own test prompts. An explanation keeps when it passes both review thresholds (specificity $\ge 0.80$, sensitivity $\ge 0.60$) on both the base model and the changed model. The *keep share* is the fraction of the 120 base-passing explanations that keep, reported with 95% Wilson confidence intervals (CI). A pole's *base margin* is its distance on the base model above the nearer review threshold, $\min(\text{specificity} - 0.80, \text{sensitivity} - 0.60)$.

To compare conditions on the same 120 poles, we run exact two-sided McNemar tests on the discordant pairs (explanations that fail under one condition and pass under the other). We also run one-sided hypergeometric tests for failure overlap with the instruct condition. To measure behavioural preservation, we compute the mean Kullback–Leibler (*KL divergence*) of the next-token distribution on the first $T = 2{,}048$ tokens of the scan corpus from both the base model and the instruct model:

$$
\mathrm{KL}(p_{\mathrm{ref}} \parallel p_{\mathrm{model}}) = \frac{1}{T} \sum_{t=1}^{T} \sum_{v} p_{\mathrm{ref}}(v \mid x_{<t}) \log \frac{p_{\mathrm{ref}}(v \mid x_{<t})}{p_{\mathrm{model}}(v \mid x_{<t})} ,
$$

where $v$ ranges over the vocabulary, $x_{<t}$ is the token prefix, $p_{\mathrm{ref}}$ is the reference model's next-token distribution (base or instruct), and $p_{\mathrm{model}}$ is the changed model's distribution. We also record top-1 next-token agreement with both models.

**Animation.** Figure 1 uses a 10-second build-up animation (`scripts/figure_motion.py`) that reveals the six condition groups in five steps (showing both random-cut conditions in step 5). Readers can compare DG-Hard directly against the instruct model, the weight average, the dropped bulk, and the random cuts on the same axes. Under reduced motion, all conditions rest visible.

## Does DG-Hard bring back the broken explanations?

The central question is whether cutting the base-to-instruct update with DG-Hard restores the explanations broken by instruction tuning while preserving instruction-tuned behaviour. Table 1 and Figure 1 summarize all ten runs on the 120 base-passing explanations.

![DG-Hard keeps the instruct model's behaviour and its broken explanations, whereas the dropped bulk breaks few](media/tradeoff.svg)

**Figure 1.** DG-Hard keeps the instruct model's behaviour and its broken explanations, whereas the dropped bulk breaks few. Explanations kept (of 120, with 95% Wilson CI) plotted against mean corpus KL divergence from the instruct model on 2,048 tokens. Lower KL divergence sits closer to the instruct model's next-token distribution. The six condition groups appear in five steps over a 10-second loop and rest visible together.

**Table 1.** Keep counts (out of 120 base-passing explanations) and 95% Wilson confidence intervals (CI) across all ten runs. Columns also report recovered and newly broken explanations relative to the instruct condition, change Frobenius norm, corpus KL divergence from base and instruct, top-1 next-token agreement with instruct, and median activation correlation ($r$).

| Condition | Keep / 120 | Keep share (95% CI) | Recovered / new | $\lVert \Delta \rVert_F$ | KL divergence from base | KL divergence from instruct | Top-1 agreement (instruct) | Median $r$ |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Instruct ($\alpha = 1.0$) | 109 | 90.8% (84.3–94.8%) | 0 / 0 | 16.876 | 0.0391 | 0.0000 | 100.0% | 0.9876 |
| Weight average ($\alpha = 0.5$) | 113 | 94.2% (88.4–97.1%) | 5 / 1 | 8.438 | 0.0087 | 0.0129 | 93.8% | 0.9971 |
| DG-Hard | 112 | 93.3% (87.4–96.6%) | 3 / 0 | 13.234 | 0.0268 | 0.0059 | 95.8% | 0.9918 |
| Dropped bulk | 118 | 98.3% (94.1–99.5%) | 10 / 1 | 10.472 | 0.0045 | 0.0282 | 91.7% | 0.9983 |
| Random cut, seed 0 | 119 | 99.2% (95.4–99.9%) | 11 / 1 | 10.098 | 0.0026 | 0.0350 | 91.3% | 0.9993 |
| Random cut, seed 1 | 117 | 97.5% (92.9–99.2%) | 9 / 1 | 5.268 | 0.0079 | 0.0385 | 89.4% | 0.9995 |
| Random cut, seed 2 | 119 | 99.2% (95.4–99.9%) | 10 / 0 | 5.210 | 0.0013 | 0.0344 | 91.2% | 0.9996 |
| Norm-matched random cut, seed 0 | 116 | 96.7% (91.7–98.7%) | 9 / 2 | 13.234 | 0.0060 | 0.0323 | 91.7% | 0.9973 |
| Norm-matched random cut, seed 1 | 115 | 95.8% (90.6–98.2%) | 8 / 2 | 13.234 | 0.0334 | 0.0501 | 87.0% | 0.9977 |
| Norm-matched random cut, seed 2 | 117 | 97.5% (92.9–99.2%) | 9 / 1 | 13.234 | 0.0100 | 0.0342 | 90.7% | 0.9981 |

DG-Hard does not bring back most of the broken explanations. Full instruction tuning keeps 109 of 120 explanations (90.8%, breaking 11), identical pole-for-pole to the updated 120-pole run of `papers/weight-average-keep/`. DG-Hard keeps 112 of 120 (93.3%, breaking 8). It recovers 3 of the 11 instruct failures and breaks 0 new explanations, which does not separate from the instruct model on a paired test (exact McNemar $p = 0.25$, Table 3). It also keeps virtually the same count as the weight average, which keeps 113 of 120 (94.2%, recovering 5 of 11 while breaking 1 new explanation). The paired tests give McNemar $p = 0.22$ for the weight average against instruct and $p = 1.0$ against DG-Hard, with 3 failures unique to DG-Hard and 2 unique to the weight average.

Where DG-Hard clearly separates from the weight average is in behavioural preservation. On the 2,048-token corpus sample, DG-Hard achieves a KL divergence from the instruct model of 0.0059 nats and 95.8% top-1 next-token agreement with instruct. By contrast, the weight average sits at 0.0129 nats and 93.8% top-1 next-token agreement (while full instruct sits 0.0391 nats from the base model). DG-Hard cuts the KL divergence from the instruct model to less than half of the weight average's value while keeping nearly the same number of explanations and breaking zero new ones. Yet on the core question of restoring broken explanations, DG-Hard leaves 8 of 11 broken. Keeping the top 12.7% of singular directions preserves both the instruct model's output distribution and most of its explanation damage.

## How much of the instruct change does DG-Hard keep?

To understand why DG-Hard preserves both instruct behaviour and explanation damage, we inspect how strongly it compresses Qwen2.5-1.5B's base-to-instruct weight update and where the kept singular directions live. Across all 197 in-scope matrices, the total base-to-instruct Frobenius norm is 16.8756 (16.8757 including the 141 biases and normalisation scales, whose norm is 0.0590). DG-Hard keeps 29,300 of 230,912 singular directions, a kept rank share of 12.7%. Those kept directions preserve an in-scope Frobenius norm of 13.2335 (13.2336 with the 141 one-dimensional parameters), which is a Frobenius norm share of 78.4% and an energy share of 61.5%. The complementary dropped bulk holds the remaining 87.3% of singular directions with an in-scope Frobenius norm of 10.4720 (10.4722 with the one-dimensional parameters, or 38.5% of total squared Frobenius norm). Thus, the instruct update concentrates heavily in its top singular directions, though the average matrix still keeps more than a tenth of its full rank.

Spectral retention varies sharply across matrix types (Table 2, Figure 2). The single tied embedding matrix (`embed_tokens`, $151{,}936 \times 1{,}536$) dominates the model's total update norm at 11.0688 (43.0% of the model's total squared Frobenius norm). DG-Hard keeps 279 of its 1,536 singular values (18.2% kept rank share), a 92.7% Frobenius norm share, and an 86.0% energy share, led by a single dominant singular value of 8.6574. Within the 28 transformer blocks, attention query, key, and output projections concentrate far more strongly above the singular-value threshold than MLP projections. Specifically, `o_proj` keeps an 86.1% Frobenius norm share in 15.1% of its rank, `q_proj` keeps 85.8% in 13.9%, and `k_proj` keeps 75.6% in 16.0%. The three MLP matrices (`up_proj`, `gate_proj`, `down_proj`) carry most of the transformer blocks' update norm (pooled 12.016 across all 84 matrices) yet keep lower Frobenius norm shares of 67.4%, 63.5%, and 57.7% across 10.1–13.3% of their ranks. Attention value projections (`v_proj`) are the most diffuse of all, keeping only an 8.6% kept rank share and a 55.0% Frobenius norm share.

![DG-Hard keeps 12.7% of singular directions and 78.4% of the change's norm, peaking in attention and mid-depth layers](media/spectrum.svg)

**Figure 2.** DG-Hard keeps 12.7% of singular directions and 78.4% of the change's norm, peaking in attention and mid-depth layers. Top: pooled Frobenius norm share (filled circles) and kept rank share (open squares) for each of the eight in-scope matrix types. Bottom: pooled attention Frobenius norm share (circles), MLP Frobenius norm share (triangles), and overall kept rank share (open squares) across transformer layers 0 to 27.

**Table 2.** DG-Hard spectral retention across the 197 in-scope matrices of Qwen2.5-1.5B, grouped by matrix type and ordered by pooled Frobenius norm share.

| Matrix type | Matrices | Kept / full rank | Kept rank share | $\lVert \Delta \rVert_F$ | $\lVert \Delta^{\mathrm{DG}} \rVert_F$ | Frobenius norm share | Energy share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `embed_tokens` | 1 | 279 / 1,536 | 18.2% | 11.069 | 10.265 | 92.7% | 86.0% |
| `o_proj` | 28 | 6,484 / 43,008 | 15.1% | 2.739 | 2.358 | 86.1% | 74.1% |
| `q_proj` | 28 | 5,997 / 43,008 | 13.9% | 2.805 | 2.406 | 85.8% | 73.5% |
| `k_proj` | 28 | 1,144 / 7,168 | 16.0% | 1.111 | 0.840 | 75.6% | 57.1% |
| `up_proj` | 28 | 5,704 / 43,008 | 13.3% | 6.866 | 4.627 | 67.4% | 45.4% |
| `gate_proj` | 28 | 4,727 / 43,008 | 11.0% | 7.114 | 4.516 | 63.5% | 40.3% |
| `down_proj` | 28 | 4,346 / 43,008 | 10.1% | 6.829 | 3.937 | 57.7% | 33.2% |
| `v_proj` | 28 | 619 / 7,168 | 8.6% | 1.126 | 0.620 | 55.0% | 30.3% |
| All in-scope | 197 | 29,300 / 230,912 | 12.7% | 16.876 | 13.233 | 78.4% | 61.5% |

Across transformer depth, spectral concentration follows a clear arch (Figure 2, bottom, and full table in Appendix B). Layer 0 stands out with a 16.9% kept rank share and a 76.2% Frobenius norm share (75.5% in MLP, 81.8% in attention). Spectral retention then drops sharply to a trough at layers 3 and 4, where only 9.0–9.5% of singular directions and 54.5–55.2% of norm survive (MLP Frobenius norm share falls to 50.1% at layer 3). From layer 5 onward, spectral retention climbs steadily to a broad mid-depth peak at layers 15 to 17. There, kept rank share reaches 15.2–15.3% and Frobenius norm share reaches 72.1–73.1%, with attention peaking at 88.3% and MLP at 71.5%. Spectral retention then eases down to a 10.9–11.4% kept rank share and a 61.1–63.1% Frobenius norm share in layers 23 to 27. At every layer in the network, attention updates stay more concentrated than MLP updates: attention Frobenius norm share spans 75.3–88.3%, whereas MLP Frobenius norm share spans 50.1–75.5%.

## Does the damage live in the top singular directions or in the bulk?

If explanation damage arose from the noisy spectral bulk that Abro and Tahir (2026) remove, then applying the dropped bulk alone should break most of the 11 explanations that instruction tuning breaks. The data show the opposite (Table 1, Table 3, Figure 1). Applying only the dropped bulk (87.3% of singular directions, Frobenius norm 10.472) keeps 118 of 120 explanations (98.3%), breaking only 2. That is significantly fewer failures than full instruction tuning (McNemar $p = 0.012$, 10 recovered and 1 newly broken) and numerically fewer than DG-Hard (8 vs 2, McNemar $p = 0.11$, with 0 shared failures between DG-Hard and the dropped bulk). At the same time, the dropped bulk barely moves the model away from base behaviour. Its KL divergence from the base model is 0.0045 nats (against 0.0268 for DG-Hard and 0.0391 for instruct), and its KL divergence from instruct is 0.0282 nats. Its median activation correlation with the base model stays at 0.9983, against 0.9918 for DG-Hard and 0.9876 for instruct.

**Table 3.** Exact two-sided McNemar paired tests on the 120 standing explanations, reporting discordant failure counts (only first / only second), shared failures, and $p$-values.

| First condition | Second condition | Only first / only second | Shared failures | McNemar $p$ |
| --- | --- | ---: | ---: | ---: |
| DG-Hard | Instruct | 0 / 3 | 8 | 0.25 |
| DG-Hard | Weight average | 3 / 2 | 5 | 1.0 |
| DG-Hard | Dropped bulk | 8 / 2 | 0 | 0.11 |
| DG-Hard | Random cut (seed 0) | 8 / 1 | 0 | 0.039 |
| DG-Hard | Random cut (seed 1) | 6 / 1 | 2 | 0.125 |
| DG-Hard | Random cut (seed 2) | 7 / 0 | 1 | 0.016 |
| DG-Hard | Norm-matched random cut (seed 0) | 6 / 2 | 2 | 0.29 |
| DG-Hard | Norm-matched random cut (seed 1) | 5 / 2 | 3 | 0.45 |
| DG-Hard | Norm-matched random cut (seed 2) | 6 / 1 | 2 | 0.125 |
| Weight average | Instruct | 1 / 5 | 6 | 0.22 |
| Dropped bulk | Instruct | 1 / 10 | 1 | 0.012 |
| Random cut (seed 0) | Instruct | 1 / 11 | 0 | 0.0063 |
| Random cut (seed 1) | Instruct | 1 / 9 | 2 | 0.021 |
| Random cut (seed 2) | Instruct | 0 / 10 | 1 | 0.0020 |
| Norm-matched random cut (seed 0) | Instruct | 2 / 9 | 2 | 0.065 |
| Norm-matched random cut (seed 1) | Instruct | 2 / 8 | 3 | 0.11 |
| Norm-matched random cut (seed 2) | Instruct | 1 / 9 | 2 | 0.021 |

The random cuts show that removing the bulk is not what keeps explanations intact. Removing the top singular directions is. Across three seeds, keeping $k_W$ randomly chosen singular directions per matrix keeps 119, 117, and 119 of 120 explanations (97.5–99.2%). Every seed breaks significantly fewer explanations than instruction tuning (McNemar $p = 0.0020$ to $0.021$) and fewer than DG-Hard (8 vs 1, 3, and 1, with $p = 0.039$, $0.125$, and $0.016$). Their corpus KL divergence from the base model stays small (0.0013 to 0.0079 nats) and their median activation correlation stays at 0.9993 to 0.9996. One seed illustrates how little norm alone drives flips when the top transformer directions are absent. Seed 0 happens to draw `embed_tokens`'s leading singular value ($s_1 = 8.6574$), raising its total Frobenius norm to 10.098 against 5.268 and 5.210 for seeds 1 and 2. Despite nearly double the norm, seed 0 still keeps 119 of 120 explanations with KL divergence from base 0.0026 nats.

Rescaling those random singular subsets per matrix to match DG-Hard's exact Frobenius norm (13.234 overall) tests whether DG-Hard breaks more explanations than random cuts merely because it keeps more norm. Even at identical per-matrix Frobenius norm, all three norm-matched random cuts still keep more explanations than DG-Hard. They keep 116, 115, and 117 of 120 (breaking 4, 5, and 3 against DG-Hard's 8), though with small failure counts the paired tests against DG-Hard do not reach $p < 0.05$ ($p = 0.29$, $0.45$, and $0.125$). Norm-matched random cuts also leave neuron activations closer to the base model (median activation correlation 0.9973 to 0.9981 vs 0.9918 for DG-Hard) while sitting far from the instruct model's output distribution (KL divergence from instruct 0.0323 to 0.0501 nats). Seed 1's elevated KL divergence from base of 0.0334 reflects one high-leverage rescaled draw that still diverges from instruct by 0.0501 nats. Taken together, the dropped bulk and random-cut controls show that DG-Hard's kept top singular directions—not its Frobenius norm and not the dropped bulk—carry both the instruct model's next-token shifts and its disruption of base-model neuron activations.

## Which explanations fail and how does the 79-pole overlap compare?

Inspecting individual failures sharpens the mechanism (Figure 3 and Appendix C). Across all ten runs, only 14 of the 120 standing poles ever fail. Every single one of DG-Hard's 8 failures is a subset of the instruct model's 11 failures (hypergeometric overlap $p < 10^{-6}$). Moreover, every one of those 8 poles fails the exact same review threshold under DG-Hard as under the instruct model. Four fail specificity (`L2/N1573-`, `L7/N3197+`, `L11/N868+`, `L18/N4643-`) and four fail sensitivity (`L2/N8765+`, `L17/N6653+`, `L24/N3825-`, `L26/N5965+`). In contrast, the weight average, the dropped bulk, and every random cut except seed 2 break 1 or 2 poles that pass on the full instruct model.

![Every explanation broken by DG-Hard is also broken by instruction tuning, and most sit near a review threshold](media/flips.svg)

**Figure 3.** Every explanation broken by DG-Hard is also broken by instruction tuning, and most sit near a review threshold. All 14 poles (of 120) that fail in at least one condition, ordered by outcome group and base margin (`m`) above the nearer review threshold. Filled cells marked with $\times$ fail. Columns label instruct (`inst`), DG-Hard (`DG`), weight average (`avg`), dropped bulk (`bulk`), random cuts (`r0`–`r2`), and norm-matched random cuts (`m0`–`m2`).

The three instruct failures that DG-Hard recovers split cleanly into two patterns. One pole, `L14/N7681-` (base specificity 0.800, base margin 0.000), passes under DG-Hard yet fails specificity under the instruct model, the weight average, and the dropped bulk alone. It is the sole instruct failure in the dataset whose loss traces directly to the dropped bulk. The other two recovered poles, `L20/N6271+` (base margin 0.067) and `L26/N6005-` (base margin 0.000), fail sensitivity only under the full instruct change and pass under every partial intervention. They appear to need the combined effect of both top singular directions and dropped bulk to tip across the sensitivity review threshold. Consistent with `papers/random-change-keep/` and `papers/weight-average-keep/`, fragility concentrates near a review threshold. Eight of the 11 instruct failures and 6 of the 8 DG-Hard failures sit in the bottom quarter of base margin (the 30 poles closest to a review threshold). Seven of the 11 instruct failures sit at an exact base margin of 0.000. Only one broadly fragile pole, `L2/N8765+` (base margin 0.174), flips across nearly every perturbation (instruct, weight average, DG-Hard, two random cuts, and all three norm-matched random cuts).

**The 79-pole overlap with `papers/weight-average-keep/`.** Restricting the analysis to the 79 standing poles shared with the original 80-pole run of `papers/weight-average-keep/` yields the exact same conclusions (Table 4). On this subset, full instruction tuning keeps 70 of 79 (88.6%, breaking 9). The weight average keeps 74 of 79 (93.7%, breaking 5: 4 shared with instruct and 1 newly broken, McNemar $p = 0.22$). DG-Hard keeps 73 of 79 (92.4%, breaking 6: all 6 shared with instruct and 0 newly broken, McNemar $p = 0.25$ against instruct and $p = 1.0$ against the weight average). The dropped bulk keeps 77 of 79 ($p = 0.039$ against instruct). The random cuts keep 78, 77, and 79 ($p = 0.0039$ to $0.039$ against instruct), and the norm-matched random cuts keep 76, 76, and 77. Thus, expanding the base-passing dataset from 80 to 120 poles did not change the qualitative ordering or any paired comparison.

**Table 4.** Keep counts and paired McNemar $p$-values against the instruct condition and DG-Hard on the 79 standing poles shared with the original 80-pole dataset of `papers/weight-average-keep/`. Random-cut rows give the range across three seeds.

| Condition | Keep / 79 | Keep share | Recovered / new | $p$ vs instruct | $p$ vs DG-Hard |
| --- | ---: | ---: | ---: | ---: | ---: |
| Instruct ($\alpha = 1.0$) | 70 | 88.6% | 0 / 0 | — | 0.25 |
| Weight average ($\alpha = 0.5$) | 74 | 93.7% | 5 / 1 | 0.22 | 1.0 |
| DG-Hard | 73 | 92.4% | 3 / 0 | 0.25 | — |
| Dropped bulk | 77 | 97.5% | 8 / 1 | 0.039 | 0.29 |
| Random cut (3 seeds) | 77–79 | 97.5–100% | 8–9 / 0–1 | 0.0039–0.039 | 0.031–0.22 |
| Norm-matched random cut (3 seeds) | 76–77 | 96.2–97.5% | 8 / 1–2 | 0.039–0.11 | 0.22–0.45 |

## Discussion

These results resolve a clear tension between the random-matrix framing of post-hoc spectral unforgetting and the empirical geometry of instruction tuning on Qwen2.5-1.5B. Abro and Tahir (2026) motivate DG-Hard by splitting a fine-tuning update into a low-rank task signal above the Gavish–Donoho singular-value threshold and a white-noise bulk below it. Across 14 narrow single-task fine-tunes, dropping the bulk heals most benchmark forgetting. On Qwen2.5-1.5B's full instruction-tuning update, DG-Hard does compress the update's behavioural effect effectively, echoing Qiu et al. (2025) on task-matrix singular values. Removing 87.3% of singular directions leaves the model within 0.0059 nats of the instruct model on corpus text, less than half the KL divergence of the weight average. Yet that same top-12.7% subspace is precisely where the explanation damage lives. Keeping it leaves 8 of 11 broken explanations broken (paired $p = 0.25$), whereas keeping only the complementary 87.3% dropped bulk breaks just 2 (paired $p = 0.012$ against instruct).

This finding aligns directly with our earlier random-change and weight-average studies. In `papers/random-change-keep/`, an isotropic Gaussian perturbation of Qwen2.5-1.5B with the instruct update's full Frobenius norm barely moved neuron activations (median activation correlation 0.999) and broke only 2 to 3 of 120 explanations. Scaling that noise up by 3.4× to reach median activation correlation 0.9876 brought its failure count (6 to 10) into the same range as instruction tuning (11, $p = 0.27$ to $1.0$). Here, the dropped bulk (norm 10.472) and the norm-matched random cuts (norm 13.234) behave almost like that unscaled random null. Their median activation correlations stay at 0.9973–0.9983 and they break only 2 to 5 explanations. By contrast, DG-Hard's top singular directions align with the active feature subspaces of the base network. They move neuron activations almost as far as full instruction tuning (median activation correlation 0.9918 vs 0.9876) and flip the same fragile poles near a review threshold. On Qwen2.5-1.5B, the spectral bulk of the instruct update is not a primary source of unit-level interference. The structured top singular directions are.

Why does our pole-level result diverge from the 80.9% benchmark recovery reported by Abro and Tahir (2026)? Three differences stand out. First, their 14 updates are narrow three-epoch single-task fine-tunes, where a small set of singular values may capture task adaptation while overfitting noise spills into the bulk. By contrast, Qwen2.5-1.5B-Instruct is a broad full-parameter post-training update spanning chat, reasoning, and instruction following—the high-rank regime documented by Biderman et al. (2024). It keeps 12.7% of rank—hundreds of singular directions per layer—rather than the 30 of 3,072 singular values highlighted for one Llama-3.2-3B `up_proj` matrix in Abro and Tahir (2026). Second, Gavish and Donoho (2014) prove optimality only for Frobenius mean squared error under i.i.d. white noise, not for activation preservation or downstream loss. Hard thresholding cannot separate beneficial from damaging directions inside the top subspace, nor can it stop kept singular directions from shifting neuron activations. Third, Shuttleworth et al. (2025) find that full fine-tuning rarely adds intruder singular vectors, and Kallel et al. (2026) point to a different spectral boundary altogether: the out-of-bulk spectral edge (upper and lower) of the base weights rather than the singular spectrum of the update. Whether an update disturbs base-model poles may depend on how it overlaps the base model's own spectral edge rather than on the update's own singular-value magnitude.

Two practical implications follow for interpretability-preserving model editing. First, suppose a practitioner wants a post-hoc compression of an instruct update that stays close to the instruct distribution without adding new explanation failures. DG-Hard beats the weight average on corpus KL divergence (0.0059 vs 0.0129 nats) at essentially equal keep share (112 vs 113 of 120, with 0 vs 1 newly broken). Second, if the goal is to recover explanations that instruction tuning breaks without sacrificing instruct behaviour, singular-value hard thresholding of the update is the wrong tool. It fails to separate the two because both reside in the top singular subspace. Methods that act on activation-space or base-weight spectral overlap (Kallel et al., 2026) or targeted low-rank interventions remain open alternatives.

## Limitations

- **One model pair and one broad post-training update.** We test only Qwen2.5-1.5B and Qwen2.5-1.5B-Instruct. Narrow single-task fine-tunes (such as those in Abro & Tahir, 2026) or smaller models where isotropic noise already breaks as many explanations as tuning (such as Qwen2.5-0.5B in `papers/random-change-keep/`) may behave differently.
- **Small failure counts and statistical power.** Only 11 of 120 standing explanations fail under full instruction tuning. Exact McNemar tests therefore have low power to detect moderate differences between DG-Hard (8 failures) and either the instruct model (11 failures, $p = 0.25$) or individual norm-matched random cuts (3 to 5 failures, $p = 0.125$ to $0.45$).
- **Behavioural proxy limited to scan-corpus KL divergence.** We measure behavioural preservation through KL divergence and top-1 next-token agreement on 2,048 plain-text corpus tokens rather than instruction-following, reasoning, or safety benchmarks. A low corpus KL divergence to the instruct model does not guarantee preserved chat or benchmark accuracy.
- **Single singular-value threshold rule.** We test DG-Hard alone, without sweeping threshold scales or testing Gavish and Donoho's (2014) optimal smooth singular-value shrinker.
- **Three random seeds.** Both random-cut controls use three seeds (0, 1, 2). Because `embed_tokens` has a single massive leading singular value ($s_1 = 8.6574$), seed-to-seed variance in random-cut Frobenius norm and norm-matched random cut KL divergence is noticeable.

## Conclusion

Applying DG-Hard to the base-to-instruct weight change of Qwen2.5-1.5B does not bring back the single-neuron explanations that instruction tuning breaks. Keeping the top 12.7% of singular directions retains 78.4% of the update's Frobenius norm and stays close to the instruct model's corpus behaviour (KL divergence 0.0059 nats from instruct, less than half the weight average's 0.0129 nats). Yet it still breaks 8 of 120 explanations against 11 for the instruct model (recovering 3, breaking 0 new, paired McNemar $p = 0.25$) and 7 for the weight average ($p = 1.0$). Applying only the dropped bulk breaks 2 ($p = 0.012$ against instruct), and random cuts break 1 to 3 (3 to 5 for norm-matched random cuts). Both the instruct model's behavioural shift and its disruption of neuron explanations reside in the large singular directions of the update rather than in its low-amplitude bulk.

## References

- Abro, A., & Tahir, M. (2026). *Spectral unforgetting: Post-hoc recovery of damaged capabilities without retraining*. Preprint. [arXiv:2605.20296](https://arxiv.org/abs/2605.20296).
- Biderman, D., Portes, J., Ortiz, J. J. G., Paul, M., Greengard, P., Jennings, C., King, D., Havens, S., Chiley, V., Frankle, J., Blakeney, C., & Cunningham, J. P. (2024). *LoRA learns less and forgets less*. Transactions on Machine Learning Research. [arXiv:2405.09673](https://arxiv.org/abs/2405.09673).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Gargiulo, A. A., Crisostomi, D., Bucarelli, M. S., Scardapane, S., Silvestri, F., & Rodolà, E. (2025). *Task singular vectors: Reducing task interference in model merging*. CVPR 2025. [arXiv:2412.00081](https://arxiv.org/abs/2412.00081).
- Gavish, M., & Donoho, D. L. (2014). *The optimal hard threshold for singular values is $4/\sqrt{3}$*. Preprint. [arXiv:1305.5870](https://arxiv.org/abs/1305.5870).
- Kallel, M., Jamoussi, N., Tölle, J., Kountouris, M., & D'Eramo, C. (2026). *A spectral perspective on catastrophic forgetting*. Preprint. [arXiv:2611.38717](https://arxiv.org/abs/2611.38717).
- Qiu, H., Wu, Y., Li, D., Guo, J., & Yao, Q. (2025). *Superpose task-specific features for model merging*. EMNLP 2025. [arXiv:2502.10698](https://arxiv.org/abs/2502.10698).
- Shuttleworth, R., Andreas, J., Torralba, A., & Sharma, P. (2025). *LoRA vs full fine-tuning: An illusion of equivalence*. NeurIPS 2025. [arXiv:2410.21228](https://arxiv.org/abs/2410.21228).
- Wortsman, M., Ilharco, G., Kim, J. W., Li, M., Kornblith, S., Roelofs, R., Gontijo-Lopes, R., Hajishirzi, H., Farhadi, A., Namkoong, H., & Schmidt, L. (2022). *Robust fine-tuning of zero-shot models*. CVPR 2022. [arXiv:2109.01903](https://arxiv.org/abs/2109.01903).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. Preprint. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### A. Reproduce

Run the full ten-condition experiment on Apple MPS (or `--device cuda`), compute the derived tables and 79-pole overlap statistics, and regenerate the figures:

```bash
uv run python scripts/spectral_cut_keep.py --base Qwen/Qwen2.5-1.5B --device mps \
    --out papers/spectral-cut-keep/results.jsonl
uv run python scripts/spectral_cut_keep_stats.py papers/spectral-cut-keep/results.jsonl \
    --overlap-from papers/weight-average-keep/results.jsonl
uv run python scripts/paper_figures.py
```

The random-cut and norm-matched random-cut conditions use seeds `0`, `1`, and `2` via `torch.Generator().manual_seed(seed)` iterating over parameters in sorted name order. Corpus activation statistics read 20,000 tokens of `corpus.jsonl` (39 windows of 512 tokens, excluding each window's first token), and corpus KL divergence reads the first 2,048 tokens (4 windows of 512 tokens). All unit tests for the singular-value threshold calculation, disk-cached SVD streaming, and statistics live in `tests/test_spectral_cut_keep.py`.

### B. Per-layer spectral retention

Table 5 lists the pooled DG-Hard spectral retention for `embed_tokens` and each of the 28 transformer layers. Each layer contains 7 in-scope matrices with combined full rank 8,192 (3,584 across the four attention projections and 4,608 across the three MLP projections).

**Table 5.** Per-layer DG-Hard kept rank, kept rank share, total change norm, pooled Frobenius norm share, and separate attention and MLP Frobenius norm shares.

| Layer | Kept / full rank | Kept rank share | $\lVert \Delta \rVert_F$ | Frobenius norm share | Attention Frobenius norm share | MLP Frobenius norm share |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `embed` | 279 / 1,536 | 18.2% | 11.069 | 92.7% | — | — |
| 0 | 1,384 / 8,192 | 16.9% | 2.150 | 76.2% | 81.8% | 75.5% |
| 1 | 941 / 8,192 | 11.5% | 2.157 | 59.7% | 86.1% | 55.2% |
| 2 | 793 / 8,192 | 9.7% | 2.194 | 56.5% | 78.8% | 52.8% |
| 3 | 776 / 8,192 | 9.5% | 2.214 | 54.5% | 79.7% | 50.1% |
| 4 | 738 / 8,192 | 9.0% | 2.241 | 55.2% | 75.3% | 51.8% |
| 5 | 846 / 8,192 | 10.3% | 2.235 | 57.2% | 81.8% | 53.0% |
| 6 | 876 / 8,192 | 10.7% | 2.256 | 60.0% | 80.4% | 56.9% |
| 7 | 994 / 8,192 | 12.1% | 2.250 | 62.0% | 84.8% | 58.7% |
| 8 | 975 / 8,192 | 11.9% | 2.273 | 63.3% | 81.0% | 60.8% |
| 9 | 1,032 / 8,192 | 12.6% | 2.311 | 65.6% | 82.4% | 63.2% |
| 10 | 1,110 / 8,192 | 13.5% | 2.342 | 67.8% | 85.0% | 65.5% |
| 11 | 1,175 / 8,192 | 14.3% | 2.377 | 70.0% | 85.5% | 68.0% |
| 12 | 1,160 / 8,192 | 14.2% | 2.385 | 70.2% | 85.0% | 68.1% |
| 13 | 1,176 / 8,192 | 14.4% | 2.384 | 70.1% | 85.5% | 68.1% |
| 14 | 1,165 / 8,192 | 14.2% | 2.427 | 69.8% | 84.3% | 68.0% |
| 15 | 1,249 / 8,192 | 15.2% | 2.462 | 72.1% | 86.4% | 70.4% |
| 16 | 1,243 / 8,192 | 15.2% | 2.530 | 73.1% | 86.5% | 71.5% |
| 17 | 1,257 / 8,192 | 15.3% | 2.554 | 73.1% | 88.3% | 71.1% |
| 18 | 1,220 / 8,192 | 14.9% | 2.548 | 71.1% | 85.6% | 69.3% |
| 19 | 1,156 / 8,192 | 14.1% | 2.558 | 68.5% | 84.8% | 66.4% |
| 20 | 1,102 / 8,192 | 13.5% | 2.586 | 67.1% | 82.6% | 65.0% |
| 21 | 1,097 / 8,192 | 13.4% | 2.585 | 65.1% | 85.0% | 62.4% |
| 22 | 986 / 8,192 | 12.0% | 2.555 | 62.8% | 81.1% | 60.4% |
| 23 | 934 / 8,192 | 11.4% | 2.522 | 61.3% | 81.5% | 58.1% |
| 24 | 912 / 8,192 | 11.1% | 2.538 | 61.1% | 80.9% | 57.9% |
| 25 | 934 / 8,192 | 11.4% | 2.596 | 63.0% | 84.6% | 59.1% |
| 26 | 901 / 8,192 | 11.0% | 2.576 | 62.7% | 81.9% | 59.8% |
| 27 | 889 / 8,192 | 10.9% | 2.470 | 63.1% | 86.0% | 58.9% |

### C. Per-pole failure table

Table 6 lists every pole among the 120 standing base-passing explanations that fails in at least one condition. It reports base specificity (`spec`) and sensitivity (`sens`), base margin, activation correlation ($r$) under the instruct condition and DG-Hard, the failing review threshold in each non-random condition, and failure counts across the three random-cut and three norm-matched random-cut seeds.

**Table 6.** All 14 poles of Qwen2.5-1.5B that fail in at least one experimental condition.

| Pole | Base spec / sens | Base margin | Instruct $r$ / fail | DG-Hard $r$ / fail | Weight average fail | Dropped bulk fail | Random / norm-matched fails |
| --- | ---: | ---: | --- | --- | --- | --- | ---: |
| `L11/N868+` | 0.800 / 0.700 | 0.000 | 0.9816 / spec | 0.9873 / spec | spec | — | 0 / 1 |
| `L18/N4643-` | 0.941 / 0.600 | 0.000 | 0.9692 / spec | 0.9789 / spec | — | — | 0 / 1 |
| `L2/N1573-` | 0.800 / 1.000 | 0.000 | 0.9991 / spec | 0.9996 / spec | — | — | 0 / 0 |
| `L26/N5965+` | 0.850 / 0.600 | 0.000 | 0.9775 / sens | 0.9826 / sens | sens | — | 0 / 0 |
| `L7/N3197+` | 0.800 / 0.875 | 0.000 | 0.9888 / spec | 0.9930 / spec | — | — | 0 / 0 |
| `L17/N6653+` | 0.846 / 0.714 | 0.046 | 0.9673 / sens | 0.9784 / sens | sens | — | 0 / 0 |
| `L24/N3825-` | 1.000 / 0.667 | 0.067 | 0.9846 / sens | 0.9904 / sens | sens | — | 1 / 2 |
| `L2/N8765+` | 0.974 / 0.778 | 0.174 | 0.9813 / sens | 0.9859 / sens | sens | — | 2 / 3 |
| `L14/N7681-` | 0.800 / 1.000 | 0.000 | 0.9639 / spec | 0.9763 / — | spec | spec | 0 / 0 |
| `L26/N6005-` | 0.816 / 0.600 | 0.000 | 0.9853 / sens | 0.9915 / — | — | — | 0 / 0 |
| `L20/N6271+` | 1.000 / 0.667 | 0.067 | 0.9760 / sens | 0.9822 / — | — | — | 0 / 0 |
| `L24/N2075+` | 1.000 / 0.600 | 0.000 | 0.9892 / — | 0.9930 / — | — | — | 0 / 1 |
| `L25/N3445+` | 0.861 / 0.833 | 0.061 | 0.9767 / — | 0.9833 / — | sens | — | 2 / 2 |
| `L21/N5791-` | 1.000 / 0.714 | 0.114 | 0.9819 / — | 0.9886 / — | — | sens | 0 / 2 |

### D. Who did the work

The maintainer proposed the question in #7491. An earlier agent session wrote the initial experiment and statistics scripts. The current agent session (Gemini) optimised the scripts for bounded-memory disk-cached SVD streaming, executed the full ten-condition experiment on Apple MPS, built the figures and animated SVG, and wrote this paper. Fresh subagents performed the independent coverage review and terms review before publication. Earlier model runs recorded in each experiment file produced the underlying neuron explanations and adversarial reviews.
