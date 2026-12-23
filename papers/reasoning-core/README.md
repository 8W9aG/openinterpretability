# Do dense language models separate encyclopedic memory from a compact reasoning core?

Whether transformer language models separate factual storage from a compact structural reasoning core matters for pruning, editing, and mechanistic interpretability. We test this separation across four dense models — Pythia-70m, GPT-2 small, Qwen2.5-0.5B, and Qwen2.5-1.5B — using 1,107 explained MLP neuron poles mapped from a fixed explanation codebook into encyclopedic memory and reasoning-core families. Encyclopedic poles make up 61% to 76% of explained neurons. Across every model, reasoning-core poles write significantly less into the unembedding subspace ($p \le 0.035$). Weight statistics with depth separate the two families at pooled cross-validated AUC 0.671 (linear) and 0.705 (quadratic). Bottom-up attribution across 24 reasoning prompts and 24 factual prompts refutes a compact monolithic core. Diverse reasoning prompts recruit larger top-50 component unions (444 to 524 unique units) and show lower pairwise Jaccard overlap than factual prompts (380 to 506 unique units) in all four models ($p \le 0.024$). Top-down norm-matched mean ablation of 95 to 137 explained poles shifts ARC-Easy and LAMBADA by under two percentage points, near or inside the random-control spread. At 5% weight-triage scale on Qwen2.5-0.5B, encyclopedic ablation lowers ARC-Easy by 12.2 points and raises output entropy by 1.03 nats, whereas reasoning-core ablation sharpens reasoning outputs by 0.94 nats.

**Status:** Published 2026-12-23. Changes since are in the addenda at the end.

## Introduction

A recurring hypothesis in mechanistic interpretability holds that a language model's feed-forward layers act primarily as a large store of lexical and factual associations, while a smaller structural core handles syntax, copying, arithmetic, and confidence regulation. If dense language models separate cleanly along this boundary, pruning or ablating encyclopedic units should increase honest uncertainty on trivia while sparing in-context reasoning. Conversely, if factual recall and algorithmic routines share distributed pathways or split into many task-specific circuits, no single compact core will emerge.

Earlier work establishes pieces of this picture without testing them together on dense models. Feed-forward layers behave like key-value memories whose upper-layer values align with vocabulary predictions (Geva et al., 2021). Factual recall depends on early-to-middle MLP enrichment (Meng et al., 2022) followed by attention extraction (Geva et al., 2023). Separately, single-neuron studies identify distinct structural and calibration families, including positional and n-gram units (Voita et al., 2023), universal syntax and suppression units (Gurnee et al., 2024), and final-layer entropy neurons (Stolfo et al., 2024). What remains open is whether these functional families separate cleanly in weight space, whether distinct reasoning tasks converge onto a smaller shared circuit than factual recall, and whether ablating one family spares the other capability.

We answer these questions across four open dense language models using three complementary tests. Our contributions are these:

- A deterministic, auditable mapping from a cross-family-validated explanation codebook to two top-level functional families — encyclopedic memory and reasoning-core — applied to 1,107 explained MLP neuron poles across four dense models.
- A weight-space analysis showing that reasoning-core poles project less strongly into the unembedding subspace in all four models, yielding modest but significant cross-validated separability (AUC 0.671 linear, 0.705 quadratic).
- A bottom-up circuit-union test across 24 algorithmic reasoning prompts and 24 factual prompts, showing that diverse reasoning prompts recruit larger, less overlapping component unions than factual prompts in every model.
- A top-down norm-matched ablation study on ARC-Easy, LAMBADA, and both prompt batteries, showing that ablating 95 to 137 explained poles stays within random-control noise, while 5% weight-triage ablation reveals opposite entropy shifts on Pythia-70m and Qwen2.5-0.5B.

This study belongs to research question 0 of `docs/research-questions.md`, which asks how much of each model's computation explained units cover.

## Related work

**Feed-forward layers as memory.** Geva et al. (2021) interpret transformer feed-forward layers as key-value memories, showing that lower layers match shallow surface patterns while upper layers match semantic patterns and write directly toward vocabulary tokens. Meng et al. (2022) locate factual associations in middle-layer MLP sublayers at the final subject token, and Geva et al. (2023) dissect factual recall into early MLP subject enrichment and later attention-based attribute extraction. Our finding that factual prompts share higher component overlap than diverse reasoning prompts fits that shared extraction template.

**Neuron families and confidence regulation.** Voita et al. (2023) document dead, n-gram, and positional neurons in OPT models and show that token detectors often suppress their own triggers. Gurnee et al. (2024) find universal neurons recurring across random seeds of GPT-2, grouped into unigram, position, syntax, semantic, prediction, and suppression roles, alongside an entropy neuron that writes almost nothing to the logits and acts through the final normalization layer. Stolfo et al. (2024) formalize the unembedding's effective null space and show that final-layer entropy neurons modulate confidence through the final normalization layer without shifting the top token directly. Our taxonomy groups these structural and calibration roles into the reasoning-core pole and finds that reasoning-core neurons have lower unembedding-span share across all four studied models.

**Circuits and native neurons.** Wang et al. (2022) isolate a 26-head circuit for indirect object identification in GPT-2 small, demonstrating that specific algorithmic tasks can rely on compact head circuits with backup components. Cammarata (2026) argues that native neuron poles carry coherent functions when audited at natural activation scales. We build directly on explained native neuron poles from our public set of tested explanations and test whether algorithmic tasks share a single compact core or separate into disjoint task-specific circuits.

## Method

**Units and poles.** Following Cammarata (2026), a *pole* is one sign of an MLP neuron's post-nonlinearity activation: the positive pole is active when the activation exceeds zero, and the negative pole is active when it falls below zero. We study all unique MLP neuron poles in our public set of tested explanations that passed the adversarial review and appear in the frozen codebook v0.1 dataset (`docs/codebook/codes-v0.1.jsonl`). That codebook achieved a three-way cross-family inter-coder reliability of Krippendorff's $\alpha = 0.779$ at the coarse level. This yields 1,107 unique poles across four dense models: 329 in Pythia-70m (Biderman et al., 2023), 247 in GPT-2 small (Radford et al., 2019), 431 in Qwen2.5-0.5B, and 100 in Qwen2.5-1.5B (Yang et al., 2024).

**Functional family taxonomy.** We map each pole's codebook v0.1 coarse category deterministically into two top-level functional families:

- **Encyclopedic / lexical memory:** `concept`, `topic`, `token`, `subword`, `chunk`, and `register`.
- **Reasoning-core / structural:** `syntax`, `format`, `position`, `reference`, `prediction`, and `nonselective`.

We exclude the ten poles coded `other` from the binary split and report them separately, leaving 1,097 binary-tagged poles. Because `chunk.slot` captures frame-selected slot fillers that sit near syntax, we also run a sensitivity test placing `chunk.slot` in the reasoning-core family.

**Weight-space statistics.** For each model, let $W_U \in \mathbb{R}^{V \times d}$ denote the unembedding matrix with the final normalization gain folded in (mean-centered across vocabulary rows for LayerNorm models). Let $w \in \mathbb{R}^{d}$ denote a neuron's output-projection column (mean-centered for LayerNorm models). Let $V \in \mathbb{R}^{r \times d}$ hold the top $r = \lfloor 0.9 d \rfloor$ right singular vectors of $W_U$. We compute four weight statistics per neuron: output norm $\|w\|_2$, kurtosis and skewness of $W_U w$, and unembedding-span share

$$
s(w) = \frac{\|V w\|_2}{\|w\|_2} .
$$

Together with relative depth $\ell / (L - 1)$ and pole sign, we evaluate 5-fold stratified cross-validation using L2-regularized logistic regression (linear and quadratic terms) and test area under the receiver operating characteristic curve (AUC) against a 1,000-permutation null.

**Bottom-up circuit-union overlap.** We construct two balanced 24-prompt batteries (Appendix B). The reasoning battery holds six in-context copying, six arithmetic or sequence, six delimiter or format, and six relational analogy prompts. The factual battery holds eight world capitals, eight science facts, and eight geography or history facts. For each prompt $p$ and intended answer token $t_p$, we compute first-order mean-ablation attribution relative to corpus means estimated over 20,000 tokens of `corpus.jsonl` across every MLP neuron pole and attention head. Let $S_k(p)$ denote the top-$k$ components by absolute attribution, with $k \in \{20, 50\}$ for all components and MLP poles, and $k = 10$ for heads. We measure the mean union accumulation curve over 200 random orderings $\pi$ of the $N = 24$ prompts,

$$
U_k(m) = \frac{1}{200} \sum_{\pi} \left| \bigcup_{i=1}^{m} S_k(\pi_i) \right| ,
$$

and the pairwise Jaccard overlap $J(A, B) = |A \cap B| / |A \cup B|$ within and across batteries, testing within-battery differences with a 1,000-permutation test.

**Top-down norm-matched ablation.** On Pythia-70m, GPT-2 small, and Qwen2.5-0.5B, we pair every explained reasoning-core pole one-to-one with the explained encyclopedic pole of nearest output norm, yielding matched sets of $n = 102$, $95$, and $137$ poles. We also draw three random-neuron control sets per model, matched in count, pole sign, layer distribution, and nearest output norm. For each arm, we apply vectorized mean ablation at all positions after token 0:

$$
\tilde{a}(t, j) =
\begin{cases}
\mu(j) & \text{if } t > 0 \text{ and pole } j \text{ is active,} \\
a(t, j) & \text{otherwise,}
\end{cases}
$$

where $\mu(j)$ is neuron $j$'s corpus mean activation. We score every arm on both 24-prompt batteries (accuracy, mean target log-probability, and mean next-token entropy in nats). We also score fixed seeded 500-item samples of ARC-Easy (Clark et al., 2018) and LAMBADA-OpenAI (Paperno et al., 2016). For ARC-Easy we use `allenai/ai2_arc` at commit `210d026` (CC BY-SA 4.0 in header), and for LAMBADA-OpenAI we use `EleutherAI/lambada_openai` at commit `900124b` (MIT licence). Finally, to test full-model scaling beyond explained poles, we fit the weight-only logistic classifier on each model's tagged poles. We then mean-ablate the top 5% of all MLP neurons ranked as encyclopedic, the top 5% ranked as reasoning-core, and a 5% random control.

## Do encyclopedic and reasoning-core poles separate in weight space?

Across all four dense models, encyclopedic memory poles outnumber reasoning-core poles by roughly two to one, accounting for 61.1% to 76.0% of binary-tagged explained neurons (Table 1 and Figure 1). Encyclopedic poles concentrate in the earliest third of layers: in Pythia-70m they represent 85.8% of early-layer explained poles (103 of 120) versus 55.4% in late layers (67 of 121, Mann-Whitney $p = 3.0 \times 10^{-6}$). Qwen2.5-0.5B shows the same early-layer concentration (79.6% encyclopedic in the first third, $p = 0.013$), and Qwen2.5-1.5B leans in the same direction (87.5% in the first third, $p = 0.091$), whereas GPT-2 small is flatter across depth ($p = 0.40$).

| Model | Coded poles | Encyclopedic | Reasoning-core | Span share (E vs. R) | Span $p$ | Linear AUC | Quad AUC |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Pythia-70m | 329 | 224 (68.7%) | 102 (31.3%) | 0.944 vs. 0.933 | 0.0014 | 0.664 | 0.692 |
| GPT-2 small | 247 | 149 (61.1%) | 95 (38.9%) | 0.947 vs. 0.930 | $2.7 \times 10^{-8}$ | 0.654 | 0.720 |
| Qwen2.5-0.5B | 431 | 290 (67.9%) | 137 (32.1%) | 0.951 vs. 0.946 | $1.3 \times 10^{-5}$ | 0.612 | 0.668 |
| Qwen2.5-1.5B | 100 | 76 (76.0%) | 24 (24.0%) | 0.959 vs. 0.953 | 0.0345 | 0.596 | 0.622 |
| Pooled | 1,107 | 739 (67.4%) | 358 (32.6%) | — | — | 0.671 | 0.705 |

**Table 1.** Functional family counts, median unembedding-span share $s(w)$, Mann-Whitney $p$-values, and 5-fold cross-validated AUCs across four dense models. Percentages and pooled AUCs exclude the 10 poles coded `other` (1,097 binary-tagged poles).

One geometric signature repeats in every single model: reasoning-core poles have a significantly lower unembedding-span share than encyclopedic poles (Table 1). This difference is strongest in GPT-2 small (0.930 against 0.947, $p = 2.7 \times 10^{-8}$) and Qwen2.5-0.5B (0.946 against 0.951, $p = 1.3 \times 10^{-5}$), and holds in Pythia-70m ($p = 0.0014$) and Qwen2.5-1.5B ($p = 0.0345$). Combining weight statistics and depth yields statistically significant 5-fold cross-validated AUCs in the three larger samples ($p = 0.001$ each) and a pooled AUC of 0.671 (linear) and 0.705 (quadratic). Moving `chunk.slot` to the reasoning-core family barely changes separability (linear AUC 0.708 on Pythia-70m, 0.647 on GPT-2 small, 0.639 on Qwen2.5-0.5B, and 0.545 on Qwen2.5-1.5B). Weight geometry therefore distinguishes the two families reliably above chance, although the distributions overlap too much for clean binary carving from weights alone.

![Encyclopedic poles form 61% to 76% of explained neurons, and weight statistics separate them at AUC 0.67.](media/taxonomy.svg)

**Figure 1.** Encyclopedic poles form 61% to 76% of explained neurons, and weight statistics separate them at AUC 0.67. Left bars show the percentage of binary-tagged explained MLP poles in encyclopedic (blue) versus reasoning-core (orange) families. Right dots show 5-fold cross-validated linear (blue) and quadratic (orange) AUC from weight statistics and relative depth.

## Do reasoning prompts saturate onto a compact shared core?

The bottom-up attribution test refutes the compact monolithic reasoning-core hypothesis in all four models. Within-battery Jaccard overlap exceeds cross-battery overlap in every model, showing that reasoning and factual prompts recruit partially distinct component sets. Yet the asymmetry runs opposite to a compact shared reasoning core (Table 2 and Figure 2).

| Model | Reasoning acc. | Factual acc. | Top-50 union (R vs. F) | MLP-50 union (R vs. F) | Jaccard all-50 (R vs. F) | Cross Jaccard | Perm $p$ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia-70m | 12.5% | 8.3% | 477 vs. 380 | 809 vs. 593 | 0.193 vs. 0.256 | 0.175 | 0.001 |
| GPT-2 small | 37.5% | 29.2% | 444 vs. 381 | 700 vs. 516 | 0.141 vs. 0.202 | 0.101 | 0.001 |
| Qwen2.5-0.5B | 50.0% | 58.3% | 484 vs. 483 | 783 vs. 683 | 0.113 vs. 0.130 | 0.082 | 0.024 |
| Qwen2.5-1.5B | 45.8% | 79.2% | 524 vs. 506 | 804 vs. 694 | 0.092 vs. 0.122 | 0.072 | 0.001 |

**Table 2.** Battery accuracy, cumulative unique top-50 components across 24 prompts, cumulative unique top-50 MLP poles, and mean pairwise Jaccard overlap within reasoning (R), within factual (F), and across batteries.

In every model, the 24 reasoning prompts recruit a *larger* union of top-50 components (444 to 524 unique units) than the 24 factual prompts (380 to 506 units). The same holds for top-50 MLP poles alone (700 to 809 versus 516 to 694 unique poles). Pairwise Jaccard overlap is correspondingly *lower* among reasoning prompts than among factual prompts in every model. For all top-50 components, $p = 0.001$ in Pythia-70m, GPT-2 small, and Qwen2.5-1.5B, and $p = 0.024$ in Qwen2.5-0.5B. For MLP poles alone, $p = 0.001$ in all four models. Neither curve flattens by 24 prompts (Figure 2), showing that neither battery saturates onto a tiny fixed core.

At the same time, the explained MLP poles that appear inside top-50 attributions align with our family labels. In Pythia-70m, where coverage of explained poles is densest, reasoning prompts recruit 45 reasoning-core poles and 47 encyclopedic poles (48.9% reasoning-core), whereas factual prompts recruit 30 reasoning-core poles and 70 encyclopedic poles (30.0% reasoning-core, Fisher's exact $p = 0.0080$). In GPT-2 small, reasoning prompts recruit 16 reasoning-core poles against 3 encyclopedic poles (84.2% reasoning-core), compared with 1 against 2 on factual prompts ($p = 0.12$). Thus reasoning prompts genuinely recruit more structural neurons, yet those structural neurons belong to distinct task-specific routines — copying, arithmetic, delimiter tracking, and analogies — rather than one small shared core.

![Diverse reasoning prompts recruit larger component unions than factual prompts in all four models.](media/accumulation.svg)

**Figure 2.** Diverse reasoning prompts recruit larger component unions than factual prompts in all four models. Curves show mean unique top-50 attributed components (attention heads and MLP poles) across 200 random orderings of 24 reasoning prompts (orange) and 24 factual prompts (blue). The animation reveals each prompt step simultaneously across all four models.

## Does ablating one functional family spare the other capability?

Norm-matched mean ablation of explained poles produces minimal capability shifts across all three ablated models (Table 3 and Figure 3). In Pythia-70m ($n = 102$ matched poles, mean output norm 0.633 versus 0.632), ablating encyclopedic poles moves ARC-Easy by $-0.4$ percentage points and LAMBADA by $-0.4$ points. Ablating reasoning-core poles moves ARC-Easy by $-0.6$ points and LAMBADA by $-1.4$ points. Both fall inside or at the edge of the three matched random controls (ARC-Easy $-1.6$ to $-0.4$ points, LAMBADA $-0.6$ to $+0.8$ points). GPT-2 small ($n = 95$ matched poles) and Qwen2.5-0.5B ($n = 137$ matched poles) show the same pattern: every explained-family ablation stays within 1.2 percentage points of baseline on ARC-Easy and within 0.8 points on LAMBADA. In Pythia-70m, encyclopedic ablation raises factual output entropy by $+0.32$ nats (5.29 to 5.61) while reasoning-core ablation lowers it by $-0.11$ nats (to 5.18), though neither GPT-2 small nor Qwen2.5-0.5B shows an entropy shift at $n \approx 100$ poles.

| Model (matched $n$) | Arm | ARC-Easy (500) | LAMBADA (500) | Factual acc. | Reasoning acc. | Factual entropy | Reasoning entropy |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pythia-70m (102) | Baseline | 35.0% | 21.4% | 8.3% | 12.5% | 5.29 | 4.10 |
| Pythia-70m (102) | Ablate encyclopedic | 34.6% | 21.0% | 8.3% | 16.7% | 5.61 | 4.19 |
| Pythia-70m (102) | Ablate reasoning-core | 34.4% | 20.0% | 4.2% | 29.2% | 5.18 | 4.10 |
| Pythia-70m (102) | Random mean (3) | 34.0% | 21.5% | 11.1% | 15.3% | 5.29 | 4.16 |
| Pythia-70m (5%, 614) | Triage encyclopedic | 31.4% | — | 4.2% | 16.7% | 5.70 | 4.71 |
| Pythia-70m (5%, 614) | Triage reasoning-core | 35.4% | — | 8.3% | 12.5% | 5.21 | 3.92 |
| Pythia-70m (5%, 614) | Triage random | 35.4% | — | 8.3% | 16.7% | 5.19 | 4.17 |
| GPT-2 small (95) | Baseline | 40.4% | 28.6% | 29.2% | 37.5% | 4.69 | 4.15 |
| GPT-2 small (95) | Ablate encyclopedic | 40.6% | 28.6% | 29.2% | 41.7% | 4.68 | 4.13 |
| GPT-2 small (95) | Ablate reasoning-core | 41.6% | 27.8% | 29.2% | 41.7% | 4.69 | 4.13 |
| GPT-2 small (95) | Random mean (3) | 40.1% | 29.0% | 29.2% | 36.1% | 4.68 | 4.13 |
| GPT-2 small (5%, 1,843) | Triage encyclopedic | 40.4% | — | 41.7% | 45.8% | 3.67 | 3.63 |
| GPT-2 small (5%, 1,843) | Triage reasoning-core | 36.8% | — | 20.8% | 37.5% | 4.29 | 4.25 |
| GPT-2 small (5%, 1,843) | Triage random | 41.4% | — | 33.3% | 37.5% | 4.60 | 4.28 |
| Qwen2.5-0.5B (137) | Baseline | 63.2% | 50.0% | 58.3% | 50.0% | 2.67 | 2.41 |
| Qwen2.5-0.5B (137) | Ablate encyclopedic | 63.2% | 49.8% | 58.3% | 50.0% | 2.67 | 2.38 |
| Qwen2.5-0.5B (137) | Ablate reasoning-core | 63.2% | 49.6% | 58.3% | 50.0% | 2.67 | 2.41 |
| Qwen2.5-0.5B (137) | Random mean (3) | 62.9% | 49.4% | 58.3% | 50.0% | 2.68 | 2.41 |
| Qwen2.5-0.5B (5%, 5,836) | Triage encyclopedic | 51.0% | — | 33.3% | 45.8% | 3.70 | 3.56 |
| Qwen2.5-0.5B (5%, 5,836) | Triage reasoning-core | 54.8% | — | 33.3% | 54.2% | 2.64 | 1.46 |
| Qwen2.5-0.5B (5%, 5,836) | Triage random | 61.0% | — | 62.5% | 54.2% | 2.90 | 2.48 |

**Table 3.** Accuracy and next-token output entropy (nats) under norm-matched explained-pole mean ablation and 5% full-model weight-triage mean ablation.

Scaling up to 5% of all MLP neurons via the weight-triage classifier reveals large, asymmetric effects that depend on architecture (Table 3 and Figure 3). On Qwen2.5-0.5B ($n = 5{,}836$ neurons), 5% random ablation costs only $-2.2$ points on ARC-Easy and spares factual accuracy at 62.5%. By contrast, ablating the 5% predicted encyclopedic neurons drops ARC-Easy by $-12.2$ points (63.2% to 51.0%) and drops factual accuracy by $-25.0$ points (58.3% to 33.3%). It also raises output entropy by $+1.03$ nats on factual prompts and $+1.15$ nats on reasoning prompts while lowering reasoning accuracy by only $-4.2$ points (50.0% to 45.8%). Ablating the 5% predicted reasoning-core neurons drops ARC-Easy by $-8.4$ points and factual accuracy by $-25.0$ points, yet keeps reasoning accuracy at 54.2% while *lowering* reasoning entropy by $-0.94$ nats (2.41 to 1.46). Pythia-70m ($n = 614$ neurons) repeats the exact same entropy polarity: 5% encyclopedic triage drops ARC-Easy by $-3.6$ points and raises factual entropy by $+0.41$ nats, whereas 5% reasoning-core triage leaves ARC-Easy unchanged (35.4%) and lowers reasoning entropy by $-0.18$ nats. GPT-2 small ($n = 1{,}843$ neurons) reverses the ARC-Easy split: 5% reasoning-core triage drops ARC-Easy by $-3.6$ points and factual accuracy to 20.8%, while 5% encyclopedic triage leaves ARC-Easy at 40.4% and lowers entropy to 3.67 nats.

![Norm-matched family ablations shift ARC-Easy and LAMBADA by under two points, near or inside the random-control spread.](media/ablation.svg)

**Figure 3.** Norm-matched family ablations shift ARC-Easy and LAMBADA by under two points, near or inside the random-control spread. Dots show percentage-point accuracy change from baseline for encyclopedic (blue), reasoning-core (orange), and random-control (grey) mean ablations across three models: norm-matched explained poles on ARC-Easy (left) and LAMBADA (middle), plus full-model 5% weight-triage ablations on ARC-Easy (right).

## Discussion

Together, the three experiments show that dense language models contain a real geometric and statistical distinction between encyclopedic and structural neurons, but do not partition cleanly into a large disposable memory plus one compact reasoning core.

First, the unembedding-span share separates the two families in all four models ($p \le 0.035$). Encyclopedic and lexical poles align more tightly with the top singular vectors of the unembedding matrix, matching the key-value vocabulary-promotion picture of Geva et al. (2021). Reasoning-core poles project more into the remaining subspace, matching the internal-routing and confidence-regulation mechanisms described by Gurnee et al. (2024) and Stolfo et al. (2024). That geometric signature explains why 5% weight-triage ablation in Pythia-70m and Qwen2.5-0.5B produces opposite entropy shifts: removing high-span encyclopedic neurons weakens vocabulary-aligned evidence and raises uncertainty, whereas removing low-span reasoning-core neurons removes confidence-damping units and makes predictions overconfident.

Second, the bottom-up circuit test explains why a single "reasoning core" fails to appear in dense models. Factual prompts share a uniform declarative extraction structure (subject enrichment followed by attribute readout, as in Geva et al., 2023), so distinct facts reuse a surprisingly large fraction of the same top-50 components. By contrast, algorithmic reasoning spans heterogeneous sub-skills — copying, counting, delimiter matching, and analogies — each recruiting its own specialized heads and MLP poles, echoing the task-specific circuit structure found by Wang et al. (2022). Pooling diverse reasoning tasks therefore produces a *wider*, not narrower, union of components than factual recall.

Third, the top-down ablation results highlight the gap between current explanation coverage and whole-model capability. Ablating 95 to 137 explained poles represents 0.06% to 0.42% of each model's MLP poles per matched arm, so dense redundancy easily absorbs the perturbation. At 5% scale, the weight-triage split strongly outperforms random ablation on Qwen2.5-0.5B: both families drop factual recall by 25 points while random ablation leaves factual recall intact at $+4.2$ points. Yet neither family is cleanly surgical, because both 5% sets degrade ARC-Easy and factual recall, and GPT-2 small behaves differently from Pythia-70m and Qwen2.5-0.5B.

## Limitations

- **Coverage of explained poles.** Each matched ablation arm covers 0.06% to 0.42% of a model's MLP poles (and all coded explained poles cover 0.02% to 1.34%). The null result for norm-matched explained-pole ablation reflects this small fraction and does not rule out stronger selective effects once future audits explain a larger share of neurons.
- **Provisional codebook.** Family labels inherit codebook v0.1, which has cross-family LLM reliability ($\alpha = 0.779$) but no human validation yet. Moving the borderline `chunk.slot` category did not change our weight-space conclusions.
- **Prompt battery size and accuracy.** Each circuit battery contains 24 prompts, and Pythia-70m answers only 12.5% of reasoning and 8.3% of factual prompts accurately. However, Qwen2.5-1.5B answers 79.2% of factual and 45.8% of reasoning prompts accurately and exhibits the same union-size and Jaccard reversal ($p = 0.001$).
- **Sampled capability benchmarks.** Experiment 3 evaluates a fixed seeded 500-item subset of ARC-Easy and 500-item subset of LAMBADA-OpenAI (95% Wilson interval up to $\pm 4.4$ points) rather than the full 2,376- and 5,153-item splits to keep three-model multi-arm runtime tractable.
- **No post-ablation refitting.** We measure zero-shot mean ablation without closed-form ridge refitting or fine-tuning, leaving recovery after carving to future work.

## Conclusion

Dense language models separate encyclopedic memory poles from reasoning-core poles in weight geometry: reasoning-core poles project less into the unembedding subspace in all four models and separate at pooled AUC 0.671 to 0.705. Yet these models do not organize reasoning into a single compact core. Diverse reasoning tasks recruit larger, less overlapping component unions than factual recall in every model. Neither explained-pole ablation (95 to 137 poles) nor 5% weight-triage ablation cleanly isolates factual recall from reasoning without collateral accuracy or calibration shifts.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. ICML 2023. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Clark, P., Cowhey, I., Etzioni, O., Khot, T., Sabharwal, A., Schoenick, C., & Tafjord, O. (2018). *Think you have solved question answering? Try ARC, the AI2 reasoning challenge*. Preprint. [arXiv:1803.05457](https://arxiv.org/abs/1803.05457).
- Geva, M., Bastings, J., Filippova, K., & Globerson, A. (2023). *Dissecting recall of factual associations in auto-regressive language models*. EMNLP 2023. [arXiv:2304.14767](https://arxiv.org/abs/2304.14767).
- Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). *Transformer feed-forward layers are key-value memories*. EMNLP 2021. [arXiv:2012.14913](https://arxiv.org/abs/2012.14913).
- Gurnee, W., Horsley, T., Guo, Z. C., Kheirkhah, T. R., Sun, Q., Hathaway, W., Nanda, N., & Bertsimas, D. (2024). *Universal neurons in GPT2 language models*. Transactions on Machine Learning Research. [arXiv:2401.12181](https://arxiv.org/abs/2401.12181).
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). *Locating and editing factual associations in GPT*. NeurIPS 2022. [arXiv:2202.05262](https://arxiv.org/abs/2202.05262).
- Paperno, D., Kruszewski, G., Lazaridou, A., Pham, N. Q., Bernardi, R., Pezzelle, S., Baroni, M., Boleda, G., & Fernández, R. (2016). *The LAMBADA dataset: Word prediction requiring a broad discourse context*. ACL 2016. [arXiv:1606.06031](https://arxiv.org/abs/1606.06031).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. OpenAI. [openai.com](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Stolfo, A., Wu, B., Gurnee, W., Belinkov, Y., Song, X., Sachan, M., & Nanda, N. (2024). *Confidence regulation neurons in language models*. NeurIPS 2024. [arXiv:2406.16254](https://arxiv.org/abs/2406.16254).
- Voita, E., Ferrando, J., & Nalmpantis, C. (2023). *Neurons in large language models: Dead, n-gram, positional*. Preprint. [arXiv:2309.04827](https://arxiv.org/abs/2309.04827).
- Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J. (2022). *Interpretability in the wild: A circuit for indirect object identification in GPT-2 small*. Preprint. [arXiv:2211.00593](https://arxiv.org/abs/2211.00593).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. Preprint. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### Appendix A: Reproduce

All experiments use seed `15322`, codebook `docs/codebook/codes-v0.1.jsonl`, and `corpus.jsonl` for 20,000-token corpus means.

```bash
uv run python scripts/reasoning_core_study.py all --out papers/reasoning-core/results.jsonl
uv run python scripts/paper_figures.py
```

An Antigravity agent (`agent-e3def211`) wrote the study code, ran the experiments, and drafted the text. The script `scripts/figures_reasoning_core.py` generates all figures directly from `papers/reasoning-core/results.jsonl`.

### Appendix B: Prompt batteries

The 24 reasoning prompts span four equal sub-types (six prompts each): in-context copying (`"Alice likes apples. Bob likes bananas. Alice likes"` $\to$ `" apples"`), sequences and arithmetic (`"10, 20, 30, 40,"` $\to$ `" 50"`, `"3 + 4 ="` $\to$ `" 7"`), delimiter and format tracking (`"values = [1, 2, 3"` $\to$ `"]"`), and relational analogies (`"Hot is to cold as up is to"` $\to$ `" down"`). The 24 factual prompts span three equal sub-types (eight prompts each): world capitals (`"The capital of France is"` $\to$ `" Paris"`), science facts (`"The chemical symbol for gold is"` $\to$ `" Au"`), and geography or history (`"Albert Einstein developed the theory of"` $\to$ `" relativity"`). The constants `REASONING_PROMPTS` and `FACTUAL_PROMPTS` in `scripts/reasoning_core_prompts.py` hold the exact prompt strings.
