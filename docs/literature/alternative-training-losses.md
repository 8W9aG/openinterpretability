# Alternative training losses and objectives for faster circuit consolidation

Synthesis for #16472. It summarizes the ten papers reviewed for #16472 beside the eight merged pages and five open issues linked there. It ranks candidate loss functions and mandatory controls for Studies 2 and 3a–3c (#16474–#16477), reporting evidence only without changing the protocol.

## Motivation from `papers/neuron-development/`

`papers/neuron-development/` established that next-token cross-entropy plateaus far before internal circuits settle. In Pythia-70m, loss reaches within 1% of its final value by step 16,000. Yet median pole correlation is only 0.62, and only 38/86 explanations hold continuously. After step 16,000, the subject–verb agreement circuit ($k_{50}$) shrinks another 10× (21 → 2 neurons), and the local learning coefficient ($\hat{\lambda}$) surges 12× (41.4 → 503.6). In OLMo 2 1B, median correlation is 0.52 halfway through Stage 1. Its 51B-token Stage 2 anneal (−2.35% loss) moves poles 6–8× faster per token while MMLU jumps 26.9% → 44.3% and GSM8K jumps 3.3% → 43.8%.

## What the reviewed literature shows

### 1. Selective, token-weighted, and multi-horizon losses (Study 3a, #16475)

- **[Rho-1](rho-1.md) (Lin et al., 2024):** Only 26% of OpenWebMath tokens drop substantially in loss while 62% stay flat and 12% rise. Training on high-excess-loss tokens over a curated reference model lifts continual math pretraining by +10.4 to +16.5 points. However, it tests continual pretraining only, omits random-mask controls and seeds, ignores forward and reference FLOPs, and lets unselected-token loss climb.
- **[Multi-token Prediction](multi-token-prediction.md) (Gloeckle et al., 2024):** Predicting $n$ future tokens improves 3B–13B code models (+12%–17% relative pass@1 at 13B) and speeds decoding 3×. Critically for our testbed (#16474), MTP hurts realistic 0.3B–0.6B code models while accelerating synthetic induction ($\le$30M) and arithmetic (30M–100M) before reversing once circuits form.
- **[LLM-JEPA](llm-jepa.md) (Huang, LeCun and Balestriero, 2025):** Adding a paired-view cosine-similarity loss improves fine-tuning across four model families (5 seeds) and induces near-linear latent maps. Yet it requires paired views (not plain single-stream text), doubles compute without loss dropout, and shows narrow pretraining evidence.

### 2. Explicit sparsity, topology, and interpretability-by-design (Study 3b, #16476)

- **[Weight-sparse transformers](weight-sparse-transformers.md) (Gao et al., 2025):** Hard $L_0$ weight sparsity (1 in 1,000) plus AbsTopK cuts circuits 16× vs. dense models on 20 Python tasks. It costs 100–1000× more compute and loses circuit compactness as token budget grows.
- **[Sparse Transformer](sparse-transformer-testbed.md) (Korznikov et al., 2026):** Top-$K$ ReLU MLP activations raise AutoInterp accuracy from 0.605 to 0.866 on TinyStories. However, it uses one seed, no empirical null and no verified loss match.
- **[Softmax Linear Units](softmax-linear-units.md) (Elhage et al., 2022):** Pure `x * softmax(x)` degrades performance to a 30%–50% smaller model. Adding LayerNorm restores loss within ±0.01 nats by smuggling superposition into small activations. Top-example gains also shrink at 50B parameters (42% vs. 33%).
- **[Are UFOs Real?](are-ufos-real.md) (Sheppard et al., 2026, #8985):** An auxiliary autoencoder loss speeds modular-division grokking 3–12× with weight decay. However, a fixed random organizer already gives 2.4–3× of that gain, and single-neuron pass rates stay unmeasured.

### 3. Post-plateau dynamics, grokking acceleration, and sharpness/stability (Study 3c, #16477)

- **[Grokfast](grokfast.md) (Lee et al., 2024):** Amplifying EMA-filtered slow gradients speeds grokking up to 44×–50× on four tiny tasks at near-zero overhead and cuts drift 16×. Its 2-stage post-overfitting schedule adds 1.53× speedup. Yet it runs zero LM tests, omits a tuned momentum baseline and reports single-run tables.
- **[Grokking at the Edge of Numerical Stability](stablemax-grokking.md) (Prieto et al., 2025):** Links unregularized grokking failure to Softmax Collapse caused by radial weight scaling (NLM). StableMax CE drops 8.63 points below Softmax CE on GPT-2 Small / WikiText-103 (51.85% vs. 60.48%). By contrast, $\perp\text{Grad}$ stays within 0.84 points on WikiText-103 and beats Softmax on CIFAR-100.
- **[Harmonic Loss](harmonic-loss.md) (Baek, Liu, Tyagi and Tegmark, 2025):** Replaces dot-product Softmax with Euclidean distance logits and HarMax. It cuts toy grokking and matches GPT-2 128M loss (3.146 vs. 3.159). However, the GPT-2 run used a 10× higher peak learning rate on one run with zero single-neuron analysis.
- **[Sharpness-Aware Minimization](sharpness-aware-minimization.md) (Foret et al., 2021):** Cuts Hessian $\lambda_{\max}$ by 24× and beats 2×-epoch SGD controls on vision CNNs (5 runs, 95% CIs). It directly targets the late sharpness surge in `papers/neuron-development/`, though it has zero LM tests and costs 2× backprop.
- **[Small-scale proxies / Z-loss](small-scale-proxies-z-loss.md) (Wortsman et al., 2023):** Small Transformers (2.4M–9.4M) at high learning rates reproduce 4.8B-scale attention and output logit instabilities. Z-loss ($10^{-4} \log^2 Z$) stops output logit divergence cheaply, and per-head QK-LayerNorm enables high learning rates (#9646).

## Cross-cutting gaps across the literature

1. **Almost no paper measures single-neuron stability or causal circuit compactness.** Only Gao et al. (2025) measure task circuits (with no random-node null), and no loss paper runs blinded adversarial single-neuron audits.
2. **Matched-FLOP accounting is widely missing.** Rho-1 counts selected loss tokens instead of forward and reference FLOPs. LLM-JEPA compares fixed epochs at 2× compute, and weight-sparse models match loss at 100–1000× compute.
3. **Critical controls are routinely skipped.** Rho-1 omits random token masking, Grokfast omits tuned momentum, and UFOs need a fixed-random control. SoLU needs a LayerNorm-only ablation, and Harmonic Loss confounds loss with a 10× learning rate.
4. **Toy grokking wins do not automatically transfer to language modeling.** StableMax CE fixes toy Softmax Collapse yet loses 8.63 points on WikiText-103. MTP helps $\le$30M synthetic induction yet hurts 0.3B–0.6B code pretraining.

## Ranked recommendations for Studies 2 and 3a–3c

| Study | Top candidates to test | Mandatory controls |
| --- | --- | --- |
| **Testbed (#16474)** | 15M–30M GPT-2-style baseline (3 seeds) with Z-loss and QK-LayerNorm checks | Matched FLOPs and tokens, 64 layer-matched random nulls, below-the-line activation checks, AdamW $\epsilon$ grad-RMS logging |
| **Study 3a (#16475)** | 1. Rho-1 excess-loss selection, 2. MTP ($n = 2, 4$ and post-warmup turn-off), 3. Conditional prefix-continuation JEPA ($LD \in \{0.5, 0.75\}$) | Matched random-token-mask arm, separate corpus loss vs. SVA/induction metrics, total forward plus reference FLOPs |
| **Study 3b (#16476)** | 1. Moderate MLP activation $L_1$ or annealed Top-$K$, 2. Structured neuron-group sparsity, 3. Intercomponent MLP UFO (#8985) | Fixed-random-UFO control, no unablated extra LayerNorm, FLOP-matched loss vs. SVA $k_{50}$ Pareto frontier, below-the-line check |
| **Study 3c (#16477)** | 1. Post-plateau periodic SAM (+ full SAM), 2. $\perp\text{AdamW}$ (over StableMax CE), 3. Z-loss + QK-LayerNorm + higher LR (#9646), 4. 2-stage Grokfast-EMA, 5. Harmonic Loss | Matched LR sweeps, tuned AdamW $\beta_1$ and WSD schedule controls, final-checkpoint $\hat{\lambda}$ and Pile/MATH plasticity |

Open issues linked for follow-up updates once merged: #9646 (higher LR → fewer circuit neurons), #6844 (Model carving), #6457 (Muon) and #13432 (SLT + MI).
