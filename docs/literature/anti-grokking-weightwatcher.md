# Late-Stage Generalization Collapse in Grokking: Detecting Anti-Grokking with WeightWatcher

**Citation.** Hari K. Prakash (University of California San Diego, Data Science and Engineering) and Charles H. Martin (Calculation Consulting, San Francisco). "Late-Stage Generalization Collapse in Grokking: Detecting anti-grokking with WeightWatcher". [arXiv:2602.02859](https://arxiv.org/abs/2602.02859) [cs.LG], version 1 of 2 February 2026, the only version. It has 27 pages. The licence is CC BY 4.0. Preprint, no venue given. The paper calls itself an extended version of the authors' ICML workshop paper, [arXiv:2506.04434](https://arxiv.org/abs/2506.04434). The tool is [WeightWatcher](https://github.com/CalculatedContent/WeightWatcher) v0.7.5.5. The tool's site, [weightwatcher.ai/grokking.html](https://weightwatcher.ai/grokking.html), links a [Grokking-MNIST notebook](https://github.com/CalculatedContent/WeightWatcher-Examples/blob/main/Grokking-MNIST.ipynb) for reproduction. The paper itself has no code or data statement. We found no funding or competing-interests statement. The second author wrote WeightWatcher and the theory that the paper uses, and the paper evaluates that tool.

**The follow-up.** [arXiv:2605.12394](https://arxiv.org/abs/2605.12394), "Detecting overfitting in Neural Networks during long-horizon grokking using Random Matrix Theory", is a separate record by the same two authors. Version 1 is of 12 May 2026, and version 3 of 29 November 2026. It has 24 pages. The issue reported that a fetch of its page returned the title and date of 2602.02859. Our fetch didn't: the two records differ. We read only its abstract. It adds a test of whether a trap harms generalization: pass random data through the model and compare the output logits by the JS divergence.

**Status.** Planned. #3552 asks whether the share of a neuron's weight outside the Marchenko–Pastur bulk predicts whether it verifies. Its notes already fit the bulk edge against the same layer with its entries shuffled. That shuffle is this paper's test for a correlation trap. So the paper gives #3552 a second per-layer count, and a reason to read it per neuron. No code, skill or protocol here depends on the paper.

**Read.** On 2026-12-04 a `web-fetch` subagent read the sources for this page's author, a model (Claude Opus 5.5). It read the abstract page and the full HTML of version 1 in four parts by offset. So we have the source's own text for every section and appendix, the tables and the figure captions. We didn't see the figures as images, the supplementary material for Table 4 and Appendix E, the PDF, or the workshop paper. The subagent read the weightwatcher.ai page in full, and only the abstract page of 2605.12394.

## Summary

**Claim.** Training far past grokking, with no weight decay, can lead to a third phase, *anti-grokking*. Test accuracy falls while training accuracy stays perfect. Two weight-only measures detect it: *correlation traps*, and the heavy-tailed exponent α falling below 2. Four measures from earlier grokking work track grokking but miss anti-grokking.

**Method.**

- **Models.** A 784→200→200→10 ReLU MLP on 1,000 MNIST training images (100 per class), with an MSE loss on one-hot targets. It uses AdamW at a learning rate of 5×10⁻⁴, weight decay 0, and 10⁷ steps in float64, with seed 0. Parameters start at PyTorch's defaults scaled by 8. A run with weight decay 0.01 is the control. The second model is a one-layer transformer on (x + y) mod 113, with d_model 128, d_MLP 512 and four heads. The text doesn't give its optimiser, weight decay, training share, steps or seeds.
- **Correlation traps.** Permute all entries of a weight matrix W at random. This keeps the values and removes the correlations between them. Fit a Marchenko–Pastur law to the eigenvalues of the shuffled matrix's correlation matrix. A trap is an eigenvalue beyond the Tracy–Widom margin of the bulk edge. The paper gives no number for the margin, and uses WeightWatcher's. A KS test of the shuffled spectrum against its fit is the check. Appendix F proves that one large enough entry leaves an outlier after the shuffle.
- **α.** For each layer, fit a power law to the tail of the eigenvalues of WᵀW by maximum likelihood. The lower cutoff is the one that minimises the KS distance. In heavy-tailed self-regularisation theory, α near 2 marks a well-trained layer. The MLP averages use FC1 and FC2 only. The paper says the fit is unreliable on modular addition, where the whole spectrum is very heavy-tailed.
- **Baselines.** The total ℓ2 norm, activation sparsity, the entropy of the absolute weights, and an approximate local circuit complexity, all after Golechha (2024). Two of these sum over training examples.

**Findings, as the source reports them.** "Pre", "grok" and "anti" are the three phases.

| Result | Setting | Value |
| --- | --- | --- |
| Mean α, pre / grok / anti | MLP, weight decay 0 (Table 1) | 4.0±0.6 / 2.9±0.2 / 1.1±0.3 |
| α of FC1, pre / grok / anti | Same (Table 1) | 5.0±0.7 / 3.6±0.5 / 0.9±0.4 |
| Mean traps in FC1 / FC2, anti phase | MLP, weight decay 0 (Table 2). Pre and grok have 0 | 7.5±5.6 / 1±0 |
| Mean traps in FC1 / FC2, anti phase | MLP, weight decay 0.01 (Table 2) | 2.0±0.0 / 1.0±0.0 |
| Shuffled FC1 against its fit, anti phase | Table 4 | KS 0.3044, p = 1.877×10⁻⁵, 9 traps. Pre and grok: p ≈ 1, 0 traps |
| Test accuracy, pre / grok / anti | Modular addition (Table 5). Training accuracy is 1.0 throughout | 0.40±0.28 / 0.97±0.02 / 0.68±0.11 |
| Mean α, pre / grok / anti | Modular addition (Table 6) | 4.10±0.83 / 2.02±0.44 / 3.89±0.68 |
| Mean traps, pre / grok / anti | Modular addition (Table 7) | 0 / 0 / 4.88±1.55 |
| Test accuracy, pre / grok / anti | Perturbation study, Appendix I | 0.4926±0.0187 / 0.8879±0.0051 / 0.6184±0.1086 |
| Mean traps, pre / grok / anti | Same (Table 15) | 0 / 0 / 4.56±3.03 |

The paper also shows a picture of the top singular vector of the MLP's first layer. In the anti phase it looks like a digit (Figure 7). It shows α histograms of gpt-oss-20b and gpt-oss-120b, with many layers below 2 (Figure 10). It doesn't show traps or any accuracy for those two models.

## Where the claims go beyond the evidence

- **"Back to chance" is not what the numbers show.** The abstract says test accuracy collapses to chance. Figure 1's caption gives 0.5 for 10-class MNIST, where chance is 0.1. On modular addition the anti phase keeps 0.60 to 0.68, against a chance of about 0.009.
- **Correlation, not cause.** No experiment removes a trap and measures the effect on test accuracy. "A definitive signal" (Section 4.2) and "reliably detect" (Section 6) are stronger than the evidence. The site's "dataset-free early-stopping criterion" has no early-stopping experiment behind it.
- **One small regime.** The MLP has 1,000 training images, a ×8 initialisation and 10⁷ steps with no weight decay. That is a setting chosen to grok. Nothing shows that ordinary training, with weight decay and many more data, reaches anti-grokking.
- **One seed, and no null over seeds.** Table 3 says seed 0, but Table 1's caption says "various seeds". The paper doesn't give the number of runs. The ± values are spreads across layers or checkpoints within a phase, not across seeds. There are no intervals or tests. The shuffled fit at initialisation (p ≈ 1) is the only null.
- **No threshold.** A trap is an eigenvalue beyond the Tracy–Widom margin, as WeightWatcher sets it. The paper reports no number for the margin, and doesn't show its Appendix F condition holds in the trained layers.
- **Nothing tests the LLM claim.** For gpt-oss, the paper shows α only. It shows no traps, no accuracy and no ablation, yet suggests the α values "may hurt LLM performance".
- **Inconsistencies.** The anti phase starts at about 10⁶ steps in Section 4.1 and at 10⁷ in Tables 1, 2 and 4. Appendix E's text gives σ_MP ≈ 2 for the anti phase, and Table 4 gives 0.949. Modular-addition accuracies differ between Table 5 and Table 8 (0.13 / 1.0 / 0.60). The trap mean is 4.13±1.13 in Appendix G and 4.88±1.55 in Table 7. Contribution 4 says weight decay suppresses traps, but FC2 has 1 trap with and without it.
- **The authors' own limit.** Section 7 says α is a phenomenological framework. A layer with α near or below 2 can still generalize badly, and the mapping from α to performance depends on context. That credit is due.

## Use in this repo

- **#3552 already plans the paper's null.** Its notes fit the bulk edge against the same layer with its entries shuffled, because trained weights are heavy-tailed. That shuffled spectrum is where this paper looks for traps. So #3552 can count traps per layer at no extra cost. It can also test whether VERIFIED poles load on a trap's eigenvector more than poles that fail review. The comparison is the untrained model of [`docs/analyses/untrained-null.md`](../analyses/untrained-null.md): 9 of 20 VERIFIED trained units against 2 of 20 random ones. We added this to #3552 as a comment, not as a new issue.
- **A trap is not the spectral edge.** [`spectral-catastrophic-forgetting.md`](spectral-catastrophic-forgetting.md) fits the bulk to the trained matrix and finds that modes outside it hold what training learned. This paper fits the bulk to the shuffled matrix. A trap is structure that survives the shuffle, such as a few very large entries. The paper reads it as damage. So the two papers point at different outliers. A large out-of-bulk share in #3552 is a sign of learned structure only after #3552 removes the trap modes from it.
- **The regime is far from our models.** Our models are Pythia and Qwen checkpoints, trained once on large corpora with weight decay. The paper's anti phase needs 1,000 images, 10⁷ steps and no weight decay. So we don't expect anti-grokking in the registry models, and nothing here tests for it. The gpt-oss α plots are no evidence either way, because the paper reports no harm in those models.
- **Grokking progress measures are a different kind of check.** [`grokking-progress-measures.md`](grokking-progress-measures.md) reads a known circuit and needs data. This paper's measures need neither, and don't say what any unit computes. The paper doesn't compare with Nanda et al.'s Fourier measures, only with Golechha's four. So it doesn't show that those measures miss anti-grokking.
- **Only a picture shows prototype memorisation.** The digit-shaped singular vector in Figure 7 is one picture from one run, with no test. It is not evidence about neurons that fire on memorised text.
- **A data-free alarm for a weight edit.** Traps or an α below 2 could flag a weight change that damages a model. The fix campaign is the maintainer's (#5220), so this page proposes nothing in it. **Question for the maintainer:** should a #5220 fix report the trap count and α of each matrix that it edits, before and after the edit? The paper shows only correlation, so such a report would be a warning, not a test.
