# Grokfast: Accelerated Grokking by Amplifying Slow Gradients

**Citation.** Jaerin Lee, Bong Gyun Kang, Kihoon Kim and Kyoung Mu Lee (Seoul National University). "Grokfast: Accelerated Grokking by Amplifying Slow Gradients". [arXiv:2405.20233](https://arxiv.org/abs/2405.20233) [cs.LG], version 2 of 5 June 2024 (version 1 of 30 May 2024). Preprint, no venue stated. License: arXiv perpetual non-exclusive license. Code: [ironjr/grokfast](https://github.com/ironjr/grokfast). Project page: `https://jaerinlee.com/research/grokfast`. No funding or AI-tool disclosures appear in the text.

**Status.** Planned. Open issues #16472 and #16477 test whether post-plateau gradient filtering accelerates circuit consolidation on our small-LM testbed. No code, skill or protocol here depends on it yet.

**Read.** On 2027-01-02 a reading subagent fetched the arXiv abstract page and full HTML text of version 2. It read Sections 1 through 7, Algorithms 1 and 2, Appendices A through E, Tables 1 through 6 and all 13 figure captions verbatim. It did not inspect the PDF or visual plot graphics.

## Summary

**Claim.** Amplifying the low-frequency (slow) components of parameter gradients accelerates delayed generalization (grokking) by up to 50× across four small tasks. It also shortens parameter-space drift.

**Method.**

- **Grokfast-MA and Grokfast-EMA.** Before `optimizer.step()`, Grokfast replaces gradient $g_t$ with $\hat{g}_t = g_t + \lambda \mu_t$. Grokfast-MA averages the last $w$ gradients in a queue (storing $w$ copies). Grokfast-EMA maintains one exponential moving average $\mu_t = \alpha \mu_{t-1} + (1 - \alpha) g_t$ with recommended $\lambda \in [0.1, 5]$ and $\alpha \in [0.8, 0.99]$.
- **Tasks and models.** Four small setups test grokking: modular multiplication mod 97 (2-layer 423k Transformer, Adam) and 1,000-image MNIST (3-layer MLP, 8× init, `wd=2.0`). The other two are 100-sample QM9 (2-layer G-CNN, 3× init, `wd=0.01`) and 1,000-review IMDb (2-layer LSTM, `wd=10.0`).
- **Metrics and baselines.** The authors measure steps and wall-clock time to 95% validation accuracy, best validation loss/accuracy, VRAM and latency. They also measure $\ell_2$ parameter distances between init (A), step 500 (B) and step 300k (C) against Adam or AdamW.

**Findings, as the source reports them.**

| Result | Setting |
| --- | --- |
| Steps to 95% val acc: 790 (MA, 50.49×) and 910 (EMA, 43.84×) vs. 39,890 | Modular multiplication mod 97, 423k Transformer, with WD 0.01 / 0.005 (Table 3) |
| Wall-clock time: 137 s (EMA, 43.79×) and 292 s (MA, 20.49×) vs. 5,984 s | Same modular multiplication setup on GTX 1080 Ti (Table 3) |
| 2-stage MA (after step 500): 1,920 steps (20.78×) vs. 2,940 (1-stage, 13.57×) | Modular multiplication, no weight decay. Slow-only fails to converge (Table 1) |
| MNIST: 2,001 steps (22.0×) vs. 44,022, final acc 91.2% vs. 89.8% | 1,000 images, 3-layer MLP, $\alpha=0.8, \lambda=0.1, \text{wd}=2.0$ (Section 4.2, Table 4) |
| QM9 min val loss: 0.00348 vs. 0.00659. IMDb best val acc: 0.90 vs. 0.84 | 100 QM9 samples (Table 5) and 1,000 IMDb samples (Table 6) |
| Init-to-final $\ell_2$ drift $\overline{\text{AC}}$: 35.8 ± 0.98 vs. 570.7 ± 199.8 (16× shorter) | 5 seeds on modular multiplication Transformer (Table 2) |

## Where the claims go beyond the evidence

- **Zero language-model pretraining experiments.** The authors test no autoregressive language model. The only Transformer is a 423k-parameter model on modular multiplication, and the only NLP task is 1,000-sample IMDb with a 2-layer LSTM.
- **No empirical momentum or NAdam baseline.** Section 5.1 and Appendix A note Grokfast's mathematical link to Nesterov momentum and NAdam. Yet the paper runs no empirical test against tuned momentum or NAdam.
- **Single-run headline tables with no statistics.** Only Table 2 (parameter distances, 5 seeds) reports standard deviations. Tables 1 and 3–6 report single numbers with no seed counts, confidence intervals, significance tests or untrained baselines.
- **Artificial grokking setups.** MNIST, QM9 and IMDb artificially induce grokking via tiny subsamples (100–1,000 examples) and 3×–8× oversized weight initializations, leaving open how Grokfast behaves under standard pretraining.

The authors note Grokfast-MA's $w$-fold memory and 2.4× latency cost in Section 2.4 and leave open why Grokfast increases trajectory determinism in Section 5.2.

## Use in this repo

- **Low-cost candidate for #16477 (Study 3c).** Grokfast-EMA adds negligible wall-clock latency (0.15 s vs. 0.15 s in Table 3) and minimal memory. Its 2-stage variant—activating slow-gradient amplification only after the loss plateau—maps directly onto our post-16k consolidation question from `papers/neuron-development/`.
- **Requires a tuned momentum / $\beta_1$ control.** Because the paper omits an empirical momentum baseline, #16477 must pair Grokfast-EMA against tuned AdamW $\beta_1$ and learning-rate controls across 3 seeds.
- **Test whether shorter weight drift means earlier circuit settling.** Grokfast cuts parameter-space drift $\overline{\text{AC}}$ by 16× on modular multiplication. Tracking adjacent-checkpoint pole correlations and SVA $k_{50}$ in #16477 will test whether that carries over to language-model pretraining.
- **No change to the protocol.** Nothing here changes the review gates or `PROTOCOL_VERSION`.
