# Numeral Base Determines the Fourier Features of Language Models

**Citation.** Alper Yıldırım (Pr(Ai)²R Group), Patrick Lutz (Boston University) and Atticus Geiger (Goodfire and Pr(Ai)²R Group). "Numeral Base Determines the Fourier Features of Language Models". [arXiv:2612.25743](https://arxiv.org/abs/2612.25743), version 1 of 16 December 2026, 32 pages. Preprint, no venue given. The code is live at [github.com/AlperYildirim1/numeral-base-fourier](https://github.com/AlperYildirim1/numeral-base-fourier). The expanded base-10 corpus is at [huggingface.co/datasets/Yujivus/nanochat-climbmix-arithmetic-base10-3000](https://huggingface.co/datasets/Yujivus/nanochat-climbmix-arithmetic-base10-3000). The text links no model checkpoints. Funding: supported in part by Open Philanthropy. The text gives no compute or tool-use disclosure.

**Status.** Planned. Open issue #8274 asks whether a helix pretraining prior makes number neurons verify more often. This paper shows that about 1% of MLP neurons per layer write base-determined Fourier harmonics in digit-level models. No code, skill or protocol here depends on it yet.

**Read.** On 2026-12-28 a `web-fetch` subagent read the abstract page and the full HTML of version 1 for this page's author, a model. It read Sections 1 to 7, Limitations, Acknowledgments, Appendices A to D, all 9 tables, all 6 equations and all 22 figure captions verbatim. We did not inspect the 22 figure images, the PDF, the bibliography, or files inside the code and dataset repositories.

## Summary

**Claim.** Rewriting a pretraining corpus into numeral bases 6 through 10 causes language models to learn the full Fourier harmonic family $b/k$ of their training base. About 1% of MLP neurons per layer write those harmonics and shift the next digit's phase on a carry.

**Method.**

- **Models.** Five 126M-parameter NanoChat models pretrained on 2B tokens in bases 6, 7, 8, 9 and 10, plus a matched-corpus base-10 control. Each has 8 layers, width 512, 2,048 $\operatorname{ReLU}^2$ MLP neurons per layer and a shared digit-level tokenizer. Also Qwen3.5-9B-Base (layers 21–31, 12,288 gated SiLU neurons per layer) and Pythia-6.9B (single-token numbers 0–198).
- **Corpus and base rewriting.** ClimbMix web text interleaved with 9,786,141 arithmetic equations, rewritten from decimal into base $b$ on every maximal ASCII digit string. The main base-10 corpus adds 5,002,000 extra addition equations with operands up to 3,000.
- **Harmonic subspaces.** Two ridge regressions ($\alpha = 1$) fit Fourier coordinates $\phi_T(n) = (\cos(2\pi n/T), \sin(2\pi n/T))^\top$ to post-layer residual activations on disjoint-sum splits. The method orthogonalises subspaces $Q_T$ from shortest to longest period.
- **Causal tests.** Phase-only interchange interventions rotate the projected residual vector to a counterfactual phase without changing its norm. Metrics are top-1 target following (%) and logit margin gain $\Delta m$ (nats). Deletion mean-ablates the subspace.
- **Neurons and controls.** NanoChat ranks MLP neurons by harmonic variance times subspace write norm. Qwen ranks them by 2D FFT power at $(k,k)$ times subspace projection. Controls include non-native periods ($|r| \le 0.015$), orthogonalised base-7 parity, cross-position patches, shuffled phases and three matched-size random neuron sets.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| NanoChat layer 7, native harmonic family, 5 bases × 2 positions ($n = 1{,}500$, Table 6) | 88.1–99.5% target following, $\Delta m = 31.3\text{–}35.6$ nats |
| NanoChat layer 7, non-native control family (Table 6) | 0.3–1.7% target following, $\Delta m = 1.9\text{–}7.1$ nats, $R^2 \le 0.015$ |
| Base-7 parity ($T_2$) control after removing native overlap (App. C.4) | 0 / 1,500 predictions changed, $\Delta m = -0.010$ nats (95% CI $[-0.062, 0.043]$) |
| NanoChat layer 7, full-family deletion (App. C.5) | accuracy drops 77–89 points. Logit advantage falls from 16.4–17.5 to $-1.2\text{–}1.1$ nats |
| NanoChat MLP neuron patching, all 8 layers (Sec. 4, App. C.7) | top 21/layer (1%) recover 96–100% of full-MLP $\Delta m$, top 3/layer (0.1%) recover 51–65%, random 1% near zero |
| NanoChat layer 7 carry step in $T_{b^2}$ across bases 6–10 (Table 8) | jumps $25.4^\circ\text{–}39.1^\circ$ (56–71% of one digit), crosses midpoint in 56–90% of contexts |
| Qwen3.5-9B-Base layer 31, harmonic family, units/tens/hundreds ($n = 800$, Table 1) | 99–100% target following, $\Delta m = 29.2$, 26.8 and 24.3 nats (additive within 0.05 nats) |
| Qwen3.5-9B-Base layers 21–31, units MLP neurons ($n = 372$, Table 2) | 985 / 135,168 neurons (0.73%): 93.55% follow, $\Delta m = 20.33$ nats (92.4% of full MLP). 3 random sets: 0.00%, 0.01–0.05 nats |
| Qwen3.5-9B-Base layer 23, neuron 1588 (App. B.3) | period 2 gives 99.818% of $(k,k)$ power and over 50% of layer 23's net parity write |
| Qwen3.5-9B-Base layers 21–31, carry MLP neurons ($n = 360$, App. B.4) | 897 neurons (0.66%): 360/360 follow, $\Delta m = 23.60$ nats. Same-carry control: 0/360, $-0.033$ nats |
| Pythia-6.9B, 2-digit addition ($n = 1{,}500$, Table 9) | layer 26 answer: 86.7% follow, 8.7 nats. Layers 0–17 operands: 88.1% follow, 9.3 nats (shuffled: 9.2%) |

## Where the claims go beyond the evidence

- **One training seed per base.** All five NanoChat models share one training seed, so the paper does not measure cross-seed variance in harmonic strength or neuron sparsity.
- **Base-10 corpus asymmetry.** The main base-10 model trained on 5,002,000 more addition equations than bases 6–9. The matched-corpus base-10 control learns the same harmonics, but full-MLP target following drops from 100% to 78%.
- **No p-values or multiple-testing corrections.** The paper reports 2,000-draw paired bootstrap intervals (over four held-out contexts in Qwen Table 2) and states that several intervals are exploratory and unadjusted.
- **No model weights released.** The code and base-10 dataset are live, but the paper releases no checkpoints for the five base-rewritten NanoChat models.
- **Control subspaces leak without orthogonalisation.** Non-native control probes reach held-out $R^2 \le 0.015$, yet inherit 4.6–38.3% of their energy from the native family. That overlap drives $\Delta m$ up to 7.1 nats until the authors project it out.
- **Late-layer and group-level interventions.** Main patches target late layers and groups of neurons rather than single neurons, except for Qwen layer 23 neuron 1588.

The authors state most of these limits themselves: the end-to-end circuit, intermediate angles, training dynamics, the base-10 corpus mismatch and unadjusted intervals remain open.

## Use in this repo

- **Resolves the single-digit tokenizer gap.** Both [`trigonometry-addition.md`](trigonometry-addition.md) and [`arithmetic-bag-of-heuristics.md`](arithmetic-bag-of-heuristics.md) needed multi-digit number tokens, leaving Qwen's single-digit tokenizer open. Here both digit-level NanoChat and Qwen3.5-9B-Base learn full base-10 harmonic families written by sparse MLP neurons, so the mechanism applies to our Qwen2.5 models.
- **Directly supports #8274.** [`manifold-pretraining-engineering.md`](manifold-pretraining-engineering.md) acts only on the residual stream, so #8274 asks whether a helix prior makes number neurons verify more often. This paper shows that 0.7–1% of MLP neurons per layer write Fourier harmonics in $\operatorname{ReLU}^2$ and gated-SiLU models. One neuron (Qwen L23 N1588) carries over half of layer 23's parity write.
- **Warns against unorthogonalised periodic controls.** Non-native periods with $R^2 \le 0.015$ still overlap the native subspace by 4.6–38.3% of energy. Any helix or harmonic control in #8274 or `openinterpretability/harness/scoring/manifold.py` should project out native directions rather than rely on low label correlation alone.
- **Separates linear decoding from causal use.** In Qwen, harmonics decode linearly several layers before patching them flips predictions. That matches the protocol's split between observational probes and causal tests, and matches [`lrh-seven-claims.md`](lrh-seven-claims.md).
- **Relation to our manifold test and addition work.** [`manifold-base-rate.md`](../analyses/manifold-base-rate.md) found 35.0% of registry units pass the `numbers` shuffle test (25.0% frequency-matched), but `manifold.py` tests word tokens `one` to `twelve`, not digit-level sums. [`papers/explanation-guided-fixes`](../../papers/explanation-guided-fixes/README.md) tested a compiled addition core on Pythia-70m (100% on digit pairs, 0.17 on new phrasings) rather than editing native Fourier neurons.
- **Question for the maintainer, recorded on this page only.** Should the registry's audit or `manifold.py` test single-neuron harmonic writes on digit-level arithmetic prompts in Qwen2.5-0.5B and Qwen2.5-1.5B, or keep periodic tests inside #8274?
- **Related pages.** [`trigonometry-addition.md`](trigonometry-addition.md), [`arithmetic-bag-of-heuristics.md`](arithmetic-bag-of-heuristics.md), [`manifold-pretraining-engineering.md`](manifold-pretraining-engineering.md) and [`grokking-progress-measures.md`](grokking-progress-measures.md).
