# Grokking at the Edge of Numerical Stability

**Citation.** Lucas Prieto, Melih Barsbey, Pedro A. M. Mediano and Tolga Birdal (Imperial College London). "Grokking at the Edge of Numerical Stability". [arXiv:2501.04697](https://arxiv.org/abs/2501.04697) [cs.LG], version 2 of 19 May 2025 (version 1 of 8 January 2025). Preprint, no venue stated. License: arXiv perpetual non-exclusive license. Code: [LucasPrietoAl/grokking-at-the-edge-of-numerical-stability](https://github.com/LucasPrietoAl/grokking-at-the-edge-of-numerical-stability). Funding: UKRI CDT in Safe and Trusted AI (EP/S0233356/1), EPSRC (EP/X011364/1) and UKRI Future Leaders Fellowship (MR/Y018818/1). No AI-tool disclosure appears in the text.

**Status.** Planned. Open issues #16472 and #16477 evaluate logit-stability losses and gradient projections on our small-LM testbed. This paper's WikiText-103 result warns against replacing Softmax with StableMax for language modeling while highlighting $\perp\text{Grad}$. No code, skill or protocol here depends on it yet.

**Read.** On 2027-01-02 a reading subagent fetched the arXiv abstract page and full HTML text of version 2. It read Sections 1 through 7, Acknowledgments, Appendices A through I, Table 1, Equations 1 through 12 and all 17 figure captions verbatim. It did not inspect the PDF or external SVG/PNG graphics, so plotted grokking curves remain unread.

## Summary

**Claim.** Without regularization, cross-entropy drives uncontrolled logit scaling (Naïve Loss Minimization, NLM) until floating-point absorption causes Softmax Collapse (SC) and halts generalization. Replacing Softmax with StableMax or projecting out weight-parallel gradients ($\perp\text{Grad}$) restores grokking without weight decay.

**Method.**

- **Softmax Collapse and StableMax.** When the true logit $z_y$ far exceeds other logits, $\sum_k e^{z_k} \doteq e^{z_y}$ in finite precision (`float32` machine epsilon $2^{-23}$), zeroing both loss and true-class gradients. StableMax replaces $e^x$ with $s(x) = x + 1$ for $x \ge 0$ and $1/(1 - x)$ for $x < 0$.
- **$\perp\text{Grad}$.** Projects each gradient orthogonal to the current weight vector: $\nabla_\perp \mathcal{L}(\theta_t) = \nabla \mathcal{L}(\theta_t) - \frac{\theta_t^\top \nabla \mathcal{L}(\theta_t)}{\theta_t^\top \theta_t} \theta_t$, blocking radial weight scaling (NLM).
- **Models and datasets.** Grokking tests use 2-hidden-layer ReLU MLPs (width 200) and 1-layer 4-head transformers on modular arithmetic mod 113, sparse parity and 200-sample MNIST (mostly $\lambda = 0$). Realistic tests (Appendix G) train ResNet-18 on CIFAR-10, CIFAR-100 and ImageNet-1k (100 epochs). They also train GPT-2 Small on WikiText-103 (1 epoch, batch 16, block 512, lr $5 \times 10^{-4}$, wd 0.01).

**Findings, as the source reports them.**

| Result | Setting |
| --- | --- |
| Output-layer update cosine similarity with NLM direction reaches 0.9 | MLPs and 1-layer transformer on modular addition (Section 4.2, Figure 5) |
| $\perp\text{SGD}$ reaches 100% test accuracy within 400 iterations | 1-layer transformer on subtraction mod 113, no weight decay (Section 5.1) |
| WikiText-103 Top-5 acc: 60.48 ± 0.04% (Softmax) vs. 51.85 ± 0.47% (StableMax) | GPT-2 Small, 1 epoch, 3 seeds (Table 1) |
| WikiText-103 Top-5 acc: 59.64 ± 0.04% ($\perp\text{Grad}$) vs. 58.52 ± 0.04% (StableMax Attn) | Same GPT-2 Small setup, 3 seeds (Table 1) |
| CIFAR-100 acc: 62.69 ± 0.1% ($\perp\text{Grad}$) vs. 59.98 ± 0.4% (Softmax) | ResNet-18, 5 seeds (Table 1) |
| ImageNet-1k acc: 69.33 ± 0.04% (Softmax) vs. 68.95 ± 0.03% ($\perp\text{Grad}$) and 65.87 ± 0.22% (StableMax) | ResNet-18, 3 seeds (Table 1) |

## Where the claims go beyond the evidence

- **StableMax severely hurts language modeling.** On GPT-2 Small / WikiText-103 (Table 1), StableMax CE drops 8.63 percentage points below Softmax CE (51.85% vs. 60.48%) and also drops 3.46 points on ImageNet-1k. Even $\perp\text{Grad}$ trails Softmax CE by 0.84 points on WikiText-103.
- **No multi-seed statistics on the grokking experiments.** Only Table 1 reports multi-seed means and standard deviations (5 seeds on CIFAR, 3 on ImageNet-1k and WikiText-103). No seed counts, confidence intervals or hypothesis tests appear for the algorithmic grokking tasks.
- **Theory assumes homogeneous networks.** Section 7 notes that NLM analysis covers homogeneous models and lacks a formal theory for transformers with skip connections, LayerNorm and biases.
- **Minor text inconsistency and zero neuron analysis.** Figure 17(a) captions WikiText-2 while Table 1 and prose state WikiText-103. The paper never mentions single neurons, inspecting only Fourier weight sparsity in one MLP (Appendix C.2).

The authors state the homogeneity limit and the open question of weight decay's effective learning rate in Section 7.

## Use in this repo

- **Deprioritizes StableMax CE and elevates $\perp\text{Grad}$ in #16477.** Table 1's −8.63-point drop on GPT-2 Small shows StableMax CE is unlikely to beat cross-entropy for LM pretraining. By contrast, $\perp\text{Grad}$ directly blocks radial weight growth (NLM) while staying within 0.84 points on WikiText-103 and beating Softmax on CIFAR-100.
- **Links NLM directly to our post-plateau sharpness question.** In `papers/neuron-development/`, Pythia-70m's loss plateaus at step 16,000 while $\hat{\lambda}$ surges 12×. Testing $\perp\text{AdamW}$ in #16477 checks whether removing radial weight scaling speeds circuit consolidation or preserves late-checkpoint plasticity.
- **No change to the protocol.** Nothing here changes the review gates or `PROTOCOL_VERSION`.
