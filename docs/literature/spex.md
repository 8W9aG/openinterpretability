# SPEX: Scaling Feature Interaction Explanations for LLMs

**Citation.** Justin Singh Kang, Landon Butler, Abhineet Agarwal, Yigit Efe Erginbas, Ramtin Pedarsani, Kannan Ramchandran and Bin Yu. Kang, Butler, Erginbas, Ramchandran and Yu are in EECS at UC Berkeley. Yu and Agarwal are also in Statistics there. Pedarsani is in ECE at UC Santa Barbara. "SPEX: Scaling Feature Interaction Explanations for LLMs". [arXiv:2502.13870](https://arxiv.org/abs/2502.13870), version 1, 19 February 2025. Preprint, no venue given. [Code](https://github.com/basics-lab/spectral-explain). The paper lists no funding. It names Nvidia L40S and A100 GPUs, and GPT-4o mini as a studied model. The issue that asked for this page says ICML 2025. The arXiv page lists no venue. Its HTML keyword line says "ICML", which looks like template text.

**Status.** Planned. Issue #15550 would run SPEX on the units of one answer. The compressed-sensing paper in this repo (`papers/compressed-sensing-units/`) cites SPEX and fits pair terms on a screened subset instead.

**Read.** On 2026-12-24, by this page's author, a model, through a web-fetch subagent. It read the abstract page and the HTML of version 1 in three parts by offset. We have the body in the source's own text. We did not see the figures. The columns of Table 3 came back garbled, so we use no number from it. We did not read the PDF.

## Summary

**Claim.** An LLM's output, as a function of which input features are masked, is sparse in the Fourier basis and has low degree. SPEX recovers this sparse function from random masks. It then reads feature interactions off its coefficients. The authors say it scales to about 1,000 features, where other interaction methods reach about 20.

**Method.**

- **Setup.** An input has n features: words, sentences or image patches. A binary mask replaces the masked features with a mask token, or blurs them for images. The value is a logit or a log-probability of the original output.
- **Masks.** Three random linear codes, combined with shifts from a BCH parity matrix. The number of masks is about C·2^b·t·log n, with C = 3, b = 8 and t = 5. All masks can run in parallel.
- **Recovery.** A message-passing decoder on a bipartite graph. It uses BCH hard decoding or Chase soft decoding. A coefficient is accepted when a correlation passes 0.9.
- **Baselines.** LIME, KernelSHAP and Banzhaf, which give marginal effects. Faith-Banzhaf, Faith-Shap and Shapley-Taylor, which give interactions. A LASSO over the low-degree Fourier basis is an alternative solver.
- **Models and data.** DistilBERT on 160 reviews. Llama-3.2-3B-Instruct on 100 HotpotQA and 100 DROP examples. GPT-4o mini on one trolley problem. LLaVA-NeXT-Mistral-7B on one image.
- **Metric.** Faithfulness, an R² against the mean of the output, on 10,000 random test masks for each sample.

**Findings, as the source reports them.**

| Setting | Result |
|---|---|
| Faithfulness at large n | Up to 20% above marginal methods (abstract). We could not check this against a table. |
| Cost of an s-sparse, degree-d transform | At most Õ(sdn) samples, against Ω(n^d) for popular interaction indices |
| Masks per explanation, b = 8 (Table 2) | 16,128 to 43,008 |
| Masks per explanation, b = 4 (Table 2) | 1,008 to 2,688 |
| Recovery, HotpotQA, third order | Highest of all interaction indices at every sample size. No number in the text. |
| Shapley-Taylor on DROP and HotpotQA | Did not finish "within thirty minutes" |
| Trolley problem, GPT-4o mini | Answers "false" 92.1% of the time |
| Abstract reasoning, Llama 3.2 3B | Accuracy 11.8% over 1,000 evaluations, and 20.8% after one sentence is removed |

## Where the claims go beyond the evidence

**Sparsity is assumed, and the authors say so.** They write that without an underlying sparse structure, SPEX "can fail". The check is the count of recovered coefficients, which falls below the number of inputs for long sentiment inputs. A degree table for low degree is not in the text we read.

**No seeds, intervals or repeat runs.** Results are averages over 100 to 160 examples. The VQA and trolley cases have one example each. The 20% gain has no interval.

**The reference is the mean.** R² of zero means no better than the mean output. The paper has no random-mask or permuted-feature null. Some methods score below zero, and the figure leaves them out.

**One number looks wrong.** The text says about 10⁻¹⁰⁰ percent of coefficients are non-zero. We treat that as unverified. The 9% gain in the abstract-reasoning case is nine percentage points.

**The theory is deferred.** The authors say the algorithm they build on "fails for all problems we consider" in its original form. They leave the analysis of their changes to future work.

**The cost is high.** 16,000 or more model calls explain one input. The authors name this as a limit, and name adaptive sampling as future work.

## Use in this repo

**The repo has the problem SPEX solves.** Units in `explain` do not add. For "A week has seven days and a year has twelve" on pythia-70m, heads alone give coverage 0.42, poles alone 0.03 and together 0.94 (`docs/literature/compressed-sensing-localization.md`). A first-order fit misses this.

**SPEX works on inputs, not on units.** Its masks drop input tokens. Ours keep a set of units and mean-ablate the rest. The mask idea carries over. Its largest case has about 1,000 features, and our universes hold 18,132 to 225,517 units (`papers/compressed-sensing-units/`). That is 18 to 225 times larger. Its masks would then number more than 16,000, against the 427 forward passes of our greedy search on the first pythia-70m prompt. So SPEX is not a likely replacement for the greedy search.

**The paper's own pair-term fit is the nearer check.** It fits pair terms on a screened subset and asks how much the interactions matter. `docs/analyses/joint-ablation-contrast.md` shows the pair-level redundancy ratio mostly reads overlap in direction. A SPEX fit could separate a true interaction from overlap, if its sparsity assumption holds.

**What would change.** Issue #15550 runs SPEX on the units of one answer and compares it with the pair-term fit. Issue #14147 holds the question of adaptive and low-keep keep-sets. SPEX is non-adaptive, and the authors name adaptive sampling as future work.
