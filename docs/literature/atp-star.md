# AtP*: An efficient and scalable method for localizing LLM behaviour to components

**Citation.** János Kramár, Tom Lieberum, Rohin Shah and Neel Nanda, of Google DeepMind. "AtP∗: An efficient and scalable method for localizing LLM behaviour to components". [arXiv:2403.00745](https://arxiv.org/abs/2403.00745), version 1 of 1 March 2024, the only version. Preprint, no venue given. The paper links no code and states no funding.

**Mismatch.** None in the citation. The paper credits attribution patching to Nanda (2022), a blog post. The [Syed et al. page](attribution-patching.md) notes that the repo cites that later paper for the method instead.

**Status.** Used. The `activation-patching-practice` skill cites it for the failure modes of attribution patching. The repo uses attribution patching in `harness/patching/attribution.py`, `harness/patching/circuit_measures.py` and `pole_effects.py`.

**Read.** On 2026-12-03 this page's author, a model (Claude Opus 5.5), read the abstract page and the HTML of version 1. It downloaded both and converted them to plain text. It read the abstract and Sections 1 to 5 in the source's own words, with the equations as LaTeX. It read Sections 6 and 7 and the appendices only by their headings. The figures are images and were not seen, so no value here comes from a plot.

## Summary

**Claim.** Attribution patching (AtP), a gradient estimate of activation patching, finds the components with the largest effects for far fewer forward passes than other methods. It has two kinds of false negative. AtP\* fixes both, and a diagnostic bounds what it may still miss.

**Method.**

- **Estimate.** AtP is the change in a node's activation times the gradient of the loss there, at the clean prompt (Equation 4). Over a distribution, it averages the absolute value of each prompt pair's estimate (Equation 5).
- **Fix 1, QK fix.** For attention queries and keys, recompute the attention softmax exactly, and take the gradient only after it. This targets saturated attention.
- **Fix 2, GradDrop.** Repeat the backward pass with one layer's gradient set to zero, for each layer, and average the absolute estimates. This targets cancellation between direct and indirect effects.
- **Nodes.** *NeuronNodes*, each MLP neuron's post-activation at each position. *AttentionNodes*, each head's query, key, value and output at each position.
- **Models and data.** Pythia from 410M to 12B. Single prompt pairs (CITY-PP, IOI-PP and a random Pile pair, RAND-PP), and two distributions: IOI on 6 names (120 pairs) and an a/an task.
- **Metric and score.** Negative log probability of the clean prompt's next token. Methods are compared by the forward passes needed to verify the top K nodes, found by exact patching in the order of the estimate.
- **Baselines.** Exact patching in random order, an iterative method, subsampling, Blocks and Hierarchical.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| All settings (abstract) | "AtP significantly outperforms all other investigated methods, with AtP∗ providing further significant improvement" |
| Pythia-12B, CITY-PP (Section 3.1.1) | Many pronounced false negatives, "especially among keys and queries". The QK fix gives most of the gain here. |
| Neuron false negatives fixed by GradDrop (Section 3.1.2) | Direct effect ratios of 5.35, 12.2 and 0. The median over nodes with a direct effect is 0.77. |
| Cost of the fixes (Section 3.1) | The QK fix costs less than two forward passes. GradDrop costs L more backward passes, L being the number of layers. |
| Random prompt pair (Section 4.3) | AtP and AtP\* are "only somewhat less effective" than on the crisp pairs |
| Distributions (Section 4.3) | Averaging over pairs "diminishes the benefit of GradDrops" |
| Recommendation (Section 5.4) | AtP\* for single prompt pairs, AtP plus the QK fix for attention on distributions, and plain AtP for neurons on distributions |
| Diagnostic (Section 3.2) | Subsampling with a one-sided Welch's t-test gives an upper confidence bound on missed effects |

## Where the claims go beyond the evidence

- **Few prompt distributions.** The authors say so: often a single prompt pair, and "our results may not generalize to other distributions".
- **One model family.** All results are on Pythia. The authors "cannot rule out qualitatively different behavior" elsewhere.
- **Ranks, not sizes.** The authors don't test how close the estimated effect sizes are to the truth. They don't count false positives either, because verification removes them.
- **Total effect as the truth.** The ground truth is the total effect of a patch. The authors note that compensation by later components can hide a node's importance. They don't measure how many false negatives that adds.
- **Variance only as shading.** The figures shade a geometric standard deviation. The text gives no seeds or intervals for the method comparison.
- **Neurons as units.** The authors note "mounting evidence" that neurons don't decompose signals into meaningful parts. They leave other directions out of scope.

## Use in this repo

- **The repo uses plain AtP on neurons, the paper's own advice for them.** `attribution_patching` in `harness/patching/attribution.py`, `attribution` in `harness/patching/circuit_measures.py` and `pole_effects.py` multiply an activation change by a gradient. None adds the QK fix or GradDrop. Section 5.4 recommends plain AtP for neurons on distributions, which is the repo's main use. Circuit growth also scores heads by their output, where the paper's QK fix doesn't apply.
- **Two of the three estimate the other direction.** The paper takes the gradient on the clean prompt, which estimates noising. `attribution.py` and `circuit_measures.py` take it on the corrupted prompt, which estimates denoising. Section 5.2 gives "some preliminary evidence" on denoising in an appendix and leaves the rest to future work. So its main results don't cover those two uses.
- **The repo verifies its estimates, as the paper does.** [`docs/analyses/pole-effects.md`](../analyses/pole-effects.md) measures 60 poles exactly per model. The estimate's Spearman correlation with the exact effect is 0.97 on GPT-2 small and 0.85 on Qwen2.5-0.5B. That test uses mean ablation of one pole, not a prompt-pair patch. On Qwen, two of the 60 poles measured 3 and 4.5 times their estimate. That fits the paper's account of non-linear false negatives.
- **The repo sums signed estimates before it ranks.** Equation 5 takes each pair's absolute value before averaging, so that opposite effects on different pairs don't cancel. `circuit_measures.attribution` sums signed scores over prompts and positions, and `grow` ranks by the sum's absolute value. Our reading: that suits a circuit's mean metric, but it can drop a unit whose effects differ in sign across pairs. Follow-up #8880 compares the two.
- **The skill credits the paper with rules that it doesn't give.** The `activation-patching-practice` skill says "Following AtP\*", distrust sign flips between pole-split and unsplit runs, and measure the top 10 exactly. Neither rule is in the paper. The paper verifies in the order of the estimate, as far as the use needs. #8880 rewrites the paragraph.
- **The diagnostic could bound what selection misses.** No repo code bounds the effects of neurons outside the top of an attribution ranking. The paper's subsampling test would. It isn't needed while attribution only chooses which units to audit. The draws stay random for the registry statistics (`docs/analyses/pole-effects.md`, *Use*).
- **Related pages.** [`attribution-patching.md`](attribution-patching.md) reviews edge attribution patching. [`activation-patching-how-to.md`](activation-patching-how-to.md) reviews the two directions of the exact patch.
