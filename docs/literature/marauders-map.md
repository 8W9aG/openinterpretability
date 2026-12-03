# The Marauder's Map: Bézier Manifolds Reveal Hidden Surfaces for Model Merging and Ensembling

**Citation.** Abhiram Iyer (Department of Electrical Engineering and Computer Science, MIT, and McGovern Institute for Brain Research, MIT). Mark T. Harnett (Department of Brain and Cognitive Sciences, MIT, and McGovern Institute). Sarthak Chandra (International Centre for Theoretical Sciences, ICTS-TIFR, Bengaluru). Harnett and Chandra share supervision and are the corresponding authors. "The Marauder's Map: Bézier Manifolds Reveal Hidden Surfaces for Model Merging and Ensembling". [arXiv:2611.33353](https://arxiv.org/abs/2611.33353) [cs.LG, q-bio.NC], version 1 of 24 November 2026, the only version. The arXiv comment says "26 pages, 17 figures, NeurIPS 2026". The code is at [github.com/abhi-iyer/nimbus](https://github.com/abhi-iyer/nimbus), which Appendix A.1 links. The paper releases no data of its own. Every dataset is public. Funding: a MathWorks Graduate Research Fellowship for Iyer. For Chandra, the Department of Atomic Energy, Government of India (Project No. RTI4001), the Murty Science Fellowship and CALIBER at ICTS-TIFR. The text we read states no use of AI tools.

**Licence.** The paper is under CC BY-NC-SA 4.0. Anyone may quote it with attribution, for non-commercial use. A work that adapts its text or figures must carry the same licence. This repo is under the MIT licence, so this page quotes only short phrases and copies no figure or table.

**Mismatches.** The HTML abstract reads "33 interaction orders". The abstract page and the body give 3, so the HTML has a rendering fault. The issue's text says that the abstract page links no code. The code link is in Appendix A.1.

**Status.** Planned. #8544 would connect two fine-tunes of Qwen2.5-0.5B with the paper's method and run the keep test along the curve. No code, skill or protocol here depends on the paper now.

**Read.** On 2026-12-03 a `web-fetch` subagent (Claude Opus 5.5) read the arXiv abstract page and the HTML full text, in two parts. We have in the source's own text the abstract, Sections 1 to 4, the acknowledgements, the references and the first sentence of Appendix A.1. The PDF was over the fetch's size limit, so we did not read it. We did not see the figures as images, only their captions. We did not see the supplement, which holds the extra baselines and the sensitivity analysis. Appendix A.1's table of hyperparameters did not render in the HTML. We did not open the code.

## Summary

**Claim.** A smooth, low-loss surface in weight space can join $N$ specialist models, each trained on its own task. Its interior points do all $N$ tasks. The surface needs corrections of at most 3 interaction orders. Ensembles of models sampled from it have lower NLL than matched baselines, with comparable calibration. Under input and weight noise they lose less.

**Method.**

- **The map.** Nimbus maps the $(N-1)$-simplex into weight space. Each vertex is one specialist, kept frozen. A point is the linear mix $\sum_i w_i \theta_i$ plus correction terms on the simplex's faces.
- **The parameterisation.** The base is an $N$-variate Bézier surface. The authors drop self-interaction terms, and share one correction tensor among all faces of one order $r$. Its parameter count is then of order $|\theta| \cdot |D|$, with no dependence on $N$ or on the Bézier degree.
- **The 3 orders.** For $N$ vertices the orders are $D = \{2, N-1, N\}$, so $|D| \le 3$. Each order has a learnable scalar gate, applied as $e^{g_r}$.
- **Training.** Phase 1 fits the corrections from low order to high. Each step samples faces and mixing weights from Dirichlet draws. The loss is cross-entropy on the face's tasks plus a KL to each vertex model on that model's own data. Phase 2 freezes the corrections and fits only the gates.
- **Models and tasks.** ConvNeXt from random starts on CIFAR-100, split into $N \in \{3, 5, 7, 10\}$ tasks of 10 classes. CLIP ViT-B/32 with LoRA of rank 64 on the 8 vision tasks of task arithmetic, from one pre-trained start. A nanoGPT from random starts on 7 text domains, with a shared 2,048-token vocabulary.
- **Baselines.** The main baselines match compute and parameters: an ensemble of $|D|$ jointly trained models, and an ensemble of $|D| + N$. On ConvNeXt, also one joint model with twice the compute and parameters. Linear interpolation, ASAM, SWA, PCGrad, Fisher merging, TIES and task arithmetic are in the supplement.
- **Measures.** Multi-task NLL along rays in the simplex, NLL and calibration error (ECE) of ensembles, and NLL under input noise and under Gaussian weight noise.
- **Compute.** One RTX 4090, about 10 to 12 hours for all experiments.

**Findings, as the source reports them.** The text has few numbers. Most results are in figures that we did not see.

| Setting | Result |
| --- | --- |
| ConvNeXt, $N = 3$, multi-task NLL along a ray (Section 3.2, Fig. 3b) | About 10.0 near one specialist, chance about 3.4. About 1.0 half-way along Nimbus's surface. Linear averaging reaches about 4.0 near the centre |
| ConvNeXt, $N = 4$ (Fig. 3d caption) | Chance NLL about 3.7 |
| Ensembles, ConvNeXt ($N = 7$), ViT-B/32 ($N = 8$), nanoGPT ($N = 7$) (Section 3.3) | Nimbus has "lower NLL on every task", and is "comparably well-calibrated" |
| Input noise, vision (Fig. 6) | Nimbus "degrades more gracefully", with the largest gaps in NLL and ECE |
| Input noise, nanoGPT (Fig. 6) | Comparable to or better than the baselines, with better calibration |
| Weight noise, ConvNeXt and nanoGPT (Fig. 7) | Nimbus "degrades significantly more gracefully", and is better than ASAM |
| Weight noise, ViT-B/32 (Fig. 7) | Comparable to or better than the baselines |

## Where the claims go beyond the evidence

- **Few numbers, and no intervals.** The text gives no seeds, no error bars and no tests. The NLL values above come from the text's description of one figure.
- **The best baselines are in the supplement.** The claim that Nimbus beats TIES, task arithmetic and Fisher merging "substantially" rests on the supplement, which we did not read.
- **"Independently initialised" holds for two of three settings.** The ViT specialists are LoRA fine-tunes of one CLIP model. The authors say so, and note that their linear sum is then close to a good start.
- **The main baseline is an ensemble, not a merge.** The authors compare Nimbus at equal compute with ensembles of jointly trained models. The usual merge methods appear only in the supplement.
- **"Weight-flat" is a perturbation curve, not a measure of curvature.** The text gives no Hessian or sharpness value. The weight noise is Gaussian, relative to the whole model's norm, with no other null direction.
- **The scale is small.** The largest model is ViT-B/32. The language models are small nanoGPTs on a 2,048-token vocabulary.

The authors state two limits themselves: they have not tested a cross-modal setting, and they have no theory of when such a surface exists.

## Use in this repo

- **The paper looks at no units.** It names "neuron asymmetries" as the reason a linear mix fails, and measures nothing inside the models. It does no permutation alignment, and calls feature-matching merges such as ZipIt! too narrow. So it predicts nothing about a VERIFIED pole along the surface.
- **The repo's evidence for the straight line is negative.** In [`papers/weight-average-keep/`](../../papers/weight-average-keep/README.md), Qwen2.5-1.5B keeps 80 of its 80 explanations on the base model. Explanations fail a few at a time along $\theta_0 + \alpha \Delta$. The average ($\alpha = 0.5$) keeps 73, and the instruct model keeps 69. The average brings back 5 of the 11 explanations that the full tuning breaks (McNemar $p$ = 0.22). So the straight line keeps neither the units nor all of the base model's explanations.
- **A curve could differ from the line.** Nimbus adds learned corrections to the linear mix, and its KL term asks each point to match each specialist on that specialist's data. That is an output-level keep test, like the KL in [`tangent-space-task-arithmetic.md`](tangent-space-task-arithmetic.md). It does not guard units. The interference report found that instruction tuning flips 8 of 59 VERIFIED poles above both noise floors, with a token KL of only 0.0377 nats ([`docs/analyses/interference.md`](../analyses/interference.md)). So a low KL along a curve does not show that the poles keep.
- **The pretrained setting is the one that applies here.** The registry's poles are in pretrained models. Only the ViT setting, LoRA specialists from one start, is like a pair of fine-tunes of a configured model. In that setting, neuron $i$ is the same unit at every point, as [`base-instruct.md`](../analyses/base-instruct.md) assumes. From random starts, it is not, and the keep test has no meaning.
- **How Nimbus compares with the merge pages.** Task arithmetic, TIES and model soups give one point, a fixed rule on the task vectors ([`task-arithmetic.md`](task-arithmetic.md), [`ties-merging.md`](ties-merging.md), [`model-soups.md`](model-soups.md)). Nimbus trains a surface, on data from every task. It is a learned merge, nearer to multi-task training than to a merge with no data. Its low-order result says that the interference between tasks needs few shared corrections. It does not say where in the model that interference is.
- **Weight-flatness does not make single-unit edits safe to read.** The flatness here is under Gaussian noise across all weights, relative to the whole model's norm. A pole's ablation or steering is a large change in one direction. The repo's random changes of matched norm already show that norm alone does not set the effect. On Qwen2.5-0.5B the random change moved activations more than the tuning did, and on Qwen2.5-1.5B less ([`papers/random-change-keep/`](../../papers/random-change-keep/README.md)). A flat region under isotropic noise therefore says little about one unit's causal effect.
- **Mode connectivity is the base of the paper.** The repo has no page on it. The paper builds on the Bézier curves of Garipov et al. (2018), and on the low-loss paths of Draxler et al. (2018). #8545 and #8546 hold their reviews.
- **Related to #6891.** The protected fine-tune asks whether a fine-tune can keep the VERIFIED poles if it projects its updates off their activation gradients. Nimbus's KL term could take such a pole term too. #8544 records this as an option, not as its main arm.
- **Follow-up issue.** #8544: fine-tune Qwen2.5-0.5B on SST-2 and on GSM8K from one base, with LoRA. Join them with a Nimbus curve ($N = 2$, so $D = \{2\}$). Run the keep test at points along the curve, against the straight line and a random change of the same norm.
