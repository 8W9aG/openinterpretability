# Reconstruct What Matters: Representation Cleaning for Sparse Autoencoders

**Citation.** Robin Hesse and Amin Parchami-Araghi (equal contributions), Umut Kaan Kavaklı and Bernt Schiele. Max Planck Institute for Informatics, Saarland Informatics Campus. *Reconstruct What Matters: Representation Cleaning for Sparse Autoencoders*. [arXiv:2612.35258v1](https://arxiv.org/abs/2612.35258v1), 21 December 2026. Preprint, no venue given. We found no project code or data link, funding statement or disclosure of writing tools.

**Status.** Not applicable. The current comparison uses a fixed GPT-2 transcoder. CLEARCUT changes how a dictionary learns from a specific task.

**Read.** On 23 December 2026 a model and its research agent read the abstract and extracted text from the [PDF](https://arxiv.org/pdf/2612.35258v1). We checked the methods, results, limitations and appendix in the authors' words. No section relied on a summary alone. We did not inspect the figure panels or reproduce the runs.

## Summary

**Claim.** A sparse autoencoder (SAE) can preserve more of a classifier's decisions even as it reconstructs less of the original activation. Hesse and colleagues attribute this trade-off to how the SAE spends its limited capacity.

**Method.** CLEAR estimates how much changes in each direction affect the output. It averages the products JᵀJ of downstream Jacobians over a set of examples. It projects the SAE input and reconstruction error onto the leading eigenvectors of this matrix. For a linear classifier these directions can span the row space of its weights. CUT gives each example a weight equal to the fraction of its activation norm that survives projection, raised to a power α.

**Findings, as the source reports them.** The dog study mixes dogs, unrelated images and logos in 10,514 training and 5,300 validation images. Each method has 24 runs across two seeds, two dictionary sizes, two learning rates and three sparsity budgets.

| Setting | Result |
| --- | --- |
| Table 1, ResNet-50, 50 dog breeds, best validation accuracy | The intact classifier scores 89.48%. A standard SAE scores 87.88%, end-to-end training 86.92%, CLEAR 88.88% and CLEARCUT with α = 8 scores 88.64%. |
| Table 1, dog images, standard SAE to CLEAR | R² rises from 0.833 to 0.873 in the classifier's row space. Across the full activation it falls from 0.567 to 0.082. |
| Figure 5, ImageNet, ResNet-50 layer 4, eight active features | CLEAR alone raises accuracy from 64.9% to 73.3%. |
| Section 4.3, FunnyBirds, DINOv2 ViT-B/14, 12 class pairs and ten settings per pair | CLEARCUT finds a detector in 103 of 120 cases. The standard SAE finds none. A detector needs the distinguishing part in at least four of its eight strongest test patches. |
| Section 4.4, LLaVA-OneVision Qwen2-0.5B, 128 features removed, Qwen2.5-7B-Instruct judges captions | Target deletion rises from 83.1% to 84.3% with CLEARCUT. Retention of other objects rises from 61.5% to 66.3%. |

## Where the claims go beyond the evidence

**The bird test supplies the distinction.** CLEARCUT trains separately for each pair with the difference between its two logits. The standard SAE serves all pairs. The 120 cases share data and settings. They do not measure how often a dictionary discovers an unknown distinction on its own.

**Selection favours the best run.** The authors select checkpoints by validation accuracy and report that same score. We found no confidence intervals or correction for multiple comparisons. The dog results give little reason to credit CUT with an accuracy gain over CLEAR alone.

**Sensitivity depends on the sample.** The authors warn that nonlinear effects can escape a local estimate, especially on new data. They also caution that norm retention only approximates semantic relevance. The Gaussian probes estimate sensitivity. The study lacks a random projection control of equal rank.

## Use in this repo

**Keep the sampling question separate.** The [GPT-2 comparison](../analyses/transcoder-baseline.md) verified 37 of 40 active transcoder features and 20 of 40 positive neuron poles. Counting inactive draws changes the first fraction to 37 of 61. Finding one detector anywhere in a dictionary tells us little about a random draw.

**Record what the dictionary learned to preserve.** The [attention head audit](../../.claude/skills/attention-head-audit/SKILL.md) compares units on the same model, layer and corpus. A future comparison with a task-specific SAE would also need to name the output used for training. Report task accuracy, full reconstruction and verification separately. The dog results show why one cannot stand in for another. The paper gives no direct test of native language units and calls for no change to the decision rule.
