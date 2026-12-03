# Similarity of Neural Network Representations Revisited

**Citation.** Simon Kornblith, Mohammad Norouzi, Honglak Lee and Geoffrey Hinton (Google Brain). "Similarity of Neural Network Representations Revisited". *Proceedings of the 36th International Conference on Machine Learning* (ICML 2019), Long Beach, California, PMLR 97. arXiv:1905.00414, version v4, 19 July 2019 (v1 1 May 2019). [Paper](https://arxiv.org/abs/1905.00414). The paper links no code or data. It states no funding.

**Status.** Used. `scripts/base_instruct_cka.py` computes the paper's linear CKA between a base model and its instruct model, layer by layer (`docs/analyses/base-instruct.md`, #5127). The sister search and the shared concept map do not use CKA. #8874 would use it to check the sister layer map.

**Read.** On 2026-12-03, for this page's author, a model (Claude Opus 5.5). We read the PDF of v4 as text: the abstract, sections 1 to 7, and the appendix headings. We read Tables 1, 2 and F.1 in the arXiv HTML, because the PDF's text mixed up their columns. We read Appendix F.1 and the start of F.3 in full. We did not see the figures, which are images. We did not read the proofs in Appendices A to D line by line.

## Summary

**Claim.** A similarity index for neural network representations should be invariant to orthogonal transformation and isotropic scaling, but not to any invertible linear transformation. Centered kernel alignment (CKA) meets this. Unlike CCA, it finds the matching layers of networks trained from different initializations.

**Method.**

- **The argument.** Take an index invariant to invertible linear transformation. It gives the same value for any representations as wide as the number of examples (Theorem 1). Such an index also ignores the scale of directions, which is consistent across networks.
- **The index.** Compare the example-by-example similarity matrices of two layers. With a linear kernel, CKA is ‖YᵀX‖²_F / (‖XᵀX‖_F ‖YᵀY‖_F) on centred activations. The RBF kernel version sets σ as a fraction of the median distance between examples.
- **Relations.** Linear CKA is like CCA, but it weights each pair of eigenvectors by their eigenvalues, the variance that each explains (Equation 14).
- **Sanity check.** For 10 networks of one architecture trained from different initializations, find each layer's most similar layer in each other network. Count how often it is the matching layer.
- **Models and data.** CNNs on CIFAR-10 and CIFAR-100 (a 10-layer "Tiny-10" CNN, deeper plain CNNs, ResNets, wider CNNs). 12-sublayer Transformer encoders trained on WMT18 English to German, read on 75,804 tokens of newstest2013.
- **Baselines.** CCA (two summaries), SVCCA, PWCCA, linear regression and linear HSIC. Untrained networks for the cross-dataset test.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Matching layers, 10 Tiny-10 CNNs, CIFAR-10 | Linear CKA 99.3%. RBF CKA 99.1% (σ 0.4 of the median) and 99.3% (0.8). Linear regression 45.4%. Linear HSIC 22.2%. SVCCA 9.9% and 15.1%. PWCCA 11.1%. CCA 1.4% and 10.6% |
| Matching sublayers, 10 Transformer encoders, after the residual | Linear CKA 73.6%. RBF CKA 98.1% (σ 0.4). CCA (R²) 95.2%. Linear regression 36.9% |
| Same, after the channel-wise scale | Linear CKA 95.6%. RBF CKA 96.5% (σ 0.4). CCA 85.3% and 87.8% |
| Deeper plain CNNs | At 8× depth, CKA shows that more than half of the network is very similar to the last layer. Accuracy falls to 91.9% from 95.0% at 2× |
| Width | As width grows, CKA approaches 1, and early layers saturate first |
| CIFAR-10 against CIFAR-100 networks | Early layers are similar. Similarity with untrained networks "is much lower" |
| Shared subspace, penultimate layer | Its dimension is about 10, the number of CIFAR-10 classes |

The authors say that "RBF and linear kernels give similar results across most experiments", so they report linear CKA unless they say otherwise. They test significance with a jackknife z-test (p < 0.05) in Tables 2 and F.1.

## Where the claims go beyond the evidence

**The sanity check is mostly on CNNs.** The headline 99.3% is on one small CNN. On Transformer encoders, the authors write that "all similarity indexes achieve non-trivial accuracy". There linear CKA is not the best at every site. After the residual it matches 73.6% of sublayers, against 95.2% for CCA.

**Matching layers is a weak test of similarity.** The check asks only which layer is most similar. It doesn't test whether a CKA of 0.6 means more shared structure than a CKA of 0.4. The paper gives no null for the value itself, apart from untrained networks in one figure.

**Large components dominate.** Equation 14 shows that linear CKA weights each direction by its variance. The authors argue for this, but it means that a few high-variance directions can set the value. The paper does not test models with outlier activations.

**No code.** The paper gives formulas, not code, and no released networks. A reader must retrain the networks to repeat the tables.

**The authors name open questions.** They leave other kernels and other weightings of Equation 14 to future work.

## Use in this repo

**The base-against-instruct analysis uses linear CKA, with a null.** `scripts/base_instruct_cka.py` computes linear CKA, raw and standardised, between Qwen2.5-0.5B and its instruct model. It adds a random-weights null that the paper lacks. Standardised CKA is 0.967 to 0.997 in every layer, against a null of at most 0.260 (`docs/analyses/base-instruct.md`).

**The repo met the large-component problem.** At L2, L3 and L21, raw CKA is 0.171, 0.033 and 0.695, while the layers' poles correlate at 0.975 or more. Standardised CKA there is 0.988, 0.983 and 0.986. A few neurons with very large activations dominate raw CKA. That follows from the paper's Equation 14, which weights directions by variance. The paper does not warn of it, so reporting both forms, as the script does, is the right choice.

**CKA can't find sister neurons, and should not.** CKA is invariant to rotation, so it can't tell which neuron in a layer matches which. The sister search needs the opposite. It correlates each pole with each pole of the other model. Then it compares the best match with a Haar-random rotation of that layer (`docs/PROTOCOL.md` §4, *Sister neurons*). A sister must beat every rotated direction. That test asks whether the neuron basis matters. A rotation-invariant index can't ask it.

**The shared concept map is not a CKA question.** `papers/shared-concept-space/` places poles by the meaning of the text they fire on, not by their activations. So CKA does not bear on it directly.

**CKA could check the sister layer map.** `docs/analyses/layer-depth.md` finds each layer's counterpart from its sisters. Between Pythia-70m and the Qwen models, only 1 of 6 layers lands within one layer of the relative-depth prediction. The paper's layer-matching check is an independent way to find counterparts, and it uses every neuron, not a few hundred poles. #8874 asks for it, with a null and with RBF CKA, since linear CKA was weaker on Transformers.

**The *Plato's Key* concern does not apply to the sister search.** `docs/literature/platos-key.md` cites this paper for geometric similarity, and finds that such a score chose layers that transfer facts poorly. The sister search chooses no layer by similarity, as that page says. #8874 would use CKA as a check beside the sisters, not as the way to choose a layer.
