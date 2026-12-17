# Evaluating Sparse Autoencoders for Monosemantic Representation

**Citation.** Moghis Fereidouni, Muhammad Umair Haider, Peizhong Ju and A.B. Siddique, all at the University of Kentucky. "Evaluating Sparse Autoencoders for Monosemantic Representation". Findings of the Association for Computational Linguistics: EACL 2026, pages 5969–5984, [doi:10.18653/v1/2026.findings-eacl.313](https://aclanthology.org/2026.findings-eacl.313). Preprint: [arXiv:2508.15094](https://arxiv.org/abs/2508.15094), v1 of 20 August 2025 and v2 of 16 October 2025. Code: [MultifacetedNLP/SAEMonosemanticity](https://github.com/MultifacetedNLP/SAEMonosemanticity), named only in the ACL version. The data are public datasets. The ACL version names NSF grant IIS-2401685. The paper gives no disclosure of AI assistants, and that question of its Responsible NLP checklist is blank.

The versions differ a lot. v1 uses IMDB and SST-2 in place of POS and NER, and only Gemma-2-2B. It takes the top 50 neurons in place of 80, and its numbers differ. v1 says that more SAE sparsity often impairs separability. Appendix G of the ACL version says that lower ℓ0 gives higher separability. Only v1 names the layer (layer 25). The venue year is 2026, and the arXiv versions are from 2025.

**Status.** Not applicable. The paper's dense units are residual-stream coordinates, and the registry audits MLP neuron poles. The residual stream has no privileged basis, so the result does not test the registry's neuron-basis claim.

**Read.** On 2026-12-17 a subagent (Claude Opus 5.5) read the source for this page. It downloaded the ACL PDF and the arXiv v1 and v2 HTML, and converted them to text. We have every section of the ACL version in the source's own words. That includes Sections 1 to 7, Appendices A to H, every table cell and the checklist. We did not see the figures as images. So we have no bar heights of Figures 1 and 6, and no scatter points of Figures 3, 4 and 7. We did not read the code or the video.

## Summary

**Claim.** SAE latents separate concepts better than the dense units of the base model. A unit is monosemantic when its activation distributions differ across concepts, not only when it fires for one concept. A new erasure method, APP, uses these distributions and removes a concept with the smallest increase in perplexity.

**Method.**

- **Models and units.** Gemma-2-2B with Gemma Scope JumpReLU SAEs, at width 16k (ℓ0 116 and 285) and 65k (ℓ0 93 and 197). DeepSeek-R1-Distill-Llama-8B with a Llama Scope SAE, which was trained on Llama-3.1-8B. The paper gives no width or ℓ0 for that SAE.
- **Where the units sit.** A dense "neuron" is one coordinate of the hidden state "after the MLP and residual addition in the final transformer block", before the LM head. The SAE units are the latents after the SAE's nonlinearity.
- **Data.** Five labelled datasets: POS (4 classes), AG News (4), Emotions (6), DBpedia (14) and NER (7). Each has 16,000 to 120,000 training examples.
- **Overlap.** For each concept, take the top 80 units by mean activation. The overlap is the intersection over union of these sets across concepts.
- **Separability.** For unit j and concepts c₁ … c_k, D_JS is the square root of the Jensen–Shannon divergence of the k activation distributions, divided by √log₂ k. A unit that fires for one concept only gets D_JS = 1 by rule. The layer score S is the mean of D_JS over all d units.
- **Erasure.** APP scales an activation x by 1 − π, where π is the posterior of the target concept at x. It acts only inside μ ± 2.5σ of that concept. The densities come from a 2,048-bin histogram. The comparisons are AURA, Range Masking, Adaptive Dampening and Full Masking. ΔAcc and ΔConf are the drop on the target concept less the mean drop on the other concepts. DPPL is the increase in perplexity.
- **Baselines.** The dense base model and the four erasure methods. There is no random unit, random direction, shuffled label or untrained model.

**Findings, as the source reports them.** All numbers are from the verbatim text and tables of the ACL version.

| Setting | Result |
| --- | --- |
| S, Gemma base, in the order POS, AG News, Emotions, DBpedia, NER (Table 1) | 0.343, 0.366, 0.322, 0.405, 0.308 |
| S, Gemma SAE 16k, ℓ0 116 (Table 1) | 0.539, 0.650, 0.431, 0.621, 0.581 |
| S, Gemma SAE 65k, ℓ0 93 (Table 1) | 0.600, 0.709, 0.446, 0.680, 0.621 |
| S, DeepSeek base / SAE (Table 1) | 0.367 / 0.597, 0.366 / 0.698, 0.291 / 0.643, 0.436 / 0.718, 0.325 / 0.698 |
| Top-80 overlap, POS (Section 3.1) | About 38% in the base model, about 18% in the 16k SAE |
| Top-80 overlap, DBpedia, base (Section 3.1) | Nearly 9% of salient units shared across all 14 concepts |
| Top-p overlap at p = 0.9, base / 16k / 65k (Table 7) | DBpedia 20.97% / 1.44% / 1.25%. POS 51.99% / 26.17% / 17.42% |
| SAE erasure better than base, of 40 comparisons (Table 2) | APP 38, AURA 40, Full Masking 19 |
| APP's DPPL, Gemma (Section 4.4) | Smallest in all 25 experiments |
| S against ΔAcc, partial methods averaged (Figure 3) | r = 0.771, p < 0.001 |
| S against ΔAcc, Full Masking (Figure 4) | r = 0.657, p < 0.001 |

## Where the claims go beyond the evidence

- **The dense units are not neurons.** The base arm reads residual-stream coordinates of the last block. These coordinates have no activation function to give them a privileged basis. So "SAEs are more monosemantic than neurons" compares SAE latents with an arbitrary basis, not with MLP neurons.
- **No null for S.** The paper does not compare S with a random rotation, shuffled labels or an untrained model. So the base-to-SAE gap has no scale.
- **The D_JS = 1 rule favours sparse units.** A latent that fires for one concept scores 1, and S is a plain mean over all units. The paper does not say how it scores latents that never fire. A sparse dictionary has many such units, so the rule can raise S with no change in meaning. The ACL Appendix G finds higher S at lower ℓ0, which agrees with this effect.
- **The density estimate for S is not given.** The paper describes the histogram only for APP. D_JS depends on the binning.
- **One run and no intervals.** All erasure results are "a single representative run". The paper gives no intervals, no tests on S or on the erasure differences, and no correction. The counts such as 38 of 40 are raw wins.
- **The correlation pools unlike points.** The r values pool both models, dense and SAE units and five datasets. The paper does not state the number of points. A model or dataset effect alone can make such a correlation.
- **The DeepSeek SAE is off its model.** The Llama Scope SAE was trained on Llama-3.1-8B and read on an R1 distill. The paper does not check the fit, and its SAE DPPLs on DeepSeek are large (up to 30.988).
- **Inconsistencies.** Section 4.4 says APP has the smallest DPPL on DeepSeek on all datasets but one. Appendix A lists two exceptions. The sparsity claim reverses between v1 and the ACL version.

The authors state one limit: the histogram approximation, whose accuracy and cost both grow with the bins. Appendix E says that the top-80 analysis "considers only a narrow slice of the activation space". The ACL version releases the code.

## Use in this repo

- **The units do not match the registry's.** The registry audits MLP neuron poles, which follow an activation function. The paper's base units are residual-stream coordinates. [`docs/dictionaries.md`](../dictionaries.md) lists Gemma Scope residual SAEs (`gemma-scope-2b-res-saes`), but the registry compares them with latents, not with residual coordinates.
- **The repo already has the null that the paper lacks.** [`docs/analyses/null-calibration.md`](../analyses/null-calibration.md) audits native Qwen2.5-0.5B units against a random rotation of the same layer. 18 of 30 native units were VERIFIED against 1 of 30 rotated units (sign test, p = 1.5 × 10⁻⁵). A residual coordinate is close to a rotated unit in this sense. So a low S for it is what the registry would expect.
- **The registry's comparison of latents and poles has other terms.** [`docs/analyses/transcoder-baseline.md`](../analyses/transcoder-baseline.md) found 37 of 40 GPT-2 transcoder latents VERIFIED against 20 of 40 positive poles. [`papers/native-vs-learned`](../../papers/native-vs-learned/README.md) then shows that at 40 audits, the poles explain about ten times as much of the MLP output. The paper's direction agrees with the per-unit result. Its units and its measure differ, so its numbers cannot go on this scale.
- **One idea carries over.** A per-unit score over labelled concepts is a cheap observational check of a pole. If the repo uses one, it needs a rotated-basis null, and it must not give a fixed score to units that fire on one concept. No open issue asks for such a score, so this page opens none.
