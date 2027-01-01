# Do Sparse Autoencoders Capture Concept Manifolds?

**Citation.** Usha Bhalla, Thomas Fel, Can Rager, Sheridan Feucht, Tal Haklay, Daniel Wurgaft and Siddharth Boppana. Then Matthew Kowal, Vasudev Shyam, Owen Lewis, Thomas McGrath, Jack Merullo, Atticus Geiger and Ekdeep Singh Lubana. "Do Sparse Autoencoders Capture Concept Manifolds?". [arXiv:2604.28119](https://arxiv.org/abs/2604.28119) v1, 30 April 2026, CC BY 4.0. Preprint, no venue given. The affiliation text names Harvard University, Northeastern University, Technion and Stanford University. The author list also carries a Goodfire logo. Bhalla and Fel are equal first authors. Code: [goodfire-ai/sae-manifold](https://github.com/goodfire-ai/sae-manifold), MIT licence. The README says it releases two of the paper's evaluations: subspace capture and unsupervised clustering. This review found no funding or AI-use statement.

Issue #8513 gave the title as "Sparse autoencoder latents and Ising-coupling communities". That was a guess from a citation key. Michaud et al. (2026) cite this paper as `bhalla2026sparse` ([page](character-counts-feature-manifold.md)). The match rests on the method: pseudolikelihood fitting, EBIC with γ = 0.5 and Louvain, which both texts state. This review did not see Michaud et al.'s reference list. They also cite a separate Bhalla blog post, `bhalla2026sparseblog`, which this review did not find.

**Status.** Planned. The paper's comparison of co-activation measures bears on the co-activation clustering of neuron poles in #8494. A comment on that issue proposes an Ising-coupling arm. The paper's units are SAE latents, so no code here depends on it.

**Read.** On 2026-12-03 a `web-fetch` subagent (Claude) read the arXiv HTML of v1. It returned the abstract, sections 1 to 7 and appendices A to G as the source's text, and it quoted short passages. Long passages, such as the full abstract, came back only as a paraphrase. It read the code repository's README but not its Python files. This review saw no figures and no PDF. The HTML reference list was empty.

## Summary

**Claim.** Many concepts lie on low-dimensional manifolds, not on single directions. An SAE can capture such a manifold globally, with a small group of atoms that spans it. Or it can capture it locally, with atoms that each tile one region. In practice SAEs often mix the two. The paper calls this fragmented regime "dilution". This motivates searches for coherent groups of atoms "rather than isolated directions".

**Method.**

- **Theory.** If decoder rows specialise to values of a concept, features can tile a manifold, and the SAE still meets its architectural constraints.
- **Synthetic benchmark.** 48 manifold instances (8 types × 6 variants), a dictionary of 512 atoms, d = 128 and expansion 4. It uses 2,000,000 training samples, and 1,000,000 evaluation samples at L0 = 4 with a separate seed.
- **Language model.** Llama-3.1-8B, residual stream at layer 19, d = 4096. Five SAE types: standard (ℓ1), JumpReLU, TopK, BatchTopK and Matryoshka. Expansion 8 or 16 and k of 64, 128 or 256. Each trains on 500M tokens of the Pile. The paper analyses only SAEs with variance explained above 0.85. Manifolds include colours, days and temperature, with 20 to 48 items each.
- **Ising model.** The paper binarises the codes and fits them with p(s) ∝ exp(Σ J_ij s_i s_j + Σ h_i s_i). The fit maximises the pseudolikelihood with L-BFGS, with J kept symmetric. EBIC with γ = 0.5 sets the regularisation, after the IsingFit procedure.
- **Communities.** Louvain on |J|. The pipeline keeps a community when its code vectors show a sharp gap in the PCA spectrum.
- **Affinity comparison.** Five measures on the top three supervised features of each of three manifolds: decoder cosine, conditional co-activation, Pearson correlation, PMI and Ising couplings.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Synthetic, capture against sparsity | "Subspace capture has a sparsity sweet-spot." The figure caption puts the peak near k = 4 |
| Llama-3.1-8B, variance explained against the number of restricted features | "plateaus at a support size well beyond each manifold" dimension. "SAEs do not achieve compact capture" |
| Affinity measures on three manifolds | "Ising couplings and conditional co-activation yield the cleanest separation". This review takes it from a figure, with no number |
| Ising pipeline, BatchTopK ×8, k = 64 | recovers known manifolds such as temperature, colours and political bias. Shown as a figure, with no number |
| Best SAE in the variance table | e.g. BatchTopK ×8, k = 256, 32,768 latents: 0.883 |

The paper gives almost no other numbers. Its results are plots.

## Where the claims go beyond the evidence

- **The recovery is qualitative.** The Ising pipeline "recovers known manifolds" in a figure. The text gives no precision, recall or overlap with a reference set. Michaud et al. (2026) later scored the released code at IoU 0.52 to 0.68 on one manifold, with α tuned on that benchmark.
- **The affinity comparison is small.** The paper compares five measures by eye, on three features for each of three manifolds. Two measures, Ising couplings and conditional co-activation, come out equally clean. So the comparison doesn't show that the Ising model adds anything.
- **No null.** The text describes no random-direction or shuffled-code baseline for the community search. The README says the code draws PCA and random baselines for the capture curves, which this review did not check.
- **One model, one layer.** All language-model results come from Llama-3.1-8B at layer 19.
- **No intervals.** The paper names one seed, for the synthetic evaluation set. It reports no intervals or corrections.
- **The method differs between the paper and the code.** The paper describes pseudolikelihood with EBIC and Louvain. Michaud et al. report that the released code fits ℓ1 logistic regressions with an α and uses Leiden. The repository README lists `--method leiden` and an `--alpha` option. This review did not read the code.

The authors state the main limit themselves. In section 5 they write that post-hoc recovery "is possible but unreliable", and that it "should be read as a workaround, not a solution".

## Use in this repo

- **The units differ.** The paper studies SAE atoms, which training makes sparse and one-dimensional. Our units are native MLP neuron poles. The tiling argument may still apply: a pole may be one tile of a curve that many poles cover. `character-counts-feature-manifold.md` raises the same point, and #8516 asks for a test.
- **Partner poles already use conditional co-activation.** The scan ranks partner poles by co-activation lift, P(partner | target) ÷ P(partner), with a Wilson lower bound (`docs/PROTOCOL.md`, covariance with other neurons). This is the paper's conditional co-activation measure, which tied with the Ising couplings. The paper gives no reason to replace it.
- **Co-activation clusters of poles could test the Ising couplings.** #8465 clustered poles by co-activation and found 0 of 27 clusters with a clear code, as the shuffled-code null did (`changelog.d/8465.added.md`). #8494 repeats it. Couplings remove co-activations that a third pole explains, which raw co-activation keeps. A comment on #8494 proposes them as one more arm, against the same null.
- **The concept map is a different graph.** Issue #8513 says the work bears on the concept map's Leiden regions. That map clusters text embeddings of the poles' top examples, not co-activations (`papers/shared-concept-space/README.md`). The paper's method does not apply to it.
- **The multi-dimensional feature check.** `harness/scoring/manifold.py` tests whether a pole and its partners form one curve, with a score after Engels et al. (2024) and a shuffle null. The paper's PCA-gap test for a community is close to that check. It adds nothing that the check lacks.
