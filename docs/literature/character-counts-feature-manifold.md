# What does it take to find a feature manifold?

**Citation.** Eric J. Michaud (Simplex, Astera Institute, UC Berkeley), Kyle J. Ray (Simplex, Astera Institute), Marmik Chaudhari (UC Berkeley) and Adam Shai (Simplex, Astera Institute). "What does it take to find a feature manifold?". The issue adds the subtitle "Character counts in Gemma-2-9B". It is a web post dated 2 December 2026, about 29,600 words, with no arXiv version and no venue. The page is at [simplex.pub/character-counts](https://simplex.pub/character-counts/). Its BibTeX gives the canonical URL as `belief-updates.pub/character-counts`, with the journal "Belief Updates (Simplex Blog)". The two addresses name one post. Code: [simplex-safety/character-counts](https://github.com/simplex-safety/character-counts). The post states no licence. This review did not open the repository. Disclosure: the post says Claude wrote the vast majority of the code for the experiments and figures, and some appendix sections were AI-drafted. The authors take responsibility for all content.

**Status.** Planned. The post's recipe could sharpen the multi-dimensional feature check (`openinterpretability/harness/scoring/manifold.py`, #3819). Its co-activation grouping bears on partner poles and on the concept map. Follow-up issues are named in *Use in this repo*.

**Read.** On 2026-12-03 a `web-fetch` subagent (Claude) read the post. It returned the abstract, introduction, background, the start of section 3, the author contributions, the BibTeX and appendices A.1 to A.5 verbatim. Sections 3.4 to 5, the related work, the discussion and the end of the appendix came back only as a summary. Every statement here about those parts comes from that summary. The reference list did not arrive, so the reference titles below come from citation keys and nobody has checked them. This review saw no figures.

## Summary

**Claim.** The "character count" manifold is a curve in the residual stream that tracks the position in a line. Gurnee et al. (2025) found it in Claude 3.5 Haiku. It also exists in Gemma-2-9B. A few tens of SAE latents tile it, and a graph of latent co-activations can find them without labels. On hexadecimal text the model also holds the count modulo 8, 4 and 2 in separate planes.

**Method.**

- **Model and data.** Gemma-2-9B in bf16, layer 11 for the SAE work, layers 6 to 36 for ablations. Gemma Scope JumpReLU SAEs with 16k latents. Project Gutenberg paragraphs wrapped to widths 20 to 160, then hex and digit strings of fixed width. About 10^9 Pile tokens for co-activation statistics.
- **The manifold.** Mean residual vector per character count, then PCA. The spiral appears only in layers 11 to 14.
- **Tiling.** Three filters rank latents (firing frequency, decoder projection on the centroid subspace, mutual information). Their intersection gives 20 latents.
- **Unlabelled search.** Leiden communities on a co-activation graph, with five edge weights, following Bhalla et al. The score is the best IoU with the 20 reference latents.
- **Causal test.** Reset the plane components to their mean at every token in layers 6 to 36, after removing the prose subspace.

**Findings, as the source reports them** (numbers from verbatim text).

| Setting | Result |
| --- | --- |
| Latents that tile the prose manifold, layer 11, 16k SAE, L0 118 | 20 |
| SAE with L0 10 | almost no selected latent fires at counts of about 20 to 40 |
| Best community IoU, mean-field Ising weight, 3M edges | 0.70, other weights 0.49 to 0.54 |
| Same, 100k edges | Jaccard 0.63, mean-field Ising 0.18 |
| Released estimator of Bhalla et al. | 0.52 at α = 0.01, and 0.68 at α = 100. The authors call 0.68 optimistic, because they tuned α on this benchmark |
| Variance of activations in the community's decoder span | 1.6% |
| Periodic planes, layer 11 on | each plane holds under 4% overlap with the prose subspace and under 1% of the prose centroids' variance |
| Variable-width hex, both planes ablated | the rise in newline log-odds falls from about 2.5 to about 0.1 |
| Fixed 48-character hex lines, planes ablated | P(newline) falls from about 0.99 to 0.84, to 0.72 with no prose projection, and to 0.07 when the top 10 hex PCs are ablated |
| Other count-dependent 12-dimension subspaces, same test | 0.50 to 0.53 |

The summary also reports that periodicity is weak across models. Gemma-2-9B shows period 8. Gemma-4-31B shows 8, 4 and 2. Qwen3-8B shows only 4 and 2. That body text was not verbatim.

## Where the claims go beyond the evidence

- **The fixed-width effect may not be specific.** Other count-dependent subspaces cut newline probability about as much (0.50 to 0.53 against 0.49). The authors say so. The sharp result holds only for variable-width hex.
- **The best IoU is tuned.** 0.70 and 0.68 come from choices made against the same reference set. The authors flag the second. The first changes from 0.70 to 0.18 when the edge budget falls from 3M to 100k.
- **The reference set is itself a method output.** The 20 latents come from filters that use the manifold. The search is then scored against them. A latent that always fires with the manifold could be missed by the mutual-information filter, which the authors note.
- **One model, one SAE size.** The SAE range is narrow. The tiling changes with sparsity, and the post shows no single best L0.
- **No intervals.** The Leiden runs use three seeds with a shaded range. This review saw no confidence interval or test elsewhere.
- **Code written by an AI.** The authors disclose it. Their statement that they take responsibility is the only check named.

## Use in this repo

- **A pole may be one tile.** The post's unit is a curve that about 20 latents tile, not one direction. A neuron pole could be one tile of such a curve. Its explanation could then be right for the tile and still miss the variable. `neuron-basis-objections.md` argues for the neuron as the unit, `universal-neurons.md` finds position and count neurons, and `biology-of-a-large-language-model.md` has features that spread over many units. None tests whether a pole is a tile. This page does not settle it.
- **The manifold check could use the recipe.** `harness/scoring/manifold.py` asks whether a pole and its partners form one multi-dimensional feature, scored as in Engels et al. (2024). The post's steps are centroids per value of a known variable, PCA, Fourier power, and a plane-ablation test. #3819 would show the check on experiment pages. This review opens an issue for a count test of the check (below).
- **No count pole is known to be VERIFIED.** This review did not search the registry for poles on line length, list index or token position. An issue asks for that search.
- **Co-activation grouping matches partner poles and the concept map.** The Leiden regions of `papers/shared-concept-space/README.md` group poles in a similar way. The post's IoU against a reference set is a benchmark that a grouping of poles could use. An issue asks whether a known reference group exists in our data.
- **Qwen2.5.** Qwen3-8B shows periods 4 and 2 in the summary. Whether Qwen2.5 MLP poles carry them is open. A cheap first check is the centroid PCA of the residual on the post's hex text with a Qwen2.5 model. No run is made here.
- **Missing pages.** Gurnee et al. (2025) and Bhalla et al. (2026) have no page. Engels et al. (2024) has no page either, though `harness/scoring/manifold.py` cites it. Issues ask for all three.
