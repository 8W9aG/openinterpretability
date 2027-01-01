# Not all language model features are one-dimensionally linear

**Citation.** Joshua Engels (MIT), Eric J. Michaud (MIT and IAIFI), Isaac Liao (MIT), Wes Gurnee (MIT) and Max Tegmark (MIT and IAIFI). "Not All Language Model Features Are One-Dimensionally Linear". [arXiv:2405.14860](https://arxiv.org/abs/2405.14860), version 3 of 27 February 2025, under CC BY 4.0. Version 1 is from 23 May 2024 and version 2 from 8 October 2024. The arXiv comment says "Accepted to ICLR 2025". So the issue's "2024" is the date of version 1, and the venue year is 2025. The [code and data](https://github.com/JoshEngels/MultiDimensionalFeatures) are public. Funding comes from the NSF Graduate Research Fellowship, IAIFI (NSF PHY-2019786), Erik Otto, Jaan Tallinn and the Rothberg Family Fund for Cognitive Science. The paper gives no disclosure of AI tools.

**Status.** Used. The multi-dimensional feature check (`openinterpretability/core/analysis/manifold.py`, `openinterpretability/harness/scoring/manifold.py`, `docs/PROTOCOL.md` §4) cites this paper. It takes the weekday and month circles from it, and its note that the first principal component is often an intensity direction. The check applies the question to one neuron pole and its partner poles, not to clusters of SAE features.

**Read.** On 2026-12-03 a model (Claude) read the source for this page through a web-fetch subagent. It read the abstract page and the version 3 HTML in three passes. It returned these parts in the source's own text: the abstract, sections 1 to 6, the references and appendices A to I. Appendix J (patching), appendix K (explanation via regression) and the last tables came back only as a summary. The subagent quoted at most 125 characters at a time, so most of this page rests on its paraphrase of text it read. It saw no figures, only their captions. It didn't open the PDF, the code repository or OpenReview.

## Summary

**Claim.** Some features in language models are irreducibly multi-dimensional: they can't be split into independent or mixed lower-dimensional features. The days of the week and the months of the year lie on circles. Models use these circles to do modular arithmetic on days and months.

**Method.**

- **Definitions.** A feature is irreducible when no rotation splits it into independent parts. The separability index, a minimum mutual information, measures this. Also, no hyperplane may hold a large share of its points, which the ε-mixture index measures.
- **Search.** Cluster the dictionary elements of a sparse autoencoder by cosine similarity. Reconstruct activations from each cluster alone, and score pairs of its principal components with both indices. GPT-2 small: Bloom's SAEs, about 25,000 layer-7 features, spectral clustering into 1,000 clusters. Mistral 7B: the authors' own SAEs with 65,536 elements on layers 8, 16 and 24, and about 2,700 clusters from layer 8. The authors inspected about 500 and about 2,000 clusters by hand.
- **Tasks.** Prompts such as "Two days from Monday is" (49 weekday prompts) and "Four months from January is" (144 month prompts). The models are GPT-2, Mistral 7B and Llama 3 8B.
- **Intervention.** Fit a circular probe in the top 5 principal components. Replace the circle coordinates with those of another answer, and mean-ablate the rest of the subspace. The measure is the logit difference between the correct token and the target token. The comparisons are patching the 5 components, patching the whole layer, and replacing the layer with its task mean.
- **Toy models.** SAEs trained on synthetic circles in 2 and 10 dimensions.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| GPT-2 small, layer 7 SAE clusters | Circles for days of the week, months and years of the 20th century |
| Mistral 7B, layer 8 SAE clusters | Circles for days and months, with regions for the weekend and for seasons |
| Shape of the circles | The first component is an intensity direction, so the shape is "perhaps best thought of as a cone" |
| Accuracy, weekdays (49 prompts) | Llama 3 8B 29, Mistral 7B 31, GPT-2 8 |
| Accuracy, months (144 prompts) | Llama 3 8B 143, Mistral 7B 125, GPT-2 10 |
| Circular intervention, Mistral 7B | "almost reaches the upper bound performance of patching the entire layer" (figure 6 caption) |
| Toy SAE on two synthetic circles | Recovers them almost exactly |

## Where the claims go beyond the evidence

**Few features for a general title.** The search finds the weekday, month and year circles. Appendix F.2 says that the authors "did not find other obviously interesting and clearly irreducible features". The title says that not all features are one-dimensional. The evidence supports that claim, but it shows a small number of cases.

**Selection by hand.** The authors rank the clusters by the two indices and then inspect them by hand. The paper reports no count of the clusters that passed the inspection, and no second reader.

**No random baseline for the indices.** The paper compares the indices with synthetic reducible and irreducible distributions, but not with clusters of random dictionary elements or with an untrained model. So a reader can't tell how often a random cluster scores as well.

**Statistics.** The error bars treat prompts as samples and assume normal errors. The paper reports no seeds, no variance over SAE training runs and no correction for multiple comparisons.

**Small inconsistencies.** Section 4 names the top 20 clusters, appendix G the top 11 and the figure 17 caption the top 10.

**The authors state their main limits.** Section 6 says that the definitions "are purely statistical and not intervention based", and that the indices give "a possibly subjective 'degree' of reducibility". It also says that they don't know why they found so few multi-dimensional features.

## Use in this repo

**The repo's citation matches the source.** `docs/PROTOCOL.md` §4 and `core/analysis/manifold.py` say that Engels et al. found weekdays, months and years on circles in GPT-2's layer 7, in clusters of SAE features. The source says the same. They also say that the first component is often an intensity direction, which matches the paper's "cone". The check takes the better of planes 1–2 and 2–3 for this reason. The paper scores pairs up to 4–5, so the check is narrower, and it pays for its choice in the shuffled p-value.

**The repo asks the paper's question of neurons, with a null that the paper lacks.** The check runs PCA on the audited pole and its 5 top partner poles over weekdays, months and number words. It scores a circle or a line against 999 shuffled orders. The paper's clusters come from SAE geometry. The repo's partners come from co-activation lift. On 2026-12-03, `wiki/` held 2,060 checks. A family had p < 0.05 in 1,472 of 6,180 tests (24%): numbers 777, months 417 and weekdays 278. 142 also passed the other filters (at least 2 active members, and roundness for a circle). The proposer saw those 142.

**Base rate measured (#8531).** A follow-up across 3,263 registry units in four models ([`manifold-base-rate.md`](../analyses/manifold-base-rate.md)) measured the base rate against untrained weights, frequency controls, and an arc control. Untrained models pass at 4.0%–5.8%, so the shuffle null holds its nominal rate. Word frequency explains about a third of the `numbers` excess. Frequency-matched non-ordered words pass at 8.6%, dropping `numbers` from 35.0% to 25.0%. Controls for `weekdays` (4.3%) and `months` (4.6%) show no frequency inflation. Non-cyclic number words pass the circle test at 15.5% (first 7) and 31.0% (all 12), so circle passes detect order rather than a closed loop. Of 230 shown families, 172 (74.8%) survive frequency-matched controls, against 53.9 expected from matched non-ordered words.

**A pole is at most one coordinate.** The paper finds the circles in clusters of SAE features, not in one feature. A neuron pole on such a circle explains one direction of it. The repo's rule already says this: the proposer may call the pole one coordinate of a multi-dimensional feature. But the explanation must still predict the pole's strength on each text. `format_for_proposer` gives this rule. #3819 would show the check on experiment pages, and #8516 would test count and position variables in the same way. #3547 asks the same question with persistent homology.

**The paper's intervention is a test the repo doesn't run.** The paper patches the circle's coordinates and changes the model's answer to day and month arithmetic. The repo's check is observational and reported, not gated. Such a plane intervention would be the step from "the poles trace a circle" to "the model uses the circle". #8516 already plans a plane ablation for counts.

**No change to the decision rule.** The check is not part of the verdict, so nothing here needs a `PROTOCOL_VERSION` bump.
