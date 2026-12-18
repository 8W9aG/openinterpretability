# The Fractured Entangled Representation Hypothesis

**Citation.** Akarsh Kumar (MIT), Jeff Clune (University of British Columbia and the Vector Institute), Joel Lehman (University of Oxford) and Kenneth O. Stanley (Lila Sciences). "Questioning Representational Optimism in Deep Learning: The Fractured Entangled Representation Hypothesis". [arXiv:2505.11581](https://arxiv.org/abs/2505.11581) [cs.CV, cs.LG, cs.NE]. Version 1 is of 16 May 2025, and version 2, the one we read, of 23 October 2026. It is a position paper of 43 pages, with no venue given. The licence is CC BY 4.0. Code and the database of weight sweeps are at [akarshkumar0101/fer](https://github.com/akarshkumar0101/fer). Kumar was supported in part by an NSF GRFP fellowship. Clune was supported by the Canada CIFAR AI Chairs programme, Schmidt Futures, an NSERC Discovery Grant and a donation from Rafael Cosman. We found no disclosure of tool use.

**Status.** Planned. #7340 asked whether this repo's layers with a higher pass rate keep more of their explanations under fine-tuning, and found no relation on Qwen2.5-0.5B ([analysis](../analyses/layer-pass-keep.md)). #14734 repeats it on a second size. That question rests on this paper's idea of a factored representation, through `unified-factored-representations.md`. No code, skill or protocol here depends on the paper.

**Read.** On 2026-11-29 a `web-fetch` subagent read the abstract page and the HTML of version 2 for this page's author, a model (Claude Opus 5.5). It read in the source's own text the abstract, Sections 1 to 8 and the acknowledgements. It also read most of the references and the captions of Figures 1 to 10. Appendices A to F came back only as a summary, so their details below are marked as unverified. We saw no figure, only the captions, and we didn't read the PDF or the code.

## Summary

**Claim.** Networks trained by SGD can match a target's output while their internal representation is *fractured* and *entangled*. A fractured representation splits one concept into disconnected, redundant pieces. In an entangled one, behaviours "that should be independent and modular end up influencing each other". The opposite is a *unified factored representation*: "a single unbroken function for each key capability", with independent capabilities kept apart. The paper argues that fractured, entangled representations may limit generalisation, creativity and continual learning. It also argues that scale may not remove them.

**Method.**

- **The networks.** CPPNs, small networks that map a pixel's coordinates $(x, y, d)$ to its colour. The main case is the "Picbreeder Skull" CPPN, evolved with NEAT on the Picbreeder site, where people chose one image from 15 at each generation. Appendix D adds a butterfly and an apple (unverified).
- **The comparison.** The evolved network's graph is converted to a dense MLP with identity connections. SGD then trains the same architecture, from new random weights, to reproduce the same image. Appendix C gives the training as mean squared error, 256 × 256 pixels and 100,000 full-batch steps (unverified). SGD fails on the raw NEAT graph, which is why the comparison uses the converted architecture.
- **How the representation is read.** By eye:
  - each neuron's activation, drawn as an image over the whole input grid.
  - *weight sweeps*, in which one weight is varied and the output image is watched.

  Appendix F adds PCA of each layer and sweeps along random directions (unverified). The paper gives no quantitative measure of fracture or entanglement.
- **Large models.** Section 5.1 gives a few behavioural examples from GPT-3 and GPT-4o, each tried three times. It also cites mechanistic work on Othello-GPT, modular arithmetic and Claude's addition.

**Findings, as the source reports them.**

| Result | Setting | Value |
| --- | --- | --- |
| Output | Skull, Picbreeder against SGD (Figure 4) | "Effectively identical" |
| Intermediate neurons | Same (Figure 5) | Picbreeder: left–right symmetry early and kept, with eyes, nose and mouth in distinct neurons. SGD: no symmetry "until the very final (output) layer", a "highly entangled patchwork" |
| Weight sweeps | Same (Figure 6) | Picbreeder: "orderly and meaningful changes", such as a wink or the mouth's width alone. SGD: "All weights in the SGD CPPN lead to similarly meaningless perturbations" |
| Where the symmetry arose | Picbreeder's lineage (Figure 8) | Between iterations 20 and 36 |
| GPT-3, counting | 3 trials each | Pencils, pens and erasers right 3 of 3. Chickens, ducks and geese wrong 3 of 3 |
| GPT-4o image generation | 3 images shown | An ape's hand with an extra thumb failed in all three. The same prompt about a man "succeeds every time" |

**Where the claims go beyond the evidence.**

- **One network per method.** The main comparison is one evolved skull against one SGD skull, with no seeds, counts or intervals. The SGD run's seed count appears only in an appendix caption, and only in the summary that we read.
- **Judged by eye, with chosen examples.** Fracture and entanglement have no metric, so every result is a reading of images. The authors say that they "sought to select the weight sweeps for both methods that present them in their best light". Yet the caption says that "All weights" of the SGD network give meaningless changes.
- **The evolved networks are selected.** People chose the Picbreeder images, and the paper calls the notable ones "needles in a haystack". It doesn't say what share of Picbreeder networks are unified and factored. So the comparison is between a selected evolved network and a typical SGD one.
- **The SGD architecture is unusual.** It is the converted NEAT graph with identity layers. Appendix E reports the same result for a standard ReLU MLP, but we read that only as a summary.
- **The evidence on large models is anecdotal.** Three trials per prompt, on models of 2025, with no controlled evaluation. The authors write that "any specific example ... could be improved in a future model update". They call the CPPN-to-LLM link "an (imperfect) analogy".
- **"For the first time".** The paper presents its side-by-side views as new, but its Figure 6 caption credits Huizinga et al. (2018) with similar weight sweeps of Picbreeder CPPNs.

The authors call the paper a position paper. They call a perfect unified representation "an aspirational ideal", and say that fracture is "almost certainly not exclusive to SGD".

## Use in this repo

- **Units that look clean against a fractured representation.** The paper's evidence is visual. A neuron of the evolved network looks like the skull's mouth, and a neuron of the SGD network looks like nothing. This repo's review is stricter than such a reading. A pole passes only when its explanation predicts held-out test prompts and hard negatives. `not-already-clean.md` records Gao's point that a pattern which fits a neuron's top examples is "nowhere near a sufficient argument". The paper's FER claim applies to those visual readings too. A unit that looks clean in its top images could still be one piece of a fractured concept. The repo's passing explanations are evidence against that only for the concept they test.
- **Large language models.** `neurons-as-an-interpretable-basis.md` reports that the MLP neurons of a large MoE model are sparse, with few modes per pole. That is a description of single units. The paper's question is whether a concept is held once or in pieces across units. A registry of single-unit explanations can't answer it directly. Duplicated concepts across units, such as poles with near-identical explanations in one layer, would be one sign of fracture. The sister search in `docs/analyses/sister-neurons.md` looks only across models.
- **Forgetting.** `unified-factored-representations.md` builds on this paper. It finds that hand-built and evolved unified networks forget 3.4–7.4× less than SGD ones under cyclic fine-tuning, by CLIP distance. Both papers use the same Picbreeder networks and the same kind of SGD comparison. So that page's critique applies here as well: the unified networks are not trained, and they are few. #7340 took the idea to the repo's units, with passing explanations standing in for factored units, and found no relation. The page notes that the step is ours, not the paper's.
- **No measure here to borrow.** The paper defines fracture and entanglement but doesn't measure them, so it gives the repo no metric to run. The nearest measurable form in this repo is the keep test under fine-tuning in `papers/sequential-tuning/`. After three narrow fine-tunes of Qwen2.5-0.5B, 74% of the base model's passing explanations keep.
