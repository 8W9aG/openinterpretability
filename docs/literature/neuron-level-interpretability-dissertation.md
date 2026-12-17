# Foundations of Neuron-level Interpretability

**Citation.** Tuomas Oikarinen (Computer Science, UC San Diego). "Foundations of Neuron-level Interpretability: Automation, Evaluation and Training". PhD dissertation, University of California San Diego, 2026. The committee chair is Lily (Tsui-Wei) Weng. eScholarship lists it with the publication date 2 October 2026. [eScholarship record](https://escholarship.org/uc/item/3v5085kq). ISBN 9798193222682. It is a dissertation, not a paper, so it has no venue. Its five chapters are five published papers, and each chapter names its paper and venue. The dissertation releases no code of its own. Chapters 3 and 4 name their code repositories, which the pages on those papers give.

**Status.** Used. Chapter 4 is the method of [Beyond Top Activations](beyond-top-activations.md), and `open-interpretability score --importance-sample` now uses its importance sampling (#3595). The dissertation adds no new method or result to that work.

**Read.** We read the PDF on 2026-12-17. eScholarship refused every request from this machine with 403 Forbidden, so the maintainer put a copy on the issue. It has 288 pages. We took its text out with `pdftotext` and read it ourselves, with no model in between. We read the front matter in full: the contents, the acknowledgements, the vita, the abstract and the three-page introduction. Of the chapters, we read the introductions, the stated contributions, the quantitative results of Chapters 1, 4 and 5, and the conclusions. We read Chapters 2 and 3 only to compare them with our pages on the same papers. We did not read Appendices A to E in full. We did not see the figures.

## Summary

**Claim.** Neuron-level interpretability has three problems. Networks have too many neurons for people to explain by hand. The field has no standard evaluation. Single neurons are often polysemantic. The dissertation gives one answer to each: automatic explanation, principled evaluation, and training for neurons that are interpretable.

**Method.** The dissertation is five papers, one for each chapter. The acknowledgements say that each chapter "in full, is based on" its paper.

| Chapter | Paper | Venue | Our page |
| --- | --- | --- | --- |
| 1 | CLIP-Dissect: Automatic Description of Neuron Representations in Deep Vision Networks (Oikarinen and Weng) | ICLR 2023 | none |
| 2 | Linear Explanations for Individual Neurons (Oikarinen and Weng) | ICML 2024 | [linear-explanations-neurons.md](linear-explanations-neurons.md) |
| 3 | Evaluating Neuron Explanations: A Unified Framework with Sanity Checks (Oikarinen, Yan and Weng) | ICML 2025 | [evaluating-neuron-explanations.md](evaluating-neuron-explanations.md) |
| 4 | Beyond Top Activations: Efficient and Reliable Crowdsourced Evaluation of Automated Interpretability (Oikarinen, Yan, Kulkarni and Weng) | CVPR 2026 | [beyond-top-activations.md](beyond-top-activations.md) |
| 5 | Label-free Concept Bottleneck Models (Oikarinen, Das, Nguyen and Weng) | ICLR 2023 | none |

- **Chapter 1, CLIP-Dissect.** It labels each neuron of a vision network with no concept-labelled data. It compares the neuron's activations on a probing set with CLIP's image–text similarities for each concept in a concept set. It tests the labels on final-layer neurons, where the class name is the ground truth.
- **Chapter 5, Label-free CBM.** It turns a trained vision backbone into a concept bottleneck model. GPT-3 writes the concept set, and CLIP gives the targets for the bottleneck layer, so no concept labels are needed. A sparse final layer then maps the concepts to the classes.
- **Chapters 2 to 4.** See the pages in the table.

**Findings, as the source reports them.** These are the numbers of the two chapters that have no page here. Each is from the dissertation's own text.

| Setting | Result |
| --- | --- |
| Final-layer labels, ResNet-50 on ImageNet, CLIP cosine against the class name (Table 1.1) | Network Dissection 0.6929, MILAN 0.7080, CLIP-Dissect with a 20k concept set 0.7900 |
| The same, with the ImageNet class names as the concept set (Table 1.1) | CLIP-Dissect 0.9902 |
| Final-layer labels, ResNet-18 on Places365, top-1 accuracy on the 267 of 365 neurons whose label is a Broden label (Table 1.2) | Network Dissection 43.82%, CLIP-Dissect 58.05% |
| Runtime against earlier labelling methods (Chapter 1 introduction) | "10×-200× more computationally efficient" |
| LF-CBM top-1 accuracy, ImageNet, ResNet-50 backbone, mean ± s.d. of three runs (Table 5.2) | 71.95% ± 0.05%. The standard model reaches 76.13%, and the same model with a sparse final layer 74.35% |
| LF-CBM top-1 accuracy, CIFAR-10, CIFAR-100, CUB200, Places365 (Table 5.2) | 86.40%, 65.13%, 74.31%, 43.68% |

**What differs from the papers.** The dissertation text of Chapters 3 and 4 differs in two places from the arXiv versions that our pages read:

- Chapter 3 says it unifies "20 existing studies". Our page on the arXiv v1 says 19. Both count 18 metrics.
- Chapter 4 gives the saving from importance sampling as "around 15×" in its contributions, its body and its conclusion. Our page notes that arXiv v2 says about 13 times in its abstract and about 15 times in its body. The dissertation removes that inconsistency.

Apart from these, the numbers that we checked in Chapters 3 and 4 match our pages. In Chapter 3, these are the 18 metrics and the five that pass. In Chapter 4, they are the 27.5% and 19.8% errors at 550 ratings and the 22,560 ratings of uniform sampling. They are also the cost of $2.16 per pair and $2,160 in total, and κ of 0.191, 0.274 and 0.774.

## Where the claims go beyond the evidence

**The introduction is the only new text.** The three-page introduction and the abstract frame the five papers. They state no new experiment, number or limitation. The dissertation has no closing chapter that compares the methods or states what is still open.

**Vision only, except where the papers say otherwise.** Chapters 1, 2, 4 and 5 test vision models only. Chapter 3 adds the final-layer neurons of GPT-2 small and GPT-2 XL. The title claims "foundations of neuron-level interpretability" in general. The language-model evidence in it is that one setting.

**Final-layer neurons as ground truth.** Chapter 1 evaluates labels on output neurons, where the class name is known. The authors give this as their quantitative test. Hidden neurons have no such ground truth, so the test does not show how well the labels fit them.

**Interpretability of LF-CBM rests on CLIP.** The bottleneck neurons are trained to match CLIP's concept scores. So they are as faithful as CLIP's scores on those concepts. Appendix E.2 gives a user study, which we did not read.

**The authors state their limits.** Chapter 1 says that CLIP-Dissect ignores spatial information. It says that the method works only where CLIP works. It also says that some neurons "perform different functions at different activation ranges", which single-word labels miss.

## Use in this repo

**What the dissertation adds is small.** Three of its chapters already have pages here, and the dissertation does not change their status. Chapter 3 stays *used* by `scripts/score_sanity.py`. Chapter 4's method is now `score --importance-sample` (#3595). Chapter 2 stays *not applicable*. The one change for our pages is the "around 15×" figure of Chapter 4, which replaces the two figures in arXiv v2.

**The plan named the wrong fourth paper.** The plan for #4396 took `faithful-stable-explanations.md` as a chapter. It is not one. That paper is by Yan, Oikarinen and Weng, and it is not in the dissertation. The two chapters with no page here are CLIP-Dissect and LF-CBM.

**CLIP-Dissect has no use here.** It needs a vision model and CLIP's image–text space. The registry explains language-model MLP poles in free text, which the proposer writes from scan evidence. The argument that carries over is Chapter 1's own limit: a neuron can do different things at different activation ranges. The repo already acts on that through `docs/analyses/score-by-range.md`.

**LF-CBM has no use here.** It trains a new layer so that each neuron is one concept. The registry studies the native neurons of models that it does not train. Training for interpretable units is a separate question. The repo's nearest work on it is `papers/gradient-routing-control/`.

**No follow-up issue.** No chapter suggests work that the registry should do and that #3595 and #14104 do not already cover.
