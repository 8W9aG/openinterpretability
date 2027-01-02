# A Spectral Perspective on Catastrophic Forgetting

**Citation.** Mahdi Kallel, Nour Jamoussi, Johannes Tölle, Marios Kountouris and Carlo D'Eramo. "A Spectral Perspective on Catastrophic Forgetting". [arXiv:2611.38717](https://arxiv.org/abs/2611.38717) [cs.LG, cs.AI], version 1 of 28 November 2026, the only version that the abstract page lists. It has 47 pages and 38 figures, with the appendices. Preprint, no venue given. The licence is CC BY 4.0. The affiliations are the University of Würzburg, EURECOM, the University of Luxembourg and DaSCI at the University of Granada. The text that we read doesn't map the authors to them. We found no code or data link. The acknowledgements name ERC grant 101003431, SNS JU grant 101192080 (6G-LEADER), the IMT "Futur, Ruptures & Impacts" programme and the PCS-GRAPHS project. We found no disclosure of tool use.

**Status.** Used. `papers/spectral-cut-narrow/` (#16312) cites its use of the noise range on trained weights. #3552 asks whether the share of a neuron's weights that lies outside the Marchenko–Pastur bulk predicts whether its explanation verifies. This paper uses the same reference range and finds that the out-of-bulk modes hold what training learned. So it supports #3552's premise, and its estimator is one that #3552 can use. No code, skill or protocol here depends on the paper. The maintainer designs the fix campaign (#5220), so this page reports evidence for it and proposes nothing in it.

**Read.** On 2026-12-04 a `web-fetch` subagent read the abstract page and the HTML of version 1 for this page's author, a model (Claude Opus 5.5). It read the HTML in four parts by offset. It read the source's own text for the abstract, Sections 1 to 6, the acknowledgements, the references and Appendices A to D.9. It read Tables 1 to 3 and the captions of Figures 1 to 38. We didn't see the figures as images, so numbers shown only in a figure are not on this page. We didn't read the PDF or the TeX source.

## Summary

**Claim.** The Marchenko–Pastur law sets a reference range for the singular values of each weight matrix. The modes outside it, the *spectral edge*, hold what the network learned on earlier tasks. New tasks also learn mostly through the edge. So protecting the edge during later training reduces forgetting more than protecting the same number of bulk modes, and the new tasks are still learned.

**Method.**

- **The edge.** For each hidden weight matrix at each checkpoint, the paper fits a Marchenko–Pastur law to all the singular values. The noise scale comes from the median, after Gavish and Donoho (2014), with no trimming of outliers and no Tracy–Widom margin. The *upper edge* is the modes above the upper cutoff, and the *lower edge* is the modes below the lower cutoff. The rest is the *bulk*. A square matrix has no lower edge.
- **Undo the edge.** After a stage, the paper removes from that stage's weight change every part that touches an edge mode, on the left or the right. The control removes the same number of randomly chosen bulk modes from each matrix. A second control scales the two parts to the same Frobenius norm.
- **Protect the edge.** During a later stage, the paper projects the gradient and the proposed update off the edge directions of earlier stages. The protected sets grow from stage to stage. The control protects the same number of random bulk modes in each matrix, stage and seed.
- **Networks and tasks.** Each has four tasks in sequence.
  - *Control:* an MLP with two hidden matrices (256→512→256), trained on four MimicGen robot tasks with an MSE loss.
  - *Vision:* a ResNet-18 with GroupNorm (19 hidden convolutions), on CIFAR-100 split into four tasks of 25 classes.
  - *Language:* GPT-2 small trained from scratch (72 hidden matrices), on English Wikipedia, OpenWebMath, CodeParrot and German FineWeb2 in turn.
  - *Fine-tuning:* the pretrained GPT-2 small, fine-tuned on DBpedia, Amazon, Yahoo Answers and AG News in turn, with forgetting read as the WebText loss.
- **Metrics.** Forgetting and cost are in units of each task's learning gain. Five seeds share the first task's training and then branch.
- **Baselines.** Only ordinary training and the bulk controls. Section 5 discusses EWC, GPM, OPLoRA, MiLoRA and others, but the paper doesn't run them.

**Findings, as the source reports them.**

| Result | Setting | Value |
| --- | --- | --- |
| Earlier tasks after the edge is undone | 3 networks, 18 comparisons (Section 3.1) | Earlier-task loss lower in 16 of 18. Undoing the bulk restores less |
| Same, at equal energy | Appendix D.1 | Below the intact endpoint in 17 of 18. The new task is hurt more in 11 of 12 stages |
| Upper edge kept across a stage | Example layers (Section 3.2) | 0.77 to 0.89, against a chance level of at most 0.20 |
| Lower edge kept across a stage | ResNet-18 and GPT-2 example layers | 0.31 to 0.48, against chance below 0.015 |
| First-task edge modes kept to task 4 | Appendix D.3 | 97% in ResNet-18 and the MLP, 81% in GPT-2. The edge grows about 2.3× (ResNet-18) and 1.7× (MLP, GPT-2) |
| New inputs onto the upper edge, before training | Table 3, input ratio against the bulk | MLP 10.6, ResNet-18 6.3, GPT-2 12.2. 100% of matrices favour the edge |
| New errors onto the upper edge, before training | Table 3, error ratio | MLP 4.3, ResNet-18 2.5, GPT-2 6.8 |
| Edge modes at initialisation | Appendix C.1 | Fewer than 0.2% of hidden modes |
| Forgetting, ordinary / bulk / edge protection | Table 2, mean ± SD over 5 seeds | MLP 1.46 / 1.47 / 1.02. ResNet-18 0.54 / 0.51 / 0.28. GPT-2 0.65 / 0.66 / 0.59 |
| Cost of edge protection on new tasks | Table 2 | 0.00 (MLP), 0.01 (ResNet-18), 0.01 (GPT-2) |
| WebText loss rise in fine-tuning | Pretrained GPT-2 (Section 4.3) | 0.31 nats per token ordinary, 0.24 with the edge protected, 0.26 with the upper edge only |
| Share of modes in the edge | Appendix D.9 | GPT-2 from scratch: 9.4% upper, 0.8% lower. Pretrained GPT-2: 12.8% upper, 2.1% lower |

**Where the claims go beyond the evidence.**

- **Small networks.** The largest model is GPT-2 small, and the only pretrained model is GPT-2 small. The control MLP has two hidden matrices. The paper doesn't show that the result holds for larger language models.
- **Short sequences.** Each setting has four tasks. The authors say themselves that the free directions shrink as protected sets grow, and they leave longer sequences to future work.
- **No baseline from the literature.** The paper compares edge protection with ordinary training and random bulk protection only. EWC, GPM and the LoRA methods appear in the related work but not in the tables. So the paper doesn't show that edge protection beats the methods in use.
- **A modest gain on language.** On GPT-2 from scratch, edge protection cuts forgetting from 0.65 to 0.59. In fine-tuning, it cuts the WebText loss rise by about a fifth. The large gains are on the MLP and ResNet-18.
- **Spread, not tests.** Table 2 gives the SD over five seeds, and the figures show the range. We found no significance test, interval or correction. Section 3.1 states the tenfold damage to the new task in the text, and only a figure shows it.
- **The control works in the same basis.** The bulk control draws random modes from the same SVD. No control uses random directions outside that basis, or the same intervention on an untrained network. The initialisation check in Appendix C.1 counts edge modes at the start, but it doesn't run the intervention.
- **The lower edge is a hypothesis.** The authors say so themselves in Section 3.2. They also say that updates through the free directions can still change the representations that earlier tasks use.

## Use in this repo

- **#3552 asks the unit-level form of the question.** The paper finds that the out-of-bulk modes hold what training learned, and that fewer than 0.2% of modes are out of bulk at initialisation. #3552 predicts that VERIFIED neurons put more of their weight norm in those modes than neurons that fail review. It also checks the method on the untrained model of [`docs/analyses/untrained-null.md`](../analyses/untrained-null.md), which verifies 2 of 20 random-init GPT-2 units against 9 of 20 trained ones. That is GPT-2 small, the paper's own language model. The paper's estimator, the median fit with the matrix's aspect ratio, is a choice that #3552 can use as it stands. The paper reads no neuron, so it can't say whether the edge lines up with the neuron basis. #4019 tests that alignment with the inverse participation ratio.
- **The edge undo is close to the intruder test.** [`lora-illusion-of-equivalence.md`](lora-illusion-of-equivalence.md) looked for new top singular directions in the Qwen2.5 base-to-instruct MLP change and found none, only rotated near-tied pairs. This paper asks a different question of the same change: how much of it touches the base model's own edge. [`docs/analyses/base-instruct.md`](../analyses/base-instruct.md) reports that 252 of 311 poles keep on 0.5B and 38 of 43 on 1.5B. #5133 then read the change at each pole. On 0.5B, neither the size of the change nor its top-r share predicted which explanations keep, beyond a within-layer shuffle. The share of a pole's change that touches the base model's edge is a third weights-only measure, and the repo hasn't read it.
- **A rank cut of the change is a different operation.** [`spectral-unforgetting.md`](spectral-unforgetting.md) keeps the top singular values of the fine-tune's change. This paper removes the parts of the change that touch the edge of the trained weights. The two methods use the same noise estimator on different matrices, so their results don't carry over to each other.
- **What the fix campaign could take from it.** The issue names an edge-avoiding edit as a test against interference. [`interference-weight-programming-and-lora.md`](interference-weight-programming-and-lora.md) collects the related work. The campaign's design is the maintainer's (#5220), so this page records the idea as evidence only. **Question for the maintainer:** should a #5220 fix report how much of its weight change touches the spectral edge of each matrix that it edits?
- **No units, no interpretability.** The paper works with singular modes only. It reads no neuron, feature or probe, and it has no result about what the edge modes compute.
