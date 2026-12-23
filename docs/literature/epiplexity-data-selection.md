# Epiplexity Guided Data Selection and Generation

**Citation.** Ellen Su, Andres Potapczynski, Shikai Qiu and Andrew Gordon Wilson (New York University). Edward Hughes (listed with Inherent). "Epiplexity Guided Data Selection and Generation for Out-of-Distribution Generalization". arXiv 2608.11746. Version 1 is from 12 August 2026 and version 2 from 4 November 2026. We read version 2. [Paper](https://arxiv.org/abs/2608.11746), [EpiSelect code](https://github.com/eysu35/EpiSelect), [EpiGen code](https://github.com/eysu35/EpiGen). Preprint, no venue given. Funding, as the paper lists it: DARPA, NSF, Google's TPU Research Cloud and Lambda's Research Grant Program. Two authors hold PhD fellowships (Meta, Two Sigma). The paper states no competing interests. The data are Common Pile and The Pile, both public. We saw no release of the authors' token-balanced Common Pile construction.

**Status.** Not applicable. The paper chooses training data with a loss-curve signal. It looks inside no model, and it names no unit or feature. The page [Persona Vectors](persona-vectors.md) already gives the repo's one data-selection fix, and this paper gives no rule that would change that fix.

**Read.** On 2026-12-23, through WebFetch. A model read the abstract page and the HTML for us. It returned verbatim text for the abstract, the introduction and the background. It also returned Sections 3 to 5 with Tables 1 to 3, the captions of Figures 2 to 7 and the reference list. Appendices A to I came back only as its summary, so the fit-quality and token-count numbers in them are not on this page. We did not see the figures or the PDF.

## Summary

**Claim.** Epiplexity measures the structure that a learner with a fixed compute budget can extract from data. The authors use an online estimate of it as a training signal. They say that higher epiplexity predicts better downstream performance.

**Method.**

- **Estimate.** The estimate is prequential: the area between the training loss curve and the final loss. The paper calls it a "tractable proxy" for epiplexity.
- **EpiSelect.** LLaMA 2-family decoders at 124M and 1.3B parameters train on Common Pile, which has 30 domains. The authors fit a power law for each domain. A softmax over the predicted epiplexity gain sets the sampling weights (τ = 1). The baselines are "Natural" (sample in proportion to domain size) and ADO, an earlier adaptive method.
- **EpiGen.** A generator and a learner both start from GPT-2 (117M). The reward for the generator is the drop in the learner's loss on a buffer of past generated data. REINFORCE with an EMA baseline trains it. The baselines include Pretrained, FrozenGen (an untrained generator), PPL (reward is negative perplexity) and NoBuffer (reward on the current batch only).
- **Metrics.** Ten zero-shot tasks for selection. Perplexity on OWT, SlimPajama and FineWeb, and seven GLUE tasks, for generation.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Table 1, zero-shot average accuracy at 124M, 3 seeds | Natural 38.7±0.5, ADO 39.4±0.2, EpiSelect 39.5±0.3 |
| Table 1, zero-shot average accuracy at 1.3B, 3 seeds | Natural 42.2±0.2, ADO 42.8±0.2, EpiSelect 43.3±0.1 |
| Figure 7, 124M models on 5 Pile domains, epiplexity against accuracy | Pearson r = 0.88 (p = 0.05), Spearman ρ = 0.90. Weight norm: r = 0.01 |
| Table 2, learner perplexity on OWT, 3 seeds | Pretrained 24.7, FrozenGen 26.6±0.1, EpiGen 27.4±0.1, PPL 32.9±0.4, NoBuffer 29.0±0.6 |
| Table 2, generator samples, GPT-2 perplexity | EpiGen 58.2±2.1, PPL 5.8±0.3, real text 25.4 |
| Table 3, GLUE average over 7 tasks, 3 seeds | Pretrained 73.9±1.6, FrozenGen 76.0±0.2, EpiGen 76.7±0.3, PPL 75.9±0.3, NoBuffer 76.3±0.4 |
| Figure 6, GLUE average, EpiGen learner | 0.739 to 0.767 with pretrained GPT-2. −0.003 with random initialisation |

## Where the claims go beyond the evidence

- **The selection gain is small.** At 124M, EpiSelect is 0.1 points above ADO, which is inside one standard deviation. At 1.3B, the gain over ADO is 0.5 points with 3 seeds. The paper reports no intervals or tests.
- **The main predictor rests on five points.** The link from epiplexity to accuracy has n = 5 domains and p = 0.05. The authors call it suggestive.
- **There is no random-selection baseline.** "Natural" samples in proportion to domain size. We saw no run with random weights across domains, which would show how much any change of weights helps.
- **The generator's gain is mostly from synthetic data in general.** Every synthetic-data learner gains 2.0 to 2.8 points on GLUE. The paper says that differences between them are small next to the seed variance. On OWT, EpiGen's learner is worse than the FrozenGen learner (27.4 against 26.6), and the paper does not discuss this.
- **The models are small.** The authors state this limit, and that they use a proxy, not epiplexity itself.
- **Interpretability claims are hypotheses.** The abstract speaks of shared circuits and subprograms. No section tests this. Figure 4 is a fitted matrix of domain interactions, not an analysis of model internals.

## Use in this repo

**It gives no second way to fix a model.** `docs/literature/fixing-models.md` asks how to fix a behaviour that an explanation names, such as the pythia-70m case of #4781. EpiSelect chooses among 30 broad corpus domains by their effect on average benchmark scores. It does not choose examples for one behaviour. [Persona Vectors](persona-vectors.md) selects samples by their projection on a direction that an explanation can name. Epiplexity has no such link to a unit or a direction.

**It says nothing about which units the data trains.** The signal is a loss curve. The paper never reads an activation, so it cannot tell what a selected domain does to any pole in the registry.

**One idea carries over.** A reward that uses a buffer of past samples resisted collapse, and the one that used perplexity alone did not (4-gram repetition 0.468 against 0.007). A fix that generates data from a score of one behaviour should expect the same collapse, and should report the same repetition check. We open no issue for this, because the repo has no data generator.

**Nothing here needs a decision from the maintainer.** No change to the decision rule follows from this paper.
