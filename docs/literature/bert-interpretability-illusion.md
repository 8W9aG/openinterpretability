# An Interpretability Illusion for BERT

**Citation.** Tolga Bolukbasi, Adam Pearce, Ann Yuan, Andy Coenen, Emily Reif, Fernanda Viégas and Martin Wattenberg (Google Research, Cambridge, MA). The first three authors contributed equally. "An Interpretability Illusion for BERT". arXiv:2104.07143, version v1, 14 April 2021. [Paper](https://arxiv.org/abs/2104.07143). Preprint, no venue given. The paper links no code and no data, and states no funding. It thanks four reviewers by name.

**Status.** Used. Two skills cite it for the rule that an explanation must hold on a second dataset. They are `interpretability-illusions-review` (item 5, cross-dataset holdouts) and `sparse-probing-search`. `docs/analyses/corpus-holdout.md` tests that rule on 30 VERIFIED explanations.

**Read.** On 2026-12-03, for this page's author, a model (Claude Opus 5.5). We read the whole PDF of v1 as text: the abstract, sections 1 to 6, Tables 1 to 7 and Appendix A. We read Tables 1, 3 and 5 again in the arXiv HTML, because the PDF's text mixed up their columns. We did not see the figures, which are images. Figures 2, 6 and 7 hold some of the numbers that the text describes.

## Summary

**Claim.** In BERT, the top activating sentences of one direction show a clear pattern within one dataset. But the pattern changes from dataset to dataset. The authors call this an "interpretability illusion", and they recommend that researchers test each reading on several datasets.

**Method.**

- **Model and units.** BERT-base uncased from HuggingFace, with no fine-tuning. A sentence's embedding is the final layer's hidden state at the `[CLS]` token. A "neuron" is one of the 768 basis directions of that hidden state. The control units are random directions in the same space.
- **Data.** Four corpora, 624,712 sentences in all: Quora Question Pairs (164,246), QNLI (58,645), Wikipedia (203,736) and a sample of Toronto BookCorpus (198,085).
- **Annotation.** An interface showed one of three sets of ten sentences: a neuron's top ten, a random direction's top ten, or ten random sentences. Annotators knew the dataset but not the condition. Two annotators marked each set for a "pattern", a property shared by the sentences. The sample is 25 neurons, 33 random directions and 29 random sets.
- **Analyses.** A UMAP plot and a linear SVM test whether the datasets separate. Token counts across activation quintiles test for directions that hold across datasets. A *locality score* compares the distances among a direction's top sentences with the distances to each one's nearest neighbours.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Neuron 221, layer 12, top sentences | Song-title questions on QQP. Sentences that start with a date on QNLI. A "third interpretation" on Books, where the examples show a character taking out an object |
| Sets with a pattern, both annotators agree (all datasets) | Neurons 20 of 25 (80%). Random directions 27 of 33 (82%). Random sentences 4 of 29 (14%) |
| Annotators split | Neurons 8%. Random directions 18%. Random sentences 38% |
| Distinct patterns per neuron across the four datasets | 2.5 on average |
| Sentences in a pattern (mean, SD) | Neurons 6.80 (2.37). Random directions 6.89 (2.13). Random sentences 5.05 (1.96) |
| Top-10 activation ranges that overlap, over all pairs of datasets and neurons | 38% |
| Neuron/token pairs with a monotonic token count over quintiles | 22.7% to 29.6% within one dataset. 1.9% in all four. The chance rate is 2/5! (1.7%) |
| Locality score, meaningful against meaningless (all datasets) | 0.026 against 0.010, p = 0.0004. On QNLI, p = 0.090. On Wiki, p = 0.064 |
| QQP outlier sentences | The most distant 1% of sentences account for 48% of all top activations |
| Patterns found per annotation, by annotator | From 0.56 to 1.6 |

The authors write that the illusion is "equally pervasive among neurons and random directions". They also report "some linear directions" that track the same tokens in all four datasets, mostly pronouns and common verbs.

## Where the claims go beyond the evidence

**One model, one layer, one position.** All results use the final layer's `[CLS]` vector of one BERT model. The authors say that an "informal investigation of layers 2 and 7" suggests the same, and they leave a full analysis for later. They also list other models and token-level embeddings as future work.

**The units are not MLP neurons.** A "neuron" here is a basis direction of the residual output. The paper shows that such a direction behaves like a random direction. So it says little about units that the architecture privileges, such as MLP neurons after a nonlinearity.

**Small samples and human judges.** 25 neurons and 33 directions, two annotators per set, and annotators who differ by a factor of three in how many patterns they find. The p-values in Table 5 have no correction for the five tests. The paper gives no interval for its percentages.

**A pattern is not an explanation that predicts.** An annotator marks a property of ten sentences. Nobody tests whether that property predicts activation on new sentences. So "the pattern changes across datasets" is shown, but "the reading on one dataset is wrong" is not measured.

**The authors state their limits.** They name annotator error as one source of the illusion, and they test the outlier explanation. They also say that global directions exist, so not every reading is an illusion.

## Use in this repo

**The repo already applies the paper's main advice.** Item 5 of `interpretability-illusions-review` asks the reviewer for at least one holdout from another genre than the scan corpus. `probe-compare` trains on one corpus and tests on another (`docs/PROTOCOL.md` §4). Both skills paraphrase the paper correctly.

**The corpus-holdout analysis tests the claim on our units.** `docs/analyses/corpus-holdout.md` scores 30 VERIFIED explanations on source code. Detection drops by 0.052 (95% CI −0.100 to −0.011). 5 of 29 poles fire often on code, and their explanations predict them less well there. Most of the other drops are poles that code seldom activates. So the repo finds a smaller effect than the paper, on different units and with a judge that predicts activations. #8574 extends the test to maths and a mixed corpus. A comment on #8574 records this page.

**The repo's units differ from the paper's.** Registry units are MLP neuron poles, attention heads and dictionary features, not residual basis directions. The paper's own control shows that its basis directions behave like random directions. Our verdicts compare each pole with an untrained null and with confound baselines. So the paper's finding about random directions does not carry over to our poles as it is.

**Our explanations face a stronger test than the paper's patterns.** The paper's annotators read ten sentences from one dataset. Our reviewer writes adversarial probes from outside the scan, and the judge predicts activation on held-out windows. The paper's illusion is a pattern seen on top examples only. The review and held-out scoring exist to catch that.

**One risk carries over: outliers in the top examples.** In QQP, 1% of sentences account for 48% of the top activations. A scan's top examples can also come from a few unusual documents. The proposer sees the top examples, so the reviewer's paraphrase and cross-genre holdouts matter most for those poles. This page opens no new issue for it, because #8574 and the existing holdout rule already cover it.
