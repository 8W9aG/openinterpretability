# Executable annotations of SAE features

**Citation.** Aditya N. Singh (Chicago Center for Theoretical Chemistry, University of Chicago). "Executable annotations of SAE features". arXiv 2612.29416v1, 17 December 2026. [Paper](https://arxiv.org/abs/2612.29416). The arXiv comment says "Accepted at ICLR 2027". The paper says its code and all annotations are at [ansingh1214/feature-dissection](https://github.com/ansingh1214/feature-dissection). We did not check that repository. Funding: a CCTCh fellowship, Anthropic API credits from the AI for Science program, and NSF ACCESS allocation CIS261309. Claude Haiku 4.5 and Claude Opus 5 wrote and judged the descriptions in the evaluations. Claude Code helped with code, figures, the related-work search and the text, and the author says that they reviewed all of it.

**Status.** Planned. #14537 computes precision and F1 at each pole's natural prevalence from the stored detection scores. #14538 fits the paper's annotation to native poles as a baseline beside N2G and the agent.

**Read.** The abstract page and the v1 HTML, on 2026-12-18. A model read the text for us in three passes by offset. It reported the whole paper, from the introduction to the last appendix, as the paper's own text. We did not see the PDF, the figures or the code. In Table 1 the column headers came back garbled, so the reader inferred the column order from the text. The Table 1 numbers below carry that caveat.

## Summary

**Claim.** LLM descriptions of SAE features look good under balanced accuracy, but they fail at the feature's natural prevalence. There, their false-positive rate swamps the rare true positives. A Boolean annotation, fitted to the feature's activations, runs as a per-token detector and scores 5 to 24 times higher F1 at natural prevalence.

**Method.**

- **Units.** All 147,456 features of three GemmaScope JumpReLU SAEs on Gemma 2 2B. These are layer 19 at 65k width, layer 19 at 16k and layer 12 at 65k.
- **Data.** 500M tokens of the uncopyrighted Pile, cut into contiguous blocks: 25% train, 25% tune and 50% test.
- **The annotation.** A monotone linear threshold function over (offset, token) literals, with non-negative weights. The window spans the full context. The fit is a class-weighted logistic loss with an ℓ1 penalty, which is convex under the sign constraint. A Poisson enrichment test with a Bonferroni correction screens the literals first. The penalty and the decision threshold are chosen for F1 on the tune split.
- **Labels.** Section 3 calls a token positive when the feature fires at all (activation > 0). The census in Section 4 uses 0.15 of the feature's range and drops weaker firings.
- **Baselines.** Haiku 4.5 descriptions, in the detection protocol of Paulo et al. (EleutherAI's delphi), and SAEBench's published descriptions. Opus 5 descriptions in one run. Labelling every token positive, which gives F1 ≈ 2π. A literal-count sweep. There is no random classifier and no untrained model.
- **Natural prevalence.** For 100 features per SAE, a judge labels 50 firing and 2,000 non-firing tokens from each description. The paper turns the TPR and FPR into F1 at the feature's prevalence π (Eq. 8). The classifier's F1 comes from exact counts on the test split.

**Findings, as the paper reports them.**

| Setting | Description | Classifier |
| --- | --- | --- |
| Detection balanced accuracy, 1,000 features per SAE, Haiku 4.5 (columns inferred) | 0.820–0.849 | 0.880–0.902 |
| The same, Opus 5 descriptions | 0.841–0.875 | — |
| Share of features where the classifier wins detection | — | 69–83% |
| Natural prevalence, 100 features per SAE: median π | 4.2e-4, 2.5e-3, 4.5e-4 | same features |
| Natural prevalence: median TPR | 0.80, 0.53, 0.66 | 0.26, 0.25, 0.21 |
| Natural prevalence: median FPR | 7.4e-2, 9.5e-2, 9.3e-2 | 3.2e-4, 1.6e-3, 4.1e-4 |
| Natural prevalence: median F1 | 0.0098, 0.046, 0.012 | 0.24, 0.21, 0.19 |
| Descriptions with a tuned threshold (Table 4), F1 | 0.015, 0.067, 0.019 | 3–16× higher |
| Descriptions from 500 + 500 examples (Table 5), F1 | 0.019, 0.072, 0.016 | 3–13× higher |
| Census of all features (Table 8, label at 0.15 of range): median F1 | — | 0.25, 0.29, 0.23 |
| Census: share of features annotated | — | 99.4%, 99.9%, 99.2% |

The three values in a cell are for L19 65k, L19 16k and L12 65k, in that order. The abstract states that the descriptions describe concepts 40 to 200 times more common than the feature. The whole census took 7 hours on one node with four GH200s. In the literal-count sweep, median F1 reaches 0.9 of the full classifier's with 29 to 67 literals.

## Where the claims go beyond the evidence

- **The two sides are not scored the same way.** The descriptions' F1 at natural prevalence comes from 2,050 sampled tokens through Eq. 8. The classifier's comes from exact counts. The paper checks that Wilson intervals on the descriptions' rates cover the classifier's exact F1 for 96–99 of 100 features. That is a fair check, but the sampled numbers are still the noisier ones.
- **The paper tunes the classifier for the target metric, and not the descriptions.** The paper chooses its threshold for F1 on the tune split. The judge reads the descriptions at its default threshold. The paper tests this with a tuned description threshold (Table 4), and the gap stays at 3–16×. The authors deserve credit for that control.
- **Two populations behind the census.** Table 2 labels at activation > 0. The census labels at 0.15 of range. The paper's appendix shows that the 0.15 line alone raises the median F1 from 0.24, 0.21 and 0.19 to 0.32, 0.29 and 0.22. So the census medians do not compare with Table 2.
- **One model and one corpus.** Every language result is Gemma 2 2B on the Pile, with train, tune and test cut from one corpus. The protein result on ESM2 is a second domain, not a second language model. The paper does not test a shift between corpora.
- **No null classifier.** The only floor is "always positive", at F1 ≈ 2π. There is no classifier fitted to shuffled labels, and no untrained model. With a convex fit over thousands of literals, the reader can't tell how much F1 a random feature would get.
- **No intervals on the census.** The fits report no seeds, and the comparisons have no significance tests. The 1,000-feature table gives standard errors below 0.005.
- **An annotation is a correlational claim.** It predicts where the feature fires. It says nothing about what the feature does to the output, and the paper runs no model-level intervention.

## Use in this repo

**Our detection score is a balanced score, so this paper's main point applies to it.** `open-interpretability score` draws detection windows half active by construction (`sample_heldout`, `openinterpretability/harness/scoring/explanation_scores.py`). So it reports balanced accuracy. [*Evaluating Neuron Explanations*](evaluating-neuron-explanations.md) already led us to say that a score on ordinary text needs F1, AUPRC or correlation. [*Beyond Top Activations*](beyond-top-activations.md) says that our scores are not population rates. This paper shows how large the gap can be: balanced accuracy of 0.70–0.85 became F1 of 0.01–0.05.

**The arithmetic is easy to apply to our stored scores.** Each record stores the pole's `active_share` at the review's 0.25×max line (`scan_active_share`, `openinterpretability/core/schemas.py`). Each detection score stores the judge's answers on active and inactive windows. Eq. 8 then gives precision and F1 at the pole's own prevalence, with no new model call. An example, not a measurement: with recall 0.6, false-positive rate 0.1 and prevalence 0.01, precision is 0.057. #14537 ran this on every stored score ([`docs/analyses/prevalence-f1.md`](../analyses/prevalence-f1.md)). Our rates are per 32-token window, so it uses each score's window prevalence, not the per-token `active_share`. Over 8,756 scores the median window prevalence is 0.31, and the median F1 is 0.44. So the paper's collapse does not happen at our window level. But only 45% of the scores beat the F1 of "always active" (VERIFIED: 58%), and 9% do so at the lower end of their interval. At the per-token prevalence, as a lower reference, the median F1 is 0.064, near the paper's numbers. **Conclusion:** a prevalence-weighted F1, with the "always active" floor, belongs next to the balanced scores as a reported number. With 25 inactive windows per score, it is too noisy per record for a rare pole, so it is read over many records.

**The verdict already has the same analysis one level up.** [`docs/analyses/verified-ppv.md`](../analyses/verified-ppv.md) gives the positive predictive value of a VERIFIED verdict over an unknown prevalence. It uses the same Bayes rule. The difference is that the registry stores each pole's prevalence, so #14537 needs no curve.

**Our reviewer already attacks the false positives that the paper finds.** The reviewer writes hard negatives that sit close to the claim, and the decision rule gates specificity (`docs/PROTOCOL.md` §4). So a VERIFIED pole passed a test for over-broad claims that the paper's descriptions never faced. That test is on chosen probes, not on natural text, so it does not give a rate at natural prevalence.

**The annotation is a stronger non-LLM baseline than the one we run.** `open-interpretability n2g-baseline` builds N2G graphs from top examples and scores below the agent: on VERIFIED experiments, detection 0.56 against 0.64 (`docs/analyses/n2g-baseline.md`). #8836 adds a token lookup. The paper's classifier differs from both, because its fit separates positives from negatives. The paper cites N2G as "similar in spirit". #14538 fits the annotation to native poles from the scan corpus and scores it on the held-out windows. If it beats the proposer there, the proposer's explanations are not the best per-token detectors that the evidence supports.

**The paper tests no native neuron.** All its units are SAE features with a sparse JumpReLU activation. A native pole has a dense activation, and our label is a line at 0.25×max, not "fires at all". So its numbers do not carry over, and #14538 is the test.

**A question for the maintainer, not an issue.** #14537 finds that 42% of VERIFIED scores do not beat "always active" at their window prevalence. Given that, should a prevalence-weighted score inform the verdict? That would change the decision rule and need a `PROTOCOL_VERSION` bump (`docs/PROTOCOL.md` §6). Until then it stays reported, not gated.
