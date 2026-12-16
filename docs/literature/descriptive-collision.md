# Descriptive Collision in Sparse Autoencoder Auto-Interpretability

**Citation.** Jordan F. McCann, Independent Researcher. "Descriptive Collision in Sparse Autoencoder Auto-Interpretability: When One Explanation Describes Many Features". arXiv [2605.12874](https://arxiv.org/abs/2605.12874), v1, submitted 13 May 2026. Preprint, no venue given. Licence CC BY 4.0.

- **Code and data.** The paper says that an analysis script, the derived statistics as JSON and a copy of the Marks et al. annotations come "alongside this preprint". It gives no link, and the arXiv page names no code.
- **Disclosures.** The paper states no funding and no use of language models or tools.
- **Mismatches.** The paper gives the date 11 May 2026, and arXiv shows submission on 13 May. Its feature count does not add up: see *Where the claims go beyond the evidence*.

**Status.** Planned. #13632 measures how often the registry's `VERIFIED` explanations collide, and scores each unit's windows with the explanation of a neighbour unit that fires on similar text.

**Read.** On 2026-12-16 a `web-fetch` subagent read the paper for this page's author, a model (Claude Opus 5.5). The fetch tool gave only a summary, so the subagent read the arXiv HTML as text. That gave the source's own text for every section from the abstract to section 8, the data statement, the references, Tables 1–3 and the formulas. It read the figures only as their text labels and axis numbers. It did not read the PDF or the TeX source, and it did not check the Marks et al. annotation files.

## Summary

**Claim.** Many interpretable features share one explanation, so an explanation can be true of a feature and still fail to identify it. Detection-style scores can't see this, because they never compare a feature with the rest of the dictionary.

**Method.**

- **No new experiments.** The paper reanalyses the human labels that Marks et al. (2025, *Sparse Feature Circuits*) released. It generates no explanations and calls no judge.
- **Units.** SAE features of Gemma 2 2B and Pythia-70m, from residual-stream, MLP, attention-output and embedding dictionaries. The paper reports 722 features after it removes one duplicate.
- **Collision.** Two features collide when their label strings are exactly the same. There is no fuzzy or semantic match.
- **Descriptive resolution.** The mutual information I between feature F and label A, with features uniform over N, is log2 N − H(F|A). It measures how many bits a label gives about which feature it names.
- **Proposition 1.** Two features with the same binarised activations on the evaluation set, and the same explanation, have the same detection-style score. The author calls the proof "trivial in form".
- **Proposals, not run.** A *discrimination score* takes the k features with the highest Jaccard overlap of binarised activations. A judge then picks between a text on which the feature fires and its neighbour does not, and a text where the opposite holds. The cost is about 32 times a detection score at k = 8 and m = 4. A *collision-adjusted detection* score divides detection by the cluster size.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Annotated features, after one duplicate is removed | 722 |
| Unique label strings | 235 |
| "Mean cluster size" | 3.07 (722 / 235, the mean over strings) |
| Median and largest cluster | 1 and 101 |
| Features in a cluster of size ≥ 2 | 593 (82.1%) |
| Features in a cluster of size ≥ 10 | 291 (40.3%) |
| log2 N, H(F\|A), I | 9.50, 2.85 and 6.65 bits (70.0% of the maximum) |
| Labels of 3 words or fewer | 527 (73.0%). The mean is 2.98 words |
| The label "plural nouns" | 101 features, 14% of the corpus, at 18 (layer, component) sites |
| I by model | Gemma 2 2B 61.8% and Pythia-70m 80.9% of the maximum |
| Labels used more than once that span ≥ 2 layers | 60 of 106 (56.6%) |
| Top 10 labels' share of features | 38.9% |

## Where the claims go beyond the evidence

- **The scoring claim has no measurement.** The paper says that detection, fuzzing, simulation and intervention scores can't see collision. It shows this only by Proposition 1, for features with the same binarised activations. It never measures how alike colliding features are, and it never runs its discrimination score.
- **Human labels only.** All numbers come from short human labels, written for circuit work and not for identification. The author expects machine labels to collide more, but says that this "is left to follow-up work". The author states this limit.
- **One corpus.** The author says that "the exact numerical estimates are corpus-specific". The corpus is 722 features from one source, with one annotator.
- **Exact string match.** "plural nouns" and "plural NPs" count as different labels, so the measure misses near-synonyms. Two features with the same short label can also differ in what the label leaves out.
- **No null.** There is no expected collision rate for a vocabulary of this size, and no comparison with random labels. There are no intervals, seeds or tests: every number is a count.
- **Counts that disagree.** The paper gives 470 Gemma and 277 Pythia features, with one duplicate. That is 746, not 722. The top-20 share is 49.7% in the Figure 2 plot and 50.1% in its caption.
- **A mean over strings, written as a mean over features.** Table 1 writes the mean cluster size as the mean of |C(f)|, a mean over features. The value 3.07 is 722 / 235, a mean over strings. Over features, the "plural nouns" cluster alone gives at least 101² / 722 ≈ 14.
- **Code not linked.** The release that the paper promises has no link.
- **Collision can be real.** The author says that some features may be truly redundant, and then collision is a fact about the model, not about the labels.

## Use in this repo

- **Our detection and fuzzing have the blind spot that the paper names.** `open-interpretability score` judges a unit's held-out windows against windows where it is inactive. It never shows the judge a window where another unit fires and this one does not. So a broad explanation that is true of a cluster scores as well as a precise one, as Proposition 1 says. Those scores are reported, not gated.
- **The verdict tests specificity, against texts, not units.** Two thirds of the reviewer's probes are hard negatives: near-miss texts that the claim says do not fire the pole (`docs/PROTOCOL.md`). [`claim-specificity.md`](../analyses/claim-specificity.md) found that a unit's base rate predicts its verdict: units that fire on much of the corpus also fire on the hard negatives. This is close to the paper's argument. But no test asks whether an explanation tells this pole apart from the neighbour that fires on the same text.
- **Our nearest control uses a random unit.** The null-explanation control ([`null-explanation-control.md`](../analyses/null-explanation-control.md), #3236) judged 7 `VERIFIED` Qwen2.5-0.5B poles with another `VERIFIED` unit's explanation. Every detection and fuzzing score fell to 0.50, against means of 0.60 and 0.69 with the unit's own. A random unit seldom shares a cluster, so this control can't find a collision.
- **What would change.** #13632 asks how many `VERIFIED` explanations collide, by exact string and by embedding cosine, against a shuffled null. It also scores each sampled unit's windows with its most-overlapping neighbour's explanation, and judges the paper's discrimination windows. It reports scores and does not change the verdict.
- **Collision is not always an error here.** The registry studies single neurons, and two neurons can do the same job. Each `VERIFIED` claim is tested causally on its own pole. So two poles with one true explanation are a finding about the model, as the paper concedes for SAEs. The question is whether their explanations name what separates them.
- **The tag on #4108 was wrong.** It named #3600 for near-identical explanations. #3600 is about scores at or below chance, which this paper does not explain.
- **A question for the maintainer, not an issue.** If #13632 finds many collisions among neighbours, should the reviewer write some hard negatives from texts that fire a neighbour pole but not this one? That changes the decision rule, so it needs a `PROTOCOL_VERSION` bump (`docs/PROTOCOL.md` §6).
- **Related pages.** [`evaluating-neuron-explanations.md`](evaluating-neuron-explanations.md) tests whether a score falls when labels are missing or extra. [`beyond-top-activations.md`](beyond-top-activations.md) argues for harder inactive windows (#3595). [`random-transformers-autointerp.md`](random-transformers-autointerp.md) shows that detection and fuzzing barely separate trained and random models.
