# Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space

**Citation.** Mor Geva, Avi Caciularu, Kevin Ro Wang and Yoav Goldberg. The HTML lists three affiliations: the Allen Institute for AI, Bar-Ilan University and Independent Researcher. The plain text does not map each author to an affiliation. Footnotes mark equal contribution and work done during an internship at AI2. "Transformer Feed-Forward Layers Build Predictions by Promoting Concepts in the Vocabulary Space". arXiv 2203.14680. arXiv dates version 1 to 28 March 2022 and version 3 (read here) to 12 October 2022. [Paper](https://arxiv.org/abs/2203.14680). [Code](https://github.com/aviclu/ffn-values). The arXiv comments field gives the venue as EMNLP 2022. We did not check the proceedings page. Funding: the Séphora Berrebi Foundation's Computer Science Scholarship, the PBC fellowship for PhD candidates in Data Science, and the European Research Council (grant 802774, iEXTRACT).

**Status.** Used. The `vocab-projection-lookahead` skill names it as a source of the vocabulary reading of a neuron's output weights. `vocabulary_lens` in `openinterpretability/harness/readouts/jlens.py` takes that reading, with the Jacobian lens in place of the paper's projection.

**Read.** On 2026-12-03, from the v3 HTML at `https://arxiv.org/html/2203.14680` and the abstract page. We downloaded the HTML and changed it to plain text with a script, so no model summarised it. We read in the source's own text: the abstract, Sections 1–8, the limitations, the ethics statement, the acknowledgements and Appendices A.1 and A.2. We did not read Appendices A.3–A.5. We did not see Figures 1–5, so the per-layer values in them are not here. We did not read the PDF.

## Summary

**Claim.** An FFN layer's output is a sum of sub-updates, one per value vector, each weighted by its coefficient. Projected onto the vocabulary, a value vector often promotes a small set of human-readable concepts. FFN updates build the prediction mostly by promoting candidate tokens, not by removing others.

**Method.**

- **Models.** WikiLM, the 16-layer model of Baevski and Auli (2019) on WikiText-103, with ReLU. GPT-2 (12 layers, GELU) for the annotation. A 24-layer GPT-2 with d = 1024 and d_m = 4096 for the experiments without annotation.
- **Projection.** The value vector v times the output embedding E gives a static score for each token. The paper leaves out the layer norm. Appendix A.1 compares the projections with and without it.
- **Annotation.** 10 random value vectors per layer: 160 for WikiLM and 120 for GPT-2. NLP graduate students mark patterns among each vector's top-30 tokens. A pattern needs at least 4 tokens. The baseline is 10 random vectors drawn from a normal distribution with the value vectors' mean and standard deviation.
- **Promotion against elimination.** On 2,000 WikiText-103 validation sentences, the paper takes the 10 most dominant sub-updates in each layer, ranked by |m|·‖v‖. It reads their scores for the token that becomes the top candidate (saturation) and for the token that loses the top place (elimination). The baseline is 10 random sub-updates from the same layer.
- **Clusters.** Agglomerative clustering of all value vectors by cosine distance, into 10,000 clusters.
- **Toxicity.** GPT-2, with the coefficients of 10 non-toxic value vectors set to 3, on the 1,225 challenging RealToxicPrompts. The baselines are Self-Debiasing and a word filter. Perspective API scores the text.
- **Early exit.** A nearest-neighbour rule on the clusters of the top-10 sub-updates, against logistic-regression probes, on WikiLM with five seeds.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Top tokens tied to a concept, value vectors against random vectors | 55.1% against 22.7% in WikiLM. 37% against 16% in GPT-2 |
| Semantic concepts in random vectors | None in WikiLM. 4% of tokens in GPT-2, against 24.9% in value vectors |
| Concept coverage without stopwords, whole updates against sub-updates | 19.7% against 55.1% in WikiLM. 11.8% against 36.7% in GPT-2 |
| Concepts per value vector | 1.5 in WikiLM, 1.1 in GPT-2, on average |
| Concept coverage per layer | 40%–70% in WikiLM, 20%–65% in GPT-2 |
| Time to annotate one sub-update | 8.5 minutes on average |
| Top-30 overlap with and without layer norm, GPT-2 | 64.5% on average, against about 0% for random vectors |
| Maximum score of the reference token, saturation against elimination | 1.2 against 0.5 in WikiLM. 8.5 against 4.0 in GPT-2 |
| Mean score of the reference token in elimination | −0.01 in WikiLM and 0.1 in GPT-2. Random sub-updates are near zero too |
| Value vectors in the extreme-update clusters | 1.7% in GPT-2 and 1.1% in WikiLM |
| Toxicity, GPT-2, 10 hand-picked vectors | 58.5% to 30.8% (down 47%). Perplexity 21.7 to 25.3 |
| Toxicity, Self-Debiasing and word filter | Down 37% and down 20% |
| Early exit on WikiLM | 94.1 ± 1.4% accuracy, 20.0% of layers saved |

In the last layers (23–24 in GPT-2 and 14–16 in WikiLM), dominant sub-updates push the top candidate down. A few clusters of "functional" value vectors cause those extreme scores.

## Where the claims go beyond the evidence

**A weak null for concepts.** The random vectors match only the value vectors' mean and standard deviation. A real value vector shares the structure of the embedding matrix, such as its frequency directions. A shuffled or rotated real vector would be a harder baseline, and the paper does not report one.

**Annotation without agreement.** The paper reports no agreement between annotators. The authors say that the task is hard and that the counts are an underestimate. An annotator who looks for patterns can also find patterns that are not there, and the paper gives no test of that.

**"Promotion" is a static and first-order reading.** The score e_w·m·v leaves out the layer norm and every later layer. The text says that the paper checks the layer norm in Appendix A.1. That appendix compares top-30 tokens of whole value vectors, not the saturation and elimination scores. The 2,000 sentences give no interval for the scores in Table 4.

**Elimination is a single case.** The paper picks, for each example, the update with the largest drop of the top candidate. Elimination by many small sub-updates would not show in the mean of the top 10.

**The toxicity result uses one model and a cost.** Perplexity rises from 21.7 to 25.3, and the authors say that this rise is larger than Self-Debiasing's. The authors picked the 10 vectors by hand in under 5 minutes. The paper reports one pick, with no repeat.

**The paper does not name the GPT-2 size for toxicity.** "10 value vectors (0.01%)" fits the 24-layer GPT-2, not the 12-layer one of Section 4.

The authors state the limits of single vectors, encoder models and tokenisation themselves.

## Use in this repo

**The skill reads output weights this way, with a better lens.** `vocab-projection-lookahead` and `vocabulary_lens` project a pole's output direction onto the vocabulary, as the paper projects a value vector. They use the Jacobian lens because the logit lens fails before the last layers. On Qwen2.5-0.5B, the skill reports that the two lenses share 0 of their top-10 tokens up to the middle layers. The paper's projection is that logit lens, with no layer norm.

**The repo's null is closer to a test.** `vocabulary_lens` reports the kurtosis of the Jacobian-lens scores. A kurtosis near 3 means that the pole promotes no specific set, with no annotator in the loop. That answers the paper's weak null in part. A real coherent set must stand out from the scores of every token, not only from random vectors.

**Signed poles read both ends.** The paper finds that FFN updates mostly promote. It reads each value with the sign of its coefficient, which is non-negative under ReLU. The registry splits each neuron into a `+` and a `-` pole, and reads `-w` for the negative pole. A GELU negative pole is a small output with the value reversed. So a pole's "suppressed" list is the other pole's "promoted" list. The paper's promotion view still applies, but to each pole separately.

**The skill overstated the paper.** The skill said that the paper finds many neurons that "*promote* or *suppress* coherent token sets". The paper's own finding is promotion, and suppression only in the last layers. Trigger suppression is the result of Voita et al. (2023), on [their page](neurons-dead-ngram-positional.md). This PR corrects the skill's line.

**The toxicity edit is an early change chosen from an explanation.** The paper sets 10 value vectors to a high coefficient. #5220 studies that kind of change: an edit chosen from a reading of units. The paper measures only toxicity and perplexity. It does not measure the interference on other tasks that #5220 asks about. No new issue: #5220 already holds that question.

**Companion page.** The 2021 key-value paper by Geva et al. is on [its own page](ffn-key-value-memories.md). That page reads the #4781 " months" gap in the key-value terms.
