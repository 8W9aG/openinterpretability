# How many kinds of neuron has random sampling not yet found?

Neuron-level interpretability finds kinds of unit, but it does not say how many kinds remain unseen. We borrow two tools from ecology, sample coverage and the Chao1 estimator, and apply them to 3,632 random draws of MLP neuron poles from four language models. Each pole is a kind by the category of its explanation in a provisional codebook with 13 coarse and 27 fine categories. Every category occurs, none occurs only once, and the estimated coverage is 1.000 at both levels. Within one model and one third of its layers, coverage falls to 0.91 in the smallest sample, which holds 68 draws. Two more tests cluster the poles without the codebook. Clustering by the text they fire on finds no cluster with a clear category, but it follows the text's source, so it cannot show kinds that the codebook cannot name. Clustering by how the poles activate on one shared corpus also finds none, and so does a shuffle of the categories, so it cannot tell an unnamed kind from a named one. The count of unseen kinds is therefore limited by the vocabulary that names them, and not by the sample size.

**Status:** Preprint. Work left: #8494 (repeat the co-activation clustering with other seeds, cluster counts and a corpus, with a measure that the shuffle does not zero).

## Introduction

Studies of single neurons usually report the units that they explain. They rarely report how many kinds of unit they have not met. A reader who sees a list of explained neurons cannot tell whether more of the same kinds are waiting, or whether whole kinds are missing. In ecology, this is the problem of species richness: a sample of individuals shows some of the species, and the question is how many the sample has missed (Chao & Jost, 2012). Ecologists answer it from the sample itself, with estimators that use the species seen once or twice.

We apply that answer to neurons. We draw MLP neuron poles at random from four language models and explain each by the same procedure. A pole is one sign of one neuron's activation, as the Method defines. The kind of a pole is the category of its explanation in a shared codebook. We then ask how many kinds the draws have found, and how many the estimators say are left.

There is a limit on the answer that the first result makes plain. Every category of the codebook appears in the draws, so the estimators find nothing left to find. That reflects the codebook as much as the neurons. A neuron whose behaviour does not match any category looks unexplained, although it may be consistent. In anthropology, a category that the observer brings is *etic*, and a category that the subject uses is *emic*. All of our categories are etic. The richness estimate counts only the kinds that our vocabulary can name. We test this with two experiments, which group poles without using the categories at all.

The paper's contributions are these:

- A measure of sample coverage, the Chao1 estimate and the accumulation curve of the kinds of neuron pole, over 3,632 random draws at two levels of detail. We give them for all draws, for the poles that passed an adversarial review, and for each model and third of its layers.
- A finding that the codebook's kinds are all seen: every one of 13 coarse and 27 fine categories occurs, none occurs only once, and the curve is flat after about 900 draws.
- A finding that small samples are not yet complete: the least complete sample, 68 draws from the late layers of Qwen2.5-1.5B, has an estimated coverage of 0.91.
- A test, set before the run, that groups poles by the text they fire on. It finds that this grouping follows the text and not the role, and so it cannot show kinds that the codebook cannot name.
- A second test, set before the run, that groups 2,575 neuron poles by their activation on 300 shared documents. It finds 0 of 27 clusters with a clear category, as a shuffle of the categories does, so it neither shows nor excludes kinds that the codebook cannot name.

The question belongs to research question 0 in `docs/research-questions.md`, which asks how much of each model the explanations cover.

## Related work

**Species richness and sample coverage.** Chao and Jost (2012) review the tools that we use. They define the coverage of a sample as the proportion of a community's individuals that belong to species that the sample contains. One minus the coverage is the coverage deficit, which they give as "the probability that a new, previously unsampled species would be found if the sample were enlarged by one individual" (Chao & Jost, 2012). They describe the estimator $1 - f_1/n$, with $f_1$ the number of species seen once and $n$ the sample size, as the one that is "commonly used", and they say that Alan Turing discovered it, citing an earlier paper by Good. They also give the Chao1 estimator of the number of undetected species, and they note that it is the limit of their extrapolation formula as the extrapolated sample grows. We take both from this source. We did not read the papers that Chao and Jost credit for them, by Good and by Chao, so we cite neither as a source and state what the review says of each. Their own purpose is to compare communities at equal completeness, which we do not attempt.

**Neurons and kinds.** The essay that gives us the term *pole* (Cammarata, 2026) argues that a neuron's response is cleaner than the polysemantic picture suggests, and that its two signs can be read apart. Our question is different. We do not ask whether one neuron is clean. We ask how many kinds the explained neurons form and how complete the list is.

**Embeddings of example text.** The second experiment embeds the text around each pole's strongest activations with a small sentence encoder, `all-MiniLM-L6-v2`. It descends from MiniLM (Wang et al., 2020) and is used through the Sentence-BERT library (Reimers & Gurevych, 2019). We use it as an off-the-shelf measure of how alike two texts are, and make no claim about it.

## Method

**Poles and draws.** A neuron in a transformer's MLP layer can mean one thing when it is strongly positive and another when it is strongly negative. Following Cammarata (2026), we study one side at a time and call it a *pole*. A *draw* is one pole picked at random from a model's MLP neuron poles. We draw from four models: Pythia-70m, GPT-2 small, Qwen2.5-0.5B and Qwen2.5-1.5B. Each pole counts once, at its first draw, because a later attempt on the same pole is not a new sample of the model. In all there are 3,632 draws.

**Kinds.** Each drawn pole is scanned on a text corpus, and a model writes an explanation of it. A second model then writes test prompts meant to break the explanation, and a set rule decides whether the explanation passes this *adversarial review*. A pole's *kind* is the category of its first explanation in the explanation codebook, version 0.1. The codebook has 13 coarse categories, such as `token`, `syntax` and `topic`, and 27 fine ones. It is provisional: two language-model coders agreed on the coarse level with Krippendorff's $\alpha = 0.838$ and on the fine level with $\alpha = 0.829$ (`docs/codebook/reliability.md`), and no person has coded a sample. One Sonnet model coded all explanations. Some draws have no explanation, because the scan found that the pole never fires or that it is on for almost every token. Each such draw is a kind of its own, and there are two: *default-on* (923 draws) and *dead* (24 draws). So the coarse level has $13 + 2 = 15$ kinds, and the fine level $27 + 2 = 29$. We also count the 735 poles whose explanation passed the adversarial review, apart from the other draws, each at the category of its passing explanation.

**Estimators.** Let $n$ be the number of draws in a sample, $S_\mathrm{obs}$ the number of kinds seen, and $f_1$ and $f_2$ the numbers of kinds seen exactly once and exactly twice. The sample coverage is estimated by

$$
\hat{C} = 1 - \frac{f_1}{n}.
$$

It estimates the chance that the next draw is a kind that the sample has already shown (Chao & Jost, 2012). The Chao1 estimate of the number of kinds is $S_\mathrm{obs} + \hat{f}_0$, where $\hat{f}_0$ estimates the kinds that the sample missed. We use the bias-corrected form

$$
\hat{f}_0 = \frac{n-1}{n} \cdot \frac{f_1 (f_1 - 1)}{2 (f_2 + 1)}.
$$

Chao and Jost (2012, Eq. 8) give this form for $f_2 = 0$. For $f_2 > 0$ they give the form $\frac{n-1}{n} \cdot \frac{f_1^2}{2 f_2}$. We apply the bias-corrected form to every sample, and we also report the other form, which is the larger estimate in most samples. The interval around our estimate is a log-normal 95% interval on $\hat{f}_0$ that our script computes. It is our choice and is not taken from the review, so we make no claim about its coverage. When $f_1 = 0$, both estimates equal the count of kinds seen, and the interval has no width.

**Accumulation curves.** The curve of a sample is the mean number of kinds seen after each number of draws, over 200 random orders of the draws.

**Clusters of example text.** For the second experiment, each of the 2,685 poles that have a category takes the windows around its first ten strongest examples (12 tokens before the peak and 3 after), joined into one text. The text is embedded with `all-MiniLM-L6-v2`, normalised to unit length, and clustered by $k$-means with $k = 27$, the number of fine categories, 10 starts and seed 3542. We set the method, the number of clusters and the following measure before the run. The *purity* of a cluster is the share of its poles that have its commonest coarse category. A cluster has a *clear category* when its purity is at least $2/3$. As a null, the categories are shuffled across poles, with the cluster sizes kept, 1,000 times.

**Clusters of co-activation.** The third experiment describes each pole by what it does. The shared corpus is 300 documents, drawn with seed 3542 from a 1,000-document corpus, each cut to its first 600 characters. We run each model on each document. A pole's vector has one value for each document: the largest value of the pole's activation on the document's tokens, with a negative pole's activation negated. Documents are the shared axis, so poles of models with different tokenizers sit in one space. Each vector is centred and scaled to unit length. Then $k$-means makes 27 clusters, with 10 starts and seed 3542, and the purity, the clear-category line of $2/3$ and the shuffled null are those of the second experiment. The method and the numbers were posted on #8465 before the run. The poles are those of the second experiment that are MLP neurons: 2,575 of 2,685. The other 110 are attention heads and other units, which have no neuron activation (Appendix A).

**Data.** The poles' explanations and scan records are in our public set of tested explanations. The codes are in `docs/codebook/codes-v0.1.jsonl`, and the example text is read from the evidence store that the scan writes. The paper's results are in `results.jsonl`, made from the two analysis files by `scripts/unseen_paper.py`. We did not train a model for this paper. We ran the four models forward on the shared documents, and embedded text for the second experiment. All figures draw measured values. Figure 1 animates the order of the draws: each frame is a measured prefix of the mean curve.

## Has random sampling found every kind that the codebook names?

At both levels, it has. Over all 3,632 draws every category of the codebook occurs, and none occurs only once, so $f_1 = 0$ (Table 1). The Chao1 estimate is therefore equal to the count of kinds seen, 15 at the coarse level and 29 at the fine level, and the estimated coverage is 1.000. The rarest category, `register.code`, has 22 draws. The 735 poles that passed the adversarial review also show every category, 13 coarse and 27 fine, so no category is found only on poles that failed.

| Sample | Level | Draws | Kinds seen | Seen once | Chao1 | Coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All draws | Coarse | 3,632 | 15 | 0 | 15.0 | 1.000 |
| All draws | Fine | 3,632 | 29 | 0 | 29.0 | 1.000 |
| Passed review | Coarse | 735 | 13 | 0 | 13.0 | 1.000 |
| Passed review | Fine | 735 | 27 | 0 | 27.0 | 1.000 |

**Table 1.** Sample coverage and the Chao1 estimate for the random draws. The kinds include the two kinds of draw without an explanation, so 15 = 13 + 2 and 29 = 27 + 2. The passed-review poles have no such draw. No interval is shown, because every interval has no width.

The accumulation curves agree (Figure 1). The mean number of fine kinds reaches 28.9 after 545 draws, within 0.005 of 29 after 908 draws, and stays there to the end. The coarse curve is complete by 1,090 draws, and the curve of the poles that passed the review reaches 26.9 of its 27 kinds after 514 of its 735 draws. Because the curves are flat for the last two thirds of the draws, we expect further random draws to add samples to the categories that exist but not new categories.

![Mean kinds seen against random draws: the fine curve reaches 29 and the coarse curve 15, both flat after about 900 draws. The curve of poles that passed review reaches 27.](media/accumulation.svg)

**Figure 1.** The mean count of kinds seen is within 0.005 of its final value after 908 random draws, and stays there. Mean kinds of neuron pole seen after each number of random draws, over 200 random orders of the draws. The coarse level has 15 kinds, the fine level 29. The animation adds each segment of the three curves in step with the draws.

## Are small samples complete?

Within one model and one third of its layers, a few fine kinds are still unseen. Figure 2 shows the estimated coverage of each of the twelve samples. Three of them fall below 0.98, and all three are from Qwen2.5-1.5B, the model with the fewest draws (281). In its late layers, 68 draws give 23 kinds, 6 of them seen once and 9 seen twice, and an estimated coverage of 0.912. About one draw in eleven is then of a kind that the sample has not shown. The Chao1 estimate is 24.5 kinds, with an interval of 23.2 to 32.9, so the estimators put up to about 10 kinds beyond the 23 seen. The classic form of the estimator gives 25.0.

![A dot for each model and third of its layers, with its estimated coverage at the fine level from 0.91 to 1.00. The three Qwen2.5-1.5B samples are the lowest.](media/coverage.svg)

**Figure 2.** Coverage is above 0.98 in all but three samples, and lowest (0.91) in the few draws of Qwen2.5-1.5B, late. Estimated sample coverage, $1 - f_1/n$, at the fine level, for each model and each third of its layers. The number beside each dot is the draws in that sample.

| Model, layers | Draws | Seen | $f_1$ | $f_2$ | Chao1 (95% interval) | Chao1, classic | Coverage |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| Qwen2.5-1.5B, late | 68 | 23 | 6 | 9 | 24.5 (23.2–32.9) | 25.0 | 0.912 |
| Qwen2.5-1.5B, early | 94 | 20 | 5 | 3 | 22.5 (20.4–36.8) | 24.1 | 0.947 |
| Qwen2.5-1.5B, middle | 119 | 21 | 4 | 1 | 24.0 (21.4–43.8) | 28.9 | 0.966 |
| pythia-70m, middle | 342 | 28 | 5 | 2 | 31.3 (28.5–50.0) | 34.2 | 0.985 |
| Qwen2.5-0.5B, early | 271 | 25 | 4 | 2 | 27.0 (25.2–41.0) | 29.0 | 0.985 |
| pythia-70m, early | 379 | 24 | 5 | 1 | 29.0 (24.8–56.1) | 36.5 | 0.987 |
| Qwen2.5-0.5B, middle | 300 | 25 | 4 | 2 | 27.0 (25.2–41.0) | 29.0 | 0.987 |

**Table 2.** The seven samples with a coverage below 0.99 at the fine level, with the Chao1 estimate in the bias-corrected form and in the classic form for $f_2 > 0$. The other five samples have a coverage of at least 0.993.

The two forms of the estimator differ in the samples where $f_1$ is large next to $f_2$ (Table 2). For the middle layers of Qwen2.5-1.5B the classic form is 28.9 against 24.0, and for the early layers of pythia-70m it is 36.5 against 29.0. The classic form would put the unseen kinds near the 29 that the whole data show, which suggests that the bias-corrected form is the low end of the range. The samples of about 270 draws or more all have a coverage of 0.985 or more. At the level of a whole model, the coverage is at least 0.998.

## Can the codebook name the kinds that the poles form?

The richness estimate counts the kinds that the codebook names, so a kind that it cannot name would not appear. To look for such kinds, we cluster the poles without using the codebook, and ask whether each cluster has a clear category. A cluster of poles that fire on similar text but share no category would be a candidate for an unnamed kind.

No cluster has a clear category: 0 of 27, and the null also gives 0 (its 97.5th percentile is 0). The purest cluster has a purity of 0.59, below the line of $2/3$ (Figure 3). The mean purity is 0.322, against 0.224 when the categories are shuffled. So the clusters carry some information about the category, but weakly.

![The purity of 27 clusters from 0.59 down to 0.16, all below the clear-category line at 0.67 and most above the shuffled mean of 0.22.](media/clusters.svg)

**Figure 3.** No cluster of example text reaches a clear code: the purest is 0.59, below the line at 0.67. Purity of each of 27 clusters: the share of its poles with its commonest coarse category. The dark line is the clear-category level. The faint line is the shuffled mean.

This result does not show kinds that the codebook cannot name, because the clusters follow the source of the text, not the role of the pole. The clusters we read are by source: Python code, French, Shakespeare, medical and financial reports, Chinese and Japanese, Turkish and licence boilerplate each make one. Several others gather poles that were scanned on the same short documents. The codebook's categories name a pole's role: completing a chunk, a part of speech, a set of tokens. Two poles with one role can fire on unrelated text, and two poles on one text can have different roles. A low purity says that text and role are different axes. It does not say that the roles include some that the codebook lacks. Answering that question needs a representation of what the poles do. Co-activation on one shared corpus is one such representation, and the next section uses it.

## Do poles cluster by what they do into kinds that the codebook cannot name?

Not clearly, and the test cannot say. Over the 2,575 neuron poles, none of the 27 clusters has a clear category: 0 of 27, and the shuffled categories also give 0 (Figure 4). The purest cluster has a purity of 0.46. The mean purity is 0.261, against 0.228 when the categories are shuffled, so the clusters carry a little information about the category, less than the text clusters did (0.322).

![The purity of 27 clusters of co-activation from 0.46 down to 0.17, all below the clear-category line at 0.67 and most above the shuffled mean of 0.23.](media/coactivation.svg)

**Figure 4.** No cluster of co-activation reaches a clear code: the purest is 0.46, below the line at 0.67. Purity of each of 27 clusters of poles, grouped by their activation on 300 shared documents: the share of its poles with its commonest coarse code. The dark line is the clear-code level. The faint line is the shuffled mean.

These clusters do not follow the model. Every one of the 27 holds poles of all four models, and in the most single-model cluster, 64% of the poles are of one model. They are 54 to 193 poles in size. So the shared documents do put poles of different models in one space, which the text clusters could not claim.

The result is as hard to read as the last one, for a different reason. Under the stated rule a kind that the codebook cannot name shows as a cluster with no clear category. But here that is every cluster, and the shuffle gives the same. A rule that a shuffle also meets cannot tell a kind that the codebook cannot name from a kind that it names but that this clustering does not find. The weak excess of purity over the shuffle (0.261 against 0.228) is the only sign that the clusters and the codes are related. We therefore do not claim that the poles form unnamed kinds, and we do not claim that they do not.

## Discussion

The two results together say that the vocabulary, and not the sample, limits the count of kinds. A coverage of 1 means that new random draws will add samples to the known categories and not new categories. It does not mean that the models have only 15 or 29 kinds of neuron. It means that a codebook with 13 and 27 categories can name no more. The estimators are sound for the question they are built for: given a list of kinds, how many are missing from a sample. They cannot say what a different list would show. This is the emic and etic point, and neither clustering test resolved it: the share of clusters with no clear category is 100% by text and 100% by co-activation, and 100% when the categories are shuffled.

The result also bears on how the explained neurons should be read. A reader may take a long list of explained neurons as evidence that the models are made of a few well-understood kinds. The first result supports a narrower claim: our random draws, coded by one codebook, find the same kinds again and again. The codebook is provisional and coded by a model, so a different set of categories would change which kinds the estimators count. Coarser categories give a smaller count and a sooner plateau, and finer ones give a larger count and a later one. The plateau at about 900 draws is a property of the pair of sample and codebook.

Ecology gives a second caution. These estimators, as we understand them, assume that the draws are independent samples of one population. Our draws are uniform over the poles of a model, but the four models differ, and the late layers of a model may form kinds that its early layers do not. We therefore report each model and third of its layers apart. The finding that the least complete samples are those with the fewest draws is expected under that assumption. It suggests that a researcher who covers a new model should draw a few hundred poles for each third of its layers before they trust a plateau.

The two forms of the Chao1 estimator differ in the small samples, and the classic form gives larger estimates. We have no source in hand to say which is better for a sample of this size, since the sources of both were not read. We therefore report both and draw no conclusion from the gap.

## Limitations

- **A provisional codebook.** A kind is the category of the first explanation. One model coded all explanations, with agreement of $\alpha = 0.83$ to $0.84$ with a second coder on a sample of 100. The 95% intervals reach down to 0.75, which is below the bar of 0.8, and both coders are Claude models. A coder from another model family agreed less, at about 0.77 (`docs/codebook/reliability.md`). No person has coded a sample. A wrong explanation gives a wrong kind.
- **A first explanation only.** A later attempt on the same pole may change its category.
- **Estimators credited, not read.** We took both estimators from Chao and Jost (2012). We did not read the papers that they credit. They take the Chao1 form from an earlier suggestion that they credit to a 1984 paper, and they prefer a coverage estimator that uses $f_2$ to the simple form that we use. The bias-corrected form for every $f_2$ and the log-normal interval are our choices.
- **Independence.** The estimators assume independent draws from one population. The four models and the thirds of their layers are different populations, which we report apart.
- **Text, not role.** The clusters follow the source of the text, so the second experiment cannot answer its own question.
- **A rule the null meets.** In the third experiment, the share of clusters with a clear category is 0 for the poles and for the shuffle, so it cannot separate them. The mean purity can (0.261 against 0.228), but we set no rule on it before the run.
- **Neurons only.** The co-activation test omits the 110 attention heads and other units of the 2,685 poles, because they have no neuron activation.
- **One corpus and one description.** The poles are described by their largest activation on each of 300 documents of 600 characters from one corpus. Another corpus, another summary of the activation or a token-level view could cluster the poles differently.
- **No interval on the clustering.** We ran each clustering once, with one seed and one cluster count. The text clustering used one embedding model. #8494 repeats the co-activation clustering.

## Conclusion

Random sampling of neuron poles has found every kind that our codebook names, at 13 coarse and 27 fine categories. Their estimated coverage is 1.000 after about 900 draws, although samples of fewer than 120 draws from one third of one model's layers can be as incomplete as 0.91. A clustering of the poles by their example text gives no cluster with a clear category, but it follows the source of the text. A clustering of 2,575 neuron poles by their activation on 300 shared documents gives none either, and a shuffle of the categories gives none too, so it can neither show nor exclude kinds that the codebook cannot name. The count of unseen kinds is limited by the codebook's vocabulary. A test that a shuffle does not zero, over more seeds and cluster counts, is #8494.

## References

- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Chao, A., & Jost, L. (2012). *Coverage-based rarefaction and extrapolation: Standardizing samples by completeness rather than size*. Ecology, 93(12), 2533–2547. [doi:10.1890/11-1952.1](https://doi.org/10.1890/11-1952.1).
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence embeddings using Siamese BERT-networks*. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084).
- Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). *MiniLM: Deep self-attention distillation for task-agnostic compression of pre-trained transformers*. [arXiv:2002.10957](https://arxiv.org/abs/2002.10957).

## Appendices

### A. Reproduce

The two analyses need the set of tested explanations, the codebook and the evidence store. The paper's results then come from them with no model:

```bash
uv run python scripts/unseen_types.py --out docs/analyses/unseen-types.json
uv run python scripts/unseen_clusters.py --out docs/analyses/unseen-clusters.json
uv run --extra map python scripts/unseen_coactivation.py --evidence <evidence store> \
    --corpus <1,000-document corpus> --out docs/analyses/unseen-coactivation.json
uv run python scripts/unseen_paper.py
uv run python scripts/paper_figures.py
```

The third command runs the four models, on the CPU, in about six minutes.

The seeds are 3542 for the accumulation orders, for both clusterings and for the choice of the shared documents. The orders number 200, and the null has 1,000 shuffles.

### B. Every sample, at the coarse level

| Model, layers | Draws | Seen | $f_1$ | $f_2$ | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B, early | 94 | 10 | 2 | 1 | 0.979 |
| Qwen2.5-1.5B, middle | 119 | 10 | 1 | 0 | 0.992 |
| Qwen2.5-0.5B, early | 271 | 12 | 2 | 0 | 0.993 |
| Qwen2.5-0.5B, middle | 300 | 13 | 2 | 1 | 0.993 |
| pythia-70m, middle | 342 | 14 | 2 | 2 | 0.994 |

**Table 3.** The five samples with the lowest coverage at the coarse level. The other seven samples have a coverage of at least 0.996.

### C. Who did the work

The maintainer set the question in #3542. Claude Sonnet 5.5 and Claude Opus 5.5 wrote the analysis code, ran the measurements and wrote this paper. A Sonnet model coded the explanations, and a second model coded a sample to measure the codebook's reliability.
