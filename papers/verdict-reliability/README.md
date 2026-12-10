# How reliable is one adversarial review of a neuron explanation?

One model explains a neuron from a scan of a text corpus. A second model writes test prompts to break it, and a fixed rule on the neuron's activations decides. We ask how often a verdict changes when one part of the review is done again, from seven measurements, most on GPT-2 small and Qwen2.5-0.5B. With the explanation and the test prompts fixed, another sample of the same corpus changes pass against not pass for 1 of 40 explanations. Another corpus changes it for 7 of 40 (17.5%), and source code for 11 of 40 (27.5%). On code, 11 of 20 passing explanations fail, as the neurons fire less strongly. With the explanation fixed, new test prompts from the same model change the verdict in 17.8% of pairs, and from another model in 24.4%. Later reviews in our set by another model change it in 31.1% of 299 pairs, which were not drawn at random. Which test prompts a review writes moves balanced accuracy about twice as much as which model writes them. Thirty test prompts in place of twenty cut the flips to 10.0%, with overlapping intervals. Two new explanations of 16 neurons, from two corpora, differ in 5 verdicts. One verdict is a noisy reading, and most of the noise is in the review, not in the scan.

**Status:** Preprint. Work left: #11956 (a second new reading on pile-10k, to measure a new reading's noise without the earlier attempts).

## Introduction

A neuron explanation says on which inputs a neuron fires. Several groups test such explanations by how well they predict the neuron's activations on new text (Huang et al., 2023, and Oikarinen et al., 2025a). We test them with an adversarial review. One model reads a scan of the neuron and writes an explanation. A second model, which never sees the activations, writes test prompts that try to break it. A fixed rule on the neuron's activations on these prompts then decides whether the explanation passes. Our other papers count the share of neurons whose explanation passes, and compare those shares across networks, layers and explaining models. Each such count rests on one review of each explanation.

A review has parts that could be done again with another result. The scan reads a seeded sample of one corpus, and the neuron's maximum activation on that sample sets the scale of every test. The second model writes one set of test prompts, out of many that it could write. And the first model writes one explanation, out of many that the scan supports. This paper asks how much each part moves the verdict, and so how far one verdict can be trusted.

The paper's contributions are these:

- The rate at which the verdict changes when only the scan changes: another sample seed of the same corpus, a scan four times as large, another web corpus and a corpus of source code.
- The rate at which it changes with new test prompts for the same explanation, from repeated reviews by the same model and by another model, and from later reviews in our set of tested explanations. A split of balanced accuracy's variance into the explanation, the testing model and the chance of which prompts a review writes.
- The effect of 30 test prompts in place of 20 on that chance.
- The rate at which it changes with a new explanation and new test prompts, from two new readings of 16 neurons, one on each of two corpora.

The paper answers research question 2, *How reliable is one verdict?* ([research questions](../../docs/research-questions.md)).

## Related work

Bolukbasi et al. (2021) found that the top activating sentences of a direction in BERT show a clear pattern within one dataset, but a different pattern in another. They called this an interpretability illusion. Their units are directions, and their evidence is the pattern of the top examples, not a test of an explanation. Our scan measurements ask a related question of a verdict: with the explanation fixed, does it hold when the scan comes from another corpus?

Huang et al. (2023) test GPT-4's explanations of GPT-2 XL's neurons by their precision and recall on new inputs, and by interventions. They find the explanations far from faithful. Oikarinen et al. (2025a) show that several common metrics for neuron explanations barely move when the explanation changes a lot, and give two sanity tests to find the metrics that do move. Balanced accuracy fails one of their tests when the concept is rare. Our review uses balanced accuracy on test prompts that are about half hard negatives, so a rare concept is not rare among them. Here we ask a related question: how much does the metric move when the explanation stays the same? Yan et al. (2025) ask that question of vision neurons, whose explanation is the best concept from a fixed list. A bootstrap over the inputs often picks another concept, so one explanation is often one of several that the data support.

A review by a model is a measurement with its own noise. Wang et al. (2023) find that a language model's judgement of two answers changes with their order in the prompt. Zheng et al. (2023) find that a strong model agrees with expert humans about as often as the experts agree with each other, and that the judge's verdicts change with the order of the answers. Oikarinen et al. (2025b) asked crowd workers which of 15 images show a vision neuron's concept, and report a Fleiss' kappa of 0.19 to 0.27 between them. We measure the corresponding noise of our review by running parts of it again.

## Method

**Units.** Following Cammarata (2026), a *pole* is one sign of a neuron's activation, positive or negative. The units of the scan, repeated-review and new-reading measurements are poles of MLP neurons of GPT-2 small (Radford et al., 2019) and Qwen2.5-0.5B (Yang et al., 2024), drawn at random. Each was explained under one version of the review rule. The later reviews in our set come from every network in it, Pythia-70m and Qwen2.5-1.5B too.

**The review.** A model reads a scan of the pole: its top activating windows of a corpus and summary statistics. It writes an explanation that names the inputs on which the pole fires. A second model, which never sees the activations, writes test prompts. Most are hard negatives that resemble the explanation but should not fire the pole. The rest are new prompts that the explanation predicts will fire it. The pole fires on a prompt when its activation passes a quarter of its *scale*, the maximum activation on the scan. The explanation also predicts how small edits to some prompts change the activation, divided by the scale. The explanation *passes* when four tests all succeed. Specificity on the hard negatives must be at least 0.80, and sensitivity on the predicted firings at least 0.60. Balanced accuracy must be above a baseline built from the explanation's likely confounds, and the edits must have their predicted effect. Otherwise the explanation needs revision or is rejected. In what follows, a verdict *changes* when it goes from pass to not pass or back.

**Corpora.** The default corpus is the first 500 documents of pile-10k, a subset of the Pile (Gao et al., 2020), each cut to 3,000 characters. The other two corpora have the same size and cut. One is fineweb-edu, educational web text. The other is source code from `github-code-clean`, in many programming languages. A scan with a token budget reads a seeded sample of the corpus's documents. With the default budget of 200,000 tokens, a sample of pile-10k takes 422 to 477 of the 500 documents.

**Four kinds of change.** We change one part of the review at a time.

- *Another scan.* 40 explanations, 10 for each pair of network and first verdict (pass and not pass), drawn with seed 0 from the first readings of random poles. Each explanation keeps its test prompts and their measured activations. Only the scan changes: at sample seeds 1, 2 and 3 of pile-10k, as one scan pooled over the four seeds, on fineweb-edu and on code. The new scan gives a new scale, a new firing threshold, a new active share and new confound baselines. The review's rule then decides again, with no model involved. The same code with each explanation's own scan gives back every stored verdict.
- *New test prompts.* 30 explanations, 10 from each of three explaining models, drawn with seed 0. Each was reviewed three times by Claude Sonnet 5.5, three times by Claude Opus 5.5 and three times by Claude Haiku 5.5, with 20 test prompts a review and the same prompt each time. Each explanation was also reviewed twice more by Sonnet with 30 test prompts: 20 hard negatives and 10 predicted firings.
- *Later reviews in our set.* Some explanations of random poles in our set of tested explanations were reviewed again later. Each later review keeps the explanation and writes new test prompts. We compare each later verdict with the first: 63 pairs where the same model wrote both sets of test prompts, and 299 where another model did. These reviews were not drawn at random. A later review is asked for after an explanation passes, to check it, or after a review by the explaining model itself.
- *Two new readings.* 16 of the 40 explanations, the first 4 of each pair of network and first verdict. Each pole was explained again from a pile-10k scan and from a fineweb-edu scan, by Claude Opus 5.5, and each explanation got 20 new test prompts from Claude Sonnet 5.5. The model that wrote the test prompts saw one explanation only.

**Weighting.** The 40 explanations of the scan measurements have as many first passes as not. Our set of tested explanations has fewer passes. On 2026-12-10, its first readings of random poles were 50 passes and 215 not on GPT-2 small, and 63 passes and 96 not on Qwen2.5-0.5B. These counts are under the version of the review rule that the 40 used. So we also give each scan rate weighted to that mix. Each of the four cells of 10 gets the weight of its cell in our set.

**Statistics.** For explanations and units, intervals are 95% Wilson score intervals (Wilson, 1927). For the repeated reviews, the three pairs of reviews of one explanation are not independent, so the interval comes from a bootstrap over explanations, with 10,000 draws and seed 0. The later reviews in our set and the 30-prompt reviews have one pair for each explanation, and they use Wilson intervals. Balanced accuracy's variance is split four ways. A two-way analysis of variance over the three testing models, with one review in each cell, gives the explanation's part, the testing model's part and a residual. The variance among the three Sonnet reviews of each explanation is the *same-model noise*. The residual less that noise is the interaction of explanation and testing model. We fixed the statistics of the code, seed, pooled-scan and new-reading measurements before we ran them.

## How much does the scan move a verdict?

Little within one corpus, more across corpora (Figure 1, first group, and Table 1). Another sample seed of pile-10k changes the verdict of 1 of 40 explanations (2.5%, 95% interval 0.4% to 12.9%), and so does the pooled scan of four seeds. Weighted to our set, that is 5.1%. Both changes are the same explanation, of GPT-2 small L8/N1020+, which passes at every seed but seed 0. Its scale is 1.12 times larger at each other seed. The seed-0 sample left out the document with the pole's peak, and every other sample took it.

![Four groups of rows, each row a dot and an interval for the share of verdicts that change](media/ladder.svg)

**Figure 1.** New test prompts or a new explanation flip a neuron explanation's review verdict up to one time in three, but a new scan of the same corpus almost never does. Each row is one kind of change, with its 95% interval and the count of changed verdicts. The groups appear in order. First: another scan, with the explanation and its test prompts fixed. Second: repeated reviews of the same explanation with new test prompts. Third: later reviews in our set, also with the explanation fixed and new test prompts, which were not drawn at random. Last: two new explanations with new test prompts. For the scans, the open dot weights the rate to the mix of first passes in our set of tested explanations. The intervals of the two rows with 90 pairs come from a bootstrap over explanations.

Another corpus changes more verdicts. fineweb-edu changes 7 of 40 (17.5%, 8.7% to 32.0%), 17.0% weighted. Code changes 11 of 40 (27.5%, 16.1% to 42.8%), but only 14.8% weighted. All of code's changes are explanations that passed and now fail, and our set has few passes. Of the 20 explanations that passed, 11 fail on code. On fineweb-edu, 5 of the 20 fail and 2 of the other 20 now pass.

| Change of scan | Verdicts changed | Rate (95% interval) | Weighted to our set |
| --- | --- | --- | --- |
| Another sample seed of pile-10k | 1 of 40 | 2.5% (0.4–12.9%) | 5.1% |
| One scan pooled over four seeds | 1 of 40 | 2.5% (0.4–12.9%) | 5.1% |
| fineweb-edu | 7 of 40 | 17.5% (8.7–32.0%) | 17.0% |
| fineweb-edu, against the pooled scan | 6 of 40 | 15.0% (7.1–29.1%) | 11.9% |
| Source code | 11 of 40 | 27.5% (16.1–42.8%) | 14.8% |

**Table 1.** How often a new scan changes the verdict, with the explanation and its test prompts fixed. The seed rate is the same at each of seeds 1, 2 and 3. The fineweb-edu row against the pooled scan compares the fineweb-edu verdict with the verdict on the pooled pile-10k scan, not with the stored one.

**The scale explains the changes.** Figure 2 shows each explanation's scale on the other scan as a ratio of its own. Across the 120 seed rescans, the median ratio is 1.00, and the range is 0.82 to 1.12. 102 of the 120 ratios are within 0.1% of 1. On fineweb-edu, the median is 1.06, and the scale moves both ways, from 0.60 to 2.29. A smaller scale lowers the firing threshold, so more hard negatives fire. A larger one raises it, so fewer predicted firings fire. On code, the median is 0.85, with a range of 0.32 to 1.57. Each of the 11 explanations that fail on code has a ratio of 0.73 or less.

![Three rows of dots on a log axis of the scale ratio, with orange dots for explanations that fail](media/scales.svg)

**Figure 2.** The scan maximum hardly moves between samples of one corpus, but it moves both ways on another corpus, and mostly down on source code. Each dot is one explanation's scan maximum on another scan, divided by its maximum on its own pile-10k scan, on a log axis. An orange dot is an explanation that passed on its own scan and fails on the other. The seed row has three dots per explanation, one for each other seed. One pole of GPT-2 small, L6/N328−, has no dot on code, because it fires on 57% of the code scan's tokens, and a scan stops on a pole that fires on most tokens.

**Which test fails depends on the direction.** On code, 10 of the 11 explanations that fail fail the predicted effect of the edits, and 5 fail specificity. The edits' effects are divided by the scale, so a lower scale makes the same raw effect larger, and it leaves the explanation's tolerance. On fineweb-edu, where the scale moves less far and both ways, no explanation failed on the edits.

**A larger scan does not remove the corpus effect.** The pooled scan fixes the one explanation whose sample missed its peak. But fineweb-edu's verdicts still disagree with the pooled pile-10k verdicts for 6 of 40 explanations, 11.9% weighted, against 7 of 40 for the stored scan. The median absolute log ratio between the fineweb-edu scale and the pile-10k scale is 0.16 with either pile-10k scan. So the corpus effect comes from what the corpus contains, not from the size of its sample.

## How much do new test prompts move a verdict?

About as much as another web corpus, or more (Figure 1, second and third groups). When Sonnet reviews the same explanation again with the same prompt, the verdict changes in 16 of 90 pairs of reviews, 17.8% (bootstrap 8.9% to 28.9%). Opus also changes it in 17.8% of pairs, and Haiku in 13.3% (4.4% to 24.4%). When the test prompts come from another of the three models, it changes in 22 of 90 pairs, 24.4% (13.3% to 35.6%).

Opus's rate mixes two kinds of change. Its first review is about five weeks older than its other two, and those two alone change the verdict in only 10% of pairs, with a noise share of 9% of balanced accuracy's variance. The difference from the first review is larger than chance (p = 0.0006). The definition of the testing agent changed between the dates, and the model behind the name may have changed too. So reviews from one day can agree better than the reviews in our set, which come from many dates.

**Later reviews in our set agree less.** When the same model wrote both sets of test prompts, the verdict changes in 10 of 63 pairs (15.9%, 8.9% to 26.8%). When another model wrote them, it changes in 93 of 299 pairs (31.1%, 26.1% to 36.6%). Both keep the explanation. These pairs are not a random sample: a later review follows a pass, or a review by the explaining model itself. They also span months, every network in our set and several testing models. So they show how much verdicts in our set move, not the noise of one review.

| Part of balanced accuracy's variance | Share |
| --- | --- |
| Explanation | 59.8% |
| Same-model noise | 20.6% |
| Testing model | 11.0% |
| Interaction of explanation and testing model | 8.6% |

**Table 2.** Where the variance of balanced accuracy over the reviews of 30 explanations comes from, with Sonnet's three reviews for the same-model noise.

**The explanation decides most of the verdict** (Table 2). That is the part a review should measure. But the same-model noise is about twice the testing model's part: which test prompts one review happens to write moves balanced accuracy more than which model writes them. With Opus or Haiku in place of Sonnet, the noise share is 21.5% and 26.7%, so the noise is not one model's habit.

**The noise comes from two tests.** Between two Sonnet reviews of one explanation, specificity changes from pass to fail or back in 20.0% of pairs, and the confound baseline in 15.6%. Sensitivity changes in 4.4%. The other tests depend on the explanation and its edits, not on the test prompts, so they do not change. A review writes about 13 hard negatives, so one hard negative that fires moves specificity by about 0.08, and a single prompt can cross the 0.80 line.

**Thirty test prompts cut the flips** (Table 3). With 20 hard negatives and 10 predicted firings, two Sonnet reviews of the same explanation agree on pass against not pass in 90% of pairs, against 82.2% with 20 prompts. The verdict changes for 3 of 30 explanations (10.0%, 3.5% to 25.6%), against 17.8% (8.9% to 28.9%) with 20. The intervals overlap, and one of the three pairs of 20-prompt reviews also agreed in 90% of pairs. Specificity changes in 6.7% of pairs and the confound baseline in 3.3%. The review now asks for 30 test prompts.

| Test prompts per review | Pairs that agree | Specificity changes | Confound baseline changes | Sensitivity changes |
| --- | --- | --- | --- | --- |
| 20 (three reviews) | 82.2% | 20.0% | 15.6% | 4.4% |
| 30 (two reviews) | 90.0% | 6.7% | 3.3% | 6.7% |

**Table 3.** How often two Sonnet reviews of one explanation agree on pass against not pass, and how often each test changes between them, by the number of test prompts.

## How much does a new reading move a verdict?

About as much as new test prompts from another model (Figure 1, last group, and Table 4). We explained 16 poles again, once from a pile-10k scan and once from a fineweb-edu scan. Each new explanation got its own new test prompts. The two new verdicts differ for 5 of the 16 (31.2%, 14.2% to 55.6%). That is about the size of the change between later reviews in our set by another testing model, which keep the explanation. So this sample shows no corpus effect larger than the noise of the review, but with 16 units it cannot exclude an effect of about 20 points.

| Comparison of verdicts, 16 poles | Differ | Rate (95% interval) |
| --- | --- | --- |
| New reading on pile-10k against new reading on fineweb-edu | 5 | 31.2% (14.2–55.6%) |
| New reading on pile-10k against the first reading | 10 | 62.5% (38.6–81.5%) |
| New reading on fineweb-edu against the first reading | 5 | 31.2% (14.2–55.6%) |

**Table 4.** How often the verdicts of the two new readings and the first reading of 16 poles differ. Both new readings saw the pole's earlier attempts in their prompt, and the first reading did not.

**The new readings learned from the old ones.** The prompt of a new reading shows the pole's earlier attempts, with the test prompts that broke them. So the comparison with the first reading is not fair. Of the 8 poles whose first explanation did not pass, 6 pass on pile-10k, and their new explanations name the test prompts that broke the old ones. The comparison of the two new readings is fair, because both saw the same history.

**A flipped verdict is not always a different idea.** One reader compared each pole's two new explanations. For 9 poles they state the same idea in other words, for 6 they share part of the idea, and for 1 they differ. Of the 5 poles whose verdicts differ, 1 has the different idea, 3 share part of it and 1 has the same idea. So most of the noise of a new reading is in its test prompts and its tests, not in which idea the explaining model chose.

## Discussion

The kinds of change form a ladder. A new sample of the same corpus changes almost no verdicts. Another corpus or new test prompts change one in six to one in four. Later reviews in our set by another testing model, and two new explanations of one pole, change about one in three. Each step adds a part of the review that a model writes or that the corpus chooses. The test prompts are the part that moves the verdict most, because the explanation is fixed in every row of the ladder but the last.

Two parts are cheap to fix, and we have fixed one. The scan's sample noise is small, and a pooled scan removes it. The noise of the test prompts was the largest part of a verdict's variance after the explanation itself, and 30 test prompts in place of 20 cut its flips from 17.8% to 10.0%, although the intervals overlap. The review asks for 30 since this measurement.

Two parts are not fixed. First, a verdict is a claim at the scale of one corpus. On code, most poles fire less strongly, and about half the explanations that passed then fail their edit predictions or their specificity. This is like the finding of Bolukbasi et al. (2021) that a unit's top examples show another pattern on another dataset, but here the explanation stays the same and only its scale moves. A scale that varies less between corpora would have to come from a reference corpus that mixes them, which is a choice of what the explanation is about. Second, a new reading differs from the first in 10 of 16 verdicts on pile-10k. Part of that is a better explanation, written with the old one's failures in view. Part is noise, and our 16 new readings cannot separate the two.

For the shares in our other papers, this means that a single pole's verdict is unreliable. Over many poles, flips in both directions partly cancel, but not fully: whether the noise raises or lowers a share depends on how many explanations sit just above or below a test's threshold, which we did not measure. The scan's corpus can shift verdicts in one direction, as code does, so a share is a share on pile-10k.

## Limitations

- **Small samples.** The scan measurements use 40 explanations, the test-prompt measurements 30, and the new readings 16. Their intervals are wide, and the code rate's interval spans from 16% to 43%.
- **The later reviews are not a random sample.** An explanation is reviewed again after it passes or after a review by its own explaining model, so the 31.1% of later reviews may be larger or smaller than the change of a random new review.
- **No second new reading on the same corpus.** The new readings on two corpora are compared only with each other and with the first reading, which saw no history. A second new reading on pile-10k would measure the noise of a new reading without the history, and so tell whether the corpus adds to it. Issue #11956 holds this.
- **One reader, not blind.** The comparison of the two new explanations was made by one reader, who knew each explanation's corpus and verdict.
- **The test prompts were written for pile-10k.** In the scan measurements, the explanation and its test prompts are fixed. On code, the test prompts are natural-language text written for an explanation of a pile-10k scan, and only the scale and the baselines come from code.
- **Two small networks.** Apart from the later reviews in our set, all units are from GPT-2 small and Qwen2.5-0.5B, under one version of the review rule.

## Conclusion

One adversarial review of a neuron explanation is a noisy reading. With the explanation fixed, a new sample of the same corpus changes 2.5% of verdicts, another corpus 17.5% to 27.5%, and new test prompts 17.8% to 24.4%. Later reviews in our set by another testing model change 31.1%, and two new explanations of one pole differ in 5 of 16. Which test prompts a review writes moves balanced accuracy about twice as much as which model writes them, and 30 test prompts in place of 20 cut the flips from 17.8% to 10.0%. Explanations that pass on one corpus often fail on source code, where their poles fire less strongly. A share of passing poles is therefore a share on one corpus, measured with noise that a single pole's verdict does not show.

## References

- Bolukbasi, T., Pearce, A., Yuan, A., Coenen, A., Reif, E., Viégas, F., & Wattenberg, M. (2021). *An interpretability illusion for BERT*. [arXiv:2104.07143](https://arxiv.org/abs/2104.07143).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Gao, L., Biderman, S., Black, S., Golding, L., Hoppe, T., Foster, C., Phang, J., He, H., Thite, A., Nabeshima, N., Presser, S., & Leahy, C. (2020). *The Pile: An 800GB dataset of diverse text for language modeling*. [arXiv:2101.00027](https://arxiv.org/abs/2101.00027).
- Huang, J., Geiger, A., D'Oosterlinck, K., Wu, Z., & Potts, C. (2023). *Rigorously assessing natural language explanations of neurons*. [arXiv:2309.10312](https://arxiv.org/abs/2309.10312).
- Oikarinen, T., Yan, G., & Weng, T.-W. (2025a). *Evaluating neuron explanations: A unified framework with sanity checks*. International Conference on Machine Learning. [arXiv:2506.05774](https://arxiv.org/abs/2506.05774).
- Oikarinen, T., Yan, G., Kulkarni, A., & Weng, T.-W. (2025b). *Beyond top activations: Efficient and reliable crowdsourced evaluation of automated interpretability*. [arXiv:2506.07985](https://arxiv.org/abs/2506.07985).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. OpenAI. [openai.com](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Wang, P., Li, L., Chen, L., Cai, Z., Zhu, D., Lin, B., Cao, Y., Liu, Q., Liu, T., & Sui, Z. (2023). *Large language models are not fair evaluators*. [arXiv:2305.17926](https://arxiv.org/abs/2305.17926).
- Wilson, E. B. (1927). *Probable inference, the law of succession, and statistical inference*. Journal of the American Statistical Association, 22(158), 209–212. [doi:10.2307/2276774](https://doi.org/10.2307/2276774).
- Yan, G., Oikarinen, T., & Weng, T.-W. (2025). *Faithful and stable neuron explanations for trustworthy mechanistic interpretability*. Mechanistic Interpretability Workshop at NeurIPS 2025. [arXiv:2512.18092](https://arxiv.org/abs/2512.18092).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).
- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., Wu, Z., Zhuang, Y., Lin, Z., Li, Z., Li, D., Xing, E. P., Zhang, H., Gonzalez, J. E., & Stoica, I. (2023). *Judging LLM-as-a-judge with MT-Bench and Chatbot Arena*. NeurIPS 2023 Datasets and Benchmarks Track. [arXiv:2306.05685](https://arxiv.org/abs/2306.05685).

## Appendices

### Reproduce

Each measurement has its own analysis page in `docs/analyses/`, with its rows and the commands that made them: `scale-seed-stability.md`, `pooled-scale.md`, `corpus-stability.md`, `code-corpus-stability.md`, `verdict-stability.md` (with its 30-prompt and Opus and Haiku sections), `reviewer-crossover.md`, `registry-stats.md` and `free-hypothesis-corpus.md`. The corpora are pinned:

| Corpus | Source | Revision | Licence | SHA-256 of the 500 documents |
| --- | --- | --- | --- | --- |
| pile-10k | `NeelNanda/pile-10k` | `127bfedc` | bigscience-bloom-rail-1.0 | `ded48cfc…` |
| fineweb-edu | `HuggingFaceFW/fineweb-edu`, `sample/10BT` | `87f09149` | odc-by | `3e64a923…` |
| Code | `codeparrot/github-code-clean` | `c48d40f9` | Apache-2.0 card, and each file keeps its repository's licence | `549de3dd…` |

```bash
uv run open-interpretability corpus --dataset github-code --docs 500 --seed 0 \
    --max-chars 3000 --out github-code.jsonl
uv run python scripts/verdict_reliability_results.py
uv run python scripts/paper_figures.py
```

`verdict_reliability_results.py` reads the rows of the analysis pages and writes `results.jsonl`. Its tables are the rate of each source of change (`source`), the variance parts (`variance`), the test flips by number of test prompts (`probes`), the same-model noise of each testing model (`reviewer_noise`) and the tests that fail on code (`code_gates`). It also holds the verdicts of the new readings (`fresh`) and each scale ratio (`scale`).

### Models and agents

Claude Opus 5.5, as an agent in Claude Code, planned the measurements, wrote the scripts and wrote this paper. In the new readings, Claude Opus 5.5 wrote the explanations and Claude Sonnet 5.5 the test prompts. The repeated reviews used Claude Sonnet 5.5, Opus 5.5 and Haiku 5.5. The first readings came from the explaining and testing models named in their records.
