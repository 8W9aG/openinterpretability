# How many random native neuron poles get an explanation that passes an adversarial review?

Cammarata (2026) argues that most neurons of a language model already do one main job, and estimates about 90% of neuron poles for Qwen3-32B. Gao (2026) replies that a pattern that fits a neuron's top examples does not show that the neuron is understood. We measure a stricter share on four small models: the share of randomly drawn MLP neuron poles whose explanation passes an adversarial review. A second model writes test prompts to break each explanation, and a fixed rule on the pole's activations decides. Of 2,623 random poles, 23.9% passed on the first explanation (95% interval 22.3% to 25.6%), and 29.5% have a passing explanation now. The share is 16.2% for Pythia-70m, 22.4% for GPT-2 small, 31.4% for Qwen2.5-0.5B and 23.1% for Qwen2.5-1.5B. In GPT-2 and Pythia-70m, the scan skips about 85% of negative poles as always on. Counted as failures, they lower the two models' shares to 13.4% and 9.3%. The model that writes the explanation moves the share more than the network does: on Qwen2.5-0.5B, from 11.8% to 73.3%. A second review of the same explanation agrees with the first with a kappa of only 0.381. So these shares are lower bounds that depend on the explainer and on the review, not a property of the networks alone.

**Status:** Preprint. Work left: #9152 (more draws for each model with one explaining model, and a refresh of the shares).

## Introduction

Whether a network's neurons are clean decides how interpretability should start. If most neurons do one job, one can read the network in its own basis. If not, one must first learn a new basis, such as a sparse dictionary. Elhage et al. (2022) give the case for the second view: a network can store more features than it has neurons, in superposition, so that one neuron answers to several of them. Cammarata (2026) argues for the first view. He reports that about 90% of Qwen3-32B's neuron poles have one main job, and about 70% of 500 neurons of GPT-2 XL look like roughly one thing. He holds that much of the polysemanticity that earlier work reported came from weak tools. Gao (2026) answers that a fit to the top examples is not enough. A neuron can fire on only part of what its pattern covers, and its weak activations can mean something else.

Neither essay reports a share that a test could fail. This paper reports one. We draw MLP neuron poles at random from four models and ask a model to explain each from a scan of a corpus. A second model then writes test prompts that try to break the explanation, and a fixed rule on the pole's activations decides whether it passes. The share of random poles that pass is a lower bound on the share that are clean, under one definition of an explanation.

The paper's contributions are these:

- The share of random poles with a passing explanation, for Pythia-70m, GPT-2 small, Qwen2.5-0.5B and Qwen2.5-1.5B, by pole and layer. We count the first explanation, the current one and any that ever passed.
- The same share over every random draw, with the draws that the scan skipped as dead or always on counted as failures.
- A breakdown by the model that wrote the explanation, with each network's share weighted to one mix of these models.
- The agreement between two reviews of the same explanation, as a bound on how far one review can be trusted.
- The history of the pooled share as the set of poles grew, which shows why an earlier estimate of 25.1% has fallen.

The paper answers research question 1, *Are native MLP neurons clean?* ([research questions](../../docs/research-questions.md)).

## Related work

Elhage et al. (2022) show in toy models that a network can represent more sparse features than it has dimensions. Then single neurons respond to several unrelated features. Gurnee et al. (2023) find, with sparse linear probes, that some features of language models are spread over many neurons, while others sit in single neurons. Their result is the empirical form of the question that this paper asks: what share of neurons are of the second kind?

Cammarata (2026) reads neuron poles with raw activations, long contexts and both signs of each neuron. Under that reading he finds most poles clean, in vision models and in Qwen3-32B and GPT-2 XL. His shares come from preliminary audits, with no agreement between raters and no baseline. Gao (2026) lists what such an audit can miss: a pattern that fits every top example need not fire the neuron on every instance of the pattern. Our review tests that converse directly, with prompts that the explanation predicts will fire the pole.

Oikarinen et al. (2025) show that several common metrics for neuron explanations fail simple sanity tests. Our pass rule uses balanced accuracy, one of the metrics that they find too lenient for rare concepts. Voita et al. (2023) find that many neurons of large OPT models are dead, or fire on a few tokens only. Dead and always-on neurons are the draws that our scan skips.

## Method

**Units.** Following Cammarata (2026), a *pole* is one sign of a neuron's activation, positive or negative. The four models are Pythia-70m (Biderman et al., 2023), GPT-2 small (Radford et al., 2019), Qwen2.5-0.5B and Qwen2.5-1.5B (Yang et al., 2024). Each unit is one pole of one MLP neuron, drawn at random from the model's MLP neurons and their two signs. Poles that an agent chose on purpose are left out, as are tests of an explanation borrowed from another model. That leaves 2,623 random poles with at least one review, read on 2026-12-04 from 5,595 experiment records.

**The review.** A model reads a scan of the pole: its top activating windows of a text corpus and summary statistics. It writes an explanation that names the inputs on which the pole fires. A second model, which never sees the activations, writes 10 to 30 test prompts. Some are hard negatives that resemble the explanation but should not fire the pole. Others are new prompts that the explanation predicts will fire it. The pole fires on a prompt when its activation passes a threshold at a quarter of its maximum activation on the corpus. The explanation *passes* when the pole's activations on the test prompts pass a specificity threshold of 0.80, a sensitivity threshold of 0.60 and the review's causal tests. Otherwise the review asks for a revision or rejects the explanation.

**Three shares.** The *first-reading* share counts a pole as passing when its first reviewed explanation passed. It is the cleanest estimate, because later attempts are not random: an agent revisits a pole when it thinks a revision might pass. The *standing* share counts a pole whose current explanation passes, after revisions and new attempts. The *ever* share counts a pole with any explanation that ever passed. A pole is *contested* when one review passed an explanation and another rejected it. Three poles are contested.

**Draws.** Since 2026-10-29, each random draw is recorded even when the scan stops before any explanation. The scan stops on a *dead* pole, which never fires on the corpus, and on a *default-on* pole, which fires on most tokens. The second share over all draws counts these stops as failures. We compute it only over draws since that date, so the audited poles in it are the ones drawn since then.

**Statistics.** Intervals are 95% Wilson score intervals (Wilson, 1927). To test whether the share varies across layers, we permute the layer labels within a model 10,000 times and compare the spread of the per-layer shares. To compare the models across their different depths, we split each model into four bands of relative depth and run the same test on the bands.

**Weighting by explaining model.** Three models wrote the explanations of nearly every pole: Claude Opus 5.5, DeepSeek Flash and Muse Spark 1.3. Their mix differs by network. We give each of them a weight $w_p$ equal to its share of the pooled poles: 0.081, 0.476 and 0.444. A network's weighted share is then $\sum_p w_p \hat{s}_{p}$, where $\hat{s}_{p}$ is the explaining model's first-reading share on that network. The other three models wrote 30 explanations, all on Qwen2.5-0.5B, and are left out of the weighting.

**Agreement between reviews.** Some explanations were reviewed twice, with new test prompts each time. For each pair of the first and a later review, we compare pass against not pass. Cohen's kappa (Cohen, 1960) adjusts the agreement for chance. Its 95% interval comes from Cohen's standard error, or from a bootstrap over the pairs when there are fewer than 100. We report it for all pairs, and split by whether the later review's test prompts came from the same model as the first.

## How many random poles pass?

About one in four (Figure 1). Of 2,623 random poles, 628 passed on the first reading, 23.9% (22.3% to 25.6%). The standing share is 29.5% (27.8% to 31.3%), and 31.0% of poles had a passing explanation at some time. Most poles that failed did not fail outright: 1,260 first reviews asked for a revision, and 735 rejected the explanation.

![Three dots per model: audited poles, explainer mix fixed, and all draws](media/shares.svg)

**Figure 1.** About one random native neuron pole in four gets an explanation that passes review (23.9%), and fewer once the draws that the scan skips are counted. Each model has three rows. The top row counts the audited poles. The middle row weights the explaining models as in the pooled data. The bottom row counts every random draw since 2026-10-29, with the skipped draws as failures. The bars are 95% Wilson intervals, and the vertical line is the pooled share.

The four networks differ (Table 1):

| Network | First reading | Standing | All draws | Explainer mix fixed |
| --- | --- | --- | --- | --- |
| Pythia-70m | 104 / 642, 16.2% (13.6–19.2) | 154, 24.0% | 104 / 1,120, 9.3% (7.7–11.1) | 16.0% |
| GPT-2 small | 189 / 842, 22.4% (19.8–25.4) | 220, 26.1% | 158 / 1,178, 13.4% (11.6–15.5) | 24.1% |
| Qwen2.5-0.5B | 271 / 862, 31.4% (28.4–34.6) | 326, 37.8% | 80 / 301, 26.6% (21.9–31.8) | 28.5% |
| Qwen2.5-1.5B | 64 / 277, 23.1% (18.5–28.4) | 75, 27.1% | 64 / 277, 23.1% (18.5–28.4) | 23.5% |

**Table 1.** The pass rate of each network, four ways. First reading: passing poles of the audited poles, with a 95% interval. Standing: poles whose current explanation passes. All draws: the stopped draws count as failures. Explainer mix fixed: each explaining model has the same weight on every network.

**Poles.** In GPT-2 and Pythia-70m, negative poles rarely pass. GPT-2's negative poles passed 9 of 126 times (7.1%), against 180 of 716 positive poles (25.1%). Pythia-70m's passed 4 of 81 times (4.9%), against 100 of 561 (17.8%). Both models use GELU, which bounds a neuron's negative activations above $-0.17$. The Qwen models use SwiGLU, whose negative side is not bounded. There the negative poles pass as often as the positive ones, or more: 143 of 425 (33.6%) against 128 of 437 (29.3%) in Qwen2.5-0.5B.

**Draws.** The scan skipped 85.0% of GPT-2's negative draws (465 of 547) and 85.5% of Pythia-70m's (478 of 559) as default-on. It skipped 3 of GPT-2's 631 positive draws as dead, and no Qwen draw. Counted as failures, these skips cut the two GELU models' shares to 13.4% and 9.3%. The Qwen shares change less, and only because the draws since 2026-10-29 are a later, smaller sample.

**Layers.** The share varies by layer in GPT-2 ($p = 0.018$). Its middle layers 4 to 7 pass 89 of 291 times (30.6%), against 56 of 343 (16.3%) in layers 0 to 2 and 10 to 11. Qwen2.5-1.5B is at the edge ($p = 0.050$), and Qwen2.5-0.5B ($p = 0.35$) and Pythia-70m ($p = 0.47$) show no layer effect. Over the four models, the four bands of relative depth pass at 23.6%, 26.2%, 24.0% and 22.1% ($p = 0.43$).

## Which matters more: the network or the explaining model?

The explaining model (Figure 2). On each network, Claude Opus 5.5 has the highest share and Muse Spark 1.3 the lowest. On Qwen2.5-0.5B, the shares are 73.3% (66 of 90), 36.5% (159 of 436) and 11.8% (36 of 306). Across networks, DeepSeek Flash ranges only from 20.3% on Pythia-70m to 36.5% on Qwen2.5-0.5B, and Muse Spark 1.3 from 9.5% to 14.6%.

![Dots per explaining model and network, with intervals](media/explainers.svg)

**Figure 2.** The model that writes the explanation moves the pass rate more than the network that is explained. Each row is one network under one explaining model, with its 95% Wilson interval. The right-hand label gives passes and units. Claude Opus 5.5 explained fewer poles, so its intervals are wide.

Weighting the explaining models to one mix narrows the networks' range from 15.2 points (16.2% to 31.4%) to 12.5 points (16.0% to 28.5%). Qwen2.5-0.5B's share falls most, from 31.4% to 28.5%, because Claude Opus 5.5 explained more of its poles, and Muse Spark 1.3 fewer, than of the pooled poles. So about a fifth of the spread between networks comes from which model explained them. The rest remains: Pythia-70m's poles pass least under every explaining model.

**Corpus.** Early explanations used a short built-in sample of text instead of a real corpus. They pass less often: 22 of 155 on GPT-2 (14.2%) against 167 of 687 (24.3%), and 28 of 289 on Qwen2.5-0.5B (9.7%) against 243 of 573 (42.4%). The built-in sample was used only in the first weeks, so this gap also contains changes in the explaining models and in the review over that time.

## How far does one review agree with another?

Moderately. Of 362 pairs of a first and a later review of the same explanation, 259 agree on pass against not pass (71.5%), a kappa of 0.381 (95% interval 0.280 to 0.482). Of 131 explanations that passed first, 78 passed again (59.5%). Of 231 that did not pass first, 50 passed later (21.6%). When the later test prompts came from the same model as the first, kappa is 0.541 over 63 pairs (0.260 to 0.776). When they came from another model, it is 0.344 over 299 pairs (0.233 to 0.455). The intervals overlap, so this doesn't show that a review by the same model agrees better. Some explanations give more than one pair, so the true intervals are a little wider.

So one review is a noisy reading. A pole's single first reading can miss a sound explanation, and can pass a weak one. The standing share, which allows a second chance, is therefore 5.6 points above the first-reading share, and part of that gap is noise.

## Why has the estimate fallen?

The pooled share fell as networks and explaining models were added (Figure 3). In the week to 2026-10-26, almost every pole was from Qwen2.5-0.5B, and 36.5% passed. By 2026-11-14, when we first estimated the share, it was 25.1% of 1,711 poles. GPT-2's poles, then Qwen2.5-1.5B's and Pythia-70m's, all pass less than Qwen2.5-0.5B's.

![The pooled share falls week by week while each network's line stays level](media/growth.svg)

**Figure 3.** The pooled pass rate fell from 36.5% to 23.9% as networks and explaining models were added, while each network's own rate moved less. Each line is one network's cumulative first-reading share at the end of each week. The thick line pools the networks. The weeks appear in order.

After its second week, each network's own share stayed within five points: Qwen2.5-0.5B between 29.9% and 31.4%, GPT-2 between 20.6% and 22.4%. So the fall in the pooled share is mostly a change in the mix of poles, not a change in how often a given network's poles pass. A pooled share is an average over a mix that we chose, and it should be reported with its mix.

## Discussion

Our shares are far below Cammarata's 90% and 70%. Three reasons stand out, and the data bound two of them.

First, the review is stricter than an audit. An auditor asks whether a pole has one main job. The review asks whether an explanation predicts the pole's activations on prompts written to break it, at fixed thresholds. A pole with one job can still fail, if its explanation is too broad or too narrow. Gao's (2026) objection, that a fit to the top examples is not enough, is exactly what the review tests. So our share is a lower bound on the share that is clean, while Cammarata's is closer to an upper bound.

Second, the explainer matters more than the network. Claude Opus 5.5 passed 73.3% of Qwen2.5-0.5B's poles, against 11.8% for Muse Spark 1.3 on the same network. If the best explainer had explained every pole, the share might be two to three times higher. This agrees with Cammarata's view that apparent polysemanticity often reflects the tool. It does not tell whether a still better explainer would reach his shares.

Third, the networks are small. Pythia-70m and GPT-2 small have 2,048 and 3,072 neurons a layer, against 25,600 in Qwen3-32B. Elhage et al. (2022) predict more superposition when a network has fewer neurons for its features. Pythia-70m, the smallest, passes least under every explaining model. Qwen2.5-1.5B does not pass more often than Qwen2.5-0.5B, however, so the data show no clear trend with size.

The negative poles of the GELU models are a separate case. About 85% of them fire on most tokens, so the scan skips them. Of those that are audited, fewer than one in fourteen passes. An always-on negative pole may act as a bias rather than a feature, which no explanation of the form "fires on X" can capture. Counting such poles as failures, as the all-draws share does, may therefore understate how clean these networks are.

## Limitations

- **One review, with noise.** A second review agrees with the first with a kappa of 0.381 (0.280 to 0.482). The first-reading share is unbiased for this review, but any single pole's result is unreliable.
- **The explaining models are not balanced.** Each network had a different mix of explaining models, and Claude Opus 5.5 explained only 210 poles. The weighted shares adjust for the mix, but not for changes in the review over time.
- **The draws are recorded only since 2026-10-29.** The all-draws share leaves out the earlier draws, which include most of Qwen2.5-0.5B's.
- **Small models only.** The largest network has 1.5 billion parameters. The shares may differ for networks of Cammarata's size.
- **The threshold is fixed.** The pole fires above a quarter of its maximum activation. Weaker activations, which Gao (2026) argues can matter, are not tested.

## Conclusion

About one random native neuron pole in four, 23.9%, gets an explanation that passes an adversarial review on its first reading, across four small language models. Counting the always-on negative poles that the scan skips, the share falls to 9% to 27% by network. The model that writes the explanation moves the share more than the network does, and two reviews of one explanation agree only moderately. So under this protocol, native neurons are far from 90% clean, but the measured share is a lower bound that a better explainer and a more reliable review would raise.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. International Conference on Machine Learning. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Cohen, J. (1960). *A coefficient of agreement for nominal scales*. Educational and Psychological Measurement, 20(1), 37–46. [doi:10.1177/001316446002000104](https://doi.org/10.1177/001316446002000104).
- Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., Kravec, S., Hatfield-Dodds, Z., Lasenby, R., Drain, D., Chen, C., Grosse, R., McCandlish, S., Kaplan, J., Amodei, D., Wattenberg, M., & Olah, C. (2022). *Toy models of superposition*. Transformer Circuits Thread. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652).
- Gao, L. (2026). *Neural networks are not already clean*. LessWrong. [lesswrong.com](https://www.lesswrong.com/posts/Dkh7pXKjoNWkkxQDz/neural-networks-are-not-already-clean).
- Gurnee, W., Nanda, N., Pauly, M., Harvey, K., Troitskii, D., & Bertsimas, D. (2023). *Finding neurons in a haystack: Case studies with sparse probing*. Transactions on Machine Learning Research. [arXiv:2305.01610](https://arxiv.org/abs/2305.01610).
- Oikarinen, T., Yan, G., & Weng, T.-W. (2025). *Evaluating neuron explanations: A unified framework with sanity checks*. International Conference on Machine Learning. [arXiv:2506.05774](https://arxiv.org/abs/2506.05774).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. OpenAI. [openai.com](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Voita, E., Ferrando, J., & Nalmpantis, C. (2023). *Neurons in large language models: Dead, n-gram, positional*. [arXiv:2309.04827](https://arxiv.org/abs/2309.04827).
- Wilson, E. B. (1927). *Probable inference, the law of succession, and statistical inference*. Journal of the American Statistical Association, 22(158), 209–212. [doi:10.2307/2276774](https://doi.org/10.2307/2276774).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### Reproduce

The shares come from the registry's parquet files, which the site build exports, or which the published site serves at `https://open-interpretability.com/data/`. This paper read the published files at commit `8d0022d79`, with 5,595 experiment records.

```bash
uv run open-interpretability build --output-dir build/site
uv run python scripts/registry_stats.py --site-dir build/site \
    --out docs/analyses/registry-stats.jsonl
uv run python scripts/native_clean_results.py
uv run python scripts/paper_figures.py
```

`registry_stats.py` writes every table, with the kappas in the `replications` rows (`verified_kappa`). `native_clean_results.py` keeps the paper's tables and adds the all-draws shares (`draw_adjusted`) and the weighted shares (`standardised`). The tables of explaining models use the `proposer` name of the records.

### Models and agents

Claude Opus 5.5, as an agent in Claude Code, planned the analysis, wrote the scripts and wrote this paper. The explanations and the test prompts came from the explaining and testing models named in the records.
