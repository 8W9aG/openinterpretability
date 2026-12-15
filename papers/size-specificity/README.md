# Do neurons become more specific as language models grow?

A larger model has more neurons for the same text, so each neuron may fire more narrowly and become easier to explain. We test this across three model families with three measures that can disagree. The first is activation sparsity: the share of held-out text on which a neuron fires, over every neuron. Within Pythia (70M to 1B), that share falls at each step, from 41.7% to 26.8% of 32-token segments. Within Qwen2.5, it falls from 10.0% at 0.5B to 8.0% at 1.5B and stays at 8.0% at 3B. On GPT-2, Stanford CRFM's GPT-2 medium (`arwen`) fires on fewer tokens than GPT-2 small (1.8% against 2.2%) but more segments (29.9% against 27.9%). The second measure is the precision of passing explanations on held-out text. On Qwen2.5, precision rises from 0.76 to 0.88, and the false-positive rate falls from 0.12 to 0.03. The third is adversarial review itself. Qwen2.5-1.5B's explanations pass more hard negatives, 89% against 78%, yet fewer random neurons pass, 24.9% against 31.5%. Activation sparsity falls early within a family and then flattens or depends on the training run. Narrower firing does not make neurons easier to explain, and passing explanations find fewer firing inputs.

**Status:** Preprint. Work left: #13045 (the GPT-2 medium and Qwen2.5-3B review and precision rungs).

## Introduction

A neuron that responds to several unrelated things is hard to explain in a sentence. One account of such neurons is superposition: a model stores more features than it has neurons, so that each neuron carries several (Elhage et al., 2022). A larger model has more neurons. If it does not store proportionally more features, each neuron needs to carry fewer of them. Its neurons would then fire on narrower sets of contexts, and a short explanation of each would hold more often. If that is true, explaining a model's own neurons gets easier as models grow.

Earlier work gives mixed answers. Gurnee et al. (2023) find that some features become sparser in larger Pythia models, while others stay the same or split into several neurons. Dravid et al. (2026) find that neurons which match across models become more selective with scale, and that the other neurons do not. Neither study asks whether the explanations of a model's neurons get better.

This paper asks that question for random neurons of three model families. Following Cammarata (2026), we study each neuron one sign at a time, and call one sign of a neuron a *pole*. We measure specificity in three ways, because they can disagree. One is how narrowly a pole fires on held-out text. One is how precise a passing explanation is on held-out text. The last is how often an explanation passes an adversarial review, and how many of the review's hard negatives it passes.

The question bears on research question 1, *Are native MLP neurons clean?* ([research questions](../../docs/research-questions.md)).

The paper's contributions are these:

- A measure of activation sparsity for every MLP pole of nine models in three families, on one held-out text, with intervals over documents. It is also given by quarter of the model's depth.
- The precision, true-positive rate and false-positive rate of passing explanations of random poles of Qwen2.5-0.5B and 1.5B, with one judge.
- The share of random poles whose explanation passes an adversarial review, and the share of hard negatives that the explanations pass, for four models.
- A finding that the three measures disagree: the poles of a larger model fire more narrowly, but they do not pass the review more often.

## Related work

**Superposition.** Elhage et al. (2022) show in toy models that a network can store more features than it has dimensions. In their models, this superposition gives polysemantic neurons, which respond to several unrelated features. If larger models need less superposition for the same text, their neurons should be more monosemantic. Cammarata (2026) argues that much of what looks like polysemanticity in native neurons comes from how they are read, not from superposition. Cammarata reads each sign of a neuron separately, as we do.

**Sparsity with scale.** Gurnee et al. (2023) fit sparse linear probes on the MLP neurons of seven Pythia models, from 70M to 6.9B parameters. They report that code languages and facts become sparser with scale, while parts of speech and compound words stay about the same. Some features split into several neurons in larger models, so that sparse probes show "less sparsity, not more" (Section 5.3). Their measure starts from labelled features. Ours starts from the neurons, and counts every one of them.

**Selectivity with scale.** Dravid et al. (2026) match neurons across independently trained models of Pythia, GPT-2, OPT and Qwen2.5. The matched neurons become more selective with scale, and the other neurons do not. They measure selectivity as the kurtosis of a neuron's output weights against the unembedding. We measure how often a pole fires on text, which needs no match and no unembedding.

**Explanation scoring.** Oikarinen et al. (2025) compare metrics that score a neuron explanation, and test which pass sanity checks. Our precision measure is a detection score: a judge model reads held-out windows and says which of them the explanation describes. Our earlier paper counted how often random poles of four models get an explanation that passes the review ([native neurons clean](../native-neurons-clean/README.md)). This paper breaks that count down by model size.

## Method

- **Models.** Pythia 70M, 160M, 410M and 1B, which saw the same data in the same order (Biderman et al., 2023). Qwen2.5 0.5B, 1.5B and 3B (Yang et al., 2024). GPT-2 small (Radford et al., 2019) and Stanford CRFM's GPT-2 medium (`arwen-gpt2-medium-x21`). We compare sizes within a family, because the families differ in their activation functions, data and tokenizers. Pythia and GPT-2 use GELU, and Qwen2.5 uses a gated MLP.
- **Poles.** A pole is one sign of one MLP neuron (Cammarata, 2026). It *fires* on a token when its activation reaches a quarter of its maximum, which is the review's threshold.
- **Text.** The first 500 documents of pile-10k, each cut to 3,000 characters. That is a sample of the Pile (Gao et al., 2020), which is Pythia's training data. Each model's tokenizer cuts the documents into windows of 128 tokens that do not overlap.

### Activation sparsity

- **Every pole.** We measure every pole of each model, not a sample.
- **Maximum.** Each pole's maximum comes from 400 fit windows. A further 800 held-out windows give the share, and no document has windows in both sets.
- **Share.** We cut each held-out window into four segments of 32 tokens. A pole's share is the fraction of segments in which it fires at least once. The first token of each window is left out, because its activations are often very large. We also report the fraction of tokens on which a pole fires.
- **Default-on poles.** A pole that fires on at least half of all tokens is *default-on*. We leave these out of the mean, and report them separately. Most negative poles of Pythia and GPT-2 are default-on, so the main results use positive poles.
- **Intervals.** 95% intervals come from 2,000 bootstrap resamples of the held-out documents.
- **Depth.** We also report the mean by quarter of the model's layers. A layer's quarter is its index times four, divided by the number of layers, rounded down.
- **Precision.** The models ran in bfloat16. On Pythia-70m, float32 gives the same mean share within 0.001.

### Explanations

The explanations come from our set of adversarial reviews of neuron poles, which are records in `wiki/experiments/`. We count only poles that were drawn uniformly at random, and only the first review of each.

- **The review.** A model reads a scan of the pole and writes an explanation that names the inputs on which the pole fires. A second model, which never sees the activations, writes 10 to 30 test prompts. Some are hard negatives that resemble the explanation but should not fire the pole. The explanation *passes* when the pole's activations on the test prompts meet a specificity threshold, a sensitivity threshold and causal tests.
- **Review specificity.** The share of first reviews that pass, with a Wilson (1927) interval. We also give the share of hard negatives on which the explanation was right, pooled over poles, with a bootstrap interval over poles.
- **Precision.** For each pole with a passing review that the judge `deepseek-flash` scored, we take its last such score. The score draws held-out windows that its scan never read: about as many on which the pole fires as on which it does not. The judge reads each window and the explanation, and says whether the explanation applies. We pool the judge's answers over poles. Precision is the share of windows that the judge picked on which the pole fires. The true-positive rate is the share of firing windows that it picked, and the false-positive rate the share of quiet windows that it picked. Intervals come from 2,000 bootstrap resamples of poles. We also give the share of all measured held-out windows on which the pole fires.
- **One judge.** The judge `deepseek-flash` scored the most passing poles of each model. Pythia-70m has no score from it, so the precision measure covers Qwen2.5 and GPT-2 only.

**Figures.** Figure 1 moves. It shows the models one at a time, from the smallest, so that a reader meets each step of the fall in turn.

## Do poles fire on less text as the model grows?

Yes, within both families. Figure 1 gives the mean share of held-out segments on which a positive pole fires.

![Within Pythia and within Qwen2.5, a typical neuron fires on fewer held-out text segments as the model grows](media/ladder.svg)

**Figure 1.** Within Pythia and within Qwen2.5, a typical neuron fires on fewer held-out text segments as the model grows. The mean share of held-out 32-token segments on which a positive pole reaches a quarter of its maximum, over every pole, against the number of MLP neurons on a log scale. The 95% intervals over documents are shorter than the dots.

**Table 1.** Activation sparsity of positive poles, bfloat16. "Segments" is the mean share of 32-token segments on which a pole fires, and "tokens" the mean share of tokens. The quartiles are of the segment share over poles.

| Model | Layers $\times$ width | Poles counted | Default-on | Segments (95% interval) | Tokens | Quartiles |
| --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | 6 $\times$ 2,048 | 12,262 | 26 | 0.417 (0.411–0.422) | 0.035 | 0.27, 0.40, 0.53 |
| Pythia-160m | 12 $\times$ 3,072 | 36,824 | 40 | 0.352 (0.346–0.358) | 0.026 | 0.22, 0.33, 0.47 |
| Pythia-410m | 24 $\times$ 4,096 | 98,286 | 16 | 0.310 (0.306–0.315) | 0.021 | 0.19, 0.29, 0.41 |
| Pythia-1b | 16 $\times$ 8,192 | 131,062 | 8 | 0.268 (0.264–0.272) | 0.018 | 0.15, 0.24, 0.35 |
| GPT-2 small | 12 $\times$ 3,072 | 36,648 | 76 | 0.279 (0.271–0.287) | 0.022 | 0.13, 0.22, 0.39 |
| GPT-2 medium (`arwen`) | 24 $\times$ 4,096 | 98,061 | 15 | 0.299 (0.292–0.306) | 0.018 | 0.11, 0.24, 0.52 |
| Qwen2.5-0.5B | 24 $\times$ 4,864 | 116,656 | 80 | 0.0999 (0.0984–0.1013) | 0.0073 | 0.022, 0.048, 0.107 |
| Qwen2.5-1.5B | 28 $\times$ 8,960 | 250,786 | 78 | 0.0804 (0.0791–0.0817) | 0.0055 | 0.017, 0.039, 0.086 |
| Qwen2.5-3B | 36 $\times$ 11,008 | 385,687 | 59 | 0.0801 (0.0785–0.0815) | 0.0053 | 0.014, 0.037, 0.084 |

Within Pythia, the mean falls at each step. Pythia-1b has about 11 times the neurons of Pythia-70m, and its poles fire on about a third fewer segments. The share of tokens falls by half, from 0.035 to 0.018. The whole distribution moves down, not only its mean: each quartile falls at each step. Within Qwen2.5, the mean falls by a fifth from 0.5B to 1.5B, from 0.0999 to 0.0804, and then stays level at 3B, 0.0801. Its token share and quartiles still edge down slightly, from 0.0055 to 0.0053. On GPT-2, GPT-2 medium (`arwen`) has a lower token share than GPT-2 small, 0.018 against 0.022, but a higher segment share, 0.299 against 0.279. Because `arwen` is a Stanford CRFM training run with inverse-layer-index attention scaling, that comparison mixes size with training differences.

The intervals are narrow, because each model has tens of thousands of poles and the held-out text has about 250 documents. They do not include the uncertainty of the choice of text, which we discuss in the Limitations.

Across families, the levels differ far more than the steps within a family. Qwen2.5's poles fire on between a quarter and a third as many segments as Pythia's. GPT-2 small has the same shape as Pythia-160m, but its mean share is lower, 0.279 against 0.352. We do not read these differences as an effect of size, because the families differ in activation function, data and tokenizer. In Qwen2.5's gated MLP, a neuron's activation is the product of two projections, so either sign can be large. Its negative poles fire about as often as its positive poles, 0.0989 and 0.0809. Most negative poles of Pythia and GPT-2 are default-on: 85% to 98%.

### Does the fall hold at each depth?

Figure 2 gives the Pythia means by quarter of the model's layers. In every quarter, Pythia-1b's poles fire on fewer segments than Pythia-70m's. In the first and third quarters, the mean falls at each step. In the second quarter, Pythia-160m is level with Pythia-70m, 0.407 against 0.404. In the last quarter, Pythia-410m is below Pythia-1b, 0.257 against 0.269. So the fall is not an effect of where the layers are, but it is not steady at each depth.

![In every quarter of the depth, Pythia-1b's neurons fire on fewer held-out segments than Pythia-70m's](media/bands.svg)

**Figure 2.** In every quarter of the depth, Pythia-1b's neurons fire on fewer held-out segments than Pythia-70m's. The mean share of held-out segments on which a positive pole fires, by quarter of the model's layers, for the four Pythia models. The blue line is Pythia-1b.

Within Qwen2.5, 1.5B's mean is below 0.5B's in every quarter: 0.072 against 0.090, 0.088 against 0.121, 0.099 against 0.119, and 0.063 against 0.070. Qwen2.5-3B drops further in the middle two quarters (0.070 and 0.088), stays level in the last (0.065), and rises in the first (0.099). On GPT-2, GPT-2 medium (`arwen`) is much sparser than GPT-2 small in the first two quarters (0.172 and 0.235 against 0.320 and 0.275), but fires on far more segments in the last two (0.363 and 0.425 against 0.275 and 0.248).

## Are passing explanations more precise in a larger model?

On Qwen2.5, yes. Table 2 gives the judge's results on held-out windows, for poles whose explanation passed the review.

**Table 2.** Detection on held-out windows by the judge `deepseek-flash`, for random poles whose explanation passed the review. Intervals are 95% bootstrap intervals over poles. "Fires on" is the share of all measured held-out windows on which the pole fires.

| Model | Poles | Precision | True-positive rate | False-positive rate | Fires on |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-0.5B | 171 | 0.759 (0.717–0.804) | 0.387 (0.343–0.431) | 0.116 (0.086–0.147) | 0.043 (0.033–0.055) |
| Qwen2.5-1.5B | 28 | 0.882 (0.820–0.955) | 0.302 (0.218–0.405) | 0.035 (0.011–0.063) | 0.012 (0.005–0.023) |
| GPT-2 small | 103 | 0.754 (0.704–0.811) | 0.419 (0.362–0.481) | 0.134 (0.091–0.182) | 0.213 (0.167–0.261) |

Qwen2.5-1.5B's passing explanations are more precise than 0.5B's, and the intervals do not overlap. The judge picks fewer quiet windows: its false-positive rate falls from 0.116 to 0.035. A passing pole of 1.5B also fires on fewer held-out windows, 1.2% against 4.3%, which agrees with the sparsity measure. The true-positive rate falls, from 0.387 to 0.302, but its intervals overlap.

So a passing explanation of the larger model describes its pole's inputs more narrowly. It finds a smaller part of the inputs that fire the pole, though that fall is not clear with 28 poles. GPT-2 small's precision and rates are close to Qwen2.5-0.5B's. Its passing poles fire on far more held-out windows, 21.3%, which agrees with its higher activation sparsity in Table 1.

## Do more random poles pass the review in a larger model?

No. Table 3 gives the share of random poles whose first review passed, and the share of hard negatives on which the explanation was right.

**Table 3.** The first review of each random pole. Intervals are 95%: Wilson for the passing share, and bootstrap over poles for the hard negatives.

| Model | Poles | Passed | Passing share | Hard negatives | Hard negatives right |
| --- | --- | --- | --- | --- | --- |
| Pythia-70m | 716 | 127 | 0.177 (0.151–0.207) | 14,298 | 0.588 (0.566–0.607) |
| GPT-2 small | 856 | 200 | 0.234 (0.207–0.263) | 11,124 | 0.663 (0.644–0.682) |
| Qwen2.5-0.5B | 873 | 275 | 0.315 (0.285–0.347) | 10,515 | 0.780 (0.764–0.797) |
| Qwen2.5-1.5B | 301 | 75 | 0.249 (0.204–0.301) | 4,924 | 0.894 (0.877–0.909) |

![Qwen2.5-1.5B's passing explanations are more precise than 0.5B's, but fewer of its random neurons pass review](media/measures.svg)

**Figure 3.** Qwen2.5-1.5B's passing explanations are more precise than 0.5B's, but fewer of its random neurons pass review. Each row is one measure, with 95% intervals. The open dot is Qwen2.5-0.5B and the filled dot Qwen2.5-1.5B. The note on the right says whether a higher or a lower value is more specific.

Figure 3 sets the two Qwen2.5 models side by side on each measure. Qwen2.5-1.5B's explanations are right on more of their hard negatives, 89.4% against 78.0%. On that part of the review, the larger model is more specific. Yet a smaller share of its random poles pass, 24.9% against 31.5%. The intervals overlap only a little. By quarter of the depth, 1.5B's passing share is lower in the middle two quarters, 0.20 against 0.31 and 0.29. In the first quarter, the two models are level, and in the last the gap is smaller, 0.26 against 0.30.

Pythia has reviews for its smallest model only, so the review measures give no Pythia ladder. Across families, the passing share and the hard-negative share both rise from Pythia-70m to GPT-2 small to Qwen2.5-0.5B. That order also follows the activation sparsity of the three models. But the families differ in many ways, and the reviews of each family come from a different mix of the models that write the explanations.

## Discussion

By every measure of how narrowly a pole fires, the poles of a larger model are more specific. Within Pythia and within Qwen2.5, a pole fires on less of the held-out text as the model grows. On Qwen2.5, a passing explanation picks fewer quiet windows, and is right on more of its hard negatives.

Narrower poles are not easier to explain, though. Qwen2.5-1.5B has fewer random poles with a passing explanation than 0.5B. Our reading is that the review asks for two things: an explanation must exclude the inputs that do not fire the pole, and it must include the inputs that do. A narrower pole makes the first easier. The fall in the true-positive rate suggests that the second gets harder. A pole of a larger model may fire on a narrow set that a short sentence does not name in full. We did not test this reading.

This agrees in part with the earlier work. Gurnee et al. (2023) find that some features become sparser with scale and that others split. Splitting would make each pole fire more narrowly, as we measure. Dravid et al. (2026) find that only the neurons which match across models become more selective. We find that the whole population of poles fires more narrowly, by a measure that is not theirs. Our measure counts how often a pole fires, and theirs how concentrated its effect on the output is.

For native-neuron explanation, the result is mixed. A larger model's poles are narrower, and their passing explanations are more precise. But the share of poles that get one does not rise, at least from Qwen2.5-0.5B to 1.5B. Explaining a larger model's neurons may need explanations that name more of what fires them, not narrower ones.

## Limitations

- **Two sizes of Qwen2.5 and one of GPT-2 in review and precision.** The review and precision measures still have one comparison within a family, Qwen2.5-0.5B against 1.5B. GPT-2 has one reviewed size. #13045 adds the review and precision rows for GPT-2 medium and Qwen2.5-3B once random audits exist.
- **Mixed training runs in GPT-2.** `stanford-crfm/arwen-gpt2-medium-x21` is a Stanford CRFM training run with inverse-layer-index attention scaling, not OpenAI's GPT-2 medium. Its sparsity step against `openai-community/gpt2` mixes size with training differences.
- **Few scored poles of Qwen2.5-1.5B.** Only 28 of its passing poles have a score from the judge. The precision intervals are wide, and the fall in the true-positive rate is not clear.
- **The review mix changes.** The models that write explanations and test prompts, and the protocol version, changed over the months of the reviews. Our earlier paper found that the model that writes the explanation moves the passing share more than the model under study ([native neurons clean](../native-neurons-clean/README.md)). The two Qwen2.5 models were not reviewed under one fixed mix, so the review measures may partly reflect it.
- **No reviews of the larger Pythia models.** The cleanest family has only the sparsity measure.
- **The maximum is a sample's.** Each pole's maximum comes from 400 windows. A larger model's poles may have rarer, larger peaks, which would raise its threshold and lower its share. Pythia-1b's poles see the same text as Pythia-70m's, so the fit sample is equal, but the tail of each pole's activations is not.
- **One text.** The sparsity measure reads one sample of the Pile, which is Pythia's training data and not Qwen2.5's. Another text could change the levels, and perhaps the steps.
- **Different tokenizers.** Within a family, the tokenizer is the same. Across families, a window of 128 tokens holds different text, so the levels are not comparable.
- **One seed.** Each Pythia size is one training run. The steps could include the variation between runs.
- **Positive poles only.** Most negative poles of Pythia and GPT-2 are default-on, so the main results leave them out.

## Conclusion

As a language model grows, its neurons fire on less text at first, then the pattern depends on family and depth. Within Pythia, from 70M to 1B, a positive pole's share of held-out segments falls from 41.7% to 26.8%, in each quarter of the depth. Within Qwen2.5, it falls from 10.0% at 0.5B to 8.0% at 1.5B and stays level at 8.0% at 3B. On GPT-2, Stanford CRFM's GPT-2 medium (`arwen`) has a lower token share than GPT-2 small (1.8% against 2.2%) but a higher segment share (29.9% against 27.9%). On Qwen2.5, passing explanations are more precise in 1.5B than 0.5B, 0.88 against 0.76. But fewer of 1.5B's random poles get an explanation that passes, 24.9% against 31.5%. So narrower firing does not make neurons easier to explain. The next tests are the review and precision rungs of #13045, and reviews of the larger Pythia models under one fixed mix of models.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. ICML 2023. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Dravid, A., Bahri, Y., Efros, A. A., & Gandelsman, Y. (2026). *Neuron populations exhibit divergent selectivity with scale*. NeurIPS 2026. [arXiv:2606.03990](https://arxiv.org/abs/2606.03990).
- Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., Kravec, S., Hatfield-Dodds, Z., Lasenby, R., Drain, D., Chen, C., Grosse, R., McCandlish, S., Kaplan, J., Amodei, D., Wattenberg, M., & Olah, C. (2022). *Toy models of superposition*. Transformer Circuits Thread. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652).
- Gao, L., Biderman, S., Black, S., Golding, L., Hoppe, T., Foster, C., Phang, J., He, H., Thite, A., Nabeshima, N., Presser, S., & Leahy, C. (2020). *The Pile: An 800GB dataset of diverse text for language modeling*. [arXiv:2101.00027](https://arxiv.org/abs/2101.00027).
- Gurnee, W., Nanda, N., Pauly, M., Harvey, K., Troitskii, D., & Bertsimas, D. (2023). *Finding neurons in a haystack: Case studies with sparse probing*. Preprint. [arXiv:2305.01610](https://arxiv.org/abs/2305.01610).
- Oikarinen, T., Yan, G., & Weng, T.-W. (2025). *Evaluating neuron explanations: A unified framework with sanity checks*. ICML 2025. [arXiv:2506.05774](https://arxiv.org/abs/2506.05774).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. [OpenAI](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Wilson, E. B. (1927). *Probable inference, the law of succession, and statistical inference*. Journal of the American Statistical Association, 22(158), 209–212. [doi:10.2307/2276774](https://doi.org/10.2307/2276774).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### Reproduce

Build the scan text as [The scan corpus](../../docs/experiments.md#the-scan-corpus) says, as `corpus.jsonl`. The sparsity measure needs a GPU for the larger models. Then:

    for m in EleutherAI/pythia-70m EleutherAI/pythia-160m EleutherAI/pythia-410m EleutherAI/pythia-1b \
             openai-community/gpt2 stanford-crfm/arwen-gpt2-medium-x21 \
             Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-3B; do
      uv run python scripts/size_specificity.py --model $m --device cuda --out papers/size-specificity/results.jsonl
    done
    uv run python scripts/size_specificity.py --model EleutherAI/pythia-70m --dtype float32 --device cuda --out papers/size-specificity/results.jsonl
    uv run python scripts/size_specificity_records.py --out papers/size-specificity/results.jsonl
    uv run python scripts/paper_figures.py

The records script reads the reviews in `wiki/experiments/` and needs no model. Reviews added later change its counts.
