# Do neuron explanations predict weak activations?

A neuron explanation is usually tested on the inputs where the neuron fires strongly. In toy models of superposition, a neuron's largest activations follow one feature, and its weaker activations are much more polysemantic. So an explanation that is correct above a threshold may say nothing about the weak activations below it. We asked whether verified explanations of MLP neurons predict activations between 0.05 and 0.25 of the pole's maximum. We used no new judge calls. Each verified explanation was already scored on held-out text windows, and many of the windows below the threshold fall in this weak band. Over 1,596 explanations of neurons in six models, a language-model judge read 71,970 windows. Within the windows of each explanation, the judge says that it applies to 7.6 more weak windows in 100 than to null windows. A permutation null gives 0.9 at its 97.5th percentile. Windows above the threshold get 27.6 more in 100. So the weak band keeps about 28% of the explanation's lift. The difference over null rises steadily with the window's peak, from 1.5 points just below 0.05 to 12.9 just below the threshold. The explanations partly hold below the threshold. Most of what they predict is still in the active band.

**Status:** Preprint. Work left: #13695 (whether the weak activations hold a second feature).

## Introduction

A neuron explanation is a short text that says when a neuron fires. The usual test reads the inputs that activate the neuron most strongly, and asks whether the text describes them. Elhage et al. (2022) give a reason to doubt that such a test says much about the rest of the neuron's range. In one of their toy models of superposition, the largest activations of many neurons follow one primary feature. The weaker activations are "much more polysemantic", and other features cause them. If real neurons behave in this way, a verified explanation is an explanation of the largest activations only. Below some level, the neuron would carry other features that the text does not name.

Earlier evaluations measure the explanation over a part of the range, not below it. Oikarinen et al. (2025b) show that a test on the top activations alone overstates how well an explanation works, and they sample inputs from across the range. Haider et al. (2026) find that the concepts of a neuron change with the range of its activation. The explanations in this paper come from an adversarial review. Each explanation describes one pole of one neuron: its positive or its negative activations (Cammarata, 2026). The maximum of a pole is its largest activation on the scan corpus. The threshold is 0.25 of the pole's maximum. The review counts an input as active when its activation reaches the threshold. An earlier analysis of their scores cut the active inputs into fifths by strength. The judge's recall rose from 0.38 in the weakest fifth to 0.51 in the strongest, but every fifth was above the threshold. It did not measure whether the explanation predicts the activations between 0.05 and 0.25 of the maximum. We call those activations weak.

We answer that question with data that already exist. Each verified explanation was scored on held-out text windows, and a language-model judge decided for each window whether the explanation applies. A window's peak is its largest activation on the pole after the first token, as a share of the pole's maximum. Half of the windows were drawn from below the threshold, uniformly, so many of them fall in the weak band. Active windows are those at or above the threshold. We call windows with a peak below 0.05 of the maximum null. A permutation null shuffles the band of each window within its pole. We compare, within each neuron, how often the judge accepts weak windows and null windows. For each band, its flag rate is the share of its windows that the judge accepts. The difference over null of a band is its flag rate minus the same pole's null flag rate, averaged over poles. The lift of the weak band is the share of the active band's difference over null that the weak band keeps. The paper bears on research question 1, whether native MLP neurons are clean ([research questions](../../docs/research-questions.md)). Its contributions are these:

- **The explanations predict weak activations, above null windows.** Within each of 1,322 poles, the judge accepts weak windows 7.6 points more often than null windows (95% interval 6.5 to 8.7). The 97.5th percentile of a permutation null is 0.9 points ($p = 0.001$).
- **The weak band keeps about a quarter of the lift.** Over the 1,311 poles that have windows in all three bands, active windows have a difference over null of 27.6 points, so the weak band keeps a lift of 28%. The lift is 20% to 33% in each of the four models with more than 50 poles.
- **The difference over null is graded.** It rises with each step of the window's peak, from 1.5 points between 0.025 and 0.05 of the maximum to 12.9 points between 0.20 and 0.25. Above the threshold it is 22.2 points at once, and it rises to 55.3 points above 0.75.

## Related work

Elhage et al. (2022) built toy models in which more features than neurons share a layer. In one of them, they report that the largest activations of many neurons follow one feature and the weaker ones are more polysemantic. Our test asks whether a verified explanation predicts the weaker activations in real models. A result near zero would agree with their picture. A result as large as the difference over null of active windows would disagree with it.

Oikarinen et al. (2025b) evaluate explanations on inputs sampled from the whole range of a neuron, with an importance-sampling scheme, and show that top activations alone are not enough. Oikarinen et al. (2025a) give sanity checks for a measure of explanation quality: when the concept's labels are perturbed at random, a good measure should fall. Our measure compares bands within one neuron and one explanation, so each pole is compared with its own null windows. Haider et al. (2026) find that the activations of a unit, conditioned on each concept, form distinct ranges with little overlap. Their units are dimensions of the residual stream, not MLP neurons. Their finding suggests that the weak band of a neuron can hold a concept that its active band lacks, which we do not test (#13695).

Cammarata (2026) argues that most native neuron poles have one main job when they are read with good tools. He notes that he does not yet have a semantic test for weak activations that he trusts. Gao (2026) replies that weak activations can mean something else, with an illustration of a neuron that fires on dogs riding bicycles at the top and on dogs alone at the bottom. Shone and Dunlap (2026) answer that a weak activation adds less of the same concept, which they state as a hypothesis. Our test reads weak activations with a judge, and the two positions predict different results. If a weak activation is a weaker form of the same concept, the weak band should keep much of the lift. If it is another concept, the weak band should keep little.

## Method

**Explanations.** We read every verified explanation of an MLP neuron in our set of tested explanations, the public audit records of the Open Interpretability project, and kept those whose held-out scores record the judge's answer on each window. The explanations passed an adversarial review, which counts an input as active when its activation reaches the threshold, 0.25 of the pole's maximum on the scan corpus. 1,596 poles qualified, from Pythia-70m (Biderman et al., 2023), GPT-2 small (Radford et al., 2019), Qwen2.5-0.5B, Qwen2.5-1.5B and Qwen2.5-3B (Yang et al., 2024), and Stanford CRFM's GPT-2 medium. We left out 154 explanations of other kinds of unit, such as attention heads.

**Windows.** For each explanation, the scoring step cut held-out documents into windows of 32 tokens and left out the documents that hold a top example. It measured each window's peak on the pole. It drew 25 windows with a peak at or above the threshold, five from each fifth of their range, and as many windows below the threshold, uniformly. A judge model read the explanation and each window, and answered whether the neuron fires on the window. We used the stored answers, and made no new judge call. The judges were Claude Haiku, DeepSeek, Muse, a smaller judge named jev, and two others with fewer than ten poles.

**Bands.** We put each window in a band by its peak. The peak leaves out the first token, which is often extreme. Active windows are those at or above the threshold. Weak windows are below the threshold with a peak of 0.05 of the maximum or more. Null windows peak below 0.05 of the maximum. On null windows the explanation should not apply. We call 0.05 of the maximum the weak edge.

**Measures.** We compute the difference over null of the weak band and of the active band for each pole, and average each over poles. A pooled flag rate over all windows would mix poles: a pole with many weak windows can have a high flag rate in every band. The lift of the weak band is $(w - n)/(a - n)$, with $w$, $n$ and $a$ the mean flag rates of the three bands. It is the share of the active band's difference over null that the weak band keeps. Intervals are 95% bootstrap intervals over poles, with 2,000 draws. The permutation null shuffles the band of each window within its pole, 1,000 times, and computes the difference over null again. For a finer view, we cut the range into ten bins and compute each bin's difference over null: its flag rate minus the pole's null flag rate. Text similarity is the cosine of two all-MiniLM-L6-v2 embeddings, a MiniLM model (Wang et al., 2020) trained as a sentence encoder (Reimers & Gurevych, 2019). It is a check that does not use the judge. For the judge's answer and for text similarity, we give the AUROC within each pole, the area under the receiver operating characteristic curve.

**Figures.** No figure animates. The result is one relation between a window's peak and the judge's answer, with no change over time, order of steps or intervention to show.

## Do the explanations predict weak activations?

We first ask whether the judge accepts weak windows more often than null windows of the same pole. 1,322 poles have windows in both bands. The mean difference over null is 7.6 points (95% interval 6.5 to 8.7). When the band labels are shuffled within each pole, the difference over null has a mean of 0.0 and a 97.5th percentile of 0.9 points. None of the 1,000 shuffles reached the observed difference over null, so $p = 0.001$, the smallest value that 1,000 shuffles can give.

Table 1 gives the flag rate of each band. The pooled flag rates are 16.2% for null windows, 36.9% for weak windows and 53.0% for active windows. The pooled difference between weak and null is larger than the difference over null, because poles with many weak windows have a higher flag rate in every band. The pole means give the fairer picture, with 21.7%, 32.7% and 52.5%.

**Table 1.** The judge's flag rate in each band. Pooled is over windows. The pole mean is over poles that have windows in the band.

| Band | Peak, share of maximum | Pooled | Pole mean |
| --- | --- | --- | --- |
| Null | below 0.05 | 16.2% | 21.7% |
| Weak | 0.05 to 0.25 | 36.9% | 32.7% |
| Active | 0.25 and above | 53.0% | 52.5% |

The judge's answer is a yes or no on each window. The AUROC within each pole asks the same question as a ranking. Against null windows, weak windows have a mean judge AUROC of 0.538 (0.532 to 0.543), and active windows 0.644 (0.637 to 0.652). Text similarity of the window to the explanation, with no judge, gives 0.524 (0.514 to 0.534) and 0.570 (0.561 to 0.579). Both measures place the weak band above null windows, and at a smaller distance than the active band. So the result does not come from the judge alone. The explanation describes something that is present in weak windows, less often than in active ones.

## How much of the lift holds below the threshold?

The difference over null alone does not say whether the weak band is a small part of the explanation's effect or most of it. For that, we compare it with the active band. Over the 1,311 poles that have windows in all three bands, the weak band's difference over null is 7.6 points (6.5 to 8.7), and the active band's is 27.6 points (26.1 to 29.1). The weak band keeps a lift of 0.28.

Figure 1 shows the two differences over null in each model. The weak band's difference over null is positive in each of the four models with more than 50 poles. Their lift is 0.30 in Pythia-70m, 0.33 in GPT-2 small, 0.20 in Qwen2.5-0.5B and 0.25 in Qwen2.5-1.5B (Table 2). The intervals overlap, so the data do not show that the models differ. Qwen2.5-3B and GPT-2 medium have five such poles each, too few to read. Their lifts, 0.42 and 0.47, are outside this range.

![Weak windows keep a fifth to a third of the explanation's lift in each of four models](media/models.svg)

**Figure 1.** Weak windows keep a fifth to a third of the explanation's lift in each of four models. Filled dots are the difference over null of the weak band, and open rings the same difference for the active band. Lines are 95% bootstrap intervals over poles, and the numbers on the right are the poles with windows in all three bands.

**Table 2.** The differences over null by model, over poles with windows in all three bands.

| Model | Poles | Weak difference over null | Active difference over null | Lift |
| --- | --- | --- | --- | --- |
| Pythia-70m | 709 | 7.0 (5.5 to 8.7) | 23.5 | 0.30 |
| GPT-2 small | 236 | 10.1 (7.5 to 12.7) | 30.8 | 0.33 |
| Qwen2.5-0.5B | 283 | 6.7 (4.6 to 8.9) | 33.7 | 0.20 |
| Qwen2.5-1.5B | 73 | 7.8 (3.2 to 12.7) | 31.7 | 0.25 |

The result also holds for each judge with more than 200 poles. Over the poles with all three bands, the weak band's difference over null is 8.4 points for DeepSeek, 6.2 for Claude Haiku, 5.4 for Muse and 8.8 for jev. Their lifts are 0.25, 0.24, 0.18 and 0.37. The jev judge accepts many null windows, with a pole mean of 45.8%, so its differences over null start from a higher floor.

## Does the difference over null fall off at the threshold, or before it?

The threshold at 0.25 of the maximum could separate two kinds of window: those that the explanation describes, and those that it does not. Then the difference over null would be flat below the threshold and jump above it. If instead the explanation describes the neuron's input at every strength, the difference over null would rise steadily with the peak. Figure 2 shows the difference over null in ten bins of the peak.

![The judge flags windows more often as their peak rises, below the threshold as above it](media/curve.svg)

**Figure 2.** The judge flags windows more often as their peak rises, below the threshold as above it. Each dot is the mean over poles of the difference over null in a bin of the peak. Bins are by the window's peak, and the last dot holds 0.75 and above. Lines are 95% bootstrap intervals over poles. The two vertical lines are the weak edge at 0.05 and the threshold at 0.25.

The difference over null rises from each bin to the next. In the lowest bin, below 0.025 of the maximum, it is −0.3 points. Between 0.025 and 0.05, still in the null band, it is 1.5 points (0.7 to 2.5). In the weak band it is 4.7, 7.4, 11.1 and 12.9 points. Just above the threshold it is 22.2 points, and it reaches 55.3 points above 0.75. So there is no flat region below the threshold. There is a step of about 9 points at the threshold, larger than the steps between the weak bins. Part of the step can come from how the windows were drawn: an active window was chosen for its peak, and it may hold more tokens above the threshold than a weak window does. We did not count the tokens above each level, so we do not separate the step from that effect.

## Discussion

The explanations hold in part below the threshold. A weak window is more likely than a null window to match the explanation, by about a quarter of the active band's difference over null. The difference over null is graded with the peak, which suggests that the neuron responds to the explained feature at all strengths, and less reliably at low ones. This is what one would see if the weak band mixed weaker cases of the explained feature with other inputs. So the result supports each of the two positions in part. Some weak activations are the same concept at a lower strength, as Shone and Dunlap (2026) suggest. Most weak windows do not match the explanation, which leaves room for the other meanings that Gao (2026) expects.

The result is consistent with the picture of Elhage et al. (2022), but it does not show it. Their toy neurons have a primary feature at the top and other features below. Our measure shows that the primary feature is still present in part of the weak band, and does not say what the rest of the band is. A judge that rejects 67% of weak windows may be rejecting other features, or weaker forms of the same one that the explanation's words do not fit. #13695 asks which.

For the scores of explanations, the result supports a sample across the whole range, as Oikarinen et al. (2025b) recommend. A test that treats every window below the threshold as a negative counts weak windows that match the explanation as false positives. Over the null windows alone, the explanation's false-positive rate is lower. A score could keep the weak band apart, or weight it by the peak.

Text similarity of a window to the explanation agrees in direction with the judge, with smaller AUROCs. Since text similarity does not read the activations or the judge's answer, the weak band's lift is not a habit of one judge. The difference between judges is in the level of their null flag rates more than in the lift.

## Limitations

- **One draw of windows per explanation.** Each pole has about 25 windows below the threshold, so a pole's flag rate on weak windows rests on a few windows. The pole means and the bootstrap over poles carry that noise, but single poles are not reliable.
- **The windows were drawn for another test.** The windows below the threshold were drawn uniformly, not by band. The weak band therefore has fewer windows than the null band in many poles, and 274 poles lack a weak or a null window.
- **The peak is one token.** A window's band is set by its largest activation. A window with one weak token and a window with many weak tokens fall in the same band. The step at the threshold may come in part from the number of tokens above the threshold.
- **The judges differ.** Six judges read the windows, and their mean null flag rates differ from 4% to 46%. The differences over null remove each pole's level, but not a judge's tendency to answer yes more often as text grows more relevant.
- **The judge reads a description, not the neuron.** The judge decides whether the explanation applies to the text. A weak window that the neuron reads for the explained feature but that the words do not fit counts against the explanation.
- **Only verified explanations.** We did not compare explanations that failed the review, so we cannot say whether the weak band's lift is a property of good explanations or of every explanation.

## Conclusion

Verified explanations of MLP neurons predict weak activations, between 0.05 and 0.25 of the pole's maximum, above null windows. The judge accepts weak windows 7.6 points more often than null windows, and the lift is about 28%. In each of the four models with more than 50 poles it is 20% to 33%. The difference over null rises with the peak, with no flat region below the threshold. So the explanations do not describe the active band alone, but most of what they predict is in it. These tests would go further:

- Ask whether the weak windows that the judge rejects hold a second feature, or weaker forms of the explained one (#13695).
- Draw windows by band, with enough weak windows per pole to read single neurons.
- Count each window's tokens above each level, to separate the step at the threshold from the number of tokens above the threshold.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling*. ICML 2023, PMLR 202, 2397–2430. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., Kravec, S., Hatfield-Dodds, Z., Lasenby, R., Drain, D., Chen, C., Grosse, R., McCandlish, S., Kaplan, J., Amodei, D., Wattenberg, M., & Olah, C. (2022). *Toy models of superposition*. Transformer Circuits Thread. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652).
- Gao, L. (2026). *Neural networks are not already clean*. LessWrong. [lesswrong.com](https://www.lesswrong.com/posts/Dkh7pXKjoNWkkxQDz/neural-networks-are-not-already-clean).
- Haider, M. U., Rizwan, H., Sajjad, H., Ju, P., & Siddique, A. B. (2026). *Neurons speak in ranges: Breaking free from discrete neuronal attribution*. Transactions on Machine Learning Research. [arXiv:2502.06809](https://arxiv.org/abs/2502.06809).
- Oikarinen, T., Yan, G., & Weng, T.-W. (2025a). *Evaluating neuron explanations: A unified framework with sanity checks*. International Conference on Machine Learning. [arXiv:2506.05774](https://arxiv.org/abs/2506.05774).
- Oikarinen, T., Yan, G., Kulkarni, A., & Weng, T.-W. (2025b). *Beyond top activations: Efficient and reliable crowdsourced evaluation of automated interpretability*. [arXiv:2506.07985](https://arxiv.org/abs/2506.07985).
- Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised multitask learners*. OpenAI. [openai.com](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf).
- Reimers, N., & Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks*. EMNLP 2019. [arXiv:1908.10084](https://arxiv.org/abs/1908.10084).
- Shone, J., & Dunlap, L. (2026). *Returning to the neuron basis for interpretability, part 1: Answering three objections*. Alignment Science Blog. [alignment.anthropic.com](https://alignment.anthropic.com/2026/neuron-basis-theory/).
- Wang, W., Wei, F., Dong, L., Bao, H., Yang, N., & Zhou, M. (2020). *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers*. Advances in Neural Information Processing Systems 33 (NeurIPS 2020). [arXiv:2002.10957](https://arxiv.org/abs/2002.10957).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### Reproduce

```bash
uv run python scripts/below_the_line.py --out papers/below-the-line/results.jsonl
uv run python scripts/paper_figures.py
```

The first command reads the verified records in `wiki/` and their evidence blobs, with no model or judge call. It takes about three minutes. The bootstrap and the permutation null use seed 0. The earlier analysis of recall in fifths of the active range is `docs/analyses/score-by-range.md`.
