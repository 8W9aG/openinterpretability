# Do the superposition finders recover the true features of a toy model?

The project has two finders of features in superposition across native neurons. One is a sparse probe, and the other reads a circuit's attributions. On Qwen2.5-0.5B the two finders chose different neurons for the same feature, and no truth was available to tell which was right. We therefore trained the absolute-value toy model of Elhage et al. (2022), with 100 features, 40 neurons and five sparsities, three seeds each. In this model each feature's true direction over the neurons is known. We ran both finders on each feature that the model represents, and counted a feature as recovered when the found direction has a cosine of 0.9 or more with the truth. When features use few neurons, at sparsity 0.7 or less, both finders recover almost every feature. At sparsity 0.9 and above, features spread over more neurons, and recovery falls fast. At sparsity 0.99, with 16 neurons, the sparse probe recovers 0 of 41 features and the circuit finder 1, although the best direction over 16 neurons recovers all 41. The sparse probe gets worse as it keeps more neurons. The circuit finder improves little after four neurons. So both finders find features that are nearly monosemantic, and neither finds a feature that is truly in superposition.

**Status:** Preprint. Work left: #13900 (a functional truth from the model's output weights, and other toy models).

## Introduction

Elhage et al. (2022) show that a small ReLU network can store more features than it has neurons, when the features are sparse. Each feature is then a direction over several neurons, and each neuron takes part in several features. A finder of such features must choose the neurons and the weights of one direction.

The project has two finders, in `openinterpretability/superposition_finders.py`. The sparse probe follows Gurnee et al. (2023): an L1 logistic regression chooses k neurons that predict a label, and an L2 regression then sets their weights. The circuit finder takes the neurons that a circuit's attribution ranks highest, and uses the attributions as the weights. The attributions follow the activation-times-gradient method of Syed et al. (2023).

On Qwen2.5-0.5B, the two finders shared 51 of 95 neurons for the same feature, and the cosine of their directions was near 0 (`docs/analyses/superposition-finders.md`). A large model has no known truth, so that result cannot say which finder is right. In a toy model the truth is the model's own weights. The question here is how many true feature directions each finder recovers, and how that changes with sparsity.

The paper's contributions are these:

- A check of both finders on 15 trained absolute-value models, at five sparsities from 0 to 0.99, against each feature's true direction.
- A ceiling for each k: the best cosine that any direction over k neurons can have with the truth.
- A finding that both finders recover almost every feature at sparsity 0.7 or less, and few at 0.9 or more, far below the ceiling.
- A finding that a finder's recovery falls as the feature spreads over more neurons, and that the two finders agree less as it does.

The question belongs to research question 3 in `docs/research-questions.md`, which compares native neurons with learned dictionaries.

## Related work

**Toy models of superposition.** Elhage et al. (2022) train small ReLU models on sparse synthetic features, and show that sparsity and importance decide whether a feature gets its own neuron, shares neurons, or is dropped. Their absolute-value model, h = ReLU(W1 x) and y = ReLU(W2 h + b), must compute |x| for each feature. It is the model that we train. They read the features from the weights. We use those weights as the truth for two finders that only see activations or attributions.

**Sparse probing.** Gurnee et al. (2023) find the neurons that encode a labelled feature with sparse probes, and report features spread over several neurons in early layers. Our sparse probe follows their recipe. Their models have no known truth, so they judge a sparse probe by its accuracy, not by the direction that it finds.

**Attribution patching.** Syed et al. (2023) estimate each component's effect on a metric with one forward and one backward pass, activation times gradient. The circuit finder ranks neurons by this attribution.

## Method

### The toy model

The model has n = 100 features and m = 40 hidden neurons: h = ReLU(W1 x) and y = ReLU(W2 h + b). A feature is 0 with probability S, the sparsity, and otherwise uniform on [−1, 1]. The target is |x|, and the loss weights feature i by the importance 0.8^i. We train with Adam at a learning rate of 0.003, for 10,000 steps of 1,024 rows. The sparsities are 0, 0.7, 0.9, 0.97 and 0.99, and each sparsity has seeds 0, 1 and 2.

### The truth and the represented features

The true direction of feature i is |W1[:, i]|, the absolute weight of each neuron on the feature. When only feature i is active, the mean hidden activation is this vector divided by 4. A feature is represented when, on 1,000 inputs where only it is active, the error of output i is less than half the error of the bias alone. Only represented features are tested.

### The two finders

Each finder gets 2,000 rows. Half of the rows force feature i on and half force it off, and the other features follow the sparsity.

- **The sparse probe** reads the hidden activations with the label "feature i is on". It keeps k neurons and fits their weights, as the Introduction says.
- **The circuit finder** reads each neuron's attribution to output i: its activation times the gradient of output i, as a mean over the rows with feature i on. The k neurons with the largest absolute attribution are the direction, with their attributions as weights.

We test k = 2, 4, 8 and 16. A feature is **recovered** when the cosine of the found direction with the truth is 0.9 or more.

### The ceiling and the baseline

The **ceiling** keeps the truth's own k largest weights. No direction over k neurons has a larger cosine with the truth, so the ceiling is the best that any finder can do at that k. The **random baseline** is the mean cosine of the truth with k random neurons of equal weight, over 200 draws.

## How many features does each finder recover?

![Four panels, one for each k from 2 to 16 neurons. In each, the share recovered is high at sparsity 0 and 0.7, and falls at 0.9 and after for both finders. The grey ceiling stays high to 0.9 and falls later, and at k = 16 it stays near 1 for every sparsity.](media/recovery.svg)

**Figure 1.** Both finders recover almost every feature at sparsity 0.7, and few at 0.9 or sparser, although a direction over 16 neurons could recover every one. Each panel is one k. The filled dot is the sparse probe, and the open ring is the circuit finder. The small grey dot is the ceiling, the best direction over k neurons. The points appear in order of sparsity.

Table 1 gives the counts, and Figure 1 shows them as shares. At sparsity 0.7, the sparse probe recovers 59 of 59 features at k = 16, and the circuit finder 57. At sparsity 0.9, the counts fall to 12 and 17, while the ceiling recovers all 59. At sparsity 0.99, the sparse probe recovers none and the circuit finder one of 41 features, against 41 for the ceiling.

| Sparsity | Represented | Sparse probe, k = 2 / 4 / 8 / 16 | Circuit, k = 2 / 4 / 8 / 16 | Ceiling, k = 2 / 4 / 8 / 16 |
| ---: | ---: | --- | --- | --- |
| 0 | 39 | 22 / 33 / 35 / 35 | 22 / 37 / 39 / 39 | 23 / 39 / 39 / 39 |
| 0.7 | 59 | 58 / 58 / 59 / 59 | 57 / 57 / 57 / 57 | 58 / 59 / 59 / 59 |
| 0.9 | 59 | 19 / 15 / 12 / 12 | 20 / 19 / 17 / 17 | 35 / 52 / 58 / 59 |
| 0.97 | 54 | 6 / 3 / 2 / 1 | 10 / 11 / 11 / 11 | 12 / 28 / 42 / 54 |
| 0.99 | 41 | 0 / 0 / 0 / 0 | 0 / 1 / 1 / 1 | 0 / 5 / 15 / 41 |

**Table 1.** The number of represented features that each finder recovers, summed over three seeds. The ceiling is the truth's own k largest weights.

The finders' directions are still much closer to the truth than random neurons are. At k = 16 and sparsity 0.99, the median cosine is 0.60 for the sparse probe and 0.69 for the circuit finder, against 0.45 for random neurons (Table 2).

The two finders change with k in different ways. The sparse probe recovers fewer features as k rises at sparsity 0.9 and 0.97, from 19 to 12 and from 6 to 1. At k = 16, a median of 7 of the sparse probe's 16 weights are negative. The truth has no negative weight, because it is an absolute value. A negative weight helps the sparse probe tell "on" from "off", but it takes the direction away from the feature's profile. The circuit finder changes little after k = 4. Its weights are attributions, which measure what a neuron does for output i. A neuron that reads the feature weakly has a small attribution, so adding it barely changes the direction.

## Why does recovery fall with sparsity?

![Two panels, the sparse probe on the left and the circuit finder on the right. In each, many features that use 1 to 3 neurons have cosines near 1. For features that use 15 to 23 neurons, the cosines lie between 0.38 and 0.76.](media/spread.svg)

**Figure 2.** The more neurons a feature spreads over, the less either finder recovers it, even with 16 neurons to choose from. Each mark is one represented feature at k = 16, from every sparsity and seed. A feature uses a neuron when the neuron's weight is at least a quarter of the feature's largest weight. The line is the recovery threshold of 0.9.

As the sparsity rises, the model puts more features in superposition, and each feature spreads over more neurons. The median number of neurons that a feature uses is 3 at sparsity 0, 2 at 0.7 and 3 at 0.9. It rises to 6 at 0.97 and to 14 at 0.99. Figure 2 shows that both finders recover features that use a few neurons, and never recover one that uses many. Of the 142 features that use 3 neurons or fewer, the sparse probe recovers 94 at k = 16 and the circuit finder 109. Of the 53 features that use 10 or more, neither recovers any.

The two finders also agree less as features spread. Table 2 gives the median cosine between the sparse probe's direction and the circuit finder's direction, at k = 16. It is 0.99 at sparsity 0.7 and 0.49 at 0.99. Their neurons overlap by about half at every sparsity: a median of 7 of 16 at sparsity 0, 0.7, 0.9 and 0.99, and 8 of 16 at 0.97. The Qwen2.5-0.5B result has the same overlap of about half. But its cosine near 0 is lower than any cosine that we see in the toy model.

| Sparsity | Neurons a feature uses | Sparse probe cosine | Circuit cosine | Random cosine | Sparse probe–circuit cosine | Sparse probe accuracy |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 3 | 0.99 | 0.98 | 0.16 | 0.95 | 0.93 |
| 0.7 | 2 | 0.99 | 1.00 | 0.14 | 0.99 | 0.92 |
| 0.9 | 3 | 0.75 | 0.85 | 0.19 | 0.89 | 0.89 |
| 0.97 | 6 | 0.66 | 0.76 | 0.34 | 0.55 | 0.80 |
| 0.99 | 14 | 0.60 | 0.69 | 0.45 | 0.49 | 0.89 |

**Table 2.** Medians over the represented features at k = 16. The cosines are with the true direction, except the sparse probe–circuit cosine. The sparse probe accuracy is on the held-out 20% of the rows.

The sparse probe's held-out accuracy stays between 0.80 and 0.93 at every sparsity. So a sparse probe can predict a feature well while its direction misses the feature's direction. Accuracy alone does not show that a sparse probe found a feature.

## Discussion

The finders work where the task is easy. At sparsity 0.7 or less, most represented features use two or three neurons, and both finders recover them. Where features are in superposition, at sparsity 0.97 and 0.99, both finders miss most of them. Yet the ceiling shows that a direction over 16 neurons can match each one. The finders fail to find the direction, not to express it.

The two failures have different causes. The sparse probe solves a classification task, and the best classifier is not the feature's direction. It uses negative weights to subtract the neurons that other features also drive. The circuit finder weights each neuron by its effect on the output. That weight is not the same as how strongly the neuron reads the feature, which is what the truth measures.

For the Qwen result, the toy model gives a partial answer. When features are in superposition, the two finders agree on about half their neurons, as on Qwen. Their directions then differ, with a median cosine near 0.5 in the toy model. The cosine near 0 on Qwen could mean that its features are spread wider than any feature here, or that the toy model is too simple to show the gap. The toy model does not tell these apart.

## Limitations

- **The truth is one choice.** We take |W1[:, i]| as the truth. That vector includes weights that the model does not use for output i. A truth from the output side, W2, could give other counts. The follow-up issue holds this test.
- **The threshold is a choice.** A cosine of 0.9 is strict. Table 2 gives the median cosines, so a reader can judge other thresholds.
- **Few features are represented.** With the importance 0.8^i, only 11 to 21 of the 100 features in each model are represented. The counts in Table 1 are therefore small, and three seeds give no error bars.
- **It is one toy model.** The absolute-value model has one layer, no residual stream and synthetic features. The results do not show how the finders behave on a language model.

## Conclusion

On the absolute-value toy model, both superposition finders recover nearly every feature that uses few neurons. They recover few of the features that are truly in superposition, while a direction over the same number of neurons could recover them all. The sparse probe gets worse with more neurons, and the circuit finder improves little after four. A finder's direction must therefore be checked against a known truth before it is read as a feature in superposition.

## References

- Elhage, N., Hume, T., Olsson, C., Schiefer, N., Henighan, T., Kravec, S., Hatfield-Dodds, Z., Lasenby, R., Drain, D., Chen, C., Grosse, R., McCandlish, S., Kaplan, J., Amodei, D., Wattenberg, M., & Olah, C. (2022). *Toy models of superposition*. Transformer Circuits Thread. [arXiv:2209.10652](https://arxiv.org/abs/2209.10652).

- Gurnee, W., Nanda, N., Pauly, M., Harvey, K., Troitskii, D., & Bertsimas, D. (2023). *Finding neurons in a haystack: Case studies with sparse probing*. Preprint. [arXiv:2305.01610](https://arxiv.org/abs/2305.01610).

- Syed, A., Rager, C., & Conmy, A. (2023). *Attribution patching outperforms automated circuit discovery*. NeurIPS 2023 ATTRIB Workshop. [arXiv:2310.10348](https://arxiv.org/abs/2310.10348).

## Appendices

### A. Reproduce

The script trains the 15 models on the CPU, in about 30 minutes on a quiet machine:

```bash
uv run python scripts/toy_superposition.py --out papers/toy-superposition-finders/results.jsonl
uv run python scripts/paper_figures.py
```

The model seed is the seed, and the finders' data use the seed plus 10,000. The script writes each finished model to `results.jsonl.partial`, and a second run goes on from that file. With `--summarise`, it computes the summary and agreement rows again from the existing rows.

### B. Who did the work

The maintainer set the question in #5136. Claude Opus 5.5 wrote the analysis code, trained the models, ran the finders and wrote this paper.
