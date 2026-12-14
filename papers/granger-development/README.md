# Do Pythia-70m's explained neurons form in an order?

Studies of training dynamics give each part of a model a time of formation, but not an order: whether the formation of one part predicts that of another. We measured 693 neuron poles of Pythia-70m, each with an explanation that passed an adversarial review, at 143 training checkpoints 1,000 steps apart. Over all 479,556 ordered pairs, a Granger test of the poles' changes finds 5,966 links at a false discovery rate of 5%. Two nulls that break the alignment in time give at most 22. More links point up the layers than down (2,640 against 1,753, permutation p = 0.0004). The links are not a network of direct effects, though. When the test also conditions on the loss and on the mean change of the other poles, 180 links remain, and they show no layer order (p = 0.20). From step 16,000, after the loss settles, the test finds 6 links and none after the conditioning. So the poles change together in early training, with lower layers slightly ahead, and the order is mostly that of one shared change.

**Status:** Preprint. Work left: #12790 (whether the early layer order replicates across the PolyPythias seeds)

## Introduction

A neuron's explanation is usually written for a finished model. Studies of training dynamics show that a network's parts form at different times. Induction heads form in a phase change early in training (Olsson et al., 2022), and a small language model passes through stages that change what it computes (Hoogland et al., 2025). These studies give each part a time of formation. They do not ask whether the formation of one part predicts the formation of another. If it does, the model may build its later features on its earlier ones. If not, the parts may form side by side, each driven by the data and the loss.

An earlier study of Pythia-70m followed its explained neurons through 20 public training checkpoints ([`papers/neuron-development`](../neuron-development/README.md)). It found that they keep changing long after the training loss settles, but it did not say in what order they change. Granger's test (Granger, 1969) gives a way to ask this of a time series. One series Granger-causes another when its past improves the prediction of the other beyond the other's own past. Across training checkpoints, each neuron's activations form a series of this kind. This paper asks whether the neurons of Pythia-70m form in an order. It answers research question 7, *When do neurons form during training?* ([research questions](../../docs/research-questions.md)).

The paper's contributions are these:

- A measurement of 693 explained neuron poles of Pythia-70m, in all six layers, at 143 evenly spaced checkpoints.
- Pairwise Granger tests over all 479,556 ordered pairs of poles, with control of the false discovery rate, two null models, and tests that condition on two common drivers: the loss and the mean of the other poles.
- A test of whether the links follow the order of the layers, with a permutation null that keeps each pole's links together, and a comparison with the direct weights between the poles.
- A repeat of the tests on the checkpoints after the loss settles, which separates the order of early training from that of late training.

## Related work

Granger (1969) defined causality between two series by prediction: a series causes another if the other is better predicted with it than without it. Granger also warned that a third series which drives both can make the two appear to cause each other. Our conditioned tests follow from that warning. We use the definition as a test of order in time, not as a claim of mechanism.

The Pythia suite was built to study how language models develop over training and scale, and it publishes checkpoints of each model through training (Biderman et al., 2023). We use the smallest model, so that every checkpoint can be read on one machine. The earlier study of this model's neurons ([`papers/neuron-development`](../neuron-development/README.md)) used 20 of these checkpoints. We use the 143 that are 1,000 steps apart, because the test needs equal steps between points.

Olsson et al. (2022) found that induction heads form in a phase change early in training, which is visible as a bump in the loss. Hoogland et al. (2025) divide the training of a small language model into stages, with boundaries that the loss does not show. In their language model, the last stage of visible change ends at step 17,000, and they find no significant changes after it. Both studies time the formation of parts of a model. We ask the next question, whether the time course of one part predicts that of another, and we find that the answer depends on the stage of training.

When many hypotheses are tested together, some pass by chance. Benjamini and Hochberg (1995) control the false discovery rate, the expected share of false rejections among all rejections. We test every ordered pair of poles, so we apply their procedure over all the pairs at once.

## Method

### Poles and checkpoints

A *pole* is one sign of one MLP neuron's activation: its positive side or its negative side (Cammarata, 2026). We take every pole of Pythia-70m whose explanation passed the adversarial review, with the selection of the earlier study ([`papers/neuron-development`](../neuron-development/README.md)). There are 693 poles: 170 in layer 0, 112 in layer 1, 86 in layer 2, 92 in layer 3, 105 in layer 4 and 128 in layer 5. Of these, 647 are positive poles and 46 are negative poles.

Pythia saves a checkpoint each 1,000 steps from step 1,000 to step 143,000 (Biderman et al., 2023). It also saves checkpoints at log-spaced steps before step 1,000. A lagged regression needs equal steps between points, so we use only the 143 checkpoints that are 1,000 steps apart.

### The series

We cut 300 fixed windows of 64 tokens from the corpus that the explanations were tested on. At each checkpoint we run every window through the model. For each pole and window we record the pole's peak strength, the largest value of the pole's sign of the activation in the window. A pole's main series is its mean peak strength on its 30 top windows. These are the windows on which the pole is strongest at the last checkpoint, so the series measures how fast the pole grows into its final role. A check series is the mean peak strength on all 300 windows. Each checkpoint also gets the mean next-token loss on the windows.

### The Granger test

Let $x_t$ and $y_t$ be the series of two poles at checkpoint $t$. Most levels are not stationary: they grow over training. The test needs stationary series, so we test the first differences $\Delta x_t = x_t - x_{t-1}$ and $\Delta y_t$. The augmented Dickey–Fuller test, with a constant and lags chosen by BIC, checks each series. We compare its statistic with MacKinnon (2010)'s 5% critical value for the length of the series.

For each ordered pair, the restricted model predicts the effect from its own past:

$$\Delta y_t = \alpha + \sum_{i=1}^{p} \beta_i \, \Delta y_{t-i} + \varepsilon_t .$$

The unrestricted model adds the past of the cause:

$$\Delta y_t = \alpha + \sum_{i=1}^{p} \beta_i \, \Delta y_{t-i} + \sum_{i=1}^{p} \gamma_i \, \Delta x_{t-i} + \varepsilon_t .$$

An F-test of $\gamma_1 = \dots = \gamma_p = 0$ gives the p-value. BIC on the unrestricted model chooses the lag order $p$ from 1 to 4. All lag orders use the same targets, so that their BICs compare. The lag order is the number of past checkpoints that the models use, not a delay between the two poles. Every pole stays in the test, including a pole whose differences fail the Dickey–Fuller test. With 693 poles there are $693 \times 692 = 479{,}556$ ordered pairs. A *link* is a pair that the Benjamini–Hochberg procedure keeps at a false discovery rate of $q = 0.05$ over all the pairs.

### Two nulls

The F-test assumes that its errors are independent and normal. Series of this length can break that assumption, so we also count the links that two nulls give. In each draw of the *shift null*, every cause is replaced by a circular shift of itself, by at least 10 checkpoints. This keeps each series' own autocorrelation and breaks its alignment in time with the effects. In each draw of the *shuffle null*, every cause is replaced by a random permutation of its values. This also breaks the autocorrelation. Each null has 100 draws. Its p-value is the share of draws that give at least as many links as the real series, with one added to the count and to the draws.

### Common drivers

A pair can be linked because a third series drives both (Granger, 1969). We test two such drivers. The first is the loss, because every pole changes as the model learns. The second is the mean of the other poles, the z-scored differences of all poles except the effect. This stands in for any change that many poles share. We add the lags of each driver to both models and test again, with the BH procedure over all the pairs. A *conditioned link* is a link that the test with both drivers keeps.

### Layer order and wiring

If the poles form in an order, one natural order is that of the layers: a layer can only build on the layers below it. For each link we compare the cause's layer with the effect's layer. A link points *up* when the cause is in a lower layer, and *down* when it is in a higher layer. The statistic is the number of links that point up less the number that point down. The null gives the poles' layers to the poles in a random order and keeps the links. A pole with many links then stays one pole, and the null keeps the number of poles in each layer. The p-value is two-sided, from 5,000 permutations.

A link may also follow a direct path in the weights. A direct path exists only from a lower layer to a higher one, so this comparison uses only the pairs that point up. For a pole $A$ in a lower layer than a pole $B$, the direct-path cosine is $\cos(s_A w^{\text{out}}_A, s_B w^{\text{in}}_B)$. Here $s$ is the pole's sign, and $w^{\text{out}}_A$ is the column that neuron $A$ writes to the residual stream. $w^{\text{in}}_B$ is the row that neuron $B$ reads from it. We ignore the layer norm between them, and use the weights of the last checkpoint. A permutation test with 5,000 draws compares the mean absolute cosine of the linked pairs with that of the pairs with no link.

### The late window

The loss of Pythia-70m falls fast in the first few thousand steps and then slowly. Hoogland et al. (2025) find no significant change in their model after step 17,000. To separate early training from late training, we repeat the plain test and the conditioned tests on the checkpoints from step 16,000 to step 143,000. That leaves 128 checkpoints and 127 differences. We do not run the nulls on this window.

## Are there more links than chance gives?

All 693 poles have a series that changes, so the test keeps every pole. Of the 693 series of differences, 691 pass the Dickey–Fuller test at 5%, against 230 of the series of levels. The 2 that fail stay in the test. The differences of the loss pass too, with a statistic of −9.09 against a critical value of −2.88.

Over the 479,556 ordered pairs, 56,974 have a raw p-value below 0.05. That is 11.9% of the pairs, which is more than the 5% that the test gives when no pair is linked. The BH procedure keeps 5,966 links, 1.24% of the pairs. BIC chose lag 1 for 573 links, lag 2 for 1,543, lag 3 for 1,799 and lag 4 for 2,051. So for most links, the models use the past three or four checkpoints of each pole. The lag order does not say at which of these lags the cause acts.

The raw rate of 11.9% can mean that the test is too liberal on these series. The nulls answer this (Figure 1). In 100 draws of the shift null, the test finds a mean of 7.2 links, and at most 22. In 100 draws of the shuffle null, it finds a mean of 2.6, and at most 10. No draw of either null comes near 5,966, so each null gives p = 0.0099, the smallest value that 100 draws can give.

![The real series give 5,966 links. No null draw gives more than 22](media/nulls.svg)

**Figure 1.** The real series give 5,966 links. No null draw gives more than 22. Each bar counts the null draws that found that many links. Left: the shift null, which turns each cause's series by a random offset of at least 10 checkpoints. Right: the shuffle null, which puts each cause's values in a random order. The real count is far beyond the right end of each axis.

The strongest link is from layer 4, neuron 732's positive pole to layer 5, neuron 121's positive pole, with $p = 1.5 \times 10^{-13}$ at lag order 4 (Figure 2). Both poles rise fast at the start of training and then fall back. The cause reaches its peak at step 4,000 and the effect at step 6,000. This link also survives the conditioned test below, with $p = 2.4 \times 10^{-13}$. It is not typical in one way: over all the links, the cause reaches its peak before the effect in only 49.6% of the pairs.

![The strongest link: one pole's change predicts another's change later](media/pair.svg)

**Figure 2.** The strongest link: one pole's change predicts another's change later. Each line is a pole's mean peak activation on its 30 top windows, at each of the 143 checkpoints. Above: the cause, layer 4, neuron 732's positive pole. Below: the effect, layer 5, neuron 121's positive pole. A ring steps through each of the first 20 checkpoints and then every fourth one, on both lines at once, and a counter names the step.

The links are not spread evenly over the poles. Each of the five poles with the most links as a cause is in layer 0, with 82 to 104 links each. Of the 693 poles, 639 are the cause of at least one link and 610 are the effect of at least one.

## Do the links come from common drivers?

A pair of poles can be linked only because a third series drives both. When the test also conditions on the loss, 467 links remain. When it conditions on the mean change of the other poles, 594 remain. When it conditions on both, 180 remain. Of these 180, 158 are also links of the plain test.

So only 158 of the 5,966 links of the plain test (2.6%) survive the conditioning. Most of them come from a change that many poles share in early training. Two measures show this shared change. For each pole, take the size of its net change from step 1,000 to step 16,000, and the size of its net change after step 16,000. For the median pole, the first is 67% of the sum of the two. And the median absolute correlation between two poles' differences is 0.26 in those 15 differences, against 0.08 after them. Most of each pole's total movement is later, but that later movement is not shared. A likely account is that each pole follows the shared change at its own delay. The test then finds that a pole with a short delay predicts a pole with a longer delay. We did not measure these delays, so this is a suggestion, not a result. The 180 conditioned links are the part of the order that the shared change does not explain.

The 158 links that the plain test and the conditioned test share keep some hubs of the plain test. The positive poles of layer 0, neurons 298 and 780, are hubs of the plain test, and each is the cause of 6 of the 158. Layer 0, neuron 1195's positive pole is the cause of 8. In the plain test, BIC chose lags of 1 to 4 for these 158 links in near-equal numbers: 31, 47, 48 and 32.

## Do the links follow the layers?

Of the 5,966 links, 2,640 point up the layers, 1,753 point down and 1,573 are in one layer (Figure 3, left). The pairs that point up and the pairs that point down are equal in number, 197,768 each. So the rate up is 133.5 links per 10,000 pairs, and the rate down is 88.6. The permutation test gives p = 0.0004 for the excess up the layers.

![Links point up the layers at 1.5 times the rate that they point down](media/layers.svg)

**Figure 3.** Links point up the layers at 1.5 times the rate that they point down. Each table counts the links by the layer of the cause (row) and the layer of the effect (column), and each cell's shade gives its rate of links per pair. Left: the 5,966 links of the plain test. Right: the 180 links that remain when the test conditions on the loss and on the mean of the other poles.

The excess comes mostly from the two ends of the model. Layer 0's poles are causes at a rate of 2.23% of their pairs, and layer 5's poles are effects at a rate of 2.00%. Layer 5's poles are also the second largest causes, at 1.47%: 442 links from layer 5 to layer 5, and 409 to layer 0. The poles of layers 1 to 3 are causes at rates of 0.62% to 0.77%, and effects at rates of 0.83% to 0.84%. The largest cell is from layer 0 to layer 0, with 875 links, and the next is from layer 0 to layer 5, with 789. So the two ends of the model predict each other in both directions, but more from layer 0 to layer 5.

The order does not survive the conditioning. Of the 180 conditioned links, 68 point up, 46 point down and 66 are in one layer (Figure 3, right). The permutation test gives p = 0.20. Layer 0 is still the largest source: 106 of the 180 links have a cause in layer 0, and 57 of these have an effect in layer 0 too.

The links follow the direct weights only a little. Over the pairs that point up, the mean absolute direct-path cosine of the linked pairs is 0.0363, and that of the pairs with no link is 0.0350 (permutation p = 0.015). For the 68 conditioned links that point up, it is 0.0433 (p = 0.016). The difference is real by the test, but it is small. A link is not, in general, a direct path from one pole to the other.

## Does the order hold after the loss settles?

On the 300 windows, the mean loss falls from 4.44 at step 1,000 to 3.62 at step 16,000, and only to 3.59 by step 143,000. From step 16,000, the test finds 6 links over the same 479,556 pairs. Of these, 2 point up, 2 point down and 2 are in one layer. When the test conditions on the loss, it finds 14 links, and on the mean of the other poles, 1. When it conditions on both drivers, it finds no link.

The late window is not short of points: it has 127 differences, against 142 for the whole run. It is also not short of change. The poles still change after step 16,000 (see [`papers/neuron-development`](../neuron-development/README.md)), and the median pole reaches its highest value on its top windows at step 74,000. The test still gives a raw p-value below 0.05 for 9.1% of the pairs. But in that change, the test finds no order. Each pole drifts on its own path, and the test finds no link between the drifts.

So the order of the whole run comes from the first 15 checkpoints. This is consistent with the stages of Hoogland et al. (2025), who find no significant change in their language model after step 17,000.

## A check series

The main series uses each pole's top windows at the last step. A different series could give a different answer, so we repeated the tests on each pole's mean peak strength over all 300 windows. This series is less specific to the pole's role. It moves more with changes that all the windows share.

The check series gives more links, not fewer. The plain test finds 19,542 links, and 4,566 remain when the test conditions on both drivers. From step 16,000, it finds 31 links, and 1 after the conditioning. So the check series agrees on the main point: the links are in early training, and few remain after it. It has more links than the main series because a mean over all windows follows the shared change more closely.

## Discussion

The poles of Pythia-70m do not form one by one, in a fixed order. They change together, in a shared change in the first few thousand steps. The plain Granger test sees thousands of links, and the nulls show that the links are not chance. But most of them come from the shared change. Our results suggest that each pole follows this change at its own delay, so that the poles with short delays predict those with long delays. When the test conditions on the shared change, 158 of the links (2.6%) remain.

The lower layers lead a little. Layer 0's poles are the main causes, and layer 5's poles are the main effects. This agrees with the idea that the later layers build on the earlier ones. But the order is a property of the shared change, not of links between single poles. It goes when the test conditions on the shared change. So the order is better described as "layer 0 changes first" than as "this pole makes that pole form".

The 180 conditioned links are the part of the order that the shared change does not explain. They are candidates for real dependence between poles, but this study cannot show that they are real. They do not follow the layers, and they follow the direct weights only a little. An intervention could test them, for example by freezing the cause during training and watching the effect. That needs training runs, which the public checkpoints do not give.

After the loss settles, there is no order. The poles keep changing until the end of training (see [`papers/neuron-development`](../neuron-development/README.md)), but each changes on its own. That gives an answer to research question 7 in two parts. In early training, the neurons form together, with the lowest layer slightly first. In late training, they keep changing, but not in an order that a time series can see.

## Limitations

- **The resolution is coarse.** The checkpoints are 1,000 steps apart, and most of the shared change is in the first 15 of them. Pythia's log-spaced checkpoints before step 1,000 are not evenly spaced, so the test cannot use them. An order that takes less than 1,000 steps cannot be seen.
- **Granger causality is prediction, not cause.** A link means that one pole's past predicts another's change. It does not mean that one pole makes the other form. We conditioned on two common drivers only. Others, such as the data order or the learning-rate schedule, can also drive many poles.
- **The F-test is liberal on these series.** It gives raw p-values below 0.05 for 11.9% of the pairs, and for 9.1% of the pairs in the late window. The nulls show that the count of links is far beyond chance. They do not show that each link is real. We did not run the nulls on the late window or on the conditioned tests.
- **The mean of the other poles includes the cause.** We z-score the poles' changes and take the mean of all of them except the effect. The cause is one of 692 terms in that mean, so its weight is small.
- **One model, one run.** We studied Pythia-70m's one main training run. Issue #12790 asks whether the order replicates across the PolyPythias seeds.
- **The poles are a selection.** We used only the poles whose explanations passed the adversarial review. They are 693 of Pythia-70m's 24,576 neuron poles, and most of them are positive poles.
- **The wiring is the direct path only.** It uses the weights of the last checkpoint, and ignores the layer norm, the attention layers and the paths through other neurons.

## Conclusion

Pythia-70m's explained neurons change together early in training. A Granger test finds thousands of links between their changes, far more than two nulls give, and more of them point up the layers than down. But 97.4% of the links go away when the test conditions on the loss and on the mean change of the other poles. The 180 that remain show no layer order. After step 16,000 the test finds almost no links. So formation has an order only in a weak sense: the lowest layer changes slightly before the others, within one shared change in early training.

## References

- Benjamini, Y., & Hochberg, Y. (1995). *Controlling the false discovery rate: A practical and powerful approach to multiple testing*. Journal of the Royal Statistical Society: Series B (Methodological), 57(1), 289–300. [doi:10.1111/j.2517-6161.1995.tb02031.x](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x).
- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. In Proceedings of the 40th International Conference on Machine Learning (PMLR 202, pp. 2397–2430). [PMLR](https://proceedings.mlr.press/v202/biderman23a.html).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Granger, C. W. J. (1969). *Investigating causal relations by econometric models and cross-spectral methods*. Econometrica, 37(3), 424–438. [doi:10.2307/1912791](https://doi.org/10.2307/1912791).
- Hoogland, J., Wang, G., Farrugia-Roberts, M., Carroll, L., Wei, S., & Murfet, D. (2025). *Loss landscape degeneracy and stagewise development in transformers*. Transactions on Machine Learning Research. [OpenReview](https://openreview.net/forum?id=45qJyBG8Oj).
- MacKinnon, J. G. (2010). *Critical values for cointegration tests*. Queen's Economics Department Working Paper No. 1227. [AgEcon Search](https://ageconsearch.umn.edu/record/273723/files/qed_wp_1227.pdf).
- Olsson, C., Elhage, N., Nanda, N., Joseph, N., DasSarma, N., Henighan, T., Mann, B., Askell, A., Bai, Y., Chen, A., Conerly, T., Drain, D., Ganguli, D., Hatfield-Dodds, Z., Hernandez, D., Johnston, S., Jones, A., Kernion, J., Lovitt, L., . . . Olah, C. (2022). *In-context learning and induction heads*. Transformer Circuits Thread. [transformer-circuits.pub](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html).

## Appendices

### Reproduce

The measurement downloads the 143 checkpoints from Hugging Face, and deletes each one after it is measured unless it was in the cache before. It took about 2 hours on an RTX 4070 Ti, mostly for the downloads. It reads the newest record of each pole from `wiki/` and keeps the poles where that record passed the adversarial review. It cuts the windows from the last 200 documents of `corpus.jsonl`. A run that stops continues from the last step that it wrote.

```bash
uv run python scripts/granger_development.py measure --device cuda \
    --out papers/granger-development/results.series.jsonl
```

The analysis uses numpy only, with seed 4588, 100 draws for each null and 5,000 permutations. It loads the last checkpoint for the wiring. With `--jobs 12` it took about 9 minutes. It writes each finished null draw to `results.draws.jsonl`, so a run that stops starts again where it stopped. The second command is the late window, with no nulls.

```bash
uv run python scripts/granger_development.py analyse --jobs 12 \
    --series papers/granger-development/results.series.jsonl \
    --out papers/granger-development/results.jsonl
uv run python scripts/granger_development.py analyse --from-step 16000 --draws 0 \
    --series papers/granger-development/results.series.jsonl \
    --out papers/granger-development/results.late.jsonl
uv run python scripts/paper_figures.py
```

The machine that ran the analysis had hardware faults. To check the stored data, we measured steps 2,000, 71,000 and 143,000 again. The new values were equal to the stored ones. Two runs of the late window gave the same file, byte for byte.
