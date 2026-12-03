# Is a neuron that tracks a count one tile of a curve?

Recent work finds that language models hold a count, such as the position in a line, as a curve in the residual stream, and that a few tens of sparse-autoencoder latents tile it. We ask whether a native MLP neuron that tracks a count is one such tile. We searched 1,055 explanations of neuron poles that passed an adversarial review, and found 12 whose strength is a function of an integer that a text can set. The integers are token position, bracket and code depth, repeat number and item count. For each pole we wrote texts in which the variable takes each value, and read the residual stream at the pole's MLP input. We then measured the centroid curve, the pole's tuning curve, and the effect of a reset of the centroids' top plane. Only one pole is a tile: GPT-2 layer 1, neuron 2971, which fires on two short arcs of a position curve that bends through a plane. Seven poles are ramps, which rise or fall steadily along the variable. The plane reset removes most of the tuning of 11 poles, far more than random planes do. So most of these neurons read a count from the same low-dimensional plane, but they read it as a ramp, not as a tile.

**Status:** Preprint. Work left: #8536 (the other tiles of GPT-2's position curve, and line-length poles).

## Introduction

Gurnee et al. (2025) show that Claude 3.5 Haiku counts the characters in a line on a curved, low-dimensional manifold. In their account, ten features of the count have response curves that overlap and tile the manifold. Michaud et al. (2026) find the same kind of curve in Gemma-2-9B, an open model, where 20 latents of one sparse autoencoder tile it. Both works study features learned by a dictionary or by attribution, not the model's own neurons.

A neuron pole that tracks a count could be one tile of such a curve. A pole is one sign of one neuron's activation, as the Method defines. If a pole is a tile, an explanation of it can be right inside its range and still miss the variable that the range belongs to. If a pole is not a tile, it may still read the count, in another shape. We test which of these holds for the poles in our set of tested explanations whose claim tracks an integer.

The paper's contributions are these:

- A search of 1,055 neuron-pole explanations that passed an adversarial review, which finds 12 poles that track a count or a position that a text can set. None of them claims line length or character count.
- For each pole, the recipe of Michaud et al. (2026): the centroid of the residual stream at each value, their principal components, their cosine spectrum and a plane-reset test. The test has two nulls of random planes.
- A finding that one pole, GPT-2 L1/N2971+, is a tile of a curved position code, and that the centroid plane carries all of its tuning.
- A finding that seven poles are ramps, three others rise and then level off, and that the centroid plane carries most of the tuning of 11 of the 12.

The question belongs to research question 1 in `docs/research-questions.md`, which asks whether native MLP neurons are clean. A tile would be clean only in its own range.

## Related work

**Count manifolds.** Gurnee et al. (2025) study line breaking in Claude 3.5 Haiku. The model adds token lengths into a curved manifold of the character count, and attention heads compare it with the line width. They test a subspace by ablating it against a random subspace of the same rank, and we use the same null. They also report that attention heads write to the count about four times more than MLPs do. Michaud et al. (2026) repeat the finding in Gemma-2-9B. Their recipe takes the centroid of the residual stream at each count, finds the principal components of the centroids, and reads their Fourier power. In their causal test they reset count planes to their mean and measure the change in the chance of a line break. They also find that other count-dependent subspaces cut that chance about as much as their planes do. We apply this recipe to neurons, not to latents, and reset the top centroid plane at the neuron's own input.

**Tiles and manifolds.** Bhalla et al. (2026) argue that a sparse autoencoder can capture a manifold in two ways. A small group of its atoms can span the manifold, or atoms can each tile one region of it. We ask the same question of neurons, whose basis no dictionary training chose. Kantamneni and Tegmark (2025) come closest to our units. They fit the preactivations of GPT-J's MLP neurons, during addition, as sums of linear and periodic terms in the numbers. So neurons can read a number manifold. We ask what shape that reading takes for counts in small models.

**Position and count neurons.** Gurnee et al. (2024) sort neurons of GPT-2 models into families, and one family is position neurons. By their explanations, our four position poles look like members of that family. We did not test them against the family's own criterion. The essay that gives us the term *pole* (Cammarata, 2026) argues that neurons are cleaner than the polysemantic picture suggests. A pole that is a tile is clean in its own range, so the two pictures can agree.

## Method

**Poles.** A neuron in a transformer's MLP layer can mean one thing when it is strongly positive and another when it is strongly negative. Following Cammarata (2026), we study one side at a time and call it a *pole*. A pole's *strength* at a token is the neuron's activation after the nonlinearity, negated for a negative pole and clipped at zero.

**Search.** We read the latest explanation of each of the 1,055 neuron poles in our set that passed the adversarial review. A pattern search for count and position words found 129 candidates, and we read each one. We kept the 12 poles whose explanation makes the strength a function of an integer that a controlled text can set (Table 1). We left out two poles. One fires at position 0 only, so its variable has two values. The other tracks the place in a memorised passage, which a new text cannot set.

| Pole | Variable | Values | Texts |
| --- | --- | ---: | --- |
| GPT-2 L1/N2971+ | token position | 48 bins of 16, 1–768 | corpus windows |
| GPT-2 L4/N2755+ | token position | 32 bins of 2, 1–64 | corpus windows |
| Pythia-70m L4/N1167+ | token position | 32 bins of 2, 1–64 | corpus windows |
| Pythia-70m L4/N975+ | token position | 32 bins of 2, 1–64 | corpus windows |
| GPT-2 L2/N676+ | open-bracket depth | 0–5 | nested calls |
| Qwen2.5-0.5B L15/N366+ | code nesting depth | 1–6 | nested Python blocks |
| GPT-2 L2/N1835+ | repeats of a template slot | 1–8 | repeated lines |
| Pythia-70m L4/N863+ | repeats of a parallel template | 1–8 | repeated segments |
| Qwen2.5-0.5B L15/N1572− | copy number of a line | 1–6 | one line copied six times |
| Qwen2.5-0.5B L13/N4336+ | label: value fields read | 1–8 | product records |
| Pythia-70m L5/N998+ | technical terms read | 1–8 | one clause of terms |
| Pythia-70m L2/N255+ | list-item number | 1–10 | numbered lists |

**Table 1.** The 12 poles, their variables and the texts that set them. The position texts are windows of a fixed corpus. The other texts come from templates with random words.

**Texts and sites.** For each pole we drew 60 texts with seed 0. In each text, every token where the variable is defined is a *site*, labelled with the variable's value there. In a numbered list, for example, the site is the numeral, and its value is the item number. We used templates for the counts because in natural text a count goes with a change of content.

**Reading.** At each site we read the residual stream at the input of the pole's MLP normalisation. We also read the pole's strength there. An MLP reads only its own token. So the strength after any change to the residual is the MLP applied to the changed residual, with no new forward pass. A check that recomputes the strength from the clean residual gives the recorded strength back, with a largest error of 0.0.

**Centroids.** Let $x_s$ be the residual at site $s$ and $v_s$ its value. The centroid of value $k$ is $c_k = \operatorname{mean}\{x_s : v_s = k\}$. We take the principal components of the $K$ centroids, and report the share of their variance in the first three. The *curvature* is the share of the variance in those three components that a straight line in the value leaves out:

$$
\kappa = 1 - \frac{\lVert t^\top Z \rVert^2}{\lVert Z \rVert^2},
$$

where $Z$ is the $K \times 3$ matrix of centred coordinates and $t$ is the centred value index, scaled to unit length. A path that is straight and has an even pace has $\kappa = 0$. We call a path curved when $\kappa \ge 0.2$.

**Cosine spectrum.** For each of the first three components, we take the discrete cosine transform (type II) of its coordinate along the value, and give the share of power at each frequency $f = 1, \ldots, K-1$. Michaud et al. (2026) use Fourier power. We use the cosine transform because a count has two ends and does not wrap round. A curve *rings* when component $j$ has most of its power at frequency $j$.

**Tuning curve.** The tuning curve is the pole's mean strength at each value, $m_k$. Its 95% interval comes from 1,000 bootstrap draws of the texts. A *tile* has its peak inside the range, and falls to half its peak or less on both sides. A *ramp* has a Spearman correlation of at least 0.8 in absolute value between $k$ and $m_k$.

**Plane reset.** We fit the plane of the top two centroid components on the even-numbered texts, with mean residual $\mu$. On the odd-numbered texts, we reset each site's residual in that plane to the mean:

$$
x' = x - P^\top P (x - \mu),
$$

where the rows of $P$ span the plane. The *kept share* is the variance of the tuning curve after the reset, over its variance before it. A plane that carries all the tuning has a kept share of 0.

**Nulls.** We compare the kept share with two nulls of 200 random rank-2 planes each. The first draws planes from the whole residual space. It follows Gurnee et al. (2025), whose null is a random subspace of the same rank. Such a plane almost never touches the directions that a pole reads, so the first null is easy to beat. Michaud et al. (2026) found that other count-dependent subspaces act almost as strongly as their count planes, which calls for a harder null. The second null draws planes from the span of the top 20 principal components of the residual at the sites. The $p$-value of each null is the share of its planes, counted with a pseudo-count of one, whose kept share is at most the centroid plane's.

**Verdicts.** We set four verdicts. The reset is *significant* when both $p$-values are below 0.05.

- *Tile of a curve*: the tuning curve is a tile, the path is curved, and the reset is significant.
- *Ramp reader*: the tuning curve is a ramp, and the reset is significant.
- *Reads the plane, not a tile*: the reset is significant, but the tuning curve is neither a tile nor a ramp.
- *Not read from the plane*: the reset is not significant.

**Data.** The explanations come from our public set of tested explanations. The position texts are windows of a fixed corpus, with the hash given in Appendix A. The paper's results are in `results.jsonl`, written by `scripts/count_tiles.py`. We did not train a model. All figures draw measured values. Figure 1 animates the order of the values: each frame adds the next measured centroid.

## Is GPT-2's layer-1 position neuron a tile?

GPT-2 L1/N2971+ is the one tile in our set. Its centroids for 48 bins of position trace a path that bends through a plane (Figure 1). The first two components hold 44% and 34% of the centroids' variance, and the third holds 19%. The curvature is 0.85. The pole fires on two short arcs of the path. Its tuning peaks at positions 129–144 and falls to 0.07 of the peak by positions 97–112 and to 0.15 by positions 161–176. A second, weaker bump peaks at positions 657–672, at 0.56 of the first peak.

![The path of 48 position centroids in their first two components, from position 1 at the middle left, out round a loop through position 257 at the top left and 513 at the bottom, to position 753 on the right. Filled dots near positions 129 and 641 mark where the pole fires.](media/curve.svg)

**Figure 1.** GPT-2's layer-1 position code bends through a plane, and GPT-2 L1/N2971+ fires on two short arcs of it. Each dot is the mean residual of one 16-token bin of position, in the plane of the centroids' first two principal components. A dot's size is the pole's mean strength there, and a small open dot marks a bin where the pole is silent. The path draws itself in order of position.

The reset of the centroid plane removes all of the pole's tuning: the kept share is 0.000. Random planes from the whole space keep a median of 0.976, and random planes from the top 20 components keep a median of 0.713. The 5% quantile of the second null is 0.018, and both $p$-values are 0.005, the smallest that 200 planes can give.

The path rings, but only partly. The first component has 52% of its cosine power at frequency 1. The second has 63% at frequency 3, not at frequency 2. The two arcs lie far apart in the plane. The first is where the first component is near zero and the second is high. The other is where the first component is at its largest.

## What shape do the other poles have?

The other 11 poles are not tiles. Seven are ramps (Figure 2). Six of these rise with the variable, with Spearman correlations from 0.93 to 1.00. The seventh, Pythia-70m L2/N255+, falls: it is strongest at item 1 of a list, and its correlation is −0.99. A falling ramp is still a ramp, since the variable could as well count from the other end.

![Twelve small panels, one for each pole, each with a line of mean strength and a band. Only the GPT-2 L1/N2971+ panel has a peak in the middle that falls by half on both sides. Most others rise steadily, and Pythia-70m L2/N255+ falls.](media/tuning.svg)

**Figure 2.** Only 1 of 12 count and position poles is a tile, with a peak that falls by half on both sides, and 7 rise or fall steadily along their range. Each panel shows one pole's mean strength at each value of its variable, over the top of its interval. The band is the 95% bootstrap interval over texts. The text under each name gives the variable and the shape.

Three poles rise and then level off. Pythia-70m L4/N1167+ reaches 0.69 of its peak by positions 3–4 and stays near 0.8 after that. Pythia-70m L4/N863+ is at 0.89 of its peak by the second repeat. Qwen2.5-0.5B L15/N1572− is near zero on the first copy of a line, and at 0.57 of its peak on the second. It peaks on the third and stays above 0.8 of its peak after that. Their correlations, 0.79, 0.60 and 0.43, fall below the line of 0.8, so the rule does not call them ramps. They are not tiles either, because none falls by half on both sides of its peak.

The last pole, Qwen2.5-0.5B L13/N4336+, has a flat, noisy tuning curve. It ranges from 0.62 to 1.0 of its peak, with a correlation of 0.24. Its texts give only one site each, so each value has 5 to 11 sites.

## Do the poles read the centroid plane?

The centroid plane carries most of the tuning of 11 poles (Figure 3). Their kept shares run from 0.000 to 0.249. Random planes from the whole space keep a median of at least 0.976 for every pole. Random planes from the top 20 components keep a median of 0.713 to 1.006. All 11 poles beat both nulls, with $p \le 0.015$.

![Twelve rows, one for each pole. For 11 rows, the filled dot is at or below 0.25, left of the bar of top-component planes and far left of the open ring of random planes near 1. For Qwen2.5-0.5B L13/N4336+, the dot is at 0.84.](media/ablation.svg)

**Figure 3.** Resetting the centroid plane removes most of the tuning of 11 of 12 poles, and random planes, even among the top components, remove far less. Each row is one pole. The filled dot is the share of tuning variance that the pole keeps after the centroid plane is reset. The ring is the median of random planes from the whole space. The bar runs from the 5% quantile to the median of random planes from the top 20 components.

The exception is Qwen2.5-0.5B L13/N4336+, which keeps 0.839 of its tuning. That is below the median of random planes from the whole space, with $p = 0.040$, but not below planes from the top components, with $p = 0.239$. Its verdict is *not read from the plane*. Its tuning curve is weak, and its sites are few, so this verdict is the least sure of the 12.

The centroid planes of most poles hold one dominant direction. In nine poles the first component holds 72% or more of the centroids' variance. Pythia-70m's two position poles and its parallel-template pole reach 96% to 100%. For these poles the plane is close to a line, and the reset tests that line.

## Discussion

The result answers the question with a "mostly not". Of 12 neuron poles that track a count, one is a tile of a curve, and the others are ramps or rises that level off. Yet 11 of the 12 read the count from the plane of the centroids, and not from any plane of the main components. So these neurons read the same low-dimensional code that the count manifold work describes. They read it as one slope across the range, not as one bump on it.

This bears on how the explanations of these poles should be read. A ramp's explanation, such as "fires more as the depth rises", names the variable and its direction. It does not leave a range of the variable out, as a tile's explanation would. For the tile, the explanation is right for positions near 129–144, but the variable runs from 1 to 768. Our set holds only this one tile, so the risk that a tile hides its variable is real but rare here.

The ramps may follow from the size of the models. A small model with few neurons per layer may have no room to tile a count, and may read only its slope. Gemma-2-9B has about 9 billion parameters, and our largest model has 0.5 billion. Our search cannot test this, because it found poles by their explanations, and an explanation names a ramp more easily than a tile.

The GPT-2 tile has a second bump at positions 657–672. Gurnee et al. (2025) report that the responses of their linear probes of the count ring: away from the peak, they oscillate. Our second bump may be such a ring, or a second tile of the same curve. We cannot tell them apart from one pole, and #8536 looks for the other tiles of GPT-2's position curve.

An MLP pole reads its own input. So the reset tests what the pole reads, not where the count is written. In Claude 3.5 Haiku attention heads write most of the count (Gurnee et al., 2025). If the same holds here, these poles are readers of a count that attention builds. Our test does not show which components build it.

## Limitations

- **Templates.** Eight of the 12 variables come from templates with random words. A pole may track a count in natural text in a way that a template does not show.
- **Few sites for one pole.** Qwen2.5-0.5B L13/N4336+ has one site per text, and 5 to 11 sites per value. Its verdict is weak.
- **The reset tests what a pole reads.** It is made at the pole's own MLP input. It does not show where the count is written, or whether the model's output needs the plane.
- **Curvature mixes bend and pace.** Our curvature measures how far the path departs from a straight line at an even pace. A straight path with an uneven pace also scores high. The Pythia-70m position poles have one component with 96% of the variance, yet a curvature of 0.84 to 0.86, so their curvature is mostly pace. Curvature enters only the tile verdict, and the one tile's path bends through two components (Figure 1).
- **Ringing is weak evidence.** A smooth path that is nearly straight puts its second component at frequency 2, from the bend alone. So ringing in most of our poles says little about a curve.
- **Rules set during the work.** We set the verdicts and the second null before the final run, but changed the curvature measure after a first run of the script. No verdict changed with it.
- **No dictionary comparison.** We did not train or load a sparse autoencoder, so we cannot say which latents would tile these models' counts.
- **A search by hand.** We found the 12 poles by a pattern search and a reading of 129 candidates. The list and the reasons for the two that we left out are in the plan on #8516, but the search is not a script.
- **No line-length poles.** None of our explanations claims line length or character count, which is the variable of both source works. #8536 searches for such poles directly.

## Conclusion

Of 12 neuron poles in three small models that track a count or a position, one is a tile of a curve: GPT-2 L1/N2971+, which fires on two short arcs of a position code that bends through a plane. Seven are ramps, and three rise and level off. A reset of the centroid plane at the MLP input removes most of the tuning of 11 poles, far more than random planes do. These neurons read the low-dimensional code of a count, but most read it as a slope, not as a tile.

## References

- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Bhalla, U., Fel, T., Rager, C., Feucht, S., Haklay, T., Wurgaft, D., Boppana, S., Kowal, M., Shyam, V., Lewis, O., McGrath, T., Merullo, J., Geiger, A., & Lubana, E. S. (2026). *Do sparse autoencoders capture concept manifolds?* [arXiv:2604.28119](https://arxiv.org/abs/2604.28119).
- Gurnee, W., Ameisen, E., Kauvar, I., Tarng, J., Pearce, A., Olah, C., & Batson, J. (2025). *When models manipulate manifolds: The geometry of a counting task*. Transformer Circuits Thread. [transformer-circuits.pub/2025/linebreaks](https://transformer-circuits.pub/2025/linebreaks/index.html). [arXiv:2601.04480](https://arxiv.org/abs/2601.04480).
- Gurnee, W., Horsley, T., Guo, Z. C., Kheirkhah, T. R., Sun, Q., Hathaway, W., Nanda, N., & Bertsimas, D. (2024). *Universal neurons in GPT2 language models*. Transactions on Machine Learning Research. [OpenReview](https://openreview.net/forum?id=ZeI104QZ8I). [arXiv:2401.12181](https://arxiv.org/abs/2401.12181).
- Kantamneni, S., & Tegmark, M. (2025). *Language models use trigonometry to do addition*. [arXiv:2502.00873](https://arxiv.org/abs/2502.00873).
- Michaud, E. J., Ray, K. J., Chaudhari, M., & Shai, A. (2026). *What does it take to find a feature manifold? Character counts in Gemma-2-9B*. Belief Updates (Simplex blog). [simplex.pub/character-counts](https://simplex.pub/character-counts/).

## Appendices

### A. Reproduce

The script runs the three models on the CPU, in about six minutes:

```bash
uv run python scripts/count_tiles.py --corpus <corpus.jsonl> \
    --out papers/count-tiles/results.jsonl --texts 60
uv run python scripts/paper_figures.py
```

The seed is 0 for the texts, the bootstrap draws and the random planes. Each pole has 60 texts, 1,000 bootstrap draws and 200 planes in each null. The SHA-256 of the corpus is `ded48cfc4898c00bd663c4e26dd02baddc48f54f53469988097030686dd2a2ad`.

### B. Every pole

| Pole | Sites | PC1, PC2 | Curvature | Shape | $\rho$ | Kept | Top-PC median | Verdict |
| --- | ---: | --- | ---: | --- | ---: | ---: | ---: | --- |
| GPT-2 L1/N2971+ | 46,080 | 44%, 34% | 0.85 | tile | 0.55 | 0.000 | 0.713 | tile of a curve |
| GPT-2 L4/N2755+ | 3,840 | 66%, 13% | 0.64 | ramp | 0.99 | 0.059 | 0.865 | ramp reader |
| Pythia-70m L4/N1167+ | 3,840 | 96%, 1% | 0.86 | other | 0.79 | 0.249 | 0.937 | reads the plane, not a tile |
| Pythia-70m L4/N975+ | 3,840 | 97%, 1% | 0.84 | ramp | 0.93 | 0.248 | 0.907 | ramp reader |
| GPT-2 L2/N676+ | 768 | 87%, 6% | 0.55 | ramp | 1.00 | 0.041 | 1.006 | ramp reader |
| Qwen2.5-0.5B L15/N366+ | 1,111 | 84%, 14% | 0.59 | ramp | 1.00 | 0.130 | 0.956 | ramp reader |
| GPT-2 L2/N1835+ | 480 | 88%, 11% | 0.57 | ramp | 1.00 | 0.007 | 0.886 | ramp reader |
| Pythia-70m L4/N863+ | 480 | 100%, 0% | 0.81 | other | 0.60 | 0.027 | 0.926 | reads the plane, not a tile |
| Qwen2.5-0.5B L15/N1572− | 3,414 | 85%, 13% | 0.62 | other | 0.43 | 0.051 | 1.005 | reads the plane, not a tile |
| Qwen2.5-0.5B L13/N4336+ | 60 | 72%, 20% | 0.72 | other | 0.24 | 0.839 | 1.050 | not read from the plane |
| Pythia-70m L5/N998+ | 480 | 85%, 6% | 0.59 | ramp | 0.98 | 0.115 | 0.871 | ramp reader |
| Pythia-70m L2/N255+ | 600 | 45%, 15% | 0.75 | ramp | −0.99 | 0.124 | 0.890 | ramp reader |

**Table 2.** Each pole's measures. PC1 and PC2 are the shares of the centroids' variance in the first two components. $\rho$ is the Spearman correlation of the tuning curve with the value. Kept is the share of tuning variance after the centroid plane is reset. The top-PC median is the median kept share of random planes from the top 20 components.

### C. Who did the work

The maintainer set the question in #8516. Claude Opus 5.5 searched the explanations, wrote the analysis code, ran the measurements and wrote this paper.
