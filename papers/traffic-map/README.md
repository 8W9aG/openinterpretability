# A traffic map of neuron explanations: which sites of pythia-70m does a change disturb?

A fix to a language model can break explanations of units elsewhere in the model, and which parts are safe to change is not known in advance. We built a traffic map of pythia-70m that predicts this damage. A site is one MLP neuron's write or one attention head's output. For each site, the map sums the gradients of the test-prompt readings of our 176 reviewed neuron explanations. We then added Gaussian noise at 108 sites and ran every explanation's test prompts again. We found that traffic predicts the number of explanations that flip, with Spearman's $\rho$ = 0.66 (95% interval 0.54 to 0.77) for noise of norm 1 and 0.83 (0.73 to 0.89) for noise of the site's own weight norm. Most of this is depth: the number of explanations above a site predicts as well. Within a layer, traffic has no clear lead over the loss Fisher, the diagonal of the Fisher information of the loss. A score built on 306 recorded routes, which explain single answers, does lead it in predicting their mean drift. The top site, a neuron silent on over 99% of tokens, flips 22 explanations and writes much of the largest values at the first token. So a fix should test the neurons of highest traffic first, and dormant neurons are not safe.

**Status:** Published 2026-12-27. Changes since are in the addenda at the end.

## Introduction

Model editing and fine-tuning change a network to fix one behaviour, and the change can damage others. The literature measures that damage after the fact, as a fall in benchmark scores or as forgetting (Kirkpatrick et al., 2017, and Shenfeld et al., 2026). A set of *reviewed explanations*, each a statement of what one neuron responds to that passed an adversarial review, allows a finer question. When a change touches one part of a model, which explanations of other parts stop being true? And could one know in advance which parts are safe to change? This repo's plan for explanation-guided fixes needs that answer, because it chooses where to place a fix by how much explained structure passes through each part (#5220).

Earlier papers here measured the damage of whole-model changes. An explanation *flips* when it passes its test prompts on the model before a change and fails them on the model after it. On Qwen2.5-0.5B, a random change of the same norm as instruction tuning flips about as many explanations as the tuning does, although on Qwen2.5-1.5B it flips fewer (`papers/random-change-keep/`). On pythia-70m, a ROME edit at one layer flips no more explanations than a random rank-one edit of its size, and fewer at layers 2 to 4 (`papers/rome-keep/`). Those results say how much a change of a given size costs, but not where it costs most. The *loss Fisher*, the diagonal of the Fisher information of the model's loss, is what elastic weight consolidation uses to protect weights (Kirkpatrick et al., 2017). It did not predict which explanations of Qwen2.5-0.5B flip under instruction tuning (`papers/fisher-keep/`). It measures what matters to the loss, not what matters to the explanations.

This paper builds the predictor from the explanations themselves and tests it with changes placed at single sites. A *site* is the output weights of one MLP neuron or of one attention head. Its contributions are these:

- The *traffic* of every site of pythia-70m (Biderman et al., 2023), a first-order estimate of how far a change at the site moves our reviewed explanations.
- A test of the map with a change of norm 1 at 118 sites. It compares the map with the loss Fisher, the change's *relative size* (its norm divided by the norm of the site's weights), the number of explanations above the site, and a shuffled null.
- A *within-layer* analysis, which ranks a site only against sites of its own layer and kind (neuron or head), and so separates what the map knows from what depth alone gives.
- A test with 10 ROME edits and 10 random rank-one edits, scored by their alignment with the gradients.
- The same score for 306 recorded *routes*, each an explanation of how the model produces one answer, and a test of which routes a change damages.
- A second test at the same 118 sites with changes of equal relative size, each as large as the site's own weights, three at each site, which compares neurons with heads.
- A test of whether the top neurons of the map write *massive activations*, entries of the residual stream that are orders of magnitude larger than the rest (Sun et al., 2024).
- Two known cases: the three heads that carry wrongly copied words in this model, and the *dormant neurons*. Both poles of such a neuron, the positive and the negative side of its activation, are active on under 1% of tokens. The second case comes out the opposite way to the expectation.

The question belongs to research question 4 of `docs/research-questions.md`, which asks when an explanation carries across a change of the model.

## Related work

**Importance for continual learning.** Elastic weight consolidation (Kirkpatrick et al., 2017) slows learning on the weights that matter most to an earlier task, and it measures that importance with the diagonal of the Fisher information. Traffic has the same form, a sum of squared or normed gradients over a site's parameters. But it takes the gradient of the neurons' activations on the explanations' test prompts instead of the loss. Our comparison uses a coarser form of the loss Fisher, the squared gradients of batches, and asks whether the substitution helps. Kirkpatrick et al. (2017) also test their importance with random noise: noise shaped by the inverse Fisher hurts less than plain noise, but noise in the Fisher's null space hurts as much as the inverse-Fisher noise, although the approximation predicts no effect. A first-order importance can thus miss what a real change does, which is why we test the map with real changes.

**What forgets, and where.** Shenfeld et al. (2026) find that the KL divergence between the tuned and the base model on the new task's inputs predicts forgetting across their fine-tuning methods. That measure needs a new task and a tuned model, so it does not apply to a random change at one site. Our earlier work on Qwen2.5-0.5B and Qwen2.5-1.5B found that the change in a neuron's own weights does not predict whether its explanation flips under instruction tuning beyond depth (`docs/analyses/base-instruct.md`). The present paper places each change at a single site, so the change's relative size is a direct test of that idea.

**Linear estimates of an intervention.** Attribution patching, as Syed et al. (2023) apply it to circuit discovery, estimates the effect of patching an activation with a linear approximation, instead of running every patch. Traffic is the same kind of estimate, applied to weights instead of activations. Kramár et al. (2024) test attribution patching on larger Pythia models. They find two kinds of failure in which the gradient misses a component that matters. Our test against real changes is therefore also a test of how far a first-order estimate carries in this model.

**Large, rare activations.** Sun et al. (2024) report massive activations: a few entries of the residual stream, at the first token and some delimiters, that are orders of magnitude larger than the rest. They act as fixed biases. Their measure is the residual stream, not a neuron, and they study no Pythia model. The top neurons of our map include some that are silent on almost every token but very strong on the rest, and the first token is among the positions where they are strong. We test below whether pythia-70m has massive activations, and whether these neurons write them.

**Editing one fact.** ROME rewrites one MLP's output matrix with a rank-one change (Meng et al., 2022). Our ROME paper found that the neurons whose explanations flip under such an edit tend to have input weights that face the edit's write (AUROC 0.67). Under random edits of the same size, the alignment did not predict the flips of the 176 explanations used here. On a larger set of 1,034, it predicts them under both types of edit (`papers/rome-keep/`). Hu et al. (2025) derive the interference between edited facts from the overlap of their keys, the MLP activations at the subject. Their quantity needs a set of facts, and traffic needs a set of explanations. The traffic map extends the idea of alignment to every site, in the form of a gradient, and tests it under random changes.

## Method

**Model and explanations.** The model is pythia-70m (Biderman et al., 2023): 6 layers, a residual width of 512, 8 attention heads and 2,048 MLP neurons in each layer, and parallel attention and MLP blocks (the model's [configuration](https://huggingface.co/EleutherAI/pythia-70m/blob/main/config.json)). Our set holds 176 reviewed explanations of its MLP neurons, 21 to 36 in each layer. Following Cammarata (2026), each explanation is of one *pole*, the positive or the negative side of one neuron's activation. No two are of the same pole, so we also say that a pole flips when its explanation does. In the review (`docs/PROTOCOL.md`), an agent that did not write the explanation wrote test prompts to break it. Among other tests, the pole then fired on at least 60% of the positive test prompts (sensitivity), and stayed quiet on at least 80% of the negative ones (specificity). We call the 60% and the 80% the *review thresholds*. A pole *fires* when its activation reaches its *activation threshold*, a quarter of the largest activation that the scan recorded for it. That largest activation is the pole's *scale*.

**Sites.** A site is one neuron's write, its column of the MLP output matrix (512 weights), or one head's output, its 64 columns of the attention output matrix (32,768 weights). The model has 12,288 neuron sites and 48 head sites.

**Traffic.** A pole's *peak* on a prompt is its largest activation on the prompt's tokens, in the pole's direction. For each pole $p$, let its *reading* $R_p$ be the mean of its peaks over its test prompts, divided by its scale. Let $\theta_s$ be the weights of site $s$, and let the *use weight* $w_p$ be the share of a 20,000-token sample of our scan corpus on which pole $p$ fires. The traffic of site $s$ is

$$
T(s) = \sum_p w_p \, \lVert \partial R_p / \partial \theta_s \rVert .
$$

One backward pass for each pole gives the gradient for every site at once. A site can reach only the poles in the layers above it, because the attention and MLP blocks of one layer read the same input. To first order, a change $\delta$ at site $s$ moves $R_p$ by $\nabla_{\theta_s} R_p \cdot \delta$. For a random direction of fixed norm, the expected size of that move is proportional to $\lVert \partial R_p / \partial \theta_s \rVert$. Traffic therefore predicts how far the readings move under a random change of fixed norm. We also record two parts of it: the sum without the use weight $w_p$, and the number of poles whose gradient at the site is not zero. These are the *poles above the site*, so their number is a measure of depth.

**Other predictors.** The loss Fisher of a site is the sum over the site's weights of the squared gradient of the loss, summed over the 10 batches of the same sample. It is therefore an empirical Fisher at the level of batches. The relative size of the change is $1 / \lVert \theta_s \rVert$, because every change in this test has norm 1. The median norm of a neuron site is 0.53, and that of a head site 3.97, so the change is about twice a neuron's write and a quarter of a head's output.

**The test.** At each tested site, we add Gaussian noise of Frobenius norm 1 to the site's weights and to no other weight. A later section repeats the test with noise of the site's own weight norm. We then run the test of `papers/random-change-keep/` on all 176 poles. Each pole's test prompts run on the base model and on the changed model. On the changed model, we multiply the pole's activation threshold by the ratio of its largest activation after the change to its largest before, both on the 20,000-token sample. On the base model, all 176 explanations meet both review thresholds. An explanation flips when it misses at least one of them on the changed model. We measure two things at each site: the number of explanations that flip, and the *mean drift*, the mean over poles of the mean over test prompts of $|\text{peak after} - \text{peak before}|$ divided by the pole's scale. We also call it *drift*, and the *damage* of a change is its flips and its drift together. Drift is close to what the score estimates, so it tests the linear estimate. Flips are the outcome that matters to a fix, and they depend on how near each pole sits to a review threshold.

**Which sites.** We test two sets of sites. The *even draw* takes 6 neuron sites at random from each decile of traffic, 60 in all, and all 48 heads. The correlations use these 108 sites. The *top draw* takes the 10 neuron sites of most traffic, none of which is in the even draw. It was added after the first run showed that the even draw had missed the map's high end, and it is reported apart.

**Statistics.** For each predictor and each measure, we give Spearman's $\rho$ over the sites, with a bootstrap 95% interval from 2,000 resamples of the sites. The null shuffles the predictor across the sites 10,000 times. Traffic falls with depth, and so does the damage, because a deep site reaches fewer poles. We therefore also rank each predictor and each measure within its kind and layer, and shuffle the predictor only within them. This within-layer test gives depth no credit. A paired bootstrap gives the difference between the $\rho$ of traffic and that of each other predictor.

**Figures.** Figure 1 moves: it shows the neurons of the even draw, then its heads, then the top draw, so that a reader sees what each group adds to the picture.

## Does traffic predict the damage of a change?

The question is whether sites of high traffic are where a change of fixed norm does the most damage. Over the 108 sites of the even draw, they are (Figure 1 and Table 1). Traffic correlates with mean drift at $\rho$ = 0.80 (95% interval 0.68 to 0.89) and with flips at $\rho$ = 0.66 (0.54 to 0.77). No shuffle of 10,000 reached either value. The neurons of the even draw flip 26 explanations in all, at most 3 at one site, whereas the heads flip 96, at most 9 at one site. The layer-5 sites, which reach no pole, flip none and have no traffic, as they must.

![The more traffic a site carries, the further one random change there moves our explanations.](media/traffic.svg)

**Figure 1.** The more traffic a site carries, the further one random change there moves our explanations. Traffic against mean drift for every tested site of pythia-70m, after Gaussian noise of norm 1 at the site. Circles are the 60 neurons of the even draw, triangles the 48 heads, and squares the 10 neurons of the top draw. The x axis is on a log scale, and sites of no traffic sit at "none". The figure adds the three groups one at a time, and rests with all of them.

**Table 1.** Spearman's $\rho$ of each predictor with each measure, over the 108 sites of the even draw, with a bootstrap 95% interval. Every shuffle $p$ is at most 0.0001, except where shown.

| Predictor | $\rho$ with mean drift | $\rho$ with flips |
| --- | --- | --- |
| Traffic | 0.80 [0.68, 0.89] | 0.66 [0.54, 0.77] |
| Traffic without the use weight | 0.85 [0.75, 0.92] | 0.69 [0.57, 0.78] |
| Poles above the site | 0.93 [0.89, 0.96] | 0.66 [0.54, 0.75] |
| Loss Fisher | 0.53 [0.33, 0.70] | 0.55 [0.38, 0.68] |
| Relative size of the change | −0.09 [−0.28, 0.14], $p$ = 0.36 | −0.25 [−0.42, −0.02], $p$ = 0.0096 |

Traffic beats the loss Fisher. The paired difference is 0.27 (0.12 to 0.42) for drift and 0.11 (0.04 to 0.19) for flips. The relative size of the change predicts almost nothing, and it has the wrong sign for flips: a site with small weights does not suffer more from a change of fixed norm. The use weight does not help, because traffic without it does as well or a little better, by 0.05 (0.02 to 0.09) for drift.

The count of poles above the site, however, predicts as well as traffic. It reaches $\rho$ = 0.93 with drift, more than traffic by 0.14 (0.03 to 0.26), and it ties with traffic for flips. That count is nothing but depth, so most of what Table 1 credits to traffic could be depth.

## What does traffic know beyond depth?

The question is whether traffic ranks the sites within one layer, where depth is fixed. Figure 2 and Table 2 give the answer: it does, but only about as well as the loss Fisher. Within each kind and layer, traffic correlates with drift at $\rho$ = 0.55 ($p$ = 0.0001 under the within-layer shuffle) and with flips at $\rho$ = 0.25 ($p$ = 0.018). The loss Fisher reaches 0.44 and 0.28. The number of poles above the site is the same for every site of a layer, so it has no rank within one.

![Much of what predicts the damage is depth. Within a layer, traffic and the loss Fisher predict it about as well.](media/predictors.svg)

**Figure 2.** Much of what predicts the damage is depth. Within a layer, traffic and the loss Fisher predict it about as well. Spearman's $\rho$ of each predictor with mean drift (left) and with flips (right), over the 108 sites of the even draw. Circles are $\rho$ over all sites, with a bootstrap 95% interval. Squares are $\rho$ within each kind and layer. "Flat" marks the number of poles above the site, which is constant within a layer.

**Table 2.** Spearman's $\rho$ within each kind and layer, with the shuffle $p$ from 10,000 shuffles within them.

| Predictor | Mean drift | Flips |
| --- | --- | --- |
| Traffic | 0.55, $p$ = 0.0001 | 0.25, $p$ = 0.018 |
| Traffic without the use weight | 0.57, $p$ = 0.0001 | 0.19, $p$ = 0.082 |
| Loss Fisher | 0.44, $p$ = 0.0001 | 0.28, $p$ = 0.0042 |
| Relative size of the change | −0.17, $p$ = 0.087 | −0.04, $p$ = 0.70 |

The gap between drift and flips is expected. Drift is close to what the score linearises, so a good linear estimate should predict it well. Whether a pole flips depends also on how near it sits to a review threshold, which no gradient at the site can know. Our earlier papers found that the poles which flip under any change are mostly those near a review threshold on the base model (`papers/random-change-keep/`, `papers/rome-keep/`). Within a layer, then, traffic tells which sites move the explanations most, but it tells only a little about which change flips one.

## What lies at the map's high end?

The even draw tested only 6 neurons from the top decile of traffic, and none of the few neurons whose traffic is far above the rest. The question is whether those neurons are as dangerous as the map says. They are. The 10 neurons of the top draw flip 91 explanations between them, and every one of them flips at least 3 (Table 3). The top site, neuron 181 of layer 2, flips 22 of 176 explanations with a change of norm 1, more than any head. Its mean drift, 3.4% of scale, is about five times that of the most damaging head.

**Table 3.** The 10 neurons of the top draw, those of most traffic, with their traffic, the explanations that flip and the mean drift, as a share of scale.

| Site | Traffic | Flips | Mean drift |
| --- | --- | --- | --- |
| L2/N181 | 18.59 | 22 | 0.034 |
| L2/N1236 | 5.28 | 16 | 0.018 |
| L2/N1149 | 4.03 | 9 | 0.014 |
| L4/N1409 | 2.96 | 4 | 0.005 |
| L3/N995 | 2.76 | 6 | 0.009 |
| L2/N1007 | 2.75 | 3 | 0.007 |
| L3/N1949 | 2.72 | 8 | 0.009 |
| L2/N315 | 2.71 | 9 | 0.010 |
| L4/N896 | 2.64 | 8 | 0.006 |
| L2/N1449 | 2.60 | 6 | 0.007 |

The loss Fisher finds the worst of these neurons too. It ranks L2/N181 first of all sites, as traffic does, and L2/N1236 and L2/N1149 6th and 7th among the neurons. It ranks the others lower, for example L2/N315 63rd and L2/N1449 237th. We chose the top draw by traffic only, so this test cannot say which of the two scores finds dangerous neurons better. By traffic, the 2nd to the 10th of all sites are heads, but at norm 1 no head flips more than 9.

For comparison, the median neuron of the even draw has traffic 0.13 and mean drift 0.0009. The top three neurons are in layer 2, and so are six of the ten. That layer lies below 87 of the 176 poles, but it is not the lowest layer, so the high traffic is not depth alone.

## Does the map score a ROME edit?

A ROME edit is not noise at one site. It adds the rank-one change $\Delta W = \Lambda u^\top$ to the output matrix of one layer, so it changes all 2,048 neuron sites of that layer at once, in one direction. We took the 10 edits of `papers/rome-keep/` (layer 2) and the 10 random rank-one changes of the same norm, and made each again with the same code. Each edit has the norm that `rome-keep` recorded. We scored each edit in two ways, and compared the scores with the number of the 176 explanations that the edit flips (`scripts/traffic_rome.py`). Only the 87 poles above layer 2 can flip. The *undirected score* is the map's own score for a change of random direction, $\sum_j T(j)\,\lVert\Lambda\rVert\,|u_j|$ over the layer's neuron sites $j$. The *aligned score* is the first-order move of the readings under this very edit, $\sum_p w_p\,|\Lambda^\top G_p u|$, where $G_p$ is the gradient of $R_p$ with respect to the output matrix. The ratio of the two says how well the edit lines up with the gradients.

Over the 20 edits, the undirected score correlates with the flips at $\rho$ = 0.48 (95% interval 0.01 to 0.79) and the aligned score at $\rho$ = 0.56 (0.17 to 0.82). The two types of edit differ. ROME flips 25 poles in all (2.5 for each edit) and the random edits flip 40 (4.0), as `papers/rome-keep/` found. The undirected score cannot tell them apart: its mean is 25.4 for ROME and 25.5 for the random edits, because the two have the same $\lVert\Lambda\rVert$ and $\lVert u\rVert$. The aligned score can. Its mean is 0.016 for ROME and 0.036 for the random edits, and it is lower for ROME on 9 of the 10 facts. So the first-order move says that a ROME edit lines up less with the gradients of the explanations than a random edit does, which fits that it flips fewer. Within one type, 10 edits are too few to say more. For ROME, the aligned score has $\rho$ = 0.60 (interval -0.06 to 0.95) against 0.20 for the undirected score (-0.49 to 0.81). For the random edits, it is the other way: 0.18 for the aligned score (-0.67 to 0.92) and 0.70 for the undirected score (0.10 to 0.98).

At the level of one pole, the first-order move $|\Lambda^\top G_p u|$ tells the flipped poles from the others with an AUROC of 0.65 over the 1,740 pairs of a pole and an edit. It is 0.60 for ROME and 0.65 for the random edits. The pole's layer gives 0.48, so the first-order move does not only repeat the pole's depth. This is a modest signal. The 65 flips are few, and one pole flips in several edits.

## Does the map also predict the damage to the routes?

A fix must also keep the *routes*, the recorded explanations of how the model produces one answer. Each route lists the neurons and heads that bring one prompt's answer back. Its *coverage* is the share of the answer's log-probability that returns when only those units keep their real values, and all others are set to their corpus means. We took the best recorded explanation of each of 306 prompts. On the base model, 305 of them have a coverage of at least 80%, the target for this model. The *route score* of a site is the traffic sum with coverage in place of a pole's reading, and without a use weight: $\sum_r \lVert \partial C_r / \partial \theta_s \rVert$, where $C_r$ is the coverage of route $r$. The gradient holds the corpus means fixed. The *weighted route score* multiplies each term by the share of sample tokens that are the route's answer. For 173 of the 306 routes that share is zero, so the weighted route score rests on the other 133.

We then made the same changes of norm 1 again at the same 118 sites, and measured every route on each changed model, with that model's own corpus means (`scripts/traffic_routes.py`). *Route drift* is the mean of $|C_r \text{ after} - C_r \text{ before}|$ over the routes. A route *drops* when its coverage falls from at least 80% to below it.

**Table 4.** Spearman's $\rho$ of each predictor with the routes' measures, over the 108 sites of the even draw, with a bootstrap 95% interval. The last column ranks within each kind and layer. Every shuffle $p$ is below 0.01.

| Predictor | $\rho$ with route drift | $\rho$ with drops | Route drift, within layer |
| --- | --- | --- | --- |
| Route score | 0.79 [0.68, 0.87] | 0.38 [0.18, 0.53] | 0.64 |
| Weighted route score | 0.78 [0.66, 0.85] | 0.36 [0.16, 0.51] | 0.53 |
| Traffic | 0.65 [0.50, 0.77] | 0.38 [0.18, 0.53] | 0.29 |
| Poles above the site | 0.39 [0.21, 0.55] | 0.36 [0.21, 0.48] | flat |
| Loss Fisher | 0.68 [0.53, 0.79] | 0.33 [0.10, 0.49] | 0.26 |

The route score predicts route drift better than traffic does (Table 4), by 0.14 (0.04 to 0.25), and better than the loss Fisher, by 0.11 (0.06 to 0.19). For this measure, depth explains much less than it does for the poles. A route ends at the logits, so a site of any layer can move it, and the layer-5 sites, which reach no pole, do move routes. On the median route instead of the mean, the lead over the loss Fisher is 0.03, and its interval includes zero ($-0.02$ to 0.09).

Drops are rare in the even draw: 17 over its 108 sites, at most 4 at one site. The correlations with drops are therefore weak for every predictor. The high end is different. The 10 neurons of the top draw drop 148 routes between them, and L2/N181 alone drops 82 of 305. It ranks first of all 12,336 sites by the route score as well as by traffic. A change at that one neuron drops more than a quarter of the recorded routes.

## Do the results hold at equal relative size?

A change of norm 1 is about twice a neuron's write, but only a quarter of a head's output. The two kinds of site are therefore not compared fairly above. We repeated the test at the same 118 sites with noise whose norm is the norm of the site's own weights, and with three *noise seeds* at each site, each an independent sample of the noise. We averaged over the three seeds, so the site remains the unit of the statistics. A first-order move grows with the norm of the change, so we multiplied each predictor that sums gradient norms by that norm, and the loss Fisher by its square. We scaled the number of poles above the site in the same way, so that depth gets the same help as traffic. The norm alone is a further control, because it shows how much the scaling explains without any score.

![At equal relative size, a change to an attention head flips far more explanations on average than a change to a neuron.](media/sizes.svg)

**Figure 3.** At equal relative size, a change to an attention head flips far more explanations on average than a change to a neuron. The explanations that flip at each tested site, against its traffic times the norm of the change. On the left, every change has norm 1. On the right, each change has the norm of the site's own weights, and the flips are the mean of three noise seeds. Circles are the 60 neurons of the even draw, triangles the 48 heads, and squares the 10 neurons of the top draw.

Heads are the more fragile kind at equal relative size (Figure 3). A head of the even draw flips 8.2 explanations on average and a neuron 0.14, against 2.0 and 0.43 at norm 1. No noise seed at any of the 60 neurons flips more than 2. A head also drops 10.1 routes on average, and none of the 60 neurons drops one. The heads' damage falls with depth, from 21.0 flips on average in layer 0 to 0.1 in layer 4. The exceptions among the neurons are in the top draw. L2/N181 flips 18.7 explanations on average, close to a head of layer 0, and drops 47 routes, more than any head. L2/N1236 flips 8.0 and L2/N1449 flips 6.0, near the average head.

**Table 5.** Spearman's $\rho$ of each predictor with each measure, for changes of the site's own weight norm, over the 108 sites of the even draw, with a bootstrap 95% interval. Every shuffle $p$ is 0.0001.

| Predictor | $\rho$ with mean drift | $\rho$ with flips | $\rho$ with route drift |
| --- | --- | --- | --- |
| Traffic $\times$ norm | 0.95 [0.90, 0.97] | 0.83 [0.73, 0.89] | 0.66 [0.49, 0.80] |
| Route score $\times$ norm | 0.63 [0.45, 0.77] | 0.69 [0.54, 0.80] | 0.96 [0.93, 0.97] |
| Poles above the site $\times$ norm | 0.97 [0.93, 0.98] | 0.82 [0.73, 0.89] | 0.61 [0.44, 0.76] |
| Loss Fisher $\times$ norm$^2$ | 0.71 [0.56, 0.83] | 0.73 [0.60, 0.82] | 0.86 [0.78, 0.91] |
| The norm alone | 0.40 [0.19, 0.56] | 0.54 [0.36, 0.67] | 0.75 [0.65, 0.82] |

Each score predicts its own type of explanation better than at norm 1 (Table 5). Traffic reaches $\rho$ = 0.83 with flips, and the route score 0.96 with route drift. Much of this rise comes from the gap between the two kinds, because a head's weights have a much larger norm and the norm alone predicts route drift at 0.75. The main results of the earlier sections hold. The number of poles above the site, scaled in the same way, still ties with traffic: the paired difference is 0.01 for flips ($-0.03$ to 0.05) and $-0.02$ for drift ($-0.05$ to 0.00). The lead of traffic over the loss Fisher is 0.10 for flips (0.04 to 0.17), and the lead of the route score over it is 0.09 for route drift (0.04 to 0.17). On the median route instead of the mean, the route score has no lead (0.01, $-0.04$ to 0.05). For the routes that drop, no score says much more than the size of the site: the route score reaches 0.87, the loss Fisher 0.86 and the norm alone 0.82.

Within each kind and layer, traffic reaches $\rho$ = 0.45 with flips, against 0.32 for the loss Fisher. The difference of 0.13 is not clear, because its interval is $-0.10$ to 0.32. At norm 1 the difference is $-0.03$ ($-0.21$ to 0.19). The route score does have a clear lead. It reaches 0.68 with route drift against 0.33, a difference of 0.36 (0.12 to 0.53), and at norm 1 the difference is 0.38 (0.17 to 0.56). For these intervals, we resampled the sites 2,000 times within each kind and layer, and ranked them again.

The three noise seeds at each site also show how far one seed can be trusted. Between two seeds, the ranks of the sites correlate at 0.996 for mean drift, 0.86 for flips and 0.88 for route drift. This suggests that one seed at each site, as in the test at norm 1, is enough to rank the sites by drift, and somewhat less so by flips.

## The known cases

**The copy heads.** Our copy failure (#4781) runs through heads L3/H3, L4/H0 and L4/H7, which carry the wrongly copied word to the last position (`docs/literature/fixing-models.md`). The issue expected them to score high. Among all 48 heads, they rank 29th, 32nd and 37th by traffic, because every head of layers 0 to 2 reaches more poles. Within their own layers they rank 5th, 1st and 5th of 8. The change of norm 1 flips 2 explanations at L3/H3 and none at the other two. The map therefore does not single them out. That is consistent with the explanations, because our explanations are of MLP neurons, and only 24 poles lie above layer 4. The routes do not single them out either. By the route score, the three heads rank 41st, 32nd and 42nd of the 48. At equal relative size, L3/H3 flips 7.3 explanations and drops 15.3 routes on average, but the other two flip at most 0.3 and drop at most 2. The recorded routes explain 306 prompts of many kinds, so a unit that matters to one behaviour does not stand out in their sum.

**The dormant neurons.** The issue expected dormant neurons, which are active on almost no token (#5134), to carry no traffic. `papers/neuron-development/` calls a pole dormant when it is active on under 1% of tokens. There, a positive pole is active when the activation is above 0, and a negative pole when it is below 0. We call a neuron dormant when both of its poles are dormant by that rule, on the sample's tokens. Of the 10,240 neurons in layers 0 to 4, two are dormant: L2/N181 and L2/N1149. They rank 1st and 3rd of the 10,240 by traffic, against a median of 0.15 for the rest. The 2nd, L2/N1236, has one dormant pole: its positive pole is active on 0.2% of tokens, and its negative pole on 3.8%. The expectation fails because the rule counts how often a neuron is active, not how strongly. These neurons sit at zero on more than 99% of tokens, but they reach very large values on the rest, and the first token of a text is one of those places. On 40 corpus texts, L2/N181 has a mean activation of about 98 at the first position. A gradient through such an activation is large, so a change to the neuron's write moves everything that reads the residual stream at that position. This pattern resembles the massive activations of Sun et al. (2024), which sit at the first token and act as biases. The next section tests whether these neurons write such values.

## Do the top neurons write massive activations?

Sun et al. (2024) call an entry of a layer's hidden state massive when its magnitude is over 100 and at least about 1,000 times the median magnitude of that hidden state. We looked for such entries in the output of each layer on the first 100 texts of the corpus, each cut to 64 tokens (`scripts/traffic_massive.py`). By this definition, pythia-70m has none. It has a weaker form of the same pattern. At the first token, two dimensions of the residual stream grow suddenly in layer 2: dimension 156 from a mean of 12 to 93, and dimension 23 from 8 to 74. At 341 and 272 times the median, they are the largest entries at that position. The largest entry at any later token is 133, in layer 3, and the largest ratio is 474, in layer 2. They stay large through layers 3 and 4, and are gone after layer 5.

The map's top neurons write them. We split each entry into what each neuron, each head, the embedding and the biases write. L2/N181, the top site of the map, is the largest writer of both dimensions, with 39% of the first and 44% of the second. L2/N1149 is the fifth largest writer of the first dimension and the third largest of the second. Five neurons of layer 2 write 71% of dimension 156: N181, N1236, N1449, N1149 and N1007. All five are in the top draw. When we set L2/N181 and L2/N1149 to zero at the first token only, the two entries fall from 93 to 50 and from 74 to 34. By the output of layer 4 they are almost gone (from 42 to 4, and from 39 to 5). The mean loss rises from 3.764 to 3.837. For 20 random pairs of other neurons in layer 2, it stays between 3.7637 and 3.7642.

This explains why the dormant rule fails here. The two neurons are active on almost no token, but at the first token they write much of the largest values in the residual stream, and all later layers can read those values. The map finds them because it weighs a write by what it moves, and not by how often it happens. The test does not show that the values act as biases, as Sun et al. (2024) report for larger models. Attention also behaves differently here. Those authors find that attention concentrates on the tokens with massive activations, but an earlier analysis of pythia-70m found that the 20 heads of layers 3 to 5 with the largest attention scores do not concentrate on the first token (`docs/analyses/pythia-attention-sinks.md`).

## Discussion

The map predicts the damage of a change, but three things limit what it adds. First, depth does much of the work. A site in a low layer reaches more poles, and the number of those poles predicts the damage at least as well as traffic, at both sizes of change. Second, within a layer, traffic has no clear lead over the loss Fisher at either size of change. We suspect, but did not test, that the two quantities are related because a site that moves many explanations also moves the output. Third, the use weight adds nothing to the prediction. That is partly by design, because flips and mean drift count every pole equally.

The map is most useful at its high end. The few neurons with traffic far above the rest are much more dangerous than their layer would suggest, and neither the dormant rule nor the change's relative size would find them. The loss Fisher would find the worst three, so this use does not need the explanations. For #5220, the result suggests a simple rule: rank the neurons and the heads apart, and test the explanations again before a fix changes one of the top few of either.

The routes give a different picture of the same model. A route ends at the output, so at norm 1 depth explains little of its drift. Its own score leads the loss Fisher for mean route drift at both sizes of change, over all sites and within a layer. It does not lead on the median route, or in predicting which routes drop at equal relative size. Traffic predicts the poles better than it predicts the routes, and the route score does the reverse. A fix that must keep both types of explanation therefore needs both scores.

The size of the change decides how the two kinds of site compare. At norm 1, the most dangerous sites are a few neurons. At equal relative size, they are the heads of the early layers, together with L2/N181. Neither size is the right one for every fix. A fix with a fixed budget of weight change is closer to the first case, and a fix that rewrites a whole unit is closer to the second.

The comparison with the loss Fisher also connects to `papers/fisher-keep/`. There, on Qwen2.5-0.5B, the loss Fisher of a neuron did not predict whether its own explanation flips under instruction tuning. Here, the loss Fisher of a site predicts how far a random change at the site moves all explanations, both over all sites and within a layer. The two results ask different questions. The first asks about the change that a real tuning makes to another model, and the second asks about a random change placed at one site of pythia-70m.

## Limitations

- **One model and two sizes of change.** Every result is on pythia-70m. The test at norm 1 has one noise seed at each site, and the test at equal relative size has three. Both use Gaussian noise, and a much smaller or larger change could give other correlations.
- **Pooled correlations mix two kinds of site.** At equal relative size, a part of each pooled $\rho$ separates heads from neurons, as the norm alone shows. The ranks within each kind and layer give that no credit.
- **Few real edits.** The ROME test has 10 edits at one layer, and 65 flips in all, so its intervals are wide. The fix arms of #5220 have their own test in `papers/explanation-guided-fixes/`, where the map ranks eight fixes by the poles that they flip at $\rho$ = 0.79. We did not repeat it here.
- **The routes are measured by coverage only.** We did not repeat the adversarial review of a route on each changed model. We also left out the two routes that had passed that review, because two are too few to rank sites. The route score holds the corpus means fixed, although a real change moves them, and the measured coverage uses the changed model's own means.
- **The weighted route score rests on few routes.** The answer of 173 of the 306 routes does not occur in the token sample, so their weight is zero.
- **Drift is close to the score.** Drift is the quantity that the score linearises, so its high correlation is in part a check of the linear estimate. Flips are the stronger test.
- **The top draw was added after the first run.** We report it apart and keep it out of the correlations. It shows the high end, not the shape of the whole map.
- **The loss Fisher is coarse.** It sums the squared gradients of 10 batches of the 20,000-token sample, not of single tokens.

## Conclusion

A traffic map, built from the gradients of the test-prompt readings of our reviewed explanations, predicts where a random change does the most damage to pythia-70m's explanations. Over sites drawn evenly across the map, its $\rho$ with the explanations that flip is 0.66 at norm 1 and 0.83 when each change has the site's own weight norm. Most of that is depth, and within a layer the map has no clear lead over the loss Fisher. A score built on the recorded routes predicts the mean drift of the routes better than the loss Fisher does, also within a layer. The map is most useful at its high end, where a few neurons carry far more traffic than the others. The top one is silent on over 99% of tokens, yet it writes much of the largest values of the residual stream at the first token. One change of norm 1 there flips 22 of 176 explanations and drops more than a quarter of the routes, and the loss Fisher ranks it first too. A fix should not touch the neurons of highest traffic, or the heads of the early layers, without testing the explanations again.

## References

- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. ICML 2023. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Hu, C., Cao, P., Chen, Y., Liu, K., & Zhao, J. (2025). *Knowledge in superposition: Unveiling the failures of lifelong knowledge editing for large language models*. AAAI 2025. [arXiv:2408.07413](https://arxiv.org/abs/2408.07413).
- Kirkpatrick, J., Pascanu, R., Rabinowitz, N., Veness, J., Desjardins, G., Rusu, A. A., Milan, K., Quan, J., Ramalho, T., Grabska-Barwinska, A., Hassabis, D., Clopath, C., Kumaran, D., & Hadsell, R. (2017). *Overcoming catastrophic forgetting in neural networks*. Proceedings of the National Academy of Sciences, 114(13), 3521–3526. [doi:10.1073/pnas.1611835114](https://doi.org/10.1073/pnas.1611835114). [arXiv:1612.00796](https://arxiv.org/abs/1612.00796).
- Kramár, J., Lieberum, T., Shah, R., & Nanda, N. (2024). *AtP\*: An efficient and scalable method for localizing LLM behaviour to components*. [arXiv:2403.00745](https://arxiv.org/abs/2403.00745).
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). *Locating and editing factual associations in GPT*. NeurIPS 2022. [arXiv:2202.05262](https://arxiv.org/abs/2202.05262).
- Shenfeld, I., Pari, J., & Agrawal, P. (2026). *RL's razor: Why online reinforcement learning forgets less*. ICLR 2026. [arXiv:2509.04259](https://arxiv.org/abs/2509.04259).
- Sun, M., Chen, X., Kolter, J. Z., & Liu, Z. (2024). *Massive activations in large language models*. COLM 2024. [arXiv:2402.17762](https://arxiv.org/abs/2402.17762).
- Syed, A., Rager, C., & Conmy, A. (2023). *Attribution patching outperforms automated circuit discovery*. NeurIPS 2023 ATTRIB Workshop. [arXiv:2310.10348](https://arxiv.org/abs/2310.10348).

## Appendices

### A. Reproduce

The run reads every VERIFIED pole of pythia-70m from `wiki/`, with errata applied, and loads the model in float32 on the GPU. The draw of sites is seeded with 5231, and the noise at the $i$-th tested site with 5231 + $i$. The map took about a minute and the 118 tests about 9 minutes on one GPU with 12 GB. The statistics are seeded too, so a second run gives the same rows.

    uv run python scripts/traffic_map.py --device cuda --out papers/traffic-map/results.jsonl
    uv run python scripts/traffic_dormant.py --device cuda --out papers/traffic-map/results.activity.jsonl
    uv run python scripts/traffic_stats.py papers/traffic-map/results.jsonl papers/traffic-map/results.activity.jsonl
    uv run python scripts/traffic_routes.py score --device mps --out papers/traffic-map/results.routes.jsonl
    uv run python scripts/traffic_routes.py test --size absolute --device mps --out papers/traffic-map/results.absolute.jsonl
    uv run python scripts/traffic_routes.py test --size relative --poles --device mps --out papers/traffic-map/results.relative.jsonl
    uv run python scripts/traffic_routes_stats.py papers/traffic-map
    uv run python scripts/traffic_massive.py --out papers/traffic-map/results.massive.jsonl
    uv run python scripts/paper_figures.py

`results.jsonl` holds a `base` row for each pole, with its readings on the base model, and a `use` row with its use weight. It holds a `site` row for each of the 12,336 sites, with its traffic, its unweighted sum, its count, its loss Fisher and its weight norm. It holds a `test` row for each tested site, with its draw, the explanations that keep and flip, and the mean drift. `results.activity.jsonl` holds each neuron's active shares on the sample, for each pole.

The runs on the routes, on equal relative size and on massive activations came later, on the GPU of an Apple computer. There, the changes of norm 1 at the 10 top sites flipped the same explanations as in the first run. At equal relative size, the noise at the $i$-th tested site in draw $d$ (from 0) is seeded with $6963 + 1000d + i$. `results.routes.jsonl` holds a `route` row for each route, with its coverage and weight, and a `route_site` row for each site, with its two route scores. `results.absolute.jsonl` and `results.relative.jsonl` hold a row for each change, with the coverage of every route after it. The rows of the second also hold the flips and the mean drift. `results.massive.jsonl` holds the largest entries of each layer, the units that write them, and the loss with neurons set to zero.

The first-token activation of L2/N181 in *The known cases* comes from a one-off reading of the first 40 texts of `corpus.jsonl`, cut to 64 tokens. It is not in the results files.

### B. Who did the work

A model, Claude Opus 5.5 in Claude Code, wrote the first plan, code, analysis and text. Another, Claude Opus 5.6 in Claude Code, did the same for the parts on routes, equal relative size and massive activations. The registry's agents wrote and reviewed the explanations and their probes.

## Addenda

### 2026-12-30: the map with exact gradients (#15636)

We made the map above on a CUDA GPU, before we found that PyTorch's fused attention kernels there give wrong gradients for pythia-70m ([`docs/analyses/cuda-attention-gradients.md`](../../docs/analyses/cuda-attention-gradients.md)). So we computed the map again on the CPU, for the same 176 explanations and the same token sample. The tests at the 118 sites take no gradients, so their flips and drift stay valid. We joined them to the new map.

**The main claims hold, and the loss Fisher column was wrong.** Traffic changed by 4.6% in layer 0 and by about 1% or less in layers 1 to 4 for the neurons, and the ten neurons of most traffic are the same. The loss Fisher changed far more. Its sum over the neurons of a layer falls by 65% in layer 0, 62% in layer 1, 68% in layer 2, 37% in layer 3 and 7% in layer 4. Layer 5 stays the same, because its gradient passes through no attention. With exact gradients, the loss Fisher predicts the damage less well than Table 1 says, so traffic's lead over it grows.

**Table A1.** The numbers that change most, as published and with exact gradients. Each is over the 108 sites of the even draw, with a bootstrap 95% interval. "Lead" is the paired difference in $\rho$.

| Measure | Published | Exact gradients |
| --- | --- | --- |
| Traffic with drift | 0.80 [0.68, 0.89] | 0.79 [0.67, 0.89] |
| Traffic with flips | 0.66 [0.54, 0.77] | 0.66 [0.54, 0.77] |
| Loss Fisher with drift | 0.53 [0.33, 0.70] | 0.43 [0.22, 0.62] |
| Loss Fisher with flips | 0.55 [0.38, 0.68] | 0.49 [0.32, 0.64] |
| Traffic's lead over the loss Fisher, drift | 0.27 [0.12, 0.42] | 0.37 [0.20, 0.54] |
| Traffic's lead over the loss Fisher, flips | 0.11 [0.04, 0.19] | 0.17 [0.07, 0.27] |
| Loss Fisher with route drift | 0.68 [0.53, 0.79] | 0.66 [0.52, 0.77] |
| Route score's lead over the loss Fisher, mean route | 0.11 [0.06, 0.19] | 0.13 [0.07, 0.20] |
| Route score's lead over the loss Fisher, median route | 0.03 [−0.02, 0.09] | 0.06 [0.01, 0.11] |
| At equal relative size: loss Fisher with drift | 0.71 [0.56, 0.83] | 0.51 [0.31, 0.67] |
| At equal relative size: loss Fisher with flips | 0.73 [0.60, 0.82] | 0.62 [0.46, 0.75] |
| At equal relative size: traffic's lead, flips | 0.10 [0.04, 0.17] | 0.21 [0.11, 0.32] |
| At equal relative size: route score's lead, median route | 0.01 [−0.04, 0.05] | 0.08 [0.03, 0.15] |

**One statement changes.** The paper says that the route score has no clear lead over the loss Fisher on the median route, at norm 1 and at equal relative size. With exact gradients it has one in both tests, and neither interval includes zero.

**Within a layer, traffic still has no clear lead.** The loss Fisher reaches $\rho$ = 0.45 with drift and 0.25 with flips there (published 0.44 and 0.28), against 0.55 and 0.24 for traffic. The difference for flips is 0.00 (−0.19 to 0.23) at norm 1 and 0.08 (−0.14 to 0.28) at equal relative size.

**The ranks of the top neurons by the loss Fisher.** L2/N181 stays first. L2/N1236 and L2/N1149 are 15th and 16th among the neurons, not 6th and 7th. L2/N315 is 57th and L2/N1449 is 233rd.

**The ROME edits.** The fit of a ROME edit also takes gradients through attention. With the edits fitted on an Apple GPU, which does not use those kernels, ROME flips 22 explanations and not 25 (`papers/rome-keep/`, addendum of the same date). Over the 20 edits, the aligned score then correlates with the flips at $\rho$ = 0.59 (0.22 to 0.82), against the published 0.56. The undirected score's correlation falls from 0.48 to 0.41, and its interval now includes zero (−0.05 to 0.77). For ROME alone the aligned score has $\rho$ = 0.43 (−0.25 to 0.86). The first-order move tells flipped poles from the others with an AUROC of 0.66 (published 0.65).

**What this did not repeat.** The even draw chose its neurons by the deciles of the published traffic. A new draw would share only 14 of the 60 neurons, because small changes move sites across the decile edges. The measured sites are still a valid sample, but not the one that the new map would draw.

`addendum-exact-map.jsonl` holds the new `site` rows and the published `test` rows. `addendum-exact-rome.jsonl` holds the published scores of each edit with the new flips. The first command below makes the map, where `<wiki>` is the `wiki/` folder of commit 21160f392 without its two poles that the published run does not have (L1/N2-positive and L4/N509-positive). It tests one site only, because the join takes the published tests. The second command gives the numbers of its first six rows and of the ranks within a layer. For the routes, `scripts/traffic_routes_stats.py` reads a copy of this folder in which `addendum-exact-map.jsonl` replaces `results.jsonl`.

    uv run python scripts/traffic_map.py --wiki-dir <wiki> --device cpu --limit 1 --out map.jsonl
    uv run python scripts/traffic_stats.py papers/traffic-map/addendum-exact-map.jsonl papers/traffic-map/results.activity.jsonl
