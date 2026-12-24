# Random keep-sets and sparse recovery do not find an answer's units faster than a greedy search

To explain one answer of a language model, we look for a small set of units that brings back the answer when every other unit is mean-ablated. A greedy search does this one unit at a time. Compressed sensing suggests another way: test many random sets of units at once, and recover the few that matter with a sparse regression. We compared them on two prompts of pythia-70m and one of Qwen2.5-0.5B, with 18,132 to 225,517 candidate units each. A gradient-guided greedy search reached 0.9 of the answer with 22 to 38 units, in 378 to 652 passes. With 50 to 3,200 random keep-sets, each unit kept with probability 0.5, the sets ranked by an L1 regression reached 0.9 on one prompt only, after 3,200 masks and 342 units. On the others they peaked at 0.73 and 0.29. Ranking units by the masks and then searching greedily among the best 400 was slower than the plain search on every prompt. The first-order fits leave about half or more of the held-out variance unexplained, and pair terms among the 200 most correlated units do not explain more of it. The answer is not a sparse sum of single units here, and the greedy search remains the cheaper way to find its units. A sparse Fourier fit does not change this.

**Status:** Preprint. Work left: #14147 (adaptive and low-keep keep-sets).

## Introduction

An explanation of one answer of a language model names the units that produce it. One causal check of such an explanation keeps the named units, mean-ablates every other unit, and asks how much of the answer is left. Circuit studies call this share faithfulness (Marks et al., 2025). To find a small set that passes the check, a search must test many sets of units, and each test is one forward pass of the model.

A greedy search adds one unit at a time, the unit that raises the answer most. With a gradient to rank the candidates, it tests only a few candidates for each unit that it adds. But its cost still grows with the size of the set. Compressed sensing promises a cost that grows only with the logarithm of the number of units. If the answer were a sparse linear function of which units are kept, a few hundred random tests would identify the important units among tens of thousands (Donoho & Tanner, 2009). Bair et al. (2026) apply this idea to attention heads and capabilities, with random masks of heads and a Lasso.

Two things are open. First, Bair et al. (2026) knock heads out and measure a task's accuracy, whereas an explanation of one answer keeps a set and ablates every other unit, which asks what suffices, not what is needed. Second, the units of one answer may not add up: a set of heads and neuron poles can bring back far more together than the sum of what each part brings back alone. Sparse recovery assumes the opposite.

This paper asks whether random keep-sets and sparse recovery can find an answer's units in fewer forward passes than a greedy search. It contributes:

- A comparison of a gradient-guided greedy search with sparse recovery from 50 to 3,200 random keep-sets, on two prompts of pythia-70m and one of Qwen2.5-0.5B, counted in forward passes.
- A hybrid that ranks units by the masks and then searches greedily among the best 400, to test whether the masks at least narrow the search.
- A measure of interaction: the held-out $R^2$ of a first-order fit against a fit with pair terms, on the same screened units.
- A sweep of the keep probability at a fixed number of masks.
- A test of SPEX's sparsity assumption with 16,128 masks. A degree-1 Fourier fit runs on the whole universe. A degree-2 fit runs on the 50 to 200 units that correlate most with the coverage, against the 0/1 pair fit.

The question belongs to the first research question, how much of each model our explanations cover ([`docs/research-questions.md`](../../docs/research-questions.md), §0).

## Related work

**Compressed sensing.** When a signal of $N$ values has only $k$ nonzero values, it can be recovered from far fewer than $N$ random linear measurements by minimising an L1 norm. Donoho and Tanner (2009) show that this recovery has a sharp phase transition. In the plane of the undersampling ratio and the sparsity ratio, a boundary separates the region where recovery succeeds from the region where it fails. They observe the same boundary across many random measurement ensembles. Their results concern a linear model. Our measurements are not linear in the mask, and the experiments below ask how far that matters.

**Compressed sensing of model components.** Bair et al. (2026) locate the attention heads behind a capability, such as arithmetic, with 100 to 400 random knock-out masks and a Lasso. They report that the five heads found this way remove much of the capability, at a fraction of the cost of a one-at-a-time search. Their top five heads agree only in part with those of a greedy search, with a recall of 0.33 to 0.53, and they treat interactions between heads as noise. We take their method to single answers, neuron poles as well as heads, and keep-sets in place of knock-out sets, and we measure the interactions that they leave out.

**Interactions.** SPEX finds interactions between the input features of a language model by masking them at random and applying a sparse Fourier transform with a channel decoding algorithm, and it scales to inputs of about 1,000 features (Kang et al., 2025). It works on inputs, not on internal units, and our universes are 18 to 225 times larger. We fit pair terms on a screened subset instead, as a first measure of how much the interactions matter. The section *Does a sparse Fourier fit find the interactions?* tests SPEX's assumption on the same prompts.

**Gradient guidance.** Attribution patching estimates the effect of each unit from one backward pass, by a first-order expansion of the metric (Syed et al., 2023). Our greedy search uses such gradients to choose which candidates to test exactly at each step, so it needs few forward passes per unit. It shares the first-order assumption only for ranking, since each unit that it keeps is measured with the real forward pass.

## Method

**Units and coverage.** A unit is a neuron pole or an attention head. A neuron pole is one sign of one MLP neuron's activation: the positive pole is the neuron when it fires above zero, and the negative pole when it fires below (Cammarata, 2026). For one prompt and its answer token, let $\ell_{\mathrm{clean}}$ be the answer's log-probability in the model as it is, and $\ell_{\mathrm{abl}}$ the log-probability when every unit is mean-ablated at every position after the first. For a kept set $S$, let $\ell(S)$ be the log-probability when every unit outside $S$ is mean-ablated and the units in $S$ keep their real values. The coverage of $S$ is

$$
c(S) = \min\left(1, \frac{\ell(S) - \ell_{\mathrm{abl}}}{\ell_{\mathrm{clean}} - \ell_{\mathrm{abl}}}\right).
$$

The means come from the first 20,000 tokens of our scan corpus. The target is a coverage of $\tau = 0.9$, and a coverage within $10^{-3}$ of it counts as reaching it.

**The universe.** For each prompt, an attribution analysis lists the units worth testing. We take every unit that it lists as the universe $U$, of size $N$: 19,606 units with 48 heads for the first pythia-70m prompt, 18,132 with 48 heads for the second, and 225,517 with 336 heads for Qwen2.5-0.5B. Every method searches the same universe, every unit outside it stays mean-ablated, and no unit is kept in advance. Keeping the whole universe gives a coverage of 0.995, 0.974 and 1.0.

**Cost.** We count the cost of a method in forward passes, one for each kept set whose coverage it measures. The passes run in batches of 256 sets, so a pass here is one row of a batch. The greedy search also uses a few backward passes, which we report beside it.

**The greedy search.** At each step the search adds the unit that raises the coverage most, given the units already kept. It ranks the candidates by a first-order estimate from the gradient at the current kept set, measures the best 16 exactly, and refreshes the gradient every 8 steps, or sooner when the estimate fails. If no candidate in the window raises the coverage, it scores every candidate exactly and measures the best 256. It stops at the target, when no candidate helps, or after 400 units.

**Random keep-sets.** We draw $M$ masks $x_1, \ldots, x_M \in \{0,1\}^N$, each unit kept with probability $p$, and measure the raw coverage $y_i$ of each (before the cap). With $p = 0.5$ we use $M$ = 50, 100, 200, 400, 800, 1,600 and 3,200, and with 1,600 masks we also use $p$ = 0.2, 0.8 and 0.95. The masks of each design have the seed 5602 plus $M$, so the four designs with 1,600 masks share their random draws and differ only in $p$.

**Sparse recovery.** We fit the first-order model

$$
y_i \approx b + \sum_{u \in U} w_u x_{iu}
$$

on standardised columns, holding out the last 20% of the masks to measure the fit's $R^2$. The L1 fit minimises half the squared error plus $\lambda \lVert w \rVert_1$ by FISTA, a proximal gradient method. It tries eight penalties, from half the smallest penalty that zeroes every weight, each half the last, and keeps the one with the best held-out $R^2$. Because the same masks choose the penalty and score it, this $R^2$ is slightly optimistic. The L1 fit ranks the units with positive weights, best first. Orthogonal matching pursuit (OMP) is the greedy alternative. Fitted on all the masks, it adds, one at a time, the column most correlated with the residual, and ranks the units in that order. For each ranking we measure the coverage of its first 1, 2, 3, … units, up to 400. A method reaches the target when one of these nested sets does.

**Pair terms.** To measure interactions, we keep the 200 units whose columns correlate most with $y$ on the training masks. We fit the L1 model on these units twice: with first-order terms only, and with a term $x_{iu} x_{iv}$ for each pair of them as well. Both fits are scored on the same held-out masks, so the difference of their $R^2$ is what the pair terms add. A greedy search on the fitted pair model then orders the units. It starts from the best single unit, or from the best pair when no single unit raises the prediction. Then it adds at each step the unit whose fitted terms, with the units already chosen, raise the prediction most, and it stops when no unit raises it.

**The hybrid.** The masks can also narrow the search instead of replacing it. The hybrid ranks the units by the correlation of their columns with $y$, and runs the greedy search over the best 400 only. Its cost is the $M$ masks plus the passes of that search.

**The random baseline.** We draw 16 random sets from the universe of the same size and the same mix of heads and poles as the greedy set, and measure their coverage.

**Data.** The prompts are those with full explanations in our records. They are "A week has seven days and a year has twelve" and "The sun rises in the" on pythia-70m (Biderman et al., 2023), and the first of these on Qwen2.5-0.5B (Yang et al., 2024). The models answer " days", " sky" and " days". Both models run in float32. No language model writes or judges anything in this study.

Figure 1 animates the growth of the recovered coverage with the number of masks, and each frame is a measured value.

## How many masks does sparse recovery need?

The first question is whether the sets that sparse recovery ranks reach the target, and at what number of masks. The greedy search sets the bar. It reached 0.9 with 25 units in 427 forward passes and 4 backward passes on the first pythia-70m prompt, with 22 units in 378 and 3 on the second, and with 38 units in 652 and 5 on Qwen2.5-0.5B. Random sets of the same size and mix keep almost nothing: their mean coverage is 0.04, 0.03 and 0.08, and the largest of the 48 draws is 0.27. So the greedy set is far from typical.

![Best coverage of the L1-ranked sets against the number of masks, one line per prompt, with the greedy search as one dot per prompt near 0.9 at a few hundred passes.](media/recovery.svg)

**Figure 1.** The greedy plan reaches the target in a few hundred forward passes, and thousands of random keep-masks mostly do not. Each line is one prompt: the best coverage of the nested sets that the L1 fit ranks, against the number of masks $M$, with each unit kept with probability 0.5. The axis is logarithmic. Each dot is the greedy search, at its forward passes and its final coverage. The grey line is the target of 0.9. The lines grow one number of masks at a time.

Sparse recovery reached the target once in 21 designs with $p = 0.5$ (Figure 1, Table 1). On the "sun" prompt of pythia-70m, 3,200 masks gave a ranking whose first 342 units reach 0.9, and whose best set reaches 0.96. That set is 16 times the size of the greedy set, and the masks alone cost 8.5 times the greedy search's passes. On the "week" prompt of pythia-70m the best set reached 0.73, and on Qwen2.5-0.5B 0.29. Below 400 masks, no L1, OMP or pair-ranked set reached 0.25 on any prompt. Orthogonal matching pursuit reached the target in no design, and at 3,200 masks its best sets reached 0.54, 0.44 and 0.28 (Appendix B).

The coverage of the recovered sets grows steadily with the number of masks, with no sharp step. In a linear model with $k$ nonzero weights among $N$, recovery switches from failure to success at a sharp boundary (Donoho & Tanner, 2009). As a scale of our own, not a bound from that source, $k \ln(N/k)$ is 167, 148 and 330 masks for the three prompts, with $k$ the size of the greedy set. The rise in Table 1 starts at one to five times these values, and it continues to about ten times them without reaching the target on two prompts. The held-out $R^2$ of the L1 fit stays at or below 0.52, so even the best first-order model leaves about half of the variance of the masks' coverage unexplained.

| Prompt | $M$ = 50 | 100 | 200 | 400 | 800 | 1,600 | 3,200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pythia-70m, “week” | 0.00 (-0.15) | 0.02 (-0.21) | 0.00 (0.06) | 0.09 (0.10) | 0.22 (0.21) | 0.63 (0.42) | 0.73 (0.38) |
| pythia-70m, “sun” | 0.01 (-0.07) | 0.03 (-0.01) | 0.22 (0.17) | 0.31 (0.32) | 0.36 (0.52) | 0.63 (0.50) | 0.96 (0.52) |
| Qwen2.5-0.5B, “week” | -0.00 (0.17) | 0.00 (-0.10) | 0.04 (-0.06) | 0.22 (0.10) | 0.20 (0.04) | 0.26 (0.14) | 0.29 (0.21) |

**Table 1.** The best coverage of the L1-ranked sets, and in brackets the held-out $R^2$ of the L1 fit, at each number of masks, with $p = 0.5$. A negative $R^2$ is worse than predicting the mean.

The recovered sets also agree poorly with the greedy set. Let $k$ be the greedy set's size. With $p = 0.5$, the first $k$ units of the L1 ranking hold at most 44% of the greedy set on the "week" prompt, 59% on the "sun" prompt and 5% on Qwen2.5-0.5B (Appendix B). Since many sets of units can carry one answer, a low overlap alone does not show that the ranking is wrong. But together with the low coverage of the ranked sets, it suggests that the ranking misses units that the answer needs.

## Do the masks narrow the greedy search?

If sparse recovery cannot replace the search, the masks might still tell it where to look. The hybrid keeps the 400 units whose columns correlate most with the coverage, and searches only among them. This is a screen of 2% of the pythia-70m universe and 0.18% of the Qwen2.5-0.5B universe.

![For each prompt, a dot plot of the forward passes that the greedy search, the hybrid and the L1 sets need to reach a coverage of 0.9, on a log scale.](media/passes.svg)

**Figure 2.** The greedy plan reaches the target in the fewest forward passes on every prompt. Each row is one prompt, and each dot is a method at its cheapest number of masks with $p = 0.5$. The dots are the greedy search (blue), the masks followed by a greedy search of the 400 screened units (orange), and the masks followed by the L1-ranked sets alone (green). A method with no dot does not reach the target at any number of masks. The axis is logarithmic.

The screen holds many of the greedy set's units on pythia-70m, between 12% and 73% of them as the masks increase, but at most 11% on Qwen2.5-0.5B. A greedy search inside the screen then finds a set that reaches 0.9 on the "sun" prompt from 1,600 masks, and on the "week" prompt from 3,200, but never on Qwen2.5-0.5B, where it stops at 0.35 or below. At its cheapest, the hybrid costs 3,785 and 4,582 forward passes on the two pythia-70m prompts, 10 to 11 times the greedy search's 378 and 427 (Figure 2). Its sets are also larger, 128 and 81 units against 22 and 25, because the screen leaves out units that the full search would choose. So the masks do not even pay for themselves as a filter: the gradient already tells the greedy search where to look, and does so for a few backward passes. On the "sun" prompt the L1 sets alone cost less than the hybrid, 3,542 passes, but that is still 9.4 times the greedy search.

## Do the units interact?

A first-order model assumes that each unit adds a fixed amount to the coverage, whatever else is kept. The pair terms test that assumption among the 200 units that correlate most with the coverage. With 400 masks or more, the fit with pair terms predicts the held-out masks no better than the first-order fit on the same units. It is worse in 11 of the 12 such designs with $p = 0.5$ (Table 2), and in all 9 designs of the keep sweep (Appendix B).

| Prompt | $M$ = 50 | 100 | 200 | 400 | 800 | 1,600 | 3,200 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pythia-70m, “week” | -0.21 / -0.02 | -0.20 / 0.06 | 0.04 / 0.09 | 0.12 / 0.07 | 0.23 / 0.17 | 0.40 / 0.40 | 0.35 / 0.34 |
| pythia-70m, “sun” | -0.38 / -0.06 | 0.00 / -0.01 | 0.19 / 0.15 | 0.33 / 0.23 | 0.49 / 0.44 | 0.47 / 0.42 | 0.50 / 0.48 |
| Qwen2.5-0.5B, “week” | 0.37 / 0.06 | 0.06 / -0.14 | 0.04 / -0.03 | 0.07 / 0.09 | 0.06 / -0.04 | 0.13 / 0.10 | 0.21 / 0.15 |

**Table 2.** The held-out $R^2$ of the first-order fit on the 200 screened units and, after the slash, of the fit that adds their pair terms, at each number of masks, with $p = 0.5$.

Below 400 masks the comparison is noise. With 40 to 160 training masks for 200 units and about 20,000 pair terms, both fits are poor, and either can come out ahead. From 400 masks up, the pair terms lower the held-out $R^2$ by up to 0.10, which is the cost of fitting many more terms to the same masks. In one design they raise it by 0.01.

The order on the pair model also gives worse sets than the L1 fit. Its best set reaches 0.65, 0.70 and 0.26 at 3,200 masks, and no pair-ranked set reaches the target in any design (Appendix B). So pairs among the strongest units do not explain the variance that the first-order fit leaves. That variance may come from interactions of three or more units, or from pairs that include a weak unit. It may also come from the log-probability itself, which is not a linear function of what each unit adds to the logits. Our designs cannot separate these causes.

## Does a sparse Fourier fit find the interactions?

SPEX assumes that the output, as a function of the mask, is sparse in the Fourier basis and has low degree (Kang et al., 2025). We tested that assumption on the units of one answer. We did not port its decoder, which uses BCH codes and message passing. Its paper names an L1 fit over the low-degree Fourier basis as an alternative solver, and we use that. So this tests SPEX's assumption and its budget, not its decoder.

**Method.** SPEX needs about $C \cdot 2^b \cdot t \cdot \log n$ masks, which its Table 2 gives as 16,128 for $b$ = 8 (Kang et al., 2025). We drew 16,128 masks with $p = 0.5$ for each prompt, and 1,600 of them as a smaller design, and measured the raw coverage of each. The masks are coded as $+1$ for a kept unit and $-1$ for an ablated one, which is the Fourier basis. The first 80% of the masks fit the weights, and the last 20% score them, as in the other sections. We fit two models. A degree-1 L1 fit runs on the whole universe. A degree-2 L1 fit (all terms of degree 1 and 2), with a term for each pair of units, runs on the 50, 100 and 200 units that correlate most with the coverage on the training masks. A degree-2 fit on the whole universe has $1.9 \times 10^{8}$, $1.6 \times 10^{8}$ and $2.5 \times 10^{10}$ pair terms, so we could not fit it, and the screen to a subset is ours, not SPEX's. The 0/1 pair fit of the section on interactions runs on the same units and masks.

**The budget.** The 16,128 masks are 38, 43 and 25 times the forward passes of the greedy search (427, 378 and 652). Measuring them took 2 s on the pythia-70m prompts and 21 s on Qwen2.5-0.5B, so the cost is in the passes, which would matter for a larger model, not in the wall-clock time here.

**Sparsity.** On the whole universe, the degree-1 fit explains 0.51 and 0.60 of the held-out variance on the two pythia-70m prompts with 16,128 masks, against 0.25 and 0.56 with 1,600 (Table 3). The best penalty keeps 2,093 and 1,007 terms, which is 84 and 46 times the size of the greedy set (25 and 22 units). The fit is therefore not sparse at the size of the answer's units: it needs many more terms than the greedy set has units, and what it leaves out is half of the variance. On Qwen2.5-0.5B the full fit has 225,517 columns and 16,128 rows, $3.6 \times 10^{9}$ entries, and we did not run it, because our solver reads the matrix 8,000 times. We report only the subsets there. At 1,600 masks its full fit explains 0.10.

| Prompt | Masks | Full degree 1: $R^2$ (terms) | 50 units: degree 1 / 2 | 100 units | 200 units |
| --- | --- | --- | --- | --- | --- |
| pythia-70m, “week” | 1,600 | 0.25 (323) | 0.25 / 0.23 | 0.24 / 0.23 | 0.23 / 0.24 |
| pythia-70m, “week” | 16,128 | 0.51 (2,093) | 0.44 / 0.45 | 0.44 / 0.45 | 0.44 / 0.44 |
| pythia-70m, “sun” | 1,600 | 0.56 (237) | 0.52 / 0.53 | 0.52 / 0.52 | 0.53 / 0.51 |
| pythia-70m, “sun” | 16,128 | 0.60 (1,007) | 0.56 / 0.57 | 0.56 / 0.57 | 0.56 / 0.57 |
| Qwen2.5-0.5B, “week” | 1,600 | 0.10 (46) | 0.12 / 0.13 | 0.14 / 0.14 | 0.11 / 0.11 |
| Qwen2.5-0.5B, “week” | 16,128 | not fitted | 0.31 / 0.31 | 0.30 / 0.30 | 0.30 / 0.30 |

**Table 3.** The held-out $R^2$ of the sparse Fourier fits. The full fit has degree 1 on the whole universe, with its number of nonzero terms in brackets. Each subset column gives the $R^2$ of the degree-1 fit and of the degree-2 fit on the units that correlate most with the coverage.

**Interactions.** With 16,128 masks, the degree-2 terms add little. On the two pythia-70m prompts they raise the held-out $R^2$ by 0.003 to 0.015, and on Qwen2.5-0.5B by $-0.005$ to 0.000, and the pair terms are 0% to 35% of the 20 largest weights in every fit. The 0/1 pair fit gives the same result: with 16,128 masks it adds 0.006 to 0.015 on pythia-70m (Appendix C). With 1,600 masks, the change is between $-0.02$ and 0.01, which is noise at this size. The first-order fit on 50 units is the same in the two codings, as it must be, because the L1 path on standardised columns does not depend on how the mask is coded. So the interaction that SPEX would recover is not there to see among the units that we can screen. That is a limit of the screen, not a proof that no interaction exists. A screen by correlation with the coverage keeps the units with a first-order effect, and misses a pair of units whose single effects are small.

**What it leaves open.** Our test cannot reach the question of the whole universe. A degree-2 fit over 19,606 units needs a sparse decoder, which SPEX supplies. Its largest case has about 1,000 features, 18 to 225 times fewer than our universes, so the masks that its decoder needs for degree 2 at our size are unknown. A port of the decoder is the next test. About half of the variance is in neither the degree-1 terms nor the degree-2 terms among the 200 strongest units, and a port should start from that.

## Does the keep probability matter?

The keep probability sets which part of the answer the masks explore. A mask that keeps half the units has a coverage of about 0.37 on pythia-70m, while the target needs 0.9. At $p = 0.95$ the masks sit near the full answer, and at $p = 0.2$ they sit near the ablated one.

![Two panels against the keep probability: the best coverage of the L1-ranked sets is lowest at high p, whereas the held-out fit is not.](media/keep.svg)

**Figure 3.** A better first-order fit does not give a better set: the fit explains the masks, not the answer. With 1,600 masks at each keep probability $p$, the left panel shows the best coverage of the L1-ranked sets, and the right panel the L1 fit's held-out $R^2$. Each line is one prompt. The grey line on the left is the target of 0.9.

A keep probability above one half gives the worst sets on all three prompts, and one below it the best sets on two (Figure 3). With $p = 0.2$ the best set reaches 0.85 on the "week" prompt, against 0.63 with $p = 0.5$, and 0.32 on Qwen2.5-0.5B against 0.26. On the "sun" prompt, $p = 0.5$ is best, with 0.63 against 0.53. With $p$ = 0.8 or 0.95, the best set falls to 0.39 or below, and to 0 on Qwen2.5-0.5B. The held-out $R^2$ does not follow: on pythia-70m it is 0.50 at $p = 0.95$, where the sets are worst, as high as at any other $p$.

The reason is the region of the answer that each design samples. The recovered sets are small, at most 400 units, so they lie in the region near the ablated model. Masks with a low keep probability sample that region, whereas masks with a high one sample the region near the full answer: on Qwen2.5-0.5B, a mask that keeps 80% of the units has a mean coverage of 0.93. A first-order fit is a local, linear summary of the region it sees. A fit near the full answer can predict its masks well and still say little about which few units suffice. This suggests that a design for finding small sufficient sets should keep at most half of the units in each mask.

## Discussion

Sparse recovery rests on two assumptions: that the coverage is close to a linear function of the mask, and that few units carry it. Our measurements break the first. The best first-order fit explains at most about half of the held-out variance. Pair terms among the strongest units do not add to it, so the shortfall is not a simple matter of pairs that work together.

The keep sweep shows where this matters. A first-order fit summarises the region of masks that it sees. Masks that keep most units sample the region near the full answer, where many units can stand in for each other. A small sufficient set lies in the other region, near the ablated model. So on two prompts of three, masks that keep 20% of the units gave better sets than masks that keep half. On the "week" prompt of pythia-70m their fit was worse, with an $R^2$ of 0.18 against 0.42. Masks that keep 80% or more gave the worst sets on all three.

The greedy search avoids the problem, because it measures each candidate with the units that it has already chosen, and its gradient is local to that set. Random masks have no such context, and the price is in masks. Even where recovery worked, on the "sun" prompt of pythia-70m, it needed 3,200 masks and a set 16 times the size of the greedy set.

For our explanations, the greedy search stays. Masks might still help in two cases that we did not test. One is a much larger universe, where each greedy step costs more. The other is an adaptive design that draws masks near the set found so far, which gives the masks the greedy search's context. Issue #14147 holds these designs.

## Limitations

- **Three prompts.** Two prompts of pythia-70m and one of Qwen2.5-0.5B, the prompts with full explanations in our records. The results are ranges over these, with no intervals.
- **One seed for each mask design.** Each number of masks and keep probability has one seed. The coverage of the recovered sets moves by a few hundredths between neighbouring designs, so a single value is noisy.
- **Random designs only.** We drew each mask independently. Stratified designs, which keep each unit equally often, and adaptive designs, which draw the next masks from what the last ones showed, may need fewer masks (#14147).
- **A greedy pair order.** The order on the fit with pair terms starts from the best unit or pair and adds one unit at a time. Another order on the same fit might give better sets. The $R^2$ values in Table 2 do not depend on the order.
- **Screened pairs.** The pair terms cover only 200 units, chosen by their own correlation, so they miss pairs of units whose single effects are small.
- **SPEX's assumption, not its decoder.** The section on the sparse Fourier fit uses an L1 fit in place of SPEX's decoder, with one seed of masks for each prompt, and a screen by marginal correlation that SPEX does not have. It could miss pairs whose single effects are small.
- **Sufficiency only.** Coverage asks whether the kept units suffice. It does not ask whether the answer needs them, which knock-out masks, as in Bair et al. (2026), would measure.
- **A strong baseline.** The greedy search that we compare against is already guided by gradients. Against a search that measures every candidate at every step, sparse recovery would compare better.

## Conclusion

Random keep-sets and sparse recovery did not find an answer's units faster than a gradient-guided greedy search. On three prompts with 18,132 to 225,517 candidate units, the greedy search reached 0.9 of the answer in 378 to 652 forward passes. The L1-ranked sets reached the target once, after 3,200 masks. With the masks as a screen, the search reached it on two prompts, at 10 to 11 times the cost of the plain search. First-order fits explain at most about half of the masks' variance, and pair terms among the strongest units do not add to it. Masks that keep most units gave the worst sets. So a future design should keep at most half of the units in each mask, and draw its masks near the set already found. SPEX's own assumption fares no better at this size: with 16,128 masks, a sparse Fourier fit leaves about half of the variance unexplained on the two pythia-70m prompts, and degree-2 terms among the 200 strongest units add at most 0.015.

## References

- Bair, A., Xu, Y. E., Sun, M., & Kolter, J. Z. (2026). *Compressed sensing for capability localization in large language models*. Preprint. [arXiv:2603.03335](https://arxiv.org/abs/2603.03335).
- Biderman, S., Schoelkopf, H., Anthony, Q., Bradley, H., O'Brien, K., Hallahan, E., Khan, M. A., Purohit, S., Prashanth, U. S. S., Raff, E., Skowron, A., Sutawika, L., & van der Wal, O. (2023). *Pythia: A suite for analyzing large language models across training and scaling*. In *Proceedings of the 40th International Conference on Machine Learning* (Vol. 202, pp. 2397–2430). PMLR. [arXiv:2304.01373](https://arxiv.org/abs/2304.01373).
- Cammarata, N. (2026). *Neural networks are already clean*. Goodfire research essay. [already-clean.goodfire.com](https://already-clean.goodfire.com/).
- Donoho, D. L., & Tanner, J. (2009). *Observed universality of phase transitions in high-dimensional geometry, with implications for modern data analysis and signal processing*. Preprint. [arXiv:0906.2530](https://arxiv.org/abs/0906.2530).
- Kang, J. S., Butler, L., Agarwal, A., Erginbas, Y. E., Pedarsani, R., Ramchandran, K., & Yu, B. (2025). *SPEX: Scaling feature interaction explanations for LLMs*. Preprint. [arXiv:2502.13870](https://arxiv.org/abs/2502.13870).
- Marks, S., Rager, C., Michaud, E. J., Belinkov, Y., Bau, D., & Mueller, A. (2025). *Sparse feature circuits: Discovering and editing interpretable causal graphs in language models*. ICLR 2025. [arXiv:2403.19647](https://arxiv.org/abs/2403.19647).
- Syed, A., Rager, C., & Conmy, A. (2023). *Attribution patching outperforms automated circuit discovery*. NeurIPS 2023 ATTRIB Workshop. [arXiv:2310.10348](https://arxiv.org/abs/2310.10348).
- Yang, A., Yang, B., Zhang, B., Hui, B., Zheng, B., Yu, B., Li, C., Liu, D., Huang, F., Wei, H., Lin, H., Yang, J., Tu, J., Zhang, J., Yang, J., Yang, J., Zhou, J., Lin, J., Dang, K., . . . Qiu, Z. (2024). *Qwen2.5 technical report*. [arXiv:2412.15115](https://arxiv.org/abs/2412.15115).

## Appendices

### A. Reproduce

```bash
uv run python scripts/compressed_sensing_units.py --device cuda --out papers/compressed-sensing-units/results.jsonl
uv run python scripts/paper_figures.py
```

```bash
uv run python scripts/spex_units.py --device cuda --out papers/compressed-sensing-units/spex.jsonl
```

The second script, for the section on the sparse Fourier fit, draws 16,128 masks for each prompt with seed 5602 plus 16,128, and writes `spex.jsonl`. It took about 40 minutes on one GPU. The first script reads the scan corpus, `corpus.jsonl`, for the means, and loads each model in float32. It took about 25 minutes on one GPU, most of them on Qwen2.5-0.5B. With `--device cpu` it runs the same steps more slowly, and the last digits can differ. The masks of each design come from seed 5602 plus $M$, and `results.jsonl` holds every number in this paper.

### B. Every design

| Prompt | $p$ | $M$ | L1 best | OMP best | Pair best | L1 $R^2$ | Screened $R^2$, first / pairs | L1 recall | Screen recall | Hybrid |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pythia-70m, “week” | 0.5 | 50 | 0.00 | 0.00 | 0.03 | -0.15 | -0.21 / -0.02 | 0.00 | 0.12 | no (0.15) |
| pythia-70m, “week” | 0.5 | 100 | 0.02 | 0.03 | 0.00 | -0.21 | -0.20 / 0.06 | 0.08 | 0.24 | no (0.34) |
| pythia-70m, “week” | 0.5 | 200 | 0.00 | 0.00 | 0.02 | 0.06 | 0.04 / 0.09 | 0.08 | 0.24 | no (0.32) |
| pythia-70m, “week” | 0.5 | 400 | 0.09 | 0.09 | 0.04 | 0.10 | 0.12 / 0.07 | 0.16 | 0.40 | no (0.66) |
| pythia-70m, “week” | 0.5 | 800 | 0.22 | 0.25 | 0.25 | 0.21 | 0.23 / 0.17 | 0.32 | 0.52 | no (0.75) |
| pythia-70m, “week” | 0.5 | 1,600 | 0.63 | 0.38 | 0.50 | 0.42 | 0.40 / 0.40 | 0.36 | 0.52 | no (0.84) |
| pythia-70m, “week” | 0.5 | 3,200 | 0.73 | 0.54 | 0.65 | 0.38 | 0.35 / 0.34 | 0.44 | 0.56 | 81 / 1,382 |
| pythia-70m, “week” | 0.2 | 1,600 | 0.85 | 0.51 | 0.67 | 0.18 | 0.18 / 0.14 | 0.36 | 0.60 | no (0.84) |
| pythia-70m, “week” | 0.8 | 1,600 | 0.37 | 0.31 | 0.23 | 0.28 | 0.20 / 0.19 | 0.32 | 0.40 | no (0.39) |
| pythia-70m, “week” | 0.95 | 1,600 | 0.00 | 0.15 | 0.02 | 0.50 | 0.42 / 0.41 | 0.20 | 0.32 | no (0.19) |
| pythia-70m, “sun” | 0.5 | 50 | 0.01 | 0.01 | -0.00 | -0.07 | -0.38 / -0.06 | 0.00 | 0.18 | no (0.32) |
| pythia-70m, “sun” | 0.5 | 100 | 0.03 | 0.06 | 0.03 | -0.01 | 0.00 / -0.01 | 0.05 | 0.18 | no (0.28) |
| pythia-70m, “sun” | 0.5 | 200 | 0.22 | 0.24 | 0.07 | 0.17 | 0.19 / 0.15 | 0.23 | 0.32 | no (0.49) |
| pythia-70m, “sun” | 0.5 | 400 | 0.31 | 0.22 | 0.21 | 0.32 | 0.33 / 0.23 | 0.23 | 0.36 | no (0.54) |
| pythia-70m, “sun” | 0.5 | 800 | 0.36 | 0.24 | 0.35 | 0.52 | 0.49 / 0.44 | 0.32 | 0.45 | no (0.60) |
| pythia-70m, “sun” | 0.5 | 1,600 | 0.63 | 0.40 | 0.53 | 0.50 | 0.47 / 0.42 | 0.50 | 0.64 | 128 / 2,185 |
| pythia-70m, “sun” | 0.5 | 3,200 | 0.96 | 0.44 | 0.70 | 0.52 | 0.50 / 0.48 | 0.59 | 0.73 | 42 / 692 |
| pythia-70m, “sun” | 0.2 | 1,600 | 0.53 | 0.24 | 0.37 | 0.36 | 0.21 / 0.19 | 0.36 | 0.41 | no (0.60) |
| pythia-70m, “sun” | 0.8 | 1,600 | 0.39 | 0.39 | 0.26 | 0.34 | 0.31 / 0.28 | 0.36 | 0.59 | no (0.85) |
| pythia-70m, “sun” | 0.95 | 1,600 | 0.18 | 0.11 | 0.15 | 0.50 | 0.32 / 0.31 | 0.32 | 0.36 | no (0.38) |
| Qwen2.5-0.5B, “week” | 0.5 | 50 | -0.00 | 0.00 | 0.00 | 0.17 | 0.37 / 0.06 | 0.00 | 0.00 | no (0.01) |
| Qwen2.5-0.5B, “week” | 0.5 | 100 | 0.00 | 0.00 | 0.00 | -0.10 | 0.06 / -0.14 | 0.00 | 0.00 | no (0.01) |
| Qwen2.5-0.5B, “week” | 0.5 | 200 | 0.04 | 0.03 | 0.03 | -0.06 | 0.04 / -0.03 | 0.00 | 0.05 | no (0.24) |
| Qwen2.5-0.5B, “week” | 0.5 | 400 | 0.22 | 0.19 | 0.00 | 0.10 | 0.07 / 0.09 | 0.03 | 0.08 | no (0.23) |
| Qwen2.5-0.5B, “week” | 0.5 | 800 | 0.20 | 0.20 | 0.20 | 0.04 | 0.06 / -0.04 | 0.03 | 0.03 | no (0.22) |
| Qwen2.5-0.5B, “week” | 0.5 | 1,600 | 0.26 | 0.24 | 0.24 | 0.14 | 0.13 / 0.10 | 0.05 | 0.05 | no (0.28) |
| Qwen2.5-0.5B, “week” | 0.5 | 3,200 | 0.29 | 0.28 | 0.26 | 0.21 | 0.21 / 0.15 | 0.05 | 0.11 | no (0.35) |
| Qwen2.5-0.5B, “week” | 0.2 | 1,600 | 0.32 | 0.30 | 0.29 | 0.38 | 0.34 / 0.30 | 0.11 | 0.11 | no (0.34) |
| Qwen2.5-0.5B, “week” | 0.8 | 1,600 | 0.00 | 0.00 | 0.00 | 0.05 | 0.05 / 0.04 | 0.03 | 0.05 | no (0.05) |
| Qwen2.5-0.5B, “week” | 0.95 | 1,600 | -0.00 | 0.00 | 0.00 | -0.01 | -0.03 / -0.05 | 0.00 | 0.03 | no (0.04) |

**Table B1.** Every mask design. *L1 best*, *OMP best* and *Pair best* are the best coverage of the nested sets that each method ranks. *L1 $R^2$* is the held-out $R^2$ of the L1 fit over the whole universe, and the next column gives the held-out $R^2$ of the first-order fit and the pair fit over the 200 screened units. *L1 recall* is the share of the greedy set among the first $k$ units of the L1 ranking, with $k$ the greedy set's size, and *Screen recall* the share of the greedy set among the hybrid's 400 screened units. *Hybrid* gives the size of the hybrid's set and its forward passes, without the $M$ masks, when it reaches 0.9, and otherwise its best coverage. No pair-ranked set reaches 0.9.

### C. The sparse Fourier fits on subsets

The held-out $R^2$ of each fit on the units that correlate most with the coverage on the training masks. The last column is the share of the greedy set that the units hold.

| Prompt | Masks | Units | Fourier 1 | Fourier 1 + 2 | 0/1 first order | 0/1 with pairs | Nonzero terms (1 + 2) | Pair share of top 20 | Greedy set in the units |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| pythia-70m, “week” | 1,600 | 50 | 0.25 | 0.23 | 0.25 | 0.23 | 101 | 0.20 | 0.36 |
| pythia-70m, “week” | 1,600 | 100 | 0.24 | 0.23 | 0.24 | 0.23 | 196 | 0.15 | 0.36 |
| pythia-70m, “week” | 1,600 | 200 | 0.23 | 0.24 | 0.23 | 0.23 | 339 | 0.35 | 0.36 |
| pythia-70m, “week” | 16,128 | 50 | 0.44 | 0.45 | 0.44 | 0.45 | 301 | 0.10 | 0.56 |
| pythia-70m, “week” | 16,128 | 100 | 0.44 | 0.45 | 0.44 | 0.45 | 824 | 0.10 | 0.60 |
| pythia-70m, “week” | 16,128 | 200 | 0.44 | 0.44 | 0.44 | 0.44 | 222 | 0.10 | 0.60 |
| pythia-70m, “sun” | 1,600 | 50 | 0.52 | 0.53 | 0.52 | 0.50 | 73 | 0.20 | 0.41 |
| pythia-70m, “sun” | 1,600 | 100 | 0.52 | 0.52 | 0.52 | 0.49 | 145 | 0.20 | 0.41 |
| pythia-70m, “sun” | 1,600 | 200 | 0.53 | 0.51 | 0.53 | 0.49 | 258 | 0.35 | 0.50 |
| pythia-70m, “sun” | 16,128 | 50 | 0.56 | 0.57 | 0.56 | 0.57 | 162 | 0.15 | 0.77 |
| pythia-70m, “sun” | 16,128 | 100 | 0.56 | 0.57 | 0.56 | 0.57 | 396 | 0.10 | 0.77 |
| pythia-70m, “sun” | 16,128 | 200 | 0.56 | 0.57 | 0.56 | 0.57 | 981 | 0.15 | 0.82 |
| Qwen2.5-0.5B, “week” | 1,600 | 50 | 0.12 | 0.13 | 0.12 | 0.10 | 83 | 0.05 | 0.03 |
| Qwen2.5-0.5B, “week” | 1,600 | 100 | 0.14 | 0.14 | 0.14 | 0.11 | 188 | 0.00 | 0.03 |
| Qwen2.5-0.5B, “week” | 1,600 | 200 | 0.11 | 0.11 | 0.11 | 0.10 | 33 | 0.00 | 0.03 |
| Qwen2.5-0.5B, “week” | 16,128 | 50 | 0.31 | 0.31 | 0.31 | 0.30 | 177 | 0.05 | 0.13 |
| Qwen2.5-0.5B, “week” | 16,128 | 100 | 0.30 | 0.30 | 0.30 | 0.30 | 496 | 0.05 | 0.13 |
| Qwen2.5-0.5B, “week” | 16,128 | 200 | 0.30 | 0.29 | 0.30 | 0.29 | 121 | 0.05 | 0.13 |

### D. Who did the work

Claude Opus 5.5 wrote the script, ran the measurements and wrote this paper. The maintainer set the question in #5602. Claude Sonnet 5.5 added the section on the sparse Fourier fit and `scripts/spex_units.py` for #15550.
