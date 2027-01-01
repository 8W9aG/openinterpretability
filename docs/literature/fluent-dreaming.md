# Fluent dreaming for language models

**Citation.** T. Ben Thompson, Zygimantas Straznickas and Michael Sklar, all of Confirm Labs. "Fluent dreaming for language models". arXiv 2402.01702, version 1 of 24 January 2024, the only version. The arXiv comments field says "11 pages, 6 figures, 4 tables". [Paper](https://arxiv.org/abs/2402.01702). [Code](https://github.com/Confirm-Solutions/dreamy), with a [companion page](https://confirmlabs.org/posts/dreamy.html). Preprint, no venue given. The paper names no funding.

**Status.** Used. `openinterpretability/harness/patching/dreaming.py` implements its algorithm, EPO, and `scripts/dream_audit.py` and `scripts/dream_arms.py` run it. [`docs/analyses/dreaming.md`](../analyses/dreaming.md) uses the dreams to test VERIFIED explanations (#3228, #3779).

**Read.** On 2026-12-03, from the v1 HTML at `https://arxiv.org/html/2402.01702` and the abstract page. We downloaded the HTML and changed it to plain text with a script, so no model summarised it. We read all of the main text in the source's own text: the abstract, Sections 1–6 and the acknowledgements. We did not read Appendix A, which holds the full Pareto frontiers. We did not see Figures 1–6, so the values in them are not here. We did not read the PDF.

## Summary

**Claim.** Evolutionary Prompt Optimization (EPO) finds prompts that drive a chosen internal feature high and stay fluent. It extends Greedy Coordinate Gradient (GCG) with a population, one member per fluency weight. So it traces the Pareto frontier between activation and the prompt's cross-entropy. The paper calls this "fluent dreaming", feature visualisation for language models.

**Method.**

- **Objective.** L_λ(t) = f(t) − (λ/n)·Σ H(m(t_≤i), t_{i+1}): the feature minus λ times the prompt's mean self-cross-entropy.
- **Search.** Each step backpropagates to one-hot tokens and keeps the top-k tokens by gradient at each position. Each of M members makes r children, each with one random position swapped. Each λ then keeps its best prompt from the pool, with replacement. Every 30 steps, a restart keeps only the best member for a random λ in [0.667, 6.0].
- **Settings.** T = 300 steps, M = 8 values of λ log-spaced from 0.1 to 10, r = 32, k = 512. All prompts are 12 tokens long, from a random start.
- **Model.** Pythia-12B, for both the feature and the fluency.
- **Features.** Token logits ("dog", "AI", "grand"), six MLP neurons, and 50 random residual directions at each of seven layers.
- **Baselines.** For residual directions: 1,024 random prompts and a scan of 100 million Pile tokens. For one neuron: the top 64 dataset examples from 500 million Pile tokens.

**Findings, as the source reports them.**

| Setting | Result |
| --- | --- |
| Cross-entropy of a 12-token Pile slice | Mean 3.7, standard deviation 1.1. The paper calls below about 6 "within-distribution" |
| 60 seeds on L10.N5 | Maximum activation from 2.4 to 10.2. Maximum with cross-entropy below 5 from 0 to 8.6 |
| L10.N5 above activation 5 | "almost always triggered by example-related phrases", in English, Spanish and misspellings |
| L10.N5 at cross-entropy about 4 | Dreams 1–1.5 units above the training distribution |
| L3.N1000 | Polysemantic even at its highest activations. The top dataset example has activation 4.6 and cross-entropy 4.3 |
| Residual directions, no fluency limit | Dreams reach the highest alignment of the three methods |
| Residual directions, cross-entropy below 6 | The dataset scan is "slightly higher", but the distributions are "broadly similar" |
| Cost | About 200 seconds per run on one RTX A6000 |

## Where the claims go beyond the evidence

**A demonstration, not an evaluation.** The paper studies one model and six neurons, with one run each, plus one neuron in depth. The authors say they leave design choices and comparisons with other methods "to future work".

**Large variation between seeds.** On L10.N5, the best activation ranges from 2.4 to 10.2 over 60 seeds. One run can thus miss most of what EPO can find. The authors name this and ask for more exploration.

**No hyperparameter search.** Section 5 says that the authors "have not performed systematic hyperparameter searches". Their settings favour exploration over speed.

**The feature's position is not stated.** For neurons, the paper does not say which token's activation f reads: the last, or the largest over the prompt.

**Reading the dreams is by eye.** The "example" neuron's description comes from the authors' reading of Table 4 and the 60 runs. No rater or held-out test puts it to the test.

**Small inconsistencies.** The introduction says "Pythia 12B layer 10, neuron" with the number missing. Section 3.5 cites "Figure 3e", which must be Figure 5e.

The authors themselves warn that the top prompts may not show typical behaviour, and that search can miss parts of the prompt space.

## Use in this repo

**The repo's EPO follows Section 2, with fewer resources.** `dreaming.py` uses the paper's objective, 12-token prompts, eight λ from 0.1 to 10, 32 children and selection with replacement. Its defaults differ: k = 128 in place of 512, 150 steps in place of 300, and no restarts. The #3779 run in `docs/analyses/dreaming.md` used k = 512 and 300 steps, still without restarts.

**Three deliberate changes.** The repo's f is the pole's largest strength over the prompt, with the first token left out, because many units take extreme values there. Fluency comes from the studied model, not a larger one. The paper says a larger model gives dreams that are easier to read. The repo also adds two goals, `min` and `hit`, that the paper does not have.

**The seed spread bears on the miss rates.** The #3228 run used one seed, and the #3779 run used seeds 0 and 1. The paper's 60-seed spread on one neuron suggests that one or two seeds see only part of a pole's frontier. More seeds would find more firing dreams, so the miss rates of 59% and 54% are rates over what two seeds found. They are not rates over what the pole can do. The analysis already lists "one seed" as a limit of its first run.

**The analysis tests what the paper only shows.** The paper reads dreams by eye to describe a neuron. The repo asks a judge whether an explanation predicts each firing dream, with silent controls, and reports Wilson intervals. That answers the paper's open question about how to use dreams in interpretation. The paper's warning is also the analysis's own reading: a miss shows what the explanation leaves out, not that it fails on real text.

**No follow-up.** Restarts and more seeds would widen the search. The analysis reports its numbers without a gate, and no verdict depends on them. A change would matter only if dreams become a reviewer arm, which the analysis names as a possible next step. That decision belongs to the maintainer.
