# TiaoQi

**Citation.** David Y. Liu (independent researcher).
[TiaoQi: A Solved Game as Exact Ground Truth for Concept Discovery and Its Validators](https://arxiv.org/abs/2612.35534v1).
Preprint, version 1, 20 December 2026. An earlier position paper appeared at the NeurIPS 2026 Interp4Discovery workshop.
Appendix B reports AI help with code, analysis, plots and writing, plus one use of the conference feedback tool.
Liu checked the work. I found no funding statement or direct code or data link despite the release claim in section 7.

**Status.** Not applicable. We know the token rules of our planted neurons. We lack a solved table that tells us which next tokens preserve an optimal outcome.

**Read.** On 29 December 2026 UTC a web agent retrieved the [abstract](https://arxiv.org/abs/2612.35534), [HTML](https://arxiv.org/html/2612.35534) and [PDF](https://arxiv.org/pdf/2612.35534).
We read the original abstract, sections 1–7 and parts of the appendices, including B, C, G, J, K and R.
No finding relies on a summary alone. We did not inspect the figure images or read every appendix in full.

## Summary

**Claim.** A solved game lets Liu check both a feature's proposed meaning and the test that accepts it.
Across seeds, dozens of features affect play. Individual features often fail a second test.

**Method.** A table gives the outcome under optimal play for each of 2,313,100,389,600 positions in 6×6 Chinese checkers.
Liu splits whole games in half for fitting and scoring. The games mix optimal play after random openings, random play and moves that favour shorter distances.
The main agent learns through self-play with tree search. It has three residual blocks of width 512.
Comparisons include agents that learn two extra facts or learn directly from the table.

Liu compares sparse autoencoder features, concept vectors and linear probes.
Liu assigns each candidate the board or table fact that fits best. Shuffling labels breaks the link between positions and facts.
A harder control gives a random direction in the same layer its own best fact at the same firing rate.

A forced wait occurs when only moves that make no progress can preserve a win or draw.
For a move test, Liu checks whether the agent's first choice without search keeps a win or draw.
He replaces one feature's activation with its value from another position that matches both sides' distances to goal.
The effect must beat 40 random pushes and a control that knows only how often the fact holds.
A second test asks whether play suffers more when the donor contradicts the fact than when it agrees at a similar activation distance.
Liu compares that gap with ten random directions. A pass also requires activity on at least 6,000 held-out scoring positions.

**Findings.** Sections 5 and 7 and Table 14 report seeds 0, 1 and 2 in order for the main agent.
The last two rows repeat the tests with fresh donors and controls for features that passed initially.

| Test | Seed 0 | Seed 1 | Seed 2 |
| --- | --- | --- | --- |
| Move features that pass across three layers | 52/743 | 62/852 | 39/736 |
| Expected passes from random directions | 0 | 0 | 3.8 |
| Median drop in the fraction of moves that keep the outcome | 0.21 | 0.18 | 0.13 |
| Median extra drop when the donor contradicts the fact | 0.016 | 0.016 | 0.014 |
| Last layer, forced wait, move test, pass again | 4/7 | 3/6 | 1/3 |
| Last layer, player to move can win, value test, pass again | 10/20 | 14/40 | 17/40 |

**Which control passes?** Shuffled labels let every dictionary pass. In the last layer of both taught agents, features beat all their matched random directions less often than chance predicts.
At seed 0, no random direction passed the last layer's forced wait test in 490 trials.
For the win fact, 3.37% of 504 random directions passed the test on the network's value estimate.
The upper limits of the 95% Wilson intervals were 0.78% and 5.34% respectively.

**Can the test detect a known effect?** In Appendix R, Liu makes five directions favour moving the rear piece.
Strength measures how often removing the direction costs a move that preserves the outcome.
At strength 0.04, all five beat every random push, but none cleared the control that knows the firing rate.
At 0.08, all five passed both causal tests. Liu tested no intermediate strength.

## Where the claims go beyond the evidence

**An exact outcome leaves the mechanism open.** Even a donor that agrees with the fact disrupts play.
The extra loss gives much weaker evidence for the proposed meaning than the full loss might suggest.
Liu notes that matching distances leaves other correlated facts free to change.
Removing a whole set of features also lacks a comparison with removing a set for another fact.

**An estimated zero has uncertainty.** Table 1 borrows last-layer control rates for the first two layers.
Even the measured zero allows occasional passes. I found no correction for multiple comparisons across features.
The two last-layer examples also change the fact along with the output, so their difference alone cannot isolate the effect of output choice.

## Use in this repo

**Check the negative example first.** Our [planted GPT-2 study](../analyses/ground-truth-calibration.md) kept seven of twelve plants.
A blind judge matched all seven explanations to their rules. Two missed VERIFIED because a supposed hard negative actually met the rule in each case.
For the repeated-token plant, two of four unexpected activations also matched the rule.
Checking token IDs separates a faulty challenge from a detector that fires outside its stated rule.

**Keep the denominators separate.** In our [stability study](../analyses/verdict-stability.md), three Sonnet reviews per submission agreed on VERIFIED versus other verdicts in 82% of pairs.
Only six of the 14 submissions with any VERIFIED verdict got three.
Liu starts with a pass and draws new controls. Pairwise agreement also counts two failures, so 82% cannot estimate that repeat rate.

**Scope.** [Issue #3584](https://github.com/8W9aG/openinterpretability/issues/3584) asks whether blind audits recover known neuron roles in InterpBench.
A solved board answers which moves preserve value. It gives no reference label for which neuron implements that choice.
Keep the blind role comparison and the verdict separate. This review changes no decision rule.
