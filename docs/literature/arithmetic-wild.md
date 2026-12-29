# Arithmetic in the Wild

**Citation.** Sheridan Feucht (Northeastern), Tal Haklay (Technion), Usha Bhalla (Harvard), Daniel Wurgaft (Stanford). The other authors are Can Rager, Raphaël Sarfati, Jack Merullo, Thomas McGrath, Owen Lewis, Ekdeep Singh Lubana, Thomas Fel and Atticus Geiger. All authors list Goodfire.
[Arithmetic in the Wild: Llama uses Base-10 Addition to Reason About Cyclic Concepts](https://arxiv.org/abs/2605.01148v1), 1 May 2026.
Preprint, no venue given. [Code](https://github.com/goodfire-ai/arithmetic-wild) and [data](https://github.com/goodfire-ai/arithmetic-wild/tree/main/datasets).
The acknowledgments credit discussions and feedback. They list no grant or writing tool.

**Status.** Planned. [#3547](https://github.com/8W9aG/openinterpretability/issues/3547) asks whether groups of neurons encode loops. The paper limits what a loop can tell us about arithmetic.

**Read.** On 28 December 2026 a web agent retrieved the paper. I checked the PDF text, including tables and captions, against its report.
The full text through the appendices was available. No section came only as a summary. I did not measure values from plots or run the code.

## Summary

**Claim.** Two calculations can end in March with different sums, 3 and 15. Llama keeps that distinction long enough for a switch to ordinary addition to reveal it.
The authors argue that the model adds in base ten before it maps the sum to a calendar or clock answer.

**Method.** The authors test Llama-3.1-8B on every starting month, weekday and hour with forward offsets from one through twice the cycle length.
They also add every pair of integers from 1 to 100.
Distributed alignment search finds directions where swapping activations between prompts gives the answer that a swap of inputs or outputs predicts.
The authors transfer those directions between tasks and test Fourier probes from addition on the other tasks.
They select neurons by the fraction of each output vector's length in the addition output space.
They then keep only those neurons, silence them or reverse their signs within the layer 18 MLP.

**Findings, as the authors report them.** The last four rows give accuracy in percent for the intact model, then with only the 28, then with those 28 silent.

| Test | Result |
| --- | --- |
| Addition into each cyclic task (Fig. 4) | At least 40% give the concept for the donor sum |
| Wrong month answers into addition (Fig. 5) | 63% of swaps recover the correct sum |
| Output overlap above 0.4 (§5) | 28 addition, 16 month, 15 weekday and 26 hour neurons |
| Periods of the addition groups (Fig. 8) | 2, 5, 10, 20, 50 and 100 |
| Weekdays, offsets 1–7 (Table 6) | 91.84 → 89.80 → 40.82 |
| Months, offsets 1–12 (Table 6) | 81.25 → 77.78 → 36.81 |
| Hours, offsets 1–24 (Table 6) | 93.06 → 80.56 → 50.69 |
| Addition, both inputs 1–100 (Table 6) | 94.60 → 86.36 → 24.11 |

## Where the claims go beyond the evidence

**The 28 form a group for addition.** The authors choose the cutoff by eye (Fig. 42). One hour neuron falls outside it. The other tasks each select fewer than 28 neurons.
Figure 44 links neurons 6721 and 11096 only to addition.
Table 7 tests new wording, but removing the group together cannot establish that each member matters on every task.
Random subspaces check overlap. Table 6 lacks a control that removes 28 random neurons.

**The test pairs help select the space.** The authors draw pairs from correct answers, train on 3,584 per task and reserve 512.
They pick the dimension with the best test accuracy (§2). That score lacks an independent check after selection.
I found no range across seeds, uncertainty intervals or correction for the search.

**Clean accuracy differs between tables.** Table 2 gives 97.2% for addition and 97.0% for hours within one cycle.
Table 6 gives 94.60% and 93.06%. I use its own controls for the interventions. The authors also label the second hour range 24–48, repeating 24.

**The final step remains open.** The authors acknowledge that they do not explain how the model turns a sum into a month.
They study one model and forward offsets. Counting backwards and finding the distance between dates could use other operations.

## Use in this repo

**Order can pass for a loop.** Our [base rate study](../analyses/manifold-base-rate.md) tests 3,263 units across four models.
The circle test passes for 12.9% of weekday sets and 19.6% of month sets.
Ordered number words pass more often at both lengths, 15.5% for seven and 31.0% for twelve.
The paper adds a second caution. Even a genuine loop need not tell us how the model adds.

**Keep the geometry question separate.** [#3547](https://github.com/8W9aG/openinterpretability/issues/3547#issuecomment-8143433350) proposes a label shuffle for persistent homology.
Renaming points leaves all distances intact, so a loop lasts just as long.
A comparison with other word sets would change the points themselves.
A claim about addition would also need evidence like the March swap, where the output stays the same while the sum changes.
Neither test alone verifies a single neuron. The audit rule stays the same.
