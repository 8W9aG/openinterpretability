# What did it cost to explain the copy family?

Run on 2026-12-23 for experiment 10 of issue #5240, with `scripts/explanation_cost.py`. The rows are in `explanation-cost.jsonl`, and the first row is the metadata. The 302 prompts are in `explanation-cost-prompts.txt`, copied from the closing comment of #7005. The paper `papers/explanation-guided-fixes/` reports the result.

**Answer.** All 302 prompts reached the coverage target of 0.8. The lowest is 0.820, and the mean is 0.930. Each prompt's explanation keeps a median of 90 units (20 to 172). Across the 302 prompts the explanations keep 679 distinct units, against 28,940 if no unit were shared. So a unit serves a median of 20 prompts. 146 of the 679 units (22%) were VERIFIED before the campaign started, and 533 were new. In the 16 days of the campaign, 3,457 Pythia-70m experiments landed, and 699 of them were VERIFIED. 1,302 of the experiments were on the 679 units that the explanations keep. That is 11.4 experiments for each prompt, and 2.4 experiments for each new unit. The chosen fix's footprint has 4,514 units. 663 of them (15%) have an explanation that passed or stopped, and 3,851 have none.

## Method

- **Prompts.** The 302 prompts of the copy family that #7005 explained (`explanation-cost-prompts.txt`). For each prompt we take its first explanation record written after the frozen commit (`57e8273`, 2026-12-12 20:24 UTC). 301 records have a target of 0.8. One prompt has only records with a target of 1.0. We use its first record after the freeze, which was written on 2026-12-15.
- **Units of a prompt.** The record's `minimal_units`: the pruned set of VERIFIED units that the coverage keeps. Labels such as `L4/N1700+` map to the experiment folders such as `L4/N1700-positive`.
- **Experiments.** Every record in `wiki/experiments/EleutherAI--pythia-70m/`, with the time in its file name and its verdict. The window starts at the Plan comment of #7005 (2026-11-26 23:19 UTC) and ends at the frozen commit. Records after the window are not counted.
- **Reused and new units.** A unit is *reused* when it had a VERIFIED record before the window. It is *new* when its first VERIFIED record is in the window.
- **Fixed failures.** From the fixed record of #5220 (`wiki/fixes/EleutherAI--pythia-70m/1ca26bf312ef/20261219T050717Z.json`), setting `F-full+heads-early-r1-mu1`, fold 0. It fixes all 155 train failures, 685 of 700 held-out failures, and 3,210 of 4,078 unseen failures. The unseen pool holds the 700 held-out failures and the other fold's wordings.
- **Footprint.** The fixed record's interference report: the units that the fix moves by more than the floor, and the units of these that have no explanation (`unstudied`). `stopped_footprint` lists the footprint units that were stopped (#5220 §9.1).

## Results

**Table 1.** The cost of explaining the 302 prompts.

| Measure | Value |
| --- | --- |
| Prompts at the target of 0.8 | 302 of 302 |
| Coverage, lowest and mean | 0.820, 0.930 |
| Units per prompt, median (range) | 90 (20–172) |
| Unit uses, summed over the prompts | 28,940 |
| Distinct units (heads) | 679 (43) |
| Prompts per unit, median | 20 |
| Units in one prompt only | 42 |
| Units VERIFIED before the window (reused) | 146 |
| Units first VERIFIED in the window (new) | 533 |
| Experiments in the window | 3,457 |
| VERIFIED experiments in the window | 699 |
| Experiments in the window on the 679 units | 1,302 |
| Experiments before the window on the 679 units | 331 |
| Experiments per prompt | 11.4 |
| Experiments per new unit | 2.4 |
| Experiments per fixed train or held-out failure (840) | 4.1 |
| Experiments per fixed train or unseen failure (3,365) | 1.0 |

**Table 2.** The chosen fix's footprint.

| Measure | Value |
| --- | --- |
| Footprint units | 4,514 |
| With an explanation (studied) | 663 (0.147) |
| With no explanation | 3,851 |
| Stopped | 3 |
| Stopped units in the prompts' explanations | 0 |

## Notes

- **Sharing saves a factor of 43.** If each prompt needed its own units, the 302 explanations would need 28,940 unit experiments. They need 679 units. The joint plan of #7061 chooses units that cover many prompts, and the prompts are one template, so the saving is large here. A family of unrelated prompts would share fewer units.
- **Most experiments are not on the units that the explanations keep.** Of the 3,457 experiments in the window, 2,155 are on other units. Some are units that the plan tried and that failed or were stopped. Others are other Pythia-70m work in the same days. The records do not say which experiments the campaign ran, so 3,457 is an upper bound and 1,302 a lower bound.
- **The cost ran faster at the end.** About 2,100 of the 3,457 experiments landed in the last 4 days, when the loops ran in parallel (Figure 1 of the paper).
- **The footprint is mostly unexplained.** The fix's interference check rests on the 663 footprint units that have an explanation. The other 3,851 have none, so a flip in them would not be seen.
- **Records count experiments, not tokens or hours.** An experiment costs three to five subagent runs (#7005), and its cost depends on the unit.
- **ARC-Easy has no explanation cost.** The 100-item study of #5238 used attribution routes, not explanations. So this account covers the copy family only.
