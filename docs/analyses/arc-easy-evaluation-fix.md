# Whole-evaluation fix study on 100 items of ARC-Easy

Built on 2026-12-21 for issue #5238 with `scripts/arc_easy_eval_study.py`. The text-free rows are in `arc-easy-evaluation-fix.jsonl`. No question text from ARC-Easy enters the repository.

## Setup

We drew 100 questions (seed 5238) from the pinned ARC-Easy test split (`allenai/ai2_arc`, 2,376 items). The base model is `EleutherAI/pythia-70m` in `float32`. Each item uses `logprob` scoring against the strongest competing wrong option. Baseline-right items form the retain set.

For each baseline-wrong item, we extracted its top 12 MLP neurons by gradient times activation attribution. We also generated two paraphrase proxies per failing item and attributed them on the base model. Route-overlap grouping used a calibrated random null (`0.200`), and each family fitted a rank-1 MLP patch on its own `PatchStore` branch before additive traffic-ordered merging.

## Results

| Measure | Value |
| --- | --- |
| Baseline accuracy (100 items) | 0.240 (24/100, 95% CI [0.167, 0.332]) |
| Baseline borderline items (`\|margin\| < 0.5`) | 45/100 |
| Route-overlap null threshold | 0.200 |
| Grouped families (final round) | 16 (7 generic, 9 overfit singletons) |
| Family types | 6 knowledge, 1 both, 9 unclassified |
| Round 0 accuracy: merged vs joint | 0.560 vs 0.290 (gap +0.270) |
| Round 1 accuracy: merged vs joint | 0.420 vs 0.270 (gap +0.150) |
| Held-out proxy accuracy (round 0 / round 1) | 0.000 / 0.121 |
| Generalisation score (round 0 / round 1) | 0.270 / 0.146 (stopped: plateau) |
| Retain-set items kept: merged vs joint | 0.750 (18/24) vs 0.583 (14/24) |
| Pairwise parameter conflicts | 240 (on `blocks.4.mlp.W_out`, `blocks.5.mlp.W_out`) |
| Polar hidden-state cosine conflicts | 19 of 120 pairs (worst: -0.635 vs null -0.0014) |
| Corpus token KL (2,000 tokens): merged vs joint | 15.330 vs 0.272 |

**Table 1.** Summary of the 100-item ARC-Easy whole-evaluation fix run on `EleutherAI/pythia-70m`.

## Findings

- **Per-family merging beats joint fitting on item accuracy and retention.** In round 0, merging per-family branches reaches 0.560 accuracy and keeps 0.750 of baseline-right items, against 0.290 and 0.583 for a single joint patch.
- **Ungated additive merging causes severe corpus drift.** Summing 16 overlapping MLP adapters without gating drives corpus token KL to 15.330, against 0.272 for the joint patch. The Polar cosine check flags 19 opposing family pairs before any KL measurement.
- **The plateau rule stops item memorisation.** Generalisation drops from 0.270 in round 0 to 0.146 in round 1, stopping the loop after two rounds.
- **Remaining gap.** This run used attribution routes directly rather than full VERIFIED-unit explanations for all 76 failing items and their proxies.
