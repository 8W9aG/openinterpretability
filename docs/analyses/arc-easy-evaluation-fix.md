# Whole-evaluation fix study on 100 items of ARC-Easy

Built on 2026-12-21 for issue #5238 with `scripts/arc_easy_eval_study.py`. The text-free rows are in `arc-easy-evaluation-fix.jsonl`. No question text from ARC-Easy enters the repository.

## Correction, 30 December 2026

These are historical first-token comparisons. They do not measure ARC-Easy accuracy.
The old scorer froze one rival per question. It compared only the first tokens, with ties against that rival counting as errors.
On 38 questions a wrong option shared the first token of the right answer. The old score could reach at most 62/100.
The fit also targeted only the first token. Round 1 replaced round 0 and kept 27 of its 56 successes.
The corrected pipeline scores complete options afresh, trains on complete answers and stacks the rounds.
The original rows remain unchanged.

## Setup

We drew 100 questions (seed 5238) from the pinned ARC-Easy test split (`allenai/ai2_arc`, 2,376 items). The base model is `EleutherAI/pythia-70m` in `float32`. The old `logprob` scorer used the strongest first-token rival on the base model. Baseline-right items form the retain set.

For each baseline-wrong item, we extracted its top 12 MLP neurons by gradient times activation attribution. We also generated two paraphrase proxies per failing item and attributed them on the base model. Route-overlap grouping used a calibrated random null (`0.200`), and each family fitted a rank-1 MLP patch on its own `PatchStore` branch before additive traffic-ordered merging.

## Results

| Measure | Value |
| --- | --- |
| Baseline accuracy (100 items) | 0.240 (24/100, 95% CI [0.167, 0.332]) |
| Baseline borderline items (`\|margin\| < 0.5`) | 45/100 |
| Route-overlap null threshold | 0.200 |
| Grouped families (final round) | 16 (7 generic, 9 lost baseline answers) |
| Family types | 6 knowledge, 1 both, 9 unclassified |
| Round 0 accuracy: merged vs joint | 0.560 vs 0.290 (gap +0.270) |
| Round 1 accuracy: merged vs joint | 0.420 vs 0.270 (gap +0.150) |
| Held-out proxy accuracy (round 0 / round 1) | 0.000 / 0.121 |
| Generalisation score (round 0 / round 1) | 0.270 / 0.146 (stopped: plateau) |
| Round 0 baseline answers kept, merged | 15/24 |
| Round 1 baseline answers kept, merged vs joint | 0.750 (18/24) vs 0.583 (14/24) |
| Pairwise parameter conflicts | 240 (on `blocks.4.mlp.W_out`, `blocks.5.mlp.W_out`) |
| Polar hidden-state cosine conflicts | 19 of 120 pairs (worst: -0.635 vs null -0.0014) |
| Round 1 corpus token KL (2,000 tokens): merged vs joint | 15.330 vs 0.272 |

**Table 1.** Summary of the 100-item ARC-Easy whole-evaluation fix run on `EleutherAI/pythia-70m`.

## Findings

Round 0 improved the old score from 24 to 56, losing nine originally right answers.
Those nine lacked routes because the study computed routes only for initial failures.
They account for the nine route-free singletons among 15 singletons in round 1. They give no evidence that the proxy test detected overfitting.

Round 1 fixed 15 of the 44 remaining failures but lost 29 earlier successes.
Only this replacement patch has a recorded KL. The study cannot establish the interference cost of the 56/100 patch or its superiority on whole options.
