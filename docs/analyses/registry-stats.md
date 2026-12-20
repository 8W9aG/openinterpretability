# Registry-wide statistics over random neuron poles

**Registry read:** commit `8d0022d79` (2026-12-04), 5,595 records.

This analysis gives the registry's verdict rates over units chosen at random. The random draws that the scan stopped on count as outcomes. It is the data for research question 1, *Are native MLP neurons clean?* (#3186, `docs/research-questions.md`). The paper that reports it is `papers/native-neurons-clean/` (#3670). The registry was read from the parquet that the published site serves, at 5,595 experiments. The first reading was on 2026-11-02, at 1,594 experiments, and the second on 2026-11-14, at 2,617. Where a number changed in a way that matters, the text says so.

The rows are in `registry-stats.jsonl`, written by `scripts/registry_stats.py` from the parquet that `open-interpretability build` exports. Reported, not gated.

## Method

- **Units.** MLP neuron poles whose first reviewed experiment has `selection = "random"`. A follow-up on a unit records `manual`, so the first experiment decides. Sister studies test a borrowed explanation and are left out. That gives 2,623 units with 3,792 experiments: 642 Pythia-70m, 842 GPT-2 small, 862 Qwen2.5-0.5B and 277 Qwen2.5-1.5B. Heads and dictionary latents (the learned-basis baseline, `transcoder-baseline.md`) are not pooled with them.
- **Three shares VERIFIED.**
  - *First reading*: the verdict of the unit's first experiment. Follow-ups can't raise it, so it is the share used below unless a table says otherwise.
  - *Standing*: the unit's status under `docs/PROTOCOL.md` §3 step 9 (`unit_status`).
  - *Ever*: any of the unit's experiments was VERIFIED.
- **Draws.** `wiki/draws/` holds the random draws the scan stopped on, dead or default-on (protocol 0.8). The first neuron-pole draw was recorded at 2026-10-29T00:16Z. Before then a stopped scan left no file. So draw rates use only units drawn since then: the draws plus the random units first reviewed since then.
- **Intervals and tests.** 95% Wilson intervals. Differences across layers are tested with Pearson's chi-square on VERIFIED against not, with its p from 10,000 permutations of the verdicts over the units.
- **Replications.** A *reading* of a hypothesis is an experiment on the unit with the same explanation and a probe set of its own. A re-measurement (`reuses_probes_of`) is not a reading. Each later reading is compared with the hypothesis's first.
- **Growth.** The `growth` rows give the cumulative first-reading share at the end of each week, by model and pooled.

## Verdict rates

| Set | Units | VERIFIED (first) | 95% CI | NEEDS_REVISION | REJECTED | VERIFIED (standing) | VERIFIED (ever) | CONTESTED |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| All | 2,623 | 628 (23.9%) | 22.3–25.6% | 1260 | 735 | 775 (29.5%) | 812 | 3 |
| Pythia-70m | 642 | 104 (16.2%) | 13.6–19.2% | 372 | 166 | 154 (24.0%) | 153 | 0 |
| … positive poles | 561 | 100 (17.8%) | 14.9–21.2% | 349 | 112 | 147 (26.2%) | 146 | 0 |
| … negative poles | 81 | 4 (4.9%) | 1.9–12.0% | 23 | 54 | 7 (8.6%) | 7 | 0 |
| GPT-2 small | 842 | 189 (22.4%) | 19.8–25.4% | 415 | 238 | 220 (26.1%) | 231 | 1 |
| … positive poles | 716 | 180 (25.1%) | 22.1–28.4% | 381 | 155 | 213 (29.7%) | 220 | 1 |
| … negative poles | 126 | 9 (7.1%) | 3.8–13.0% | 34 | 83 | 7 (5.6%) | 11 | 0 |
| Qwen2.5-0.5B | 862 | 271 (31.4%) | 28.4–34.6% | 343 | 248 | 326 (37.8%) | 349 | 2 |
| … positive poles | 437 | 128 (29.3%) | 25.2–33.7% | 174 | 135 | 161 (36.8%) | 172 | 2 |
| … negative poles | 425 | 143 (33.6%) | 29.3–38.3% | 169 | 113 | 165 (38.8%) | 177 | 0 |
| Qwen2.5-1.5B | 277 | 64 (23.1%) | 18.5–28.4% | 130 | 83 | 75 (27.1%) | 79 | 0 |
| … positive poles | 141 | 28 (19.9%) | 14.1–27.2% | 68 | 45 | 34 (24.1%) | 38 | 0 |
| … negative poles | 136 | 36 (26.5%) | 19.8–34.5% | 62 | 38 | 41 (30.1%) | 41 | 0 |

About a quarter of random audited poles are VERIFIED on their first reading. Follow-ups raise that to 29.5% standing and 31.0% ever.

- **The pooled share fell again**, from 25.1% on 2026-11-14 to 23.9%. Pythia-70m's 642 units are new since then, and they have the lowest share. Each model's own share changed less: GPT-2 small 21.1% to 22.4%, Qwen2.5-0.5B 30.2% to 31.4%, and Qwen2.5-1.5B 18.9% to 23.1%.
- **The negative poles of the GELU models hardly ever pass**: 7.1% of GPT-2 small's and 4.9% of Pythia-70m's, on first reading. The Qwen models' negative poles pass as often as their positive ones.

These shares are not a property of the models alone. They depend strongly on the agents and the scan corpus (below), so they compare like with like only within one agent pair and one corpus.

## Scan stops

Random draws since 2026-10-29T00:16Z, by model and pole:

| Model | Pole | Drawn | Audited | VERIFIED (first) | Default-on | Dead | Stopped |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | negative | 559 | 81 | 4 | 478 | 0 | 85.5% |
| Pythia-70m | positive | 561 | 561 | 100 | 0 | 0 | 0.0% |
| GPT-2 small | negative | 547 | 82 | 3 | 465 | 0 | 85.0% |
| GPT-2 small | positive | 631 | 628 | 155 | 0 | 3 | 0.5% |
| Qwen2.5-0.5B | negative | 154 | 154 | 41 | 0 | 0 | 0.0% |
| Qwen2.5-0.5B | positive | 147 | 147 | 39 | 0 | 0 | 0.0% |
| Qwen2.5-1.5B | negative | 136 | 136 | 36 | 0 | 0 | 0.0% |
| Qwen2.5-1.5B | positive | 141 | 141 | 28 | 0 | 0 | 0.0% |

- **About 85% of the negative draws of GPT-2 small and Pythia-70m stop at the scan as default-on.** That agrees with the 87% of GPT-2 small's negative poles that `position-zero.md` measured as default-on. No Qwen draw stopped.
- **With the stopped draws counted, 13.4% of GPT-2 small's random draws are VERIFIED** on first reading (158 of 1,178). Pythia-70m's share is 9.3% (104 of 1,120). A rate without the draws overstates these models' share of poles with a verified explanation.
- **3 neuron poles were dead**, all GPT-2 positive poles. 21 dictionary-latent draws were dead.
- The pole of a random draw is random unless `--pole positive` is passed, as the learned-basis baseline did for GPT-2. Records before issue #3205 don't say whether it was passed, so the split between poles is not exactly uniform. Since then, `provenance.pole_forced` says it.

## By layer

Pythia-70m, first reading (p = 0.475):

| Layer | 0 | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- | --- |
| Units | 127 | 94 | 98 | 106 | 97 | 120 |
| VERIFIED | 16 | 17 | 22 | 16 | 15 | 18 |
| Share | 13% | 18% | 22% | 15% | 15% | 15% |

GPT-2 small, first reading (p = 0.018):

| Layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Units | 51 | 89 | 71 | 69 | 58 | 79 | 70 | 84 | 48 | 91 | 57 | 75 |
| VERIFIED | 12 | 14 | 10 | 14 | 19 | 23 | 25 | 22 | 10 | 20 | 8 | 12 |
| Share | 24% | 16% | 14% | 20% | 33% | 29% | 36% | 26% | 21% | 22% | 14% | 16% |

Qwen2.5-0.5B, first reading (p = 0.349):

| Layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Units | 34 | 36 | 36 | 34 | 42 | 33 | 33 | 22 | 28 | 37 | 33 | 33 | 37 | 48 |
| VERIFIED | 16 | 11 | 10 | 12 | 20 | 9 | 11 | 7 | 9 | 12 | 10 | 7 | 14 | 11 |
| Share | 47% | 31% | 28% | 35% | 48% | 27% | 33% | 32% | 32% | 32% | 30% | 21% | 38% | 23% |

| Layer | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Units | 38 | 43 | 40 | 41 | 33 | 36 | 34 | 53 | 31 | 27 |
| VERIFIED | 10 | 10 | 15 | 12 | 10 | 9 | 7 | 16 | 16 | 7 |
| Share | 26% | 23% | 38% | 29% | 30% | 25% | 21% | 30% | 52% | 26% |

Qwen2.5-1.5B, first reading (p = 0.050):

| Layer | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Units | 4 | 8 | 9 | 8 | 11 | 11 | 9 | 10 | 15 | 9 | 15 | 12 | 15 | 14 |
| VERIFIED | 0 | 2 | 6 | 3 | 1 | 4 | 4 | 5 | 2 | 2 | 0 | 5 | 1 | 3 |
| Share | 0% | 25% | 67% | 38% | 9% | 36% | 44% | 50% | 13% | 22% | 0% | 42% | 7% | 21% |

| Layer | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 | 24 | 25 | 26 | 27 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Units | 11 | 13 | 10 | 13 | 15 | 2 | 10 | 10 | 4 | 12 | 8 | 8 | 7 | 4 |
| VERIFIED | 1 | 3 | 3 | 3 | 3 | 1 | 0 | 3 | 1 | 2 | 1 | 2 | 3 | 0 |
| Share | 9% | 23% | 30% | 23% | 20% | 50% | 0% | 30% | 25% | 17% | 12% | 25% | 43% | 0% |

GPT-2 small now shows a layer effect (p = 0.018, against 0.075 on 2026-11-14). Its middle layers 4–7 have the highest share (89 of 291, 30.6%). Its first three and last two layers have the lowest (56 of 343, 16.3%). Qwen2.5-1.5B is at the edge (p = 0.050) with 2–15 units a layer. By quarter of depth, all four models pooled: 23.6%, 26.2%, 24.0% and 22.1% (p = 0.43). The per-layer rows with standing and intervals are in the JSONL.

## Replications

362 later readings of a hypothesis on a random unit, each compared with the hypothesis's first reading:

| First reading → later reading | VERIFIED | NEEDS_REVISION | REJECTED |
| --- | --- | --- | --- |
| VERIFIED (131) | 78 | 48 | 5 |
| NEEDS_REVISION (139) | 45 | 77 | 17 |
| REJECTED (92) | 5 | 30 | 57 |

- **The status agrees in 59% of pairs** (212 of 362). VERIFIED or not agrees in 72% (259), Cohen's κ = 0.38 (95% interval 0.28 to 0.48).
- **A VERIFIED hypothesis is VERIFIED again 60% of the time** (78 of 131). One that was not VERIFIED becomes VERIFIED 22% of the time (50 of 231), nearly always from NEEDS_REVISION.
- **Most later readings are by another reviewer model** (299). Those agree in 57% of pairs (κ = 0.34 on VERIFIED or not, 0.23 to 0.45), against 68% for the 63 by the same model (κ = 0.54, 0.26 to 0.78). The two intervals overlap. Same-model pairs mix run-to-run noise with the planner's choice of which units to re-read, so `verdict-stability.md` measures that noise instead.
- The later readings weren't drawn at random. The planner asks for `replicate` after VERIFIED and for `independent_review` after a self-review. So these are agreement rates given a verdict, not one registry-wide agreement rate.
- `registry_stats.py` computes each κ with `scripts/cohen_kappa.py` (#7412). The interval comes from Cohen's standard error, or from a bootstrap over the pairs when there are fewer than 100. Both treat the pairs as independent. Some hypotheses have more than one later reading, so the true intervals are a little wider.

A single reading is a noisy measurement of a hypothesis, and a registry share VERIFIED inherits that noise.

## What the rates depend on

**The proposer.** First-reading VERIFIED by proposer model:

| Proposer | Pythia-70m | GPT-2 small | Qwen2.5-0.5B | Qwen2.5-1.5B |
| --- | --- | --- | --- | --- |
| Claude Opus 5.5 | 14 / 53 (26%) | 24 / 55 (44%) | 66 / 90 (73%) | 6 / 12 |
| deepseek-flash | 64 / 316 (20%) | 99 / 335 (30%) | 159 / 436 (36%) | 46 / 146 (32%) |
| muse-spark-1.3 | 26 / 273 (10%) | 66 / 452 (15%) | 36 / 306 (12%) | 12 / 119 (10%) |
| gemini-3.8-flash | — | — | 7 / 17 | — |
| glm-5.3-flash | — | — | 3 / 9 | — |
| Claude Haiku 5.5 | — | — | 0 / 4 | — |

The proposer moves the rate by a factor of 3–7 on one model. The reviewer crossover (`reviewer-crossover.md`) found that most of this is the submission. The proposers ran on different models in different proportions, so comparisons between models must be made within one proposer. Within each of the three main proposers, Pythia-70m has the lowest share. With the three main proposers weighted as in the pooled units, the first-reading shares are 16.0% (Pythia-70m), 24.1% (GPT-2 small), 28.5% (Qwen2.5-0.5B) and 23.5% (Qwen2.5-1.5B) (`papers/native-neurons-clean/`).

**The scan corpus.** 444 units were scanned on the 552-token built-in sample, not a real corpus. None of the units added since 2026-11-02 were:

| Model | Built-in sample | Real corpus |
| --- | --- | --- |
| Pythia-70m | — | 104 / 642 (16%) |
| GPT-2 small | 22 / 155 (14%) | 167 / 687 (24%) |
| Qwen2.5-0.5B | 28 / 289 (10%) | 243 / 573 (42%) |
| Qwen2.5-1.5B | — | 64 / 277 (23%) |

Part of this is the proposer mix, because muse-spark ran most built-in scans. Within one proposer the effect holds for Qwen2.5-0.5B: deepseek-flash 5 / 41 (12%) against 154 / 395 (39%), muse-spark 18 / 230 (8%) against 18 / 76 (24%). It is small or absent for GPT-2 small: deepseek-flash 10 / 43 (23%) against 89 / 292 (30%), muse-spark 12 / 112 (11%) against 54 / 340 (16%). The built-in scans also ran earlier, under older protocols.

## Growth

Cumulative first-reading VERIFIED by week:

| Week ending | All | Pythia-70m | GPT-2 small | Qwen2.5-0.5B | Qwen2.5-1.5B |
| --- | --- | --- | --- | --- | --- |
| 2026-10-26 | 127 / 348 (36.5%) | — | 2 / 10 (20.0%) | 125 / 338 (37.0%) | — |
| 2026-11-02 | 284 / 1040 (27.3%) | — | 67 / 314 (21.3%) | 217 / 726 (29.9%) | — |
| 2026-11-09 | 365 / 1431 (25.5%) | — | 116 / 562 (20.6%) | 228 / 756 (30.2%) | 21 / 113 (18.6%) |
| 2026-11-16 | 452 / 1805 (25.0%) | 6 / 48 (12.5%) | 171 / 787 (21.7%) | 242 / 800 (30.2%) | 33 / 170 (19.4%) |
| 2026-11-23 | 538 / 2203 (24.4%) | 55 / 342 (16.1%) | 178 / 813 (21.9%) | 250 / 822 (30.4%) | 55 / 226 (24.3%) |
| 2026-11-30 | 603 / 2513 (24.0%) | 89 / 562 (15.8%) | 181 / 829 (21.8%) | 269 / 858 (31.4%) | 64 / 264 (24.2%) |
| 2026-12-03 | 628 / 2623 (23.9%) | 104 / 642 (16.2%) | 189 / 842 (22.4%) | 271 / 862 (31.4%) | 64 / 277 (23.1%) |

The pooled share fell from 36.5% to 23.9% as models and proposers were added. After each model's second week, its own share stayed within five points. So a pooled share is an average over a chosen mix of models and proposers, and it should be reported with its mix.

## Consequences for the other items

- *Measure verdict stability*: the registry's same-reviewer replications (63) are not a random sample, so they can't replace the planned reruns.
- *Account for retries*: 812 units were ever VERIFIED, against 628 on first reading.
- *Check whether VERIFIED predicts held-out detection*: compare within one proposer–reviewer pair and one corpus, or adjust for them. Both move the share VERIFIED more than the model does.
- Any headline "share of neurons with a verified explanation" must name its denominator and its proposer mix. For GPT-2 small, with stopped draws counted, it is about 60% of the audited share. For Pythia-70m it is about 57%.
