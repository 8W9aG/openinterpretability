# Jev as a held-in draft simulator

Issue #9220. In #9211, the proposer writes 3–5 candidate drafts and submits the best one. Scoring each draft with an LLM costs tokens. Jev (`openinterpretability/agents/jev.py`) answers one yes/no detection question per scan window in one batched call (~$0.0004, ~150 ms for 100 windows). This page calibrates Jev on held-in scan windows over stored records and asks three questions:

1. What cutoff maximizes balanced accuracy on held-in scan windows?
2. Does Jev's draft-level score predict the reviewer's specificity and the verdict (`VERIFIED` vs non-`VERIFIED`)?
3. When one unit has several explanations across attempts, does Jev rank the better explanation higher?

## Method

`scripts/draft_simulator_calibration.py` evaluates every stored detector record in `wiki/experiments/` with a local weekly scan corpus (`2026-W49`). That yields 678 candidate records and 668 usable records after dropping 10 single-class units. The usable sample spans 289 units across all four configured models. Model counts are `EleutherAI/pythia-70m` (577 records, 216 units), `Qwen/Qwen2.5-0.5B` (34, 26), `Qwen/Qwen2.5-1.5B` (30, 24), and `openai-community/gpt2` (27, 23). Verdicts include 108 `VERIFIED`, 382 `NEEDS_REVISION`, and 178 `REJECTED` records.

For each unit, `openinterpretability.measure_simulate.sample_scan_windows` draws up to 100 balanced 32-token held-in windows. Median counts are 25 top (`>= 0.5 × max`), 25 weak band (`[0.25, 0.5) × max`), and 50 random inactive (`< 0.25 × max`). Each window runs standalone on the unit to match what Jev sees and remove window-length confounds. All attempts of the same unit share the exact same window sample. Each record runs one batched Jev detection call (`typesafe/jev-latest`).

The numbers are in [`draft-simulator.json`](draft-simulator.json).

```bash
uv run python scripts/draft_simulator_calibration.py \
    --cache logs/draft-simulator.jsonl --out docs/analyses/draft-simulator.json
```

## Results

### 1. Window-level calibration (5-fold unit-grouped CV)

Across 66,800 windows, Jev's pooled continuous AUROC against measured activations is **0.6727**. Five-fold unit-grouped cross-validation chose cutoff **0.45** in 4 of 5 folds (0.50 in 1 fold). Pooled out-of-fold balanced accuracy is **0.6290** (mean per-record **0.6196**). At 0.45, top-bucket recall is **73.4%** and weak-band recall is **46.4%**.

| Threshold | Balanced accuracy | TPR | Specificity |
| ---: | ---: | ---: | ---: |
| 0.25 | 0.6028 | 0.7926 | 0.4130 |
| 0.35 (`DETECTION_THRESHOLD`) | 0.6201 | 0.6861 | 0.5542 |
| **0.45 (`SIMULATION_THRESHOLD`)** | **0.6291** | **0.5998** | **0.6585** |
| 0.50 | 0.6291 | 0.5528 | 0.7053 |
| 0.60 | 0.6226 | 0.4544 | 0.7908 |

Held-in scan windows include strong top examples. Those peaks shift Jev probabilities upward relative to held-out uniform quantile windows (`DETECTION_THRESHOLD = 0.35`).

### 2. Across-record prediction of specificity and verdict

Every composite Jev draft score predicts both reviewer specificity and `VERIFIED` verdict significantly better than chance. The signal holds across all 668 records and on one record per unit (`n = 289`):

| Draft score (`n = 668`) | Spearman ρ vs specificity (*p*) | AUROC spec gate (*p*) | AUROC `VERIFIED` (*p*) | AUROC `VERIFIED` vs `REJECTED` (*p*) |
| --- | ---: | ---: | ---: | ---: |
| `jev_auroc` | +0.138 (`3.3e-4`) | 0.602 (`3.6e-5`) | **0.626** (`3.3e-5`) | 0.646 (`3.4e-5`) |
| `jev_ba_cv` (at 0.45) | +0.128 (`9.3e-4`) | 0.589 (`3.1e-4`) | 0.603 (`7.1e-4`) | 0.625 (`3.7e-4`) |
| `jev_ba_det` (at 0.35) | +0.160 (`3.1e-5`) | 0.595 (`1.3e-4`) | 0.608 (`3.7e-4`) | 0.651 (`1.9e-5`) |
| `jev_spec_cv` (at 0.45) | +0.125 (`1.2e-3`) | 0.571 (`4.1e-3`) | 0.603 (`6.6e-4`) | 0.636 (`1.2e-4`) |

On one record per unit (`n = 289`), the signal gets stronger. `jev_auroc` gives ρ = +0.176 (*p* = 0.0026) and `VERIFIED` AUROC 0.636 (*p* = `8.5e-4`). `jev_ba_det` gives ρ = +0.290 (*p* = `4.4e-7`) and `VERIFIED` vs `REJECTED` AUROC 0.750 (*p* = `4.6e-7`).

By quartile of `jev_auroc` (`n = 167` per quartile), the `VERIFIED` rate climbs monotonically from **9.6%** to **25.8%** (2.7×):

| `jev_auroc` quartile | Range | `VERIFIED` rate | Mean specificity | Specificity gate pass |
| --- | --- | ---: | ---: | ---: |
| Q1 | 0.040–0.640 | 9.6% | 0.549 | 25.2% |
| Q2 | 0.641–0.711 | 12.6% | 0.520 | 21.0% |
| Q3 | 0.712–0.779 | 16.8% | 0.562 | 24.6% |
| Q4 | 0.780–0.989 | **25.8%** | **0.633** | **43.7%** |

### 3. Within-unit draft ranking (same unit, different explanations)

Multi-attempt units test the exact #9211 task: picking the better draft among several explanations of one unit. Here, **threshold-free `jev_auroc` clearly outperforms fixed-threshold scores**:

| Draft score | `VERIFIED` > non-`VERIFIED` pairs (`n = 112`, 41 units) | Unit-mean pair acc (42 mixed units) | Top-1 `VERIFIED` pick (random: 38.7%) | Higher specificity ≥ 0.05 (`n = 1,089`, 122 units) |
| --- | ---: | ---: | ---: | ---: |
| **`jev_auroc`** | **63.4%** (71/112, 0 ties, *p* = 0.0059) | **65.3%** | **54.8%** (23/42) | **54.0%** (*p* = 0.0099) |
| `jev_ba_cv` (at 0.45) | 56.3% (55/112, 16 ties, *p* = 0.18) | 53.0% | 42.9% (18/42) | 49.5% (*p* = 0.73) |
| `jev_ba_det` (at 0.35) | 49.1% (42/112, 26 ties, *p* = 0.91) | 41.5% | 23.8% (10/42) | 45.2% (*p* = `8.8e-4`) |
| `jev_spec_cv` (at 0.45) | 42.4% (31/112, 33 ties, *p* = 0.071) | 35.6% | 19.1% (8/42) | 34.6% (*p* = `2.7e-28`) |

Fixed thresholds invert within one unit. When a proposer widens a draft to cover fired near misses or a weak band, Jev probabilities rise on both active and borderline inactive windows. Fixed cutoffs penalize that shift. On specificity pairs, `jev_spec_cv` picks the wrong draft 65% of the time. On mixed units, `jev_ba_det` picks a `VERIFIED` winner only 23.8% of the time, below the 38.7% random baseline. Continuous `jev_auroc` resists uniform calibration shifts and produces zero ties on mixed-verdict pairs. It lifts top-1 `VERIFIED` selection by **+16.1 percentage points** over random (54.8% vs 38.7%).

## Decision

1. Set `SIMULATION_THRESHOLD = 0.45` in `openinterpretability/agents/jev.py`. Use it as the single-source cutoff for reporting balanced accuracy, TPR, specificity, and bucket recalls in `simulate_explanation` and `open-interpretability measure <ev.json> --simulate "<explanation>"`.
2. In `open-interpretability measure <ev.json> --hypothesis d1.json --hypothesis d2.json ... --jev`, rank eligible drafts (passing `#9210`'s counterfactual check) by **`jev_auroc`**. Use `self_checks` balanced accuracy, specificity, sensitivity, and draft order only to break ties.
3. Keep Jev's draft simulation strictly proposer-side. Its scores never enter a review gate, a verdict, or an archived record (`PROTOCOL_VERSION` unchanged).

## Limits

- Multi-attempt histories are revisions across rounds rather than independent parallel drafts. Within-unit pairs partly reflect revision progress as well as simultaneous draft differences.
- `EleutherAI/pythia-70m` makes up 577 of the 668 records in the 2026-W49 sample. Still, `Qwen/Qwen2.5-0.5B` (0.641), `Qwen/Qwen2.5-1.5B` (0.625), and `openai-community/gpt2` (0.531) all show `auroc_verified > 0.53`.
- Within-unit specificity accuracy for `jev_auroc` (54.0%) is modest compared with verdict accuracy (63.4%). Therefore `self_checks` and `#9210` counterfactual checks remain essential alongside Jev ranking.
