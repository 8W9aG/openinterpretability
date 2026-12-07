# Proposer routing by active share: measurement and decision

**Registry read:** commit `c0f1318de` (2026-12-06), 5,919 records.

Issue #9213 asks whether a cheap proposer suffices on narrow units while a stronger proposer gains more on broad units. If the gap between proposer models grows with active share, routing broad units to a stronger model could cut cost per `VERIFIED` record. If the gap does not grow, the issue says to stop and record the result.

**Finding and decision.** The gap between proposer models does not grow with active share. It shrinks sharply and monotonically across every active-share band, in absolute percentage points, risk ratios, odds ratios and confound-controlled logistic regressions. Routing a stronger proposer onto broad units also raises cost per `VERIFIED` record under every downstream cost scenario. **We decline breadth-based proposer routing.**

## Method

`scripts/proposer_routing_analysis.py` reads all 5,919 verdict records in `wiki/experiments/`. The primary baseline window matches issue #9213 (`>= 2026-11-20`, 2,547 records, all under protocol 0.10 or 0.11). Within that window, 2,395 records come from the three primary proposers: `external/claude-opus-5-5` (`n = 688`), `external/deepseek-flash` (`n = 911`) and `external/muse-spark-1.3` (`n = 796`).

Each record's active share comes from `verdict.metrics.active_share` (with histogram fallback for older records). Active-share bands align with issue #9213 (`<1%` and `>=10%`) and `BROAD_SHARE` (`3%` in `openinterpretability/agents/proposer_line.py`): `<1%`, `1–3%`, `3–10%` and `>=10%`.

Confidence intervals use 95% Wilson bounds for cell rates and 2,000 unit-clustered bootstrap resamples for pairwise gaps and broad-minus-narrow difference-in-differences (DiD). Logistic regression tests the `proposer × log10(active_share)` interaction both unadjusted and adjusted for target model, unit type, selection method, revision status and protocol version. Cost per `VERIFIED` comes from `submission.provenance.costs` on priced records.

The structured output is in [`proposer-routing.json`](proposer-routing.json).

```bash
uv run python scripts/proposer_routing_analysis.py --out docs/analyses/proposer-routing.json
```

## Results

### 1. VERIFIED rate by proposer model and active-share band (`>= 2026-11-20`)

Every proposer's `VERIFIED` rate falls as active share rises. However, `external/claude-opus-5-5` drops far more steeply than `external/deepseek-flash` or `external/muse-spark-1.3`, so the models converge on broad units:

| Band | `external/claude-opus-5-5` | `external/deepseek-flash` | `external/muse-spark-1.3` |
| --- | ---: | ---: | ---: |
| `<1%` | **58.2%** (92/158, 50.4–65.6%) | 36.3% (130/358, 31.5–41.4%) | 23.3% (65/279, 18.7–28.6%) |
| `1–3%` | **33.8%** (72/213, 27.8–40.4%) | 23.7% (59/249, 18.8–29.4%) | 15.8% (34/215, 11.5–21.3%) |
| `3–10%` | **21.2%** (40/189, 15.9–27.5%) | 16.0% (25/156, 11.1–22.6%) | 10.9% (17/156, 6.9–16.8%) |
| `>=10%` | **20.3%** (26/128, 14.3–28.1%) | 17.6% (26/148, 12.3–24.5%) | 11.0% (16/146, 6.9–17.1%) |
| **All** | **33.4%** (230/688, 30.0–37.0%) | 26.3% (240/911, 23.6–29.3%) | 16.6% (132/796, 14.2–19.3%) |

Canonicalized proposer names (`n = 2,512` across the three families since `2026-11-20`) show the same pattern. On `<1%`, rates are 58.2% (Opus), 36.2% (DeepSeek) and 23.3% (Muse). On `>=10%`, rates compress to 20.3%, 15.7% and 10.9%.

Mean specificity explains why all three models flatten together on broad units. On `<1%` units, mean specificity is 0.823 (Opus), 0.832 (DeepSeek) and 0.801 (Muse). On `3–10%` units, every proposer drops to 0.54–0.56. On `>=10%` units, Opus reaches only 0.530, far below the 0.80 specificity gate (`ReviewPolicy.min_specificity`).

### 2. Pairwise gaps and interaction tests

The gap between stronger and cheaper proposers shrinks across bands on every scale (absolute percentage points, risk ratio and odds ratio):

| Comparison | `<1%` gap (95% CI, OR) | `1–3%` gap (OR) | `3–10%` gap (OR) | `>=10%` gap (OR) | DiD `>=3%` vs `<1%` (*p*) | Logistic interaction β (*p*, adjusted) |
| --- | --- | --- | --- | --- | --- | --- |
| Opus vs DeepSeek | +21.9 pp (+12.8 to +31.6, 2.44) | +10.1 pp (1.64) | +5.1 pp (1.41) | +2.7 pp (1.20) | **−17.9 pp** (0.002) | **−0.375** (0.022) |
| Opus vs Muse | +34.9 pp (+25.8 to +44.6, 4.59) | +18.0 pp (2.72) | +10.3 pp (2.20) | +9.4 pp (2.07) | **−25.0 pp** (<0.001) | **−0.599** (0.0009) |
| DeepSeek vs Muse | +13.0 pp (+5.1 to +21.4, 1.88) | +7.9 pp (1.65) | +5.1 pp (1.56) | +6.6 pp (1.73) | −7.2 pp (0.16) | −0.163 (0.26) |

- **Opus vs DeepSeek.** The absolute gap falls from +21.9 pp on `<1%` units to +2.7 pp on `>=10%` units (DiD −19.2 pp, 95% CI −31.7 to −6.0 pp, *p* = 0.006). The odds ratio halves from 2.44 to 1.20. The negative `opus × log10(active_share)` interaction holds unadjusted (β = −0.480, *p* = 0.0017). It also holds with controls for target model, unit type, selection method, revision status and protocol version (β = −0.375, *p* = 0.022).
- **Opus vs Muse.** The gap drops from +34.9 pp (`<1%`) to +9.4 pp (`>=10%`, DiD −25.6 pp, *p* < 0.001). The adjusted logistic interaction is strongly negative (β = −0.599, *p* = 0.0009).
- **DeepSeek vs Muse.** The gap falls from +13.0 pp (`<1%`) to +5.1–6.6 pp (`>=3%`), with a flat-to-negative interaction (adjusted β = −0.163, *p* = 0.26).

### 3. Confound-stratified checks

The three proposers differ in target-model mix, selection method and reviewer pairing. Stratifying on each confound shows that the shrinking gap is not an artifact:

| Slice (`>= 2026-11-20`) | `<1%` (Opus / DeepSeek / Muse) | `1–3%` (Opus / DeepSeek / Muse) | `3–10%` (Opus / DeepSeek / Muse) | `>=10%` (Opus / DeepSeek / Muse) |
| --- | --- | --- | --- | --- |
| `EleutherAI/pythia-70m` (`n = 1,658`) | 51.2% / 29.8% / 18.2% | 33.5% / 23.0% / 13.0% | 21.0% / 15.8% / 10.0% | 20.0% / 16.7% / 10.6% |
| Non-Pythia (`gpt2` + `Qwen`, `n = 737`) | 66.2% / 39.0% / 25.2% | 37.5% / 29.6% / 32.3% | 22.7% / 17.4% / 13.9% | 33.3% / 25.0% / 12.1% |
| Random first-attempt explores (`n = 990`) | 68.3% / 38.4% / 21.5% | 24.1% / 24.6% / 14.7% | 28.0% / 18.3% / 15.2% | 15.4% / 22.4% / 14.1% |
| Same reviewer: Muse (`n = 861`, DS vs Muse) | — / 38.6% / 24.4% | — / 28.9% / 15.6% | — / 14.9% / 16.0% | — / 13.8% / 13.0% |
| Same reviewer: DeepSeek (`n = 716`, DS vs Muse) | — / 34.0% / 15.0% | — / 18.8% / 15.1% | — / 17.9% / 3.4% | — / 20.2% / 6.5% |

- Within `pythia-70m` alone, Opus minus DeepSeek falls from +21.4 pp (`<1%`) to +3.3 pp (`>=10%`).
- On random first-attempt explores, Opus beats DeepSeek by +29.9 pp at `<1%` (41/60 vs 63/164) and trails slightly at `>=10%` (2/13 vs 17/76).
- With a fixed Muse reviewer, DeepSeek minus Muse shrinks from +14.2 pp (`<1%`) to +0.8 pp (`>=10%`). With a fixed DeepSeek reviewer, the gap peaks at `<1%` (+19.0 pp) and stays smaller on broader bands (+3.7 pp to +14.5 pp).
- Across all 5,919 historical records (protocols 0.2–0.11), canonicalized Opus minus DeepSeek still shrinks from +29.5 pp at `<1%` to +16.5 pp at `>=10%`. Rates fall from 68.7% vs 39.2% to 29.0% vs 12.5%. Pre-0.10 protocols lift Opus's broad-unit rate relative to current rules, yet narrow units still carry the largest gap.

### 4. Cost per VERIFIED before and after counterfactual routing

In `submission.provenance.costs`, Opus's proposer cost per attempt rises on broad units ($0.424 on `<1%` vs $0.672 on `>=10%`). Over the same bands, its `VERIFIED` rate drops almost threefold:

| Band | Opus prop $/run ($/VER) | DeepSeek prop $/run ($/VER) | Muse prop $/run ($/VER) | Observed total $/VER (Opus / DS / Muse) |
| --- | ---: | ---: | ---: | ---: |
| `<1%` | $0.424 ($0.764) | $0.067 ($0.196) | $0.010 ($0.051) | $1.059 / $0.595 / $0.550 |
| `1–3%` | $0.528 ($1.591) | $0.068 ($0.290) | $0.012 ($0.103) | $2.079 / $1.382 / $1.553 |
| `3–10%` | $0.606 ($2.981) | $0.068 ($0.430) | $0.012 ($0.105) | $4.066 / $1.493 / $3.966 |
| `>=10%` | $0.672 ($3.414) | $0.080 ($0.435) | $0.013 ($0.136) | $4.358 / $1.405 / $3.456 |

Observed total costs reflect historical reviewer mixes (Muse records on broad units frequently paired with DeepSeek reviewers). The table below weights the four bands by their empirical primary-window shares (`<1%`: 33.2%, `1–3%`: 28.3%, `3–10%`: 20.9%, `>=10%`: 17.6%). It compares uniform and routed policies under fixed downstream overheads:

| Policy | Expected VERIFIED | Proposer only ($/VER) | Muse rev + Jev $0.06 ($/VER) | Sonnet rev + Jev $0.165 ($/VER) |
| --- | ---: | ---: | ---: | ---: |
| Uniform `external/muse-spark-1.3` | 16.4% | **$0.071** | **$0.436** | $1.076 |
| Uniform `external/deepseek-flash` | 25.2% | $0.278 | $0.516 | **$0.932** |
| Uniform `external/claude-opus-5-5` | 36.9% | $1.450 | $1.613 | $1.898 |
| Broad escalation: DeepSeek `<3%`, Opus `>=3%` | 26.8% | $1.072 | $1.296 | $1.688 |
| Broad escalation: DeepSeek `<10%`, Opus `>=10%` | 25.7% | $0.679 | $0.912 | $1.321 |
| Broad escalation: Muse `<3%`, Opus `>=3%` | 20.2% | $1.246 | $1.543 | $2.063 |
| Broad escalation: Muse `<3%`, DeepSeek `>=3%` | 18.7% | $0.188 | $0.509 | $1.072 |
| Reverse routing: Opus `<1%`, DeepSeek `>=1%` | 32.5% | $0.580 | $0.765 | $1.088 |

Key cost takeaways:

1. **Broad-unit escalation makes cost per `VERIFIED` sharply worse.** Routing `>=3%` units from DeepSeek to Opus lifts `VERIFIED` yield by only +1.6 pp (25.2% to 26.8%). It raises total cost per `VERIFIED` by +81% under Sonnet+Jev ($0.932 to $1.688) and +151% under Muse+Jev ($0.516 to $1.296). Routing `>=3%` from Muse to Opus is worse than uniform Opus ($2.063 vs $1.898 under Sonnet+Jev).
2. **Even Muse-to-DeepSeek broad escalation does not beat uniform models.** Under low downstream overhead ($0.06), uniform Muse wins ($0.436 vs $0.509). Under higher downstream overhead ($0.165), uniform DeepSeek wins ($0.932 vs $1.072).
3. **If routing were ever used, the direction would be reversed.** Using Opus only on `<1%` units and DeepSeek on `>=1%` lifts yield to 32.5% (+7.3 pp) at $1.088/`VERIFIED` under Sonnet+Jev. Even then, uniform DeepSeek stays cheaper per `VERIFIED` until fixed non-proposer overhead exceeds **$0.524 per experiment** (break-even on `<1%` units).

## Decision

We **decline breadth-based proposer routing** and add no routing logic or provenance fields.

1. The empirical interaction runs opposite to the hypothesis in #9213. Stronger proposers earn their advantage on **narrow** (`<1%`) units, where concepts are clean and separable. On broad (`>=3%` and `>=10%`) units, every proposer hits the same specificity ceiling.
2. Escalating broad units to Opus multiplies spend per `VERIFIED` record without meaningful yield gain.
3. Effort on broad units belongs in evidence and boundary tooling (`#9208` embedding-mined near misses, `#9214` strength-band protocol design), not in routing a costlier proposer to broad units.

## Limits

- **Observational data, not randomized assignment.** Opus records paired overwhelmingly with Sonnet reviewers (680/688), while DeepSeek and Muse paired mostly with DeepSeek and Muse reviewers. Same-reviewer slices for DeepSeek vs Muse and controlled logistic regressions agree with the unadjusted result, but a randomized matched-reviewer trial was not run.
- **Small paired-unit sample.** Both Opus and DeepSeek audited only 22 shared units in the primary window (24 for Opus and Muse, 77 for DeepSeek and Muse). Same-unit estimates therefore carry wide uncertainty.
- **Unpriced records.** In the primary window, 666/688 Opus records, 810/911 DeepSeek records and 575/796 Muse records report priced proposer calls. Cost averages rest on those priced subsets.
- **Driver and scan costs sit outside `provenance.costs`.** The counterfactual table captures this with fixed downstream overheads ($0.00, $0.06, $0.165) and reports the exact $0.524 break-even point for `<1%` units.
