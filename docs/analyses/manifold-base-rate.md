# Base rate of the multi-dimensional feature check

Run on 2026-12-22 for #8531, with `scripts/manifold_base_rate.py` and `scripts/manifold_base_rate_stats.py`. The per-unit rows sit in [`manifold-base-rate.jsonl`](manifold-base-rate.jsonl) and the summary in [`manifold-base-rate.json`](manifold-base-rate.json). The review of Engels et al. (2025) in [`multi-dimensional-features.md`](../literature/multi-dimensional-features.md) proposed this study. The review of Burian (2026) in [`atlas-circuits-manifolds.md`](../literature/atlas-circuits-manifolds.md) added the arc control.

**Result.** Across 3,263 registry units (9,789 family tests) in four models, 22.5% of tests have shuffle p < 0.05 (12.9% weekdays, 19.6% months, 35.0% numbers). The shuffle test holds its nominal 5% rate on untrained models (4.0% to 5.8%). Random poles on trained models pass at 15.5% to 36.8%. The excess therefore comes from training rather than audit selection. Word frequency explains about a third of the `numbers` excess. Frequency-matched non-ordered words pass at 8.6%, which drops `numbers` to 25.0%. Frequency does not inflate `weekdays` (4.3%) or `months` (4.6%). However, the circle test does not separate a closed cycle from an ordered arc. Non-cyclic number words pass the circle test at 15.5% (first 7) and 31.0% (all 12), higher than `weekdays` and `months`. Of 230 families shown to proposers, 172 (74.8%) survive frequency-matched controls. An average control set produces 53.9 shown families.

## Method

- **Models.** `EleutherAI/pythia-70m` (2,355 registry units), `openai-community/gpt2` (316), `Qwen/Qwen2.5-0.5B` (379), and `Qwen/Qwen2.5-1.5B` (213). Each model runs in float32.
- **Pole sets.**
  - *Registry*: the newest stored check per unit with its stored partner poles (3,263 units total).
  - *Random, trained*: 100 random poles per model (400 total), scanned on `corpus.jsonl` with a 1,024-token window.
  - *Random, untrained*: 40 random poles per model across 3 fresh-weight seeds (480 total), each scanned with its own partners.
- **Frequency controls.** For each family, 199 control sets replace each member with a word of similar frequency in `NeelNanda/pile-10k`, matching case and token count. The script excludes ordered words (numbers, ordinals, seasons, calendar abbreviations). We measure two rates: the control-set pass rate (`control_p`), and `matched_p`. Here `matched_p` is the share of control sets scoring at least as high as the real family on the same poles. We also compute `residual_p` by linearly regressing log frequency out of each pole before PCA.
- **Arc control.** Following Burian (2026), we score the first 7 and all 12 number words (ordered, not cyclic) with the circle test on the same poles.
- **Uncertainty and noise.** Units in one layer share partner poles, so 95% confidence intervals resample whole `(model, seed, layer)` blocks (2,000 draws). We flag any test whose scored PCA component holds less than `1e-9` of total variance as rounding noise.
- **Replay.** Re-scoring the 9,789 stored registry tests matches the `p < 0.05` call in 9,745 cases (99.6%). It stays within 0.01 of the stored p-value in 9,448 cases (96.5%).

## Results

### Pass rates by pole set

Rates of `p < 0.05` with 95% layer-bootstrap intervals:

| Pole set | Family | Units | Shuffle p | Control p | Matched p | Residual p |
| --- | --- | --- | --- | --- | --- | --- |
| Registry | weekdays | 3,263 | 12.9% (11.1–14.8) | 4.3% (4.0–4.6) | 14.1% (12.4–16.1) | 0.7% (0.3–1.1) |
| Registry | months | 3,263 | 19.6% (17.8–22.3) | 4.6% (4.5–4.7) | 21.3% (19.6–24.0) | 16.4% (14.8–18.9) |
| Registry | numbers | 3,263 | 35.0% (31.1–38.8) | 8.6% (8.0–9.2) | 25.0% (21.1–28.5) | 4.1% (3.0–5.1) |
| Random, trained | weekdays | 400 | 15.5% (11.8–19.6) | 4.5% (4.2–4.8) | 16.3% (13.0–19.9) | 1.0% (0.2–2.0) |
| Random, trained | months | 400 | 22.8% (18.6–27.1) | 4.7% (4.5–4.8) | 24.5% (20.5–29.0) | 18.3% (14.6–21.9) |
| Random, trained | numbers | 400 | 36.8% (31.8–42.3) | 8.1% (7.5–8.8) | 28.0% (23.2–33.0) | 2.5% (1.1–4.1) |
| Random, untrained | weekdays | 480 | 4.2% (2.6–5.8) | 5.0% (4.9–5.2) | 4.0% (2.5–5.7) | 0.0% (0.0–0.0) |
| Random, untrained | months | 480 | 5.8% (3.7–8.1) | 5.0% (4.8–5.1) | 5.2% (3.2–7.3) | 5.0% (3.3–6.9) |
| Random, untrained | numbers | 480 | 4.0% (2.4–5.6) | 4.8% (4.6–4.9) | 4.0% (2.4–5.8) | 0.0% (0.0–0.0) |

- **Untrained models sit at the 5% null.** Every family and control rate on fresh weights lies within its 95% interval of 5.0%.
- **Frequency inflates `numbers`, not calendar circles.** Non-ordered words with the `numbers` frequency trend pass at 8.6% on registry poles (8.1% on random trained poles). Matching frequency drops `numbers` from 35.0% to 25.0%. Linearly regressing out log frequency drops `numbers` to 4.1%. Value and frequency are collinear, so regression also removes real order.
- **Rounding noise is minor.** Of 9,789 registry tests, 1,316 have a zero-variance scored component (649 weekdays, 598 months, 69 numbers). Only 66 of them pass `p < 0.05` (0 weekdays, 50 months, 16 numbers). That is 0.7% of all tests and 3.0% of passes.

### Registry rates by model

| Model | Units | Weekdays p | Months p | Numbers p | Numbers control p | Numbers matched p |
| --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | 2,355 | 11.9% | 17.8% | 34.0% | 8.5% | 23.9% |
| GPT-2 small | 316 | 10.4% | 12.7% | 29.4% | 10.2% | 19.0% |
| Qwen2.5-0.5B | 379 | 16.6% | 30.1% | 42.5% | 7.8% | 33.8% |
| Qwen2.5-1.5B | 213 | 21.6% | 31.0% | 41.8% | 8.2% | 30.1% |

Combined `p < 0.05` rates rise with model scale: 17.5% on GPT-2 small, 21.2% on Pythia-70m, 29.7% on Qwen2.5-0.5B, and 31.5% on Qwen2.5-1.5B.

### Arc control (Burian, 2026)

Scoring non-cyclic number words as a circle on the 3,263 registry units:

| Family | Circle p < 0.05 | Number-word arc p < 0.05 | Median passing score | Arc median passing score | Arc 95th percentile | Passes above arc 95th |
| --- | --- | --- | --- | --- | --- | --- |
| weekdays (7 words) | 12.9% (421) | 15.5% | 0.8321 | 0.8191 | 0.9141 | 33 / 421 (7.8%) |
| months (12 words) | 19.6% (638) | 31.0% | 0.6439 | 0.6572 | 0.8142 | 21 / 638 (3.3%) |

Non-cyclic number words pass the circle test more often than weekdays or months, with nearly identical median scores. Only 4 of 25 shown weekday families and 1 of 38 shown month families exceed the 95th percentile of passing number-word arcs. A low shuffle p-value on `weekdays` or `months` therefore indicates order, not a closed circle.

### Shown families

Families passing all display filters (`p < 0.05`, at least 2 active members, and roundness ≥ 0.25 for circles) across the 3,263 registry units:

| Family | Shown | Avg control shown | Survive `matched_p < 0.05` | Survive `residual_p < 0.05` |
| --- | --- | --- | --- | --- |
| weekdays | 25 | 7.9 | 21 (84%) | 1 |
| months | 38 | 10.7 | 35 (92%) | 21 |
| numbers | 167 | 35.3 | 116 (69%) | 1 |
| **Total** | **230** | **53.9** | **172 (74.8%)** | **23** |

Most shown families (74.8%) beat their frequency-matched controls. Still, an average non-ordered control set produces 53.9 shown families out of 230, roughly a quarter of the total.

## What changes

- **Interpretation of the check.** `docs/PROTOCOL.md` §4 and `docs/literature/multi-dimensional-features.md` now state these base rates. Untrained models pass at 4.0%–5.8%, frequency inflates `numbers` passes (control rate 8.6%), and circle passes indicate order rather than a closed loop.
- **No decision-rule change.** The multi-dimensional check reports to the proposer without gating verdicts, so `PROTOCOL_VERSION` stays unchanged.

## Limits

- This study covers only the four models named in #8531, leaving out `Qwen/Qwen2.5-3B` and `arwen-gpt2-medium-x21`.
- Control words match `NeelNanda/pile-10k` frequency, case, and token count, not part of speech or semantic cohesion.
- `matched_p` uses 199 control sets per family, so its minimum value is 0.005.
