# Which Pythia-70m attention heads carry scores of 169,000, and why

Run on 2026-12-06 for #8707, with `scripts/pythia_attention_sinks.py` and `scripts/pythia_attention_sinks_stats.py`. The rows are in `pythia-attention-sinks.jsonl`. [`pythia-float32-sensitivity.md`](pythia-float32-sensitivity.md) found that Pythia-70m's scaled attention scores reach 75,000 to 199,000 in layers 3 to 5, causing its float32 sensitivity (#4749). It left open which heads carry those scores and whether they act as attention sinks.

**Result.** Twenty of the 24 heads in layers 3 to 5 carry the giant scores. That is 4 of 8 in layer 3 (`L3H0`, `L3H1`, `L3H5`, `L3H6`), all 8 in layer 4, and all 8 in layer 5. They are not position-0 attention sinks. In every one of those 20 heads, 97.5% to 99.9% of the peak score comes from a giant unrotated key bias (`||k_bias[16:64]|| = 237–410`) times large query weights (`||W_Q|| = 24–83`). That product adds one constant offset to every key in a query row. Per-head maxima explain more text-to-text variance in the next MLP's float32 move than the layer maximum, because score rank does not match move rank. Even so, per-head maxima add nothing practical to #8595's layer-maximum floor rule. Every giant-score head in layers 3 and 4 causes a large MLP move on its own. All of them sit within 2.3 times of the layer maximum.

## Method

- **Texts.** 60 of the 14,696 unique top-example texts of the Pythia-70m neuron records, evenly spaced in sorted order (`every_nth(record_texts("EleutherAI/pythia-70m"), 60)`). That uses the same selection rule as `pythia-float32-sensitivity.md`, which sampled 60 of the 14,647 texts then in the registry. The script also measures `PROBE_TEXT` from `openinterpretability/harness/runtime/float32_floor.py`.
- **Precision.** Each text runs on CPU (Intel i7-13700KF) in float32 and float64. A `scaled_dot_product_attention` wrapper computes causal attention scores `q·k × scale` in float64.
- **Per-head metrics.** For each layer and head, the script records the largest `|score|`, its signed value, its query and key positions, and its decoded key token. It also records the softmax weight at that peak, the largest positive score, and the most negative score. In addition, it records the largest `|score|` among active keys (softmax weight above 0.01) and the causal row spread (`max − min`) at the peak row.
- **Sink tests.** Across the 60 texts, the script counts how often position 0 receives a head's peak `|score|` or peak positive score. It also records the mean softmax weight on position 0 and on single-token delimiters (`\n`, `.`, `,`, `\r\n`, `\t`), over query positions `1..T−1`.
- **Key-bias decomposition.** Pythia-70m rotates 16 of each head's 64 dimensions (`rotary_pct = 0.25`). RoPE leaves the other 48 dimensions unchanged, so `q_unrot · k_bias_unrot × scale` adds one scalar offset to every key in a query row. The script measures that offset's peak size and the largest causal score left after subtracting it.
- **Move prediction and causal sweeps.** On each text, the script pairs the float32-vs-float64 MLP move of layer `L + 1` with the per-head and layer maxima of layer `L` (`r`, Spearman `ρ`, OLS `R²`, and leave-one-out `R²`). It then runs mixed-precision sweeps in layers 3 and 4, splicing float64 head outputs before `attention.dense` while keeping the other heads in float32.

## Results

### Layers 0 to 2 stay small

Every head in layers 0 to 2 stays below 189 (`L0`: 14–63, `L1`: 27–81, `L2`: 35–189). The largest is `L2H6` at `-188.6`, where the unrotated key-bias offset already reaches 171.6 (`||k_bias[16:64]|| = 122.3`). The baseline MLP moves across the 60 texts are `[0.000002, 0.000024, 0.000228, 0.000026, 0.024280, 0.023078]` for layers 0 to 5.

### Per-head peak scores in layers 3 to 5

| Head | Peak signed score | Key pos & token | Softmax weight | Active peak score | Row spread (med / max) | Bias offset max | Remainder max | `PROBE_TEXT` score |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L3H0 | +42,995 | 29 `\n` | 0.5305 | +42,995 | 28.6 / 43.0 | 42,763 | 233 | +28,226 |
| L3H1 | +32,870 | 29 `\n` | 0.9130 | +32,870 | 33.6 / 45.9 | 32,687 | 183 | +16,378 |
| L3H2 | +79 | 552 `(` | 0.5489 | +79 | 16.2 / 42.3 | 51 | 35 | +44 |
| L3H3 | -348 | 77 ` general` | 0.0001 | -344 | 10.3 / 14.2 | 348 | 16 | -254 |
| L3H4 | +43 | 10 `\n` | 0.7143 | +43 | 19.8 / 54.9 | 35 | 46 | +31 |
| L3H5 | +76,664 | 29 `\n` | 0.9660 | +76,664 | 40.9 / 57.9 | 76,049 | 615 | +42,719 |
| L3H6 | +43,767 | 29 `\n` | 0.9641 | +43,767 | 40.2 / 55.1 | 43,539 | 227 | +22,954 |
| L3H7 | +392 | 370 `        ` | 0.3356 | +392 | 18.0 / 28.3 | 383 | 33 | +117 |
| L4H0 | -101,664 | 74 `-` | 0.0000 | -101,607 | 51.8 / 85.7 | 100,539 | 1,128 | -55,168 |
| L4H1 | -83,599 | 488 `k` | 0.0000 | -83,533 | 45.1 / 78.6 | 81,789 | 1,810 | -82,447 |
| L4H2 | -135,838 | 34 `\r\n` | 0.0000 | -135,762 | 58.9 / 85.9 | 132,459 | 3,380 | -98,166 |
| L4H3 | -172,631 | 88 ` an` | 0.0000 | -172,480 | 118.6 / 170.4 | 170,409 | 2,223 | -152,324 |
| L4H4 | -122,919 | 24 ` this` | 0.0000 | -122,834 | 66.3 / 98.6 | 121,437 | 1,482 | -96,706 |
| L4H5 | -77,828 | 321 `touch` | 0.0000 | -77,719 | 91.0 / 127.2 | 76,581 | 1,249 | -61,340 |
| L4H6 | -138,083 | 117 ` specific` | 0.0000 | -137,988 | 81.9 / 119.8 | 136,954 | 1,130 | -100,644 |
| L4H7 | -136,133 | 34 `\r\n` | 0.0000 | -136,067 | 71.0 / 101.8 | 134,300 | 1,832 | -112,043 |
| L5H0 | -172,921 | 4 ` taking` | 0.0000 | -172,842 | 77.3 / 124.6 | 172,697 | 239 | +89,946 |
| L5H1 | -173,293 | 44 ` both` | 0.0000 | -173,129 | 132.1 / 269.2 | 172,894 | 408 | +94,513 |
| L5H2 | +168,376 | 1 `\n` | 0.9997 | +168,376 | 162.7 / 289.8 | 168,111 | 405 | +128,217 |
| L5H3 | -194,924 | 38 ` poverty` | 0.0000 | -194,669 | 212.9 / 320.2 | 194,517 | 523 | -157,868 |
| L5H4 | -149,731 | 22 ` waiting` | 0.0000 | -149,575 | 176.1 / 277.0 | 149,516 | 398 | -125,687 |
| L5H5 | +194,853 | 7 `\n` | 1.0000 | +194,853 | 79.2 / 150.3 | 194,618 | 339 | +103,395 |
| L5H6 | -147,596 | 172 ` qualities` | 0.0000 | -147,320 | 244.9 / 368.8 | 147,226 | 481 | -128,675 |
| L5H7 | +168,449 | 674 `",` | 1.0000 | +168,449 | 197.8 / 297.2 | 167,900 | 548 | +174,644 |

- **Not a small subset of heads.** Layer 3 splits cleanly into 4 giant-score heads (`L3H0`, `L3H1`, `L3H5`, `L3H6`, at 32,870 to 76,664) and 4 ordinary heads (`L3H2`, `L3H3`, `L3H4`, `L3H7`, at 43 to 392). Layers 4 and 5 have no ordinary heads left. Every head in layer 4 reaches 77,828 to 172,631, and every head in layer 5 reaches 147,596 to 194,924.
- **Unrotated key biases explain 97.5% to 99.9% of every giant score.** In the 20 giant-score heads, `||k_bias[16:64]||` is 236.9 to 410.0, while `||k_bias[0:16]||` stays at 1.3 to 3.9 (except `L5H1` at 27.8 and `L5H7` at 36.4). Paired with large query weights (`||W_Q|| = 23.6–82.5`), `q_unrot · k_bias_unrot × scale` shifts every causal key in a query row by up to ±194,618. The key-dependent spread across the whole peak row is only 29 to 58 in layer 3. It is 45 to 170 in layer 4, and 77 to 369 in layer 5.
- **Why exact softmax ignores the offset while float32 does not.** Adding one constant to every key in a query row cancels out in exact softmax. In float32, values near ±170,000 sit 0.0156 apart, so rounding perturbs the differences between active keys and moves the softmax weights. That explains layer 4: every head has active keys (weight above 0.01, up to 0.994) at `-77,719` to `-172,480`. Its largest `|score|` has weight 0.0000, yet the active keys sit right beside it.

### Attention-sink tests

| Layer | Giant-score heads | Position-0 peak count (of 60) | Position-0 mean weight | Delimiter mean weight | Top peak `+score` tokens (of 60) |
| --- | --- | --- | --- | --- | --- |
| L3 | H0, H1, H5, H6 | 0–7 | 0.109–0.166 | 0.444–0.695 | `\n` (22–34), `.` (12–17) |
| L4 | H0–H7 (all 8) | 0–1 | 0.047–0.158 | 0.318–0.616 | `\n` (4–13), `.` (4–17), L4H7 varied |
| L5 | H0–H7 (all 8) | 0–1 | 0.002–0.066 | 0.146–0.601 | `\n` (15–35), `.` (6–17) for H0–H6, L5H7 varied |

- **Not position-0 sinks.** Position 0 receives the peak `|score|` in at most 7 of 60 texts (`L3H0`), and 0 or 1 of 60 texts in every other giant-score head. Mean attention weight on position 0 stays between 0.002 and 0.166.
- **Why receiving tokens split between delimiters and random words.** Because the giant offset is constant across keys, the sign of `q_unrot · k_bias_unrot` decides which end of the row wins `argmax |score|`. When the offset is positive (`L3H0`, `L3H1`, `L3H5`, `L3H6`, `L5H2`, `L5H5`, `L5H7`), the winning key is the row maximum. In layer 3, that key is usually `\n` or `.` (34 to 51 of 60 peaks), and delimiters carry 44% to 70% of mean attention weight. When the offset is negative (all 8 layer-4 heads and 5 of 8 layer-5 heads), the winning key is the row minimum. That key carries weight 0.0000 and lands on varied content tokens (`-`, `k`, ` an`, ` this`, `touch`, ` specific`, ` taking`, ` both`, ` poverty`, ` waiting`, ` qualities`).

### Per-head vs layer-maximum prediction of the next MLP's float32 move

| Transition | Predictor | Pearson `r` | Spearman `ρ` | OLS `R²` | LOO `R²` |
| --- | --- | --- | --- | --- | --- |
| L3 → L4 MLP | Layer 3 max (= `L3H5` on all 60 texts) | 0.349 | 0.426 | 0.122 | 0.068 |
| L3 → L4 MLP | Best single large head (`L3H5`) | 0.349 | 0.426 | 0.122 | 0.068 |
| L3 → L4 MLP | 4 large L3 heads (H0, H1, H5, H6) | — | — | 0.256 | 0.127 |
| L3 → L4 MLP | All 8 L3 heads | — | — | 0.404 | 0.166 |
| L4 → L5 MLP | Layer 4 max | 0.417 | 0.387 | 0.174 | 0.095 |
| L4 → L5 MLP | Best single head (`L4H5`, max 77,828) | 0.567 | 0.610 | 0.321 | 0.270 |
| L4 → L5 MLP | All 8 L4 heads | — | — | 0.484 | 0.240 |

Across the 60 texts, per-head maxima predict more text-to-text variance than the single layer maximum. In layer 3, `L3H5` is the layer maximum on every text. Fitting all 4 large heads doubles leave-one-out `R²` from 0.068 to 0.127, and all 8 heads reach 0.166. In layer 4, `L4H5` alone (the smallest peak of layer 4 at 77,828) beats the layer maximum (`R² = 0.321`, LOO `0.270`, vs `0.174` and `0.095`). All 8 layer-4 heads together reach `R² = 0.484` (LOO `0.240`).

### Causal per-head float64 sweeps

| Configuration (heads computed in float64) | L4 MLP move | L5 MLP move |
| --- | --- | --- |
| Baseline (all float32) | 0.024280 | 0.023078 |
| L3 all 8 heads | 0.000090 | 0.011159 |
| L3 4 large heads (H0, H1, H5, H6) | 0.000093 | 0.011881 |
| L3 4 small heads (H2, H3, H4, H7) | 0.024287 | 0.023072 |
| L3 only H5 (the layer-max head) | 0.024180 | 0.022622 |
| L3 all except H0 (solo H0 in float32) | 0.011380 | 0.014471 |
| L3 all except H1 (solo H1 in float32) | 0.025039 | 0.022791 |
| L3 all except H5 (solo H5 in float32) | 0.008273 | 0.017088 |
| L3 all except H6 (solo H6 in float32) | 0.010775 | 0.012886 |
| L3 all 8 + L4 all 8 heads | 0.000090 | 0.000131 |
| L3 all 8 + L4 all except H0 (solo L4H0) | 0.000090 | 0.011489 |
| L3 all 8 + L4 all except H1 (solo L4H1) | 0.000090 | 0.007253 |
| L3 all 8 + L4 all except H2 (solo L4H2) | 0.000090 | 0.008555 |
| L3 all 8 + L4 all except H3 (solo L4H3) | 0.000090 | 0.009227 |
| L3 all 8 + L4 all except H4 (solo L4H4) | 0.000090 | 0.010343 |
| L3 all 8 + L4 all except H5 (solo L4H5) | 0.000090 | 0.006249 |
| L3 all 8 + L4 all except H6 (solo L4H6) | 0.000090 | 0.008444 |
| L3 all 8 + L4 all except H7 (solo L4H7) | 0.000090 | 0.006128 |

- **In layer 3, all 4 large-score heads cause the L4 move, and the 4 small heads cause none.** Putting `L3H0`, `L3H1`, `L3H5` and `L3H6` in float64 drops L4's move 260 times, from 0.02428 to 0.000093, matching all 8 heads (0.000090). Putting the 4 small heads in float64 leaves the move unchanged (0.02429). Putting only `L3H5` in float64 also leaves L4 unchanged (0.02418).
- **Score rank does not equal move rank.** Leaving only `L3H1` in float32 moves L4 by 0.02504, three times more than `L3H5` alone (0.00827). Yet `L3H1`'s peak score (32,870) is less than half of `L3H5`'s (76,664). In layer 4, every head moves L5 by 0.0061 to 0.0115 on its own. `L4H0` (0.01149, score 101,664) and `L4H4` (0.01034, score 122,919) both lead `L4H3` (0.00923, score 172,631).

## What this adds to #8595's rule

Per-head maxima add nothing practical to #8595's floor rule (`1.5 × S × 2⁻²⁴` on `PROBE_TEXT`). Keep the layer maximum:

- **Not localized to a few heads.** All 4 giant-score heads in layer 3 and all 8 heads in layer 4 drive large MLP moves on their own. Computing the floor from 1 or 2 named sink heads would miss the other causal heads.
- **Layer max already tracks every causal head within 2.3 times.** Within each layer, every causal head shares the same unrotated key-bias mechanism (32.9k–76.7k in L3, 77.8k–172.6k in L4, 147.6k–194.9k in L5).
- **Per-head maxima alone cannot beat the layer maximum as a simple bound.** `L3H1` moves L4 three times more than `L3H5` at half the score. A tighter per-head rule would need per-head output or value sensitivity weights, not just per-head score maxima.
- **`PROBE_TEXT` still works, for a better reason.** [`float32-floor-fit.md`](float32-floor-fit.md) wrote that a short probe text finds most large scores because they come at the first tokens (attention sinks). For Pythia-70m, `q_unrot · k_bias_unrot` fires on every text. That triggers all 20 giant-score heads on `PROBE_TEXT` (16k–43k in L3, 55k–152k in L4, 90k–175k in L5).
- **Screening new models.** A model with unrotated key biases (like GPT-NeoX) can develop giant constant offsets without any position-0 attention sinks. Checking `||k_bias_unrot|| × ||W_Q||` flags this mechanism directly from weights, while #8595's SDPA probe catches giant scores from any cause.

## Limits

- One model (`EleutherAI/pythia-70m`), 60 texts, and one CPU. [`qwen-attention-sinks.md`](qwen-attention-sinks.md) does the per-head breakdown for Qwen2.5-1.5B, which reached 24,270 in layer 0 in `float32-floor-fit.md` (#9648). It finds the same constant key-bias offset, in RoPE pairs that barely turn.
- The causal sweeps measure the all-neuron maximum move across 60 texts, not individual neuron records.
- Mixed-precision head splicing keeps `attention.dense` in float32. `pythia-float32-sensitivity.md` already showed that `attention.dense` in float64 does not change the move, and splicing all 8 heads matches full-attention float64 (`0.000090` at L4, `0.000131` at L5).
