# Which Qwen2.5-1.5B attention heads carry scores of 24,270, and why

Run on 2026-12-10 for #9648, with `scripts/qwen_attention_sinks.py` and `scripts/qwen_attention_sinks_stats.py`. The rows are in `qwen-attention-sinks.jsonl`. [`float32-floor-fit.md`](float32-floor-fit.md) found that `Qwen/Qwen2.5-1.5B` reaches scaled attention scores of 24,270 in layer 0, so every MLP of the model sees them. [`pythia-attention-sinks.md`](pythia-attention-sinks.md) found that Pythia-70m's giant scores come from an unrotated key bias, not from attention sinks. Its *Limits* section left Qwen2.5-1.5B open.

**Result.** Qwen2.5-1.5B has the same constant-offset mechanism as Pythia-70m. It has no position-0 sink in layer 0. In 8 of the 12 heads of layer 0, the peak score is 1,998 to 24,270. In each of them, the key-bias offset `q · R_j b_k` is 99.2% to 99.8% of the peak. The key biases of layer 0 are very large (`||b_k|| = 821` and 736 for the 2 key heads). 99.96% of their squared norm sits in the 16 RoPE pairs that turn by less than 0.1 rad over the longest text. Thus full RoPE leaves them almost unrotated, as Pythia's 48 unrotated dimensions are. The offset changes by at most 106 along a peak row of 24,162. No head of layer 0 or 1 is a position-0 sink. Position 0 gets at most 1.6% (layer 0) and 3.0% (layer 1) of the mean attention weight. From layer 2 on, position 0 is a real sink (mean weight up to 0.92). But the scores of those layers stay below 250. The one exception is `L15H7` at 1,511, which has the same key-bias mechanism.

## Method

- **Texts.** 60 of the 6,479 unique top-example texts of the Qwen2.5-1.5B neuron records, evenly spaced in sorted order (`every_nth(record_texts("Qwen/Qwen2.5-1.5B"), 60)`), as in `pythia-attention-sinks.md`. The texts have 64 to 2,760 tokens, 38,475 in total. The script also measures `PROBE_TEXT` from `openinterpretability/harness/runtime/float32_floor.py`.
- **Precision.** The model runs in float32 on an RTX 4070 Ti. A 12 GB GPU can't hold the model in float64. A float64 run on the CPU of this loaded machine did not finish in 75 minutes. A `scaled_dot_product_attention` wrapper computes every causal score `q·k × scale` in float64 on the CPU, from the float32 `q` and `k`. The script also runs in float64 on the CPU (`--device cpu`, the default). The float32 scores differ only in their last bits: the largest difference between the sum of the four parts below and the score is 0.0019.
- **Per-head metrics and sink tests.** The same helpers as for Pythia-70m (`pythia_attention_sinks_stats.py`): each head's largest `|score|`, its query and key positions and key token, and its softmax weight. Also the causal row spread (`max − min`) at the peak row and how often position 0 gets the peak. Also the mean softmax weight on position 0 and on single-token delimiters. The script expands the 2 key/value heads to the 12 query heads, as `transformers` does (query head `h` reads key head `h // 6`). A new count, `self_peak_count`, says how often the peak is on the query's own key.
- **Bias parts under full RoPE.** Qwen2.5 rotates all 128 dimensions of a head, so Pythia's unrotated key bias has no direct analogue. Each score is `R_i(W_q x_i + b_q) · R_j(W_k x_j + b_k) × scale`. RoPE is linear, so the score splits exactly into 4 parts: `b_q·b_k` (bias–bias), `b_q·W_k x` (bias–input), `W_q x·b_k` (input–bias) and `W_q x·W_k x` (input–input). Each part keeps its rotation. The key-bias offset is `q · R_j b_k`, the sum of the bias–bias and input–bias parts. If it is the same for every key in a row, it cancels in exact softmax, as in Pythia. The script records the offset's spread along the peak row.
- **Key-bias spectrum.** RoPE turns pair `p` (dimensions `p` and `p + 64`) by `distance × inv_freq[p]`. With `rope_theta = 1,000,000`, the slowest pairs have wavelengths of up to 5 million tokens. For each key head, the script records the share of `||b_k||²` in pairs that turn by less than 0.1 rad over the longest text (2,760 tokens). Over such a pair, the score part changes by at most 0.5%.

## Results

### Layer 0

| Head | Key head | Peak score | Query → key | Weight at peak | Bias–bias | Input–bias | Input–input | Offset share | Offset spread on peak row | Row spread (med / max) | Self-key peaks (of 60) | Position-0 peaks | Position-0 mean weight | `PROBE_TEXT` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| L0H0 | 0 | +2,114 | 7→7 ` of` | 1.0000 | 252 | 1,846 | 16 | 99.2% | 3 | 29 / 38 | 49 | 0 | 0.0143 | +708 |
| L0H1 | 0 | +20,463 | 407→187 ` the` | 0.9747 | 1,201 | 19,159 | 104 | 99.5% | 38 | 207 / 225 | 0 | 0 | 0.0008 | +20,456 |
| L0H2 | 0 | +268 | 286→284 | 0.9734 | 45 | 216 | 7 | 97.2% | 11 | 15 / 25 | 24 | 0 | 0.0049 | +130 |
| L0H3 | 0 | +24,270 | 411→218 ` the` | 0.9999 | 2,468 | 21,680 | 125 | 99.5% | 106 | 256 / 360 | 15 | 0 | 0.0001 | +23,375 |
| L0H4 | 0 | +362 | 218→200 `class` | 0.0555 | 128 | 230 | 2 | 99.1% | 1 | 8 / 16 | 0 | 1 | 0.0156 | +294 |
| L0H5 | 0 | +2,437 | 35→34 `8` | 1.0000 | 186 | 2,244 | 8 | 99.7% | 33 | 54 / 68 | 2 | 0 | 0.0030 | +431 |
| L0H6 | 1 | +4,970 | 18→18 `was` | 1.0000 | −39 | 4,996 | 13 | 99.7% | 38 | 51 / 69 | 32 | 2 | 0.0002 | +3,619 |
| L0H7 | 1 | +1,998 | 554→554 `،` | 0.9988 | 384 | 1,607 | 7 | 99.6% | 16 | 20 / 30 | 60 | 0 | 0.0016 | +864 |
| L0H8 | 1 | +2,056 | 431→430 ` Olymp` | 0.9999 | 166 | 1,886 | 3 | 99.8% | 49 | 48 / 57 | 0 | 0 | 0.0029 | +573 |
| L0H9 | 1 | +134 | 139→137 ` any` | 0.9700 | 43 | 84 | 6 | 95.1% | 13 | 20 / 25 | 1 | 1 | 0.0087 | +83 |
| L0H10 | 1 | +4,445 | 32→31 ` of` | 0.9675 | 443 | 3,972 | 30 | 99.3% | 6 | 43 / 53 | 17 | 0 | 0.0001 | +4,434 |
| L0H11 | 1 | +84 | 455→454 ` Ta` | 0.7189 | 20 | 61 | 2 | 97.0% | 13 | 14 / 18 | 0 | 0 | 0.0067 | +45 |

The bias–input part is at most 3.2 at any peak, so the table leaves it out. Offset share is `(bias–bias + input–bias) / peak score`.

- **Two heads carry the giant scores, and six more pass 1,000.** `L0H3` (24,270) and `L0H1` (20,463) are the two that `float32-floor-fit.md` saw as the layer maximum. Both read key head 0. Six more heads reach 1,998 to 4,970 (`L0H0`, `L0H5`, `L0H6`, `L0H7`, `L0H8`, `L0H10`). The other four stay at 84 to 362.
- **The input–bias part is the offset.** In every head of layer 0, the query's input `W_q x_i` times the key bias `R_j b_k` gives 63% to 101% of the peak (21,680 of 24,270 in `L0H3`). The bias–bias part adds most of the rest (2,468 in `L0H3`). The key-dependent input–input part, which is what the head reads from the text, is at most 125.
- **The offset is constant along the row.** On the peak row of `L0H3`, the offset changes by 106, against a value of about 24,160. In the other heads it changes by 1 to 49. In exact softmax, this offset cancels, as in Pythia-70m. The row's key-dependent spread is 256 in `L0H3` and 207 in `L0H1`, so these heads still attend sharply: the weight at the peak is 0.97 to 1.00.
- **The receiving keys are words, not sinks.** Position 0 gets the peak in at most 2 of 60 texts, and at most 1.6% of the mean weight. Delimiters get 1.8% to 9.6%. The peaks of `L0H1` and `L0H3` fall on ` the` (45 and 42 of 60 texts), and those of `L0H0` and `L0H10` on ` of` (48 and 43 of 60). `L0H7` peaks on its own key in all 60 texts, mostly on `,`.

### Why full RoPE leaves the key bias in place

| Layer | Key head | `‖b_k‖` | Share of `‖b_k‖²` in pairs that turn less than 0.1 rad over 2,760 tokens |
| --- | --- | --- | --- |
| 0 | 0 | 821.2 | 0.9996 |
| 0 | 1 | 736.0 | 0.9996 |
| 15 | 1 | 91.9 | 0.9951 |

With this cut, the 16 slowest of the 64 pairs count as unrotated, and they hold almost all of layer 0's key bias. The slowest pair alone (a wavelength of 5.1 million tokens) holds 24.7% of key head 0's squared norm and 17.7% of key head 1's. Thus `R_j b_k` is almost the same vector at every position of a text, and `q_i · R_j b_k` is almost one number for each query row. This is the full-RoPE form of Pythia-70m's unrotated key bias. Here the model puts the bias in dimensions that RoPE barely turns.

### The other layers

- **Layers 1 to 27 stay below 250, except `L15H7`.** The largest is `L1H5` at 242. `L15H7` reaches 1,511, with an offset share of 97.9% from key head 1 (`‖b_k‖ = 91.9`, 99.5% slow). It peaks on its own key in all 60 texts.
- **Position-0 sinks start at layer 2, with small scores.** The largest per-head mean weight on position 0 is 0.016 in layer 0 and 0.030 in layer 1. From layer 2 to layer 26 it is 0.33 to 0.92. Layer 27 drops to 0.010. Thus Qwen2.5-1.5B has the usual first-token sink, but the sink needs no large score.

## What this means

- **The question of #9648.** Layer 0's large scores share Pythia-70m's constant-offset mechanism. They don't come from attention sinks. The key bias that makes the offset is large (`‖b_k‖ = 821`), and it sits in RoPE pairs that barely turn over a text.
- **Why Qwen2.5-1.5B moves so little in float32.** An offset of 24,000 rounds by about 0.002 in float32, and it adds the same value to each key of a row. The key-dependent spread of those rows is 200 to 360. Rounding of 0.002 hardly changes the softmax of a row with that spread. The offset is about 95 times the row spread in `L0H3`. In Pythia-70m it is about 1,900 times in `L3H5` (76,049 against 41), so the same rounding is a far larger share of the spread. This agrees with `float32-floor-fit.md`, where Qwen2.5-1.5B's records moved by at most 0.12 × S × 2⁻²⁴ and needed no excess.
- **The floor rule.** `reproduce`'s floor (1.5 × S × 2⁻²⁴, with S on `PROBE_TEXT`) counts the offset as if it moved the softmax. For Qwen2.5-1.5B the floor is therefore loose (0.0021, against record moves of at most 0.00018), but it is still small. This page gives no reason to change the rule. A tighter floor would subtract the row-constant offset from S. That needs the key-bias decomposition at each `reproduce`, and the gain would be only on models whose records already pass.
- **Screening new models.** `pythia-attention-sinks.md` proposed `‖k_bias_unrot‖ × ‖W_Q‖` as a check from the weights. For a model with full RoPE, the share of `‖b_k‖²` in slow pairs (`key_bias_spectrum`) gives the unrotated part.

## Limits

- One model, 60 texts, one GPU. The model ran in float32. The statistics ran in float64, and the score parts match the scores within 0.0019.
- No causal test. The page does not put heads in float64 one at a time, as `pythia-attention-sinks.md` did. `float32-floor-fit.md` found no float32 excess on Qwen2.5-1.5B to explain.
- The "slow" cut (0.1 rad over the longest text) is a choice. The offset spreads in the layer 0 table measure the same thing directly, with no cut.
