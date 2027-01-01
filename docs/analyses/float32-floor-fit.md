# A float32 floor computed from the attention scores

Run on 2026-12-04 for #8595, with `scripts/float32_sensitivity.py`, `scripts/neuron_float32_floor.py` and `scripts/float32_floor_fit.py`. The rows are in `float32-floor-fit.jsonl` (scores and all-neuron moves), `float32-floor-records.jsonl` (record moves) and `float32-floor-probe.jsonl` (the computed floors). [`pythia-float32-sensitivity.md`](pythia-float32-sensitivity.md) found that float32 rounding of Pythia-70m's very large attention scores moves its neurons (#4749). It proposed a floor computed from those scores. This page tests that rule on four models.

**Result.** The rule holds on Pythia-70m, GPT-2, Qwen2.5-0.5B and Qwen2.5-1.5B. On every sampled record, the part of the float32 move that `0.001 × scale` doesn't allow (the excess) is at most 0.56 × S × 2⁻²⁴. S is the largest attention score that the layer's MLP sees. `reproduce` now computes each layer's floor as 1.5 × S × 2⁻²⁴, with S measured on a fixed probe text, and `[tool.openinterpretability.reproduce_floor]` is gone.

## The rule

A float32 number near S is rounded by up to about S × 2⁻²⁴. When a model's attention scores are large, that rounding moves the softmax, and then every neuron after it. So the floor of layer L is `c × S_L × 2⁻²⁴`.

- **S_L** is the largest |`q·k × scale`| over the causal scores that layer L's MLP sees. In a sequential block (GPT-2, Qwen2.5), the MLP sees the attention of layers 0 to L. In a parallel block (Pythia, `use_parallel_residual`), it sees layers 0 to L − 1 only, and layer 0's MLP sees none.
- **The excess** is what the floor must cover. `DEFAULT_TOLERANCE` already allows `0.001 × scale + 0.01 × |recorded|`. The fit takes off the `0.001 × scale` part, and never goes below 0.
- **The move** of a record is the larger of `float32_vs_float64` and `one_vs_default_threads` (`neuron-float32-floor.md`). `remeasured_vs_recorded` is left out: a record made in a 16-bit dtype or on another device moves for other reasons.

## Method

- **Scores and all-neuron moves.** `scripts/float32_sensitivity.py` on 60 record texts of each model, on this CPU, in float32 and float64. Qwen2.5-1.5B ran with `--no-zeroed`, and Qwen2.5-0.5B with zeroed dimensions k = 1, 2 only: those rows found the cause for Pythia, and the fit doesn't need them.
- **Records.** `scripts/neuron_float32_floor.py --per-layer`. Each record takes up to 20 minutes on this CPU, so the sample is per layer. Pythia-70m and GPT-2 have 3 records for each layer and pole. Qwen2.5-0.5B has 1 record for each of 16 layers (L0–2, L10–22). Qwen2.5-1.5B has 8 records (L0, L1, L2, L5, L10, L15, L20, L27).
- **The probe.** `reproduce` can't read 60 texts for each record. `harness.runtime.float32_floor` reads the scores on one fixed text, `"The quick brown fox jumps over the lazy dog. "` 8 times, through `scaled_dot_product_attention`. The largest scores come at the first tokens (attention sinks), so a short text finds most of them.

## Results

### Scores

| Model | S of each layer's MLP (60 texts) | S on the probe text | Probe / texts |
| --- | --- | --- | --- |
| Pythia-70m | 0, 62, 81, 191, 74,030, 172,631 | 0, 36, 47, 100, 42,719, 152,323 | 0.52–0.88 |
| GPT-2 | 28–141 | up to 94 | 0.67 |
| Qwen2.5-0.5B | 1,728 (L0–7), 2,068 (L8–23) | 1,627, 1,664 | 0.80–0.94 |
| Qwen2.5-1.5B | 24,270 at every layer | 23,375 at every layer | 0.96 |

Qwen2.5-1.5B's largest score is in layer 0, so every MLP of the model sees it.

### The fit

| Model | Layers sampled | Largest ratio move / (S × 2⁻²⁴) | Largest excess ratio | Largest excess | Computed floor (largest) | Uncovered layers |
| --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | 6 | 1.63 (L1) | 0.56 (L5) | 0.0057 (L5) | 0.0136 (L5) | 0 |
| GPT-2 | 12 | 1.22 (L1) | 0 | 0 | 0.0000084 | 0 |
| Qwen2.5-0.5B | 16 | 1.05 (L21) | 0 | 0 | 0.00015 | 0 |
| Qwen2.5-1.5B | 8 | 0.12 (L2) | 0 | 0 | 0.0021 | 0 |

The ratio of the whole move reaches 1.63, but only where the moves are about 0.000001 and `0.001 × scale` covers them. Only Pythia-70m's layers 4 and 5 have an excess. Its layer 5 has the largest: 0.0057, or 0.56 × S × 2⁻²⁴.

Qwen2.5-1.5B's all-neuron moves (every neuron, not one record) are up to 0.0093 (L1), and its records move by at most 0.00018 (L2). `0.001 × scale` covers each of them, and the floor of 0.0021 adds a margin of more than 10 times.

### The check on every record

With the computed floors, all 147 sampled records pass. Of the 283 rows of `neuron-float32-floor.jsonl`, the same 2 GPT-2 records fail as before (`neuron-float32-floor.md`, *Limits*): L3/N2838, recorded on MPS, and L11/N1071, recorded under another rule.

## The constant

The floor must cover the excess with S measured on the probe. The probe finds 0.52 to 0.96 of the S over the texts, and 0.58 to 0.96 at the layers that have an excess. So a floor of c × S_probe × 2⁻²⁴ covers an excess of 0.56 × S × 2⁻²⁴ when c ≥ 0.56 / 0.58 ≈ 0.97. The constant also must not let a real edit pass.

| c | Pythia-70m L5 floor | Tolerance at a negative pole's peak (0.17, scale 0.3) | A 10% edit (0.017) |
| --- | --- | --- | --- |
| 1 | 0.0091 | 0.0111 | fails |
| 1.5 | 0.0136 | 0.0156 | fails |
| 2 | 0.0182 | 0.0202 | passes |

**c = 1.5.** It is at least 1.5 times the largest excess measured, and a 10% edit of a negative pole's peak still fails on Pythia-70m's layer 5. Layers with small scores get a floor near 0, so they keep the tolerance they had. Pythia-70m's layers 0–3 get a floor of at most 0.000009, not the old 0.01. No record of those layers has an excess.

## Limits

- One CPU. Another CPU or a GPU can round differently. The rule's unit is the size of one float32 rounding, so it should carry over, but this run didn't test another device.
- A sample of records, not every record. The largest excess comes from a few heads with very large scores, and the all-neuron moves bound every neuron of a layer.
- The probe reads scores only through `scaled_dot_product_attention`. A model loaded with eager attention raises `ArchitectureNotSupportedError` in `reproduce`. The configured models load with SDPA.
- Four models. A model whose float32 move doesn't come from its attention scores (a very large residual stream, for example) would need another term.
