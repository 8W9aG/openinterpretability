# Why Pythia-70m's activations are sensitive to float32 rounding

Run on 2026-12-03 for #4749, with `scripts/float32_sensitivity.py`. The rows are in `pythia-float32-sensitivity.jsonl`. [`neuron-float32-floor.md`](neuron-float32-floor.md) found that float32 rounding moves Pythia-70m's neuron activations by up to 0.005, and GPT-2's by less than 0.00001. It named one possible cause, large activations in the residual stream, and did not test it. This page tests that cause and finds another one.

**Result.** The cause is Pythia-70m's very large attention scores, not large activations in its residual stream. In layers 3–5, the scaled scores `q·k × scale` reach 75,000 to 199,000. GPT-2's stay below 281. Near 199,000, float32 numbers are 0.016 apart, so the softmax weights move by about 1%. Attention in float64 removes 99.5% of the move. Zeroing the largest residual dimensions removes none of it. GPT-2's residual activations are 17 times larger than Pythia-70m's, and its neurons move less.

## Method

- **Texts.** 60 of the 14,647 unique top-example texts of the Pythia-70m neuron records, evenly spaced in sorted order. Both models read the same texts.
- **Precision.** Each text runs on the CPU (Apple M1 Max) in float32 and in float64. The float64 run is the reference.
- **Move.** The largest |float32 − float64| of each layer's MLP activations, over every neuron, token and text. A record measures one neuron, so this is larger than the numbers of `neuron-float32-floor.jsonl`.
- **Massive activations.** At each layer's input, the largest residual norm, and each token's share of its norm in its 1, 2 and 4 largest dimensions.
- **Attention scores.** Each layer's largest |`q·k × scale`| over the scores that the causal mask keeps.
- **One component in float64.** The model runs in float32, except for one component in float64 in every layer. The component whose float64 run removes the move is where the rounding enters. "Attention core" is the attention in float64 with its QKV and output projections kept in float32.
- **Zeroed dimensions.** The issue's second test. The `k` dimensions with the largest mean |value| are set to 0 before the MLP's layer norm, in both precisions.
- **Load.** The machine ran other jobs (load average about 40), so the sample is small. A move is a maximum over 60 texts, and it varies by up to 2 times between configurations that should not change it. Only a change of 10 times or more counts here.

## Results

### Per layer

| Model, layer | Largest attention score | Largest residual norm | Top-4 share (mean) | MLP move | Record move (`neuron-float32-floor`) |
| --- | --- | --- | --- | --- | --- |
| Pythia-70m L0 | 62 | 0.75 | 0.39 | 0.000004 | 0.000002 |
| Pythia-70m L1 | 88 | 13 | 0.60 | 0.000076 | 0.000016 |
| Pythia-70m L2 | 221 | 36 | 0.58 | 0.0011 | 0.000025 |
| Pythia-70m L3 | 75,095 | 182 | 0.52 | 0.000067 | 0.000029 |
| Pythia-70m L4 | 168,990 | 179 | 0.47 | 0.020 | 0.0015 |
| Pythia-70m L5 | 198,963 | 108 | 0.55 | 0.026 | 0.0039 |
| GPT-2 L0–L10 | 28–281 | 11–3,165 | 0.41–0.69 | 0.000024–0.00021 | 0.0000 |
| GPT-2 L11 | 46 | 3,167 | 0.72 | 0.0014 | 0.0000 |

- **The move starts after the first layer with large scores.** In Pythia-70m's parallel block, the MLP of layer L reads the layer's input. So it sees the attention of layers 0 to L − 1 only. Layer 3's MLP sees scores of at most 221, and moves by 0.00007. Layer 4's MLP sees layer 3's scores of 75,000, and moves by 0.020, 300 times more. The records of `neuron-float32-floor.jsonl` show the same step from layer 3 to layer 4.
- **Massive activations don't follow the move.** Pythia-70m's residual norm is about the same at layers 3 and 4 (182 and 179), but the move grows 300 times. GPT-2's residual norm is 17 times larger than Pythia-70m's, and its top-4 share is higher. Yet in layers 0–10, GPT-2's MLP move is about 100 to 1,000 times smaller than Pythia-70m's in layers 4–5.
- **Pythia-70m L2 is an exception.** Its MLP move of 0.0011 comes from layer 0 (layer 0 in float64 removes it). It is in no record: the records in layer 2 move by at most 0.000025.

### One component in float64 (Pythia-70m)

| Component in float64 | MLP move, L4 | MLP move, L5 |
| --- | --- | --- |
| none (all float32) | 0.020 | 0.026 |
| embedding | 0.020 | 0.026 |
| rotary frequencies | 0.020 | 0.026 |
| attention layer norm | 0.023 | 0.024 |
| MLP layer norm | 0.026 | 0.023 |
| MLP input projection | 0.019 | 0.026 |
| MLP | 0.023 | 0.023 |
| attention QKV projection | 0.028 | 0.020 |
| attention output projection | 0.024 | 0.026 |
| attention core (rotation, scores, softmax, sum) | 0.011 | 0.013 |
| **attention** | **0.000054** | **0.00012** |
| layer 3 only | 0.00020 | 0.020 |

- **Attention holds the cause.** With attention in float64, the move falls 370 times at layer 4 and 220 times at layer 5. No other component changes it by more than the spread.
- **Neither part of attention is enough alone.** The core in float64 halves the move. The QKV projection in float64 doesn't change it. A score of 199,000 is the product of a large query and a large key. A float32 rounding of either one moves the score by about 199,000 × 2⁻²⁴ ≈ 0.012. So the projections and the score product each add rounding of the same size.
- **Layer 3 alone fixes layer 4.** With layer 3 in float64, layer 4's move falls to 0.0002. Layer 5's stays, because layer 4's own scores (169,000) feed it.

### Zeroed dimensions

| Dimensions zeroed | Pythia-70m L4 | Pythia-70m L5 | GPT-2 L11 |
| --- | --- | --- | --- |
| none | 0.020 | 0.026 | 0.0014 |
| 1 largest | 0.016 | 0.039 | 0.00049 |
| 2 largest | 0.024 | 0.019 | 0.00044 |
| 4 largest | 0.016 | 0.014 | 0.0010 |

Zeroing the largest dimensions before the MLP leaves Pythia-70m's move within the spread. The issue's test therefore rules out massive activations at the MLP's input as the cause. Pythia-70m's largest dimension is 156 in layers 1–5. GPT-2's is 447 in layers 2–10.

## What this means for the floor

When this page was written, `[tool.openinterpretability.reproduce_floor]` set Pythia-70m's floor from one CPU's measurement. These results suggest a floor computed from the model: the largest attention score that a layer's MLP sees, times 2⁻²⁴, times a constant. Layer 5's MLP sees layer 4's scores of up to 169,000, and 169,000 × 2⁻²⁴ ≈ 0.010. Its all-neuron move is 0.026, and its largest record move is 0.0039. For GPT-2, 281 × 2⁻²⁴ ≈ 0.000017. One model with large scores and one without them can't set the constant. #8595 tested the rule on four models, and `reproduce` now computes the floor with a constant of 1.5 ([`float32-floor-fit.md`](float32-floor-fit.md)).

## Limits

- 60 texts, one CPU, and one run of each configuration. The largest move varies by up to 2 times between configurations that should not change it. The conclusions use only changes of 10 times or more.
- The move is over every neuron. A record follows one neuron, and moves 5 to 50 times less.
- The page says where the rounding enters, not why Pythia-70m's scores are so large. [`pythia-attention-sinks.md`](pythia-attention-sinks.md) checks every head in layers 3–5 (#8707). Twenty of 24 heads carry giant scores from unrotated key biases, not position-0 sinks.
- GPT-2 ran without the per-component sweep, as a control for the size of the scores and of the residual stream.
