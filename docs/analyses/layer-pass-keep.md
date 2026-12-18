# Layer pass rate against keeps under fine-tuning

Do the layers of Qwen2.5-0.5B with a higher pass rate keep more of their explanations when the model is fine-tuned (#7340)? The question comes from Lehman and Stanley (2026), reviewed in [`unified-factored-representations.md`](../literature/unified-factored-representations.md). They find that networks with unified, factored representations forget less. If a high pass rate marks a more factored layer, the layers with a higher pass rate should keep more. That step from their networks to our layers is ours, not theirs. Numbers: `layer-pass-keep.jsonl`, from `scripts/layer_pass_keep.py`. Run 2026-12-19, on stored data only. No model ran and no fine-tune ran.

**Answer: no.** Across the 24 layers, no outcome shows a rank correlation between the pass rate and the keep share. Every 95% interval includes 0, and the smallest permutation p-value of the 54 tests is 0.25. Holding the token-set label fixed does not change this. The relation that `papers/sequential-tuning/` Table 3 hints at does not hold layer by layer.

## Method

- **Pass rate of a layer.** The `layer` rows of [`registry-stats.jsonl`](registry-stats.jsonl), 862 audited units in all, 22 to 53 for each layer. The main measure is the *first reading*: the share of a layer's units whose first hypothesis was VERIFIED. The second measure is the *standing* share: the units whose current explanation is VERIFIED.
- **Keep share of a layer.** The share of the layer's VERIFIED poles whose explanation still passes its own test prompts after the fine-tune. There are 10 outcomes:
  - `instruct` and `instruct_chat`: the 311 poles of [`papers/fisher-keep/`](../../papers/fisher-keep/README.md), read on Qwen2.5-0.5B-Instruct, as plain text and inside the chat template.
  - `instruct_stage0`: the 362 poles of [`papers/sequential-tuning/`](../../papers/sequential-tuning/README.md), read on the instruct model before its narrow stages.
  - `base_stage1`–`3` and `instruct_stage1`–`3`: the same poles after each narrow stage (SST-2, XSum, GSM8K) of that paper, on each model. L16/N2071+ fails its own reproduction at base stage 0, so that paper leaves it out, and this analysis does too.
- **Correlation.** The Spearman ρ across the 24 layers. The 95% interval is a percentile bootstrap that resamples the 24 layers, 10,000 times with seed 7340. *p* is two-sided, from 10,000 shuffles of the keep shares across the layers, with the +1 correction. The layer, not the pole, is the unit, because the question is about layers.
- **Token-set covariate.** [`papers/token-set-ceiling/`](../../papers/token-set-ceiling/README.md) labels each of the 362 poles `token-set`, `mixed` or `context`. Its token-set poles are explanations about a list of tokens, which a short fine-tune changes little. They cluster in the first layers (layer 0: 21 of 27). The script controls for them in two ways:
  - `partial`: the partial Spearman correlation, with each layer's token-set share held fixed.
  - `no_token_set`: the keep share over the `context` and `mixed` poles only.
- `instruct-difference` stores a KL per layer, not a keep per pole, so it gives no outcome here.

## Results

**Table 1.** Spearman ρ between the first-reading pass rate and the keep share, across the 24 layers, with its 95% bootstrap interval and *p*.

| Outcome | Poles | No control | Token-set share fixed | Token-set poles out |
| --- | --- | --- | --- | --- |
| `instruct` | 311 | 0.07 [−0.38, 0.48], *p* 0.74 | 0.08 [−0.40, 0.48], *p* 0.73 | 0.09 [−0.37, 0.50], *p* 0.68 |
| `instruct_chat` | 311 | −0.15 [−0.56, 0.28], *p* 0.49 | −0.16 [−0.54, 0.21], *p* 0.45 | −0.15 [−0.57, 0.29], *p* 0.49 |
| `instruct_stage0` | 362 | 0.05 [−0.38, 0.46], *p* 0.82 | 0.04 [−0.41, 0.44], *p* 0.84 | 0.06 [−0.37, 0.46], *p* 0.78 |
| `base_stage1` | 362 | −0.13 [−0.52, 0.31], *p* 0.54 | −0.14 [−0.55, 0.31], *p* 0.52 | −0.01 [−0.42, 0.41], *p* 0.97 |
| `base_stage2` | 362 | −0.01 [−0.40, 0.38], *p* 0.95 | −0.02 [−0.41, 0.36], *p* 0.93 | −0.05 [−0.44, 0.35], *p* 0.80 |
| `base_stage3` | 362 | 0.09 [−0.33, 0.47], *p* 0.68 | 0.08 [−0.35, 0.47], *p* 0.70 | 0.04 [−0.37, 0.43], *p* 0.87 |
| `instruct_stage1` | 362 | 0.24 [−0.17, 0.62], *p* 0.25 | 0.25 [−0.20, 0.62], *p* 0.25 | 0.22 [−0.21, 0.59], *p* 0.31 |
| `instruct_stage2` | 362 | 0.09 [−0.31, 0.48], *p* 0.66 | 0.09 [−0.33, 0.48], *p* 0.67 | −0.01 [−0.40, 0.39], *p* 0.96 |
| `instruct_stage3` | 362 | −0.17 [−0.57, 0.26], *p* 0.43 | −0.19 [−0.60, 0.24], *p* 0.37 | −0.24 [−0.62, 0.19], *p* 0.25 |

The standing share gives the same picture: ρ lies between −0.20 and 0.23, and no *p* is below 0.26. Its rows are in the JSONL file. The signs change from one outcome to the next, so the outcomes do not share a weak trend that the intervals hide.

**Table 2.** The thirds of the layers. Pass rates from the registry, and keeps after the last narrow stage on the base model.

| Layers | Units | First reading | Standing | Poles | Keeps after stage 3 |
| --- | --- | --- | --- | --- | --- |
| 0–7 | 270 | 0.36 | 0.42 | 133 | 115 (86%) |
| 8–15 | 297 | 0.28 | 0.33 | 101 | 57 (56%) |
| 16–23 | 295 | 0.31 | 0.39 | 128 | 95 (74%) |

By thirds, the order agrees with the hypothesis: the middle third has the lowest pass rate and keeps the fewest. That is the hint from `papers/sequential-tuning/`. (That paper's Table 3 counts passing poles, 133, 101 and 128. This table adds the pass rate, which has the same order.) Layer by layer, the agreement goes away. Layers 8 and 9 lose the most after stage 3: 3 of 12 and 7 of 14 keep. But their first-reading pass rates, 0.32 and 0.32, are near the median of 0.30. Layer 22 has the highest pass rate (0.52) and keeps 12 of 17, below the last third's share. So the dip in the middle is a dip in keeps that the pass rate does not track.

## Limitations

- **Few poles per layer.** A layer has 8 to 27 poles in the keep outcomes, so each keep share has a wide binomial interval. A layer-level ρ of about 0.4 or more would have shown. A smaller relation could hide in this noise. The bootstrap resamples layers, so it carries the layer-to-layer spread, but not the binomial noise inside a layer.
- **The pass rate is a weak proxy for factoring.** It also moves with the proposer, the corpus and the explaining model (`papers/native-neurons-clean/`). Lehman and Stanley's networks are built or evolved, not trained, and are judged by CLIP distance. A null here does not test their claim. It only says that our pass rate does not predict our keeps.
- **One model.** Qwen2.5-0.5B is the only model with stored keeps under fine-tuning.
- **Shared selection.** The keep outcomes read only VERIFIED poles, which the pass rate counts. A layer's pass rate and its pool of keep poles are not independent.

## Reproduce

```bash
uv run python scripts/layer_pass_keep.py            # writes layer-pass-keep.jsonl
uv run python scripts/layer_pass_keep.py --check    # fails if the file is stale
```

`layer-pass-keep.jsonl` holds a `summary` row, one `layer` row for each outcome and layer, and one `test` row for each pass-rate measure, outcome and control.
