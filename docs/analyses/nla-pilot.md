# NLA pilot for Qwen2.5-0.5B: reconstruction improves with data, unit readings stay at the null

Run on 2026-12-26 for issue #8917, with `scripts/nla_pilot.py`. The numbers below come from the script's `results.json` and `readings.1.0.json`. These files and the trained LoRA weights are not in git. The explanations are the pilot data of the issue.

## Scale

**This is a reduced-scale pilot. A weak result here is not evidence against NLAs in general.** The paper (Fraser-Taliente, Kantamneni, Ong et al., 2026) trains on 250,000 explanations for each half, then adds reinforcement learning. This pilot differs in these ways:

- **Data.** 15,791 explanations by `claude-sonnet-5-6`, from 1,592 documents. They are the rows of `scripts/nla_datagen.py` that exist. No new API call ran.
- **Split by document.** 178 documents (1,766 rows) are held out. 720 documents (7,142 rows) train the AV. 694 documents (6,883 rows) train the AR. No document is in two sets.
- **LoRA.** Both halves train a rank-64 LoRA update on the frozen base model. They do not train all weights. Another process held 7 GB of the GPU.
- **No RL stage.** Both halves have only the supervised stage. Training is 3 epochs, with a batch of 16 and a learning rate of 2e-4.
- **Exact gradients.** Training uses `exact_attention_grads` (#8777). A first run with the fused kernels gave the same AR results to within 0.03 FVE (0.24, 0.38, 0.45).
- **Layer 16.** The residual after 16 of 24 blocks, at the last token of each prefix.

## Method

- **AR.** The first 16 layers of the model, and a linear head. It reads an explanation and predicts the unit-norm residual. The loss is the squared error.
- **AV.** The full model. A unit-norm vector, scaled to the mean norm of a token embedding, replaces the embedding of one placeholder token. The model writes the explanation. The loss is the next-token loss on the explanation.
- **Fractions.** Each half trains on 25%, 50% and 100% of its documents. Each smaller set is inside the larger one.
- **FVE.** The fraction of variance explained, around the mean of the held-out vectors. A prediction of the mean scores 0.

## Result

**Table 1.** Held-out results, by the share of the training documents.

| Share | AR rows | AR FVE | AV rows | AV loss, true vector | AV loss, shuffled vector |
| --- | --- | --- | --- | --- | --- |
| 25% | 1,727 | 0.23 | 1,798 | 3.53 | 3.70 |
| 50% | 3,448 | 0.38 | 3,580 | 3.40 | 3.63 |
| 100% | 6,883 | 0.45 | 7,142 | 3.28 | 3.61 |

- **More data helps.** The AR's FVE rises with each doubling (0.23, 0.38, 0.45). The AV's gain from the true vector over a shuffled one also rises (0.17, 0.23, 0.33 nats). Neither has levelled off.
- **The AV uses the vector, but little.** With a shuffled vector the loss is 3.61 and with the true vector 3.28 (100% of the data). A reading is mostly a guess from the style of the prompt.
- **The round trip fails.** On 150 held-out rows, the AV writes a reading and the AR (trained on all its documents) reconstructs the vector. The FVE is -6.5 at 100% of the AV, against -7.2 with shuffled vectors. A reading is fluent and detailed, but its content is wrong more often than not. The AR on the gold explanations scores 0.41.

**Table 2.** Readings of 15 Qwen2.5-0.5B poles from layers 0 to 15 (the AV at 100%). For each pole, the AR re-encodes each reading, and the cosine is taken with the pole's signed `w_out`. For the overlap, a reading's content words are counted that the pole's submitted explanation also has.

| Reading of | Cosine with `w_out` | Overlap with the explanation |
| --- | --- | --- |
| `w_out` | 0.001 | |
| random direction of the same norm | 0.017 (with the direction itself) | |
| residual at the pole's top tokens | 0.002 | 0.030 |
| residual at random tokens | -0.011 | 0.027 |

- **At the null.** The reading of `w_out` re-encodes to a direction no closer to `w_out` than the reading of a random direction does to its own. The top-token readings beat the random-token ones in 9 of 15 poles. The mean difference is 0.013, with a standard deviation of 0.037. The sample is small, and the effect is much smaller than the spread between poles.
- **Not scored by a judge.** Detection and fuzzing scores need a judge, and a judge costs tokens. That step waits for the maintainer's decision on #8917.

## What this does not show

The readings sit at the null at this scale, with a LoRA, one layer and no RL. The held-out reconstruction still rises with data. So the pilot cannot say whether 10 to 40 times more data would lift the readings above the null.

## Doubling run with Claude Haiku 5.5

Run on 2026-12-27 for issue #8917 after the maintainer approved option 1 (a 200-passage check with `claude-haiku-5-5`, then a doubling). The numbers below come from `pilot-2x/results.json` and `pilot-2x/readings.1.0.json`. Those files, the new explanations and the trained LoRA weights are not in git.

### Haiku 200-passage check

We ran `anthropic/claude-haiku-5-5` on 200 rows from `av.explained.jsonl` that `claude-sonnet-5-6` already explained. By default, `claude-haiku-5-5` enabled thinking and spent 435 of 450 `max_tokens` on hidden reasoning tokens. Setting `reasoning_effort="none"` fixed this (`scripts/nla_datagen.py` now sets it for `anthropic` by default).

- **Format and cost.** Haiku kept 198 of 200 replies (99.0%, 0 failed) for $0.0468 ($0.000234 per call, 1,049 input and 258 output tokens on average).
- **Length and style.** Haiku averaged 2.93 features and 111.5 words (156.4 Qwen tokens, max 227), against Sonnet's 3.01 features and 71.6 words (118.1 Qwen tokens, max 163). Because 200 tokens cut off the end of long Haiku replies, we raised `MAX_EXPLANATION_TOKENS` from 200 to 256.
- **Accuracy.** Haiku named the last word of the prefix in 94.9% of kept replies, against 98.5% for Sonnet. Content-word overlap with Sonnet averaged 0.366. On 106 rows outside the pilot AR's training set, the Sonnet-trained AR scored 0.279 FVE on Haiku explanations at `max_length=350`, against 0.444 on Sonnet. Truncating at 200 tokens dropped Haiku FVE to 0.186.

### Doubled data and split

We ran 16,200 Haiku calls on the disjoint `ar.positions.jsonl` rows into `haiku/ar.explained.jsonl`. The run kept 15,973 explanations (98.6%, 0 failed) for $3.83 (17.57M input and 4.15M output tokens). Total spend with the check was $3.88.

To avoid training one half on Sonnet and the other half on Haiku, `scripts/nla_pilot.py` splits both files together by `doc_set(doc_id)`. No document appears in two sets, and every split holds an even mix of both models:

- **Held-out.** 347 documents (3,442 rows): the exact 178 Sonnet documents (1,766 rows) from Table 1, plus 169 Haiku documents (1,676 rows).
- **AV train.** 1,462 documents (14,463 rows): 7,142 Sonnet and 7,321 Haiku.
- **AR train.** 1,404 documents (13,859 rows): 6,883 Sonnet and 6,976 Haiku.

Training kept the same reduced scale: rank-64 LoRA, layer 16, no RL, 3 epochs, batch 16, learning rate 2e-4 and `exact_attention_grads`. Both `train-ar` and `train-av` used micro-batch 4 gradient accumulation.

### Doubled results

**Table 3.** Held-out results on the doubled dataset, by the share of training documents.

| Share | AR rows | AR FVE (all / Sonnet / Haiku) | AV rows | AV loss true / shuffled (all) | AV gain in nats (all / Sonnet / Haiku) |
| --- | --- | --- | --- | --- | --- |
| 25% | 3,479 | 0.329 / 0.350 / 0.305 | 3,643 | 3.024 / 3.236 | 0.212 / 0.237 / 0.186 |
| 50% | 6,953 | 0.397 / 0.417 / 0.376 | 7,243 | 2.904 / 3.198 | 0.293 / 0.330 / 0.256 |
| 100% | 13,859 | 0.463 / 0.487 / 0.438 | 14,463 | 2.776 / 3.161 | 0.385 / 0.439 / 0.328 |

- **Doubling still helps.** On the exact 178 Sonnet held-out documents from Table 1, AR FVE rose from 0.450 (1x pilot) to 0.487 (2x). The AV's true-vector gain rose from 0.333 nats to 0.439 nats. Combined AR FVE and AV gain keep climbing across 25%, 50% and 100%.
- **Round-trip truncation bug fixed.** The 1x pilot's `-6.5` round-trip FVE (and an initial `-21.6` at 2x) came from `verbalize` stopping at `max_new=120` tokens. That cut readings mid-clause and broke the AR's last-token readout. Raising `max_new` to `MAX_EXPLANATION_TOKENS` (256) lets readings finish. On 150 held-out rows with `max_new=256`:
  - **1x pilot at 100%.** Round-trip FVE is -0.161 against -0.593 with shuffled vectors (gain +0.432). Mean cosine is 0.591 against 0.431, and gold text scores 0.407 FVE (0.790 cosine).
  - **2x run at 25%, 50% and 100%.** Round-trip FVE is -0.277, -0.380 and -0.024 against -0.644, -0.836 and -0.626 with shuffled vectors (gain +0.367, +0.456 and +0.601). At 100%, mean cosine is 0.639 against 0.424 with shuffled vectors, and gold text scores 0.446 FVE (0.807 cosine).

**Table 4.** Readings of the same 15 Qwen2.5-0.5B poles (layers 0 to 15) from the 2x AV at 100%, with `max_new=256`.

| Reading of | Cosine with `w_out` | Overlap with the explanation |
| --- | --- | --- |
| `w_out` | 0.001 | |
| random direction of the same norm | 0.030 (with the direction itself) | |
| residual at the pole's top tokens | 0.022 | 0.050 |
| residual at random tokens | -0.023 | 0.045 |

- **Top-token residual readings now beat the random-token null in cosine.** Top-token readings beat random-token ones on 13 of 15 poles (mean difference +0.045, standard deviation 0.060, paired `t = 2.92`). The 1x pilot won on 9 of 15 (+0.013).
- **`w_out` readings and word overlap stay at the null.** The `w_out` reading beat its random-direction control on 6 of 15 poles (mean difference -0.029, standard deviation 0.071). Content-word overlap on top tokens beat random tokens on 7 of 15 poles (mean difference +0.005, standard deviation 0.019).
- **Still reduced scale and unscored by a judge.** Both training curves and the top-token cosine gap rose with doubling. Raw `w_out` directions still sit out of distribution for a residual-trained LoRA AV. Further scaling or judge scoring (detection and fuzzing) waits on the maintainer's reply on #8917.

## Single-provider dataset with DeepSeek Flash

Run on 2026-12-28 for issue #15754 after `scripts/nla_datagen.py` switched to `deepseek/deepseek-flash` (`reasoning_effort="none"`, PR #15828). The maintainer approved a 200-call check and a fresh 32,000-call single-provider set (option 1). The explanation files are not in git. The existing Sonnet files and `SHA256SUMS` did not change.

### DeepSeek 200-passage check

We ran `deepseek/deepseek-flash` on 200 rows from `av.explained.jsonl` (seed 42) into `deepseek-check/av.explained.jsonl`. The run took 18 seconds at concurrency 16, with 0 failed calls.

- **Format and cost.** DeepSeek kept 194 of 200 replies (97.0%) for $0.0271 ($0.000136 per call, 662.5 input and 107.2 output tokens). On the same 200 rows, `claude-sonnet-5-6` cost $0.9129 ($0.004564 per call).
- **Length and grounding.** DeepSeek averaged 3.00 features, 68.8 words and 102.3 Qwen2.5 tokens (p95 120, max 148). Sonnet averaged 3.00 features, 71.5 words and 118.1 Qwen2.5 tokens (max 163). DeepSeek named the last prefix word in 99.0% of kept replies (192 of 194, against 98.5% for Sonnet). Content-word overlap with Sonnet averaged 0.302.

### Fresh 32,000-call set

We ran 16,000 `av` calls and 16,000 `ar` calls with `deepseek/deepseek-flash` at concurrency 16 (0 failed calls). The run read `av.positions.jsonl` and `ar.positions.jsonl` and wrote `deepseek/av.explained.jsonl` and `deepseek/ar.explained.jsonl`.

**Table 5.** Summary of the single-provider `deepseek/deepseek-flash` dataset.

| Split | Calls | Kept | Docs | Mean Qwen tokens (p95 / max) | Last-word mention | Billed tokens (in / out) | Cost |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `av` | 16,000 | 15,679 (98.0%) | 1,600 | 102.0 (126 / 224) | 98.8% | 10.72M / 1.72M | $1.54 |
| `ar` | 16,000 | 15,685 (98.0%) | 1,601 | 102.0 (126 / 171) | 98.8% | 11.00M / 1.72M | $1.55 |
| **Total** | **32,000** | **31,364 (98.0%)** | **3,201** | **102.0 (126 / 224)** | **98.8%** | **21.72M / 3.44M** | **$3.09** |

- **Clean and disjoint.** All 32,000 keys are unique, and `av` and `ar` share 0 documents. Kept rows average 3.00 features and 68.3 words, and 0 rows exceed `MAX_EXPLANATION_TOKENS = 256`.
- **Cost and checksums.** Total spend with the 200-call check was $3.12 ($0.000097 per call on the 32,000-call run, 49.4 minutes wall time). The SHA-256 digests in `deepseek/SHA256SUMS` are `f41b46a89fcd7b70cfb31b81f368a47b8b4994e9ef5a756c95f5b355ed2d1420` (`av.explained.jsonl`) and `d60c866232438827229e31247b67570befe130597adceccf1c696bc8a24470d5` (`ar.explained.jsonl`).

## Single-provider training and judge scoring with DeepSeek Flash

Run on 2026-12-30 for issue #8917 after the maintainer approved option 1. We trained AR and AV at 25/50/100% on the single-provider `deepseek/deepseek-flash` 32k dataset on Apple M1 Max MPS. We then scored the 100% AV with `deepseek/deepseek-flash` on 60 DeepSeek-paired poles. The numbers below come from `pilot-deepseek/results.json`, `pilot-deepseek/readings.1.0.json` and `score-deepseek/report.md` (not in git).

**Reduced-scale reminder.** Every result below stays at reduced scale. The dataset holds 31,364 single-provider explanations across 3,201 disjoint documents. Splitting by `doc_set(doc_id)` puts 3,335 rows (340 docs) in `held`, 14,377 rows (1,468 docs) in `av` and 13,652 rows (1,393 docs) in `ar`. Both halves use rank-64 LoRA on the frozen base model at layer 16, with 3 epochs, batch 16 and learning rate 2e-4. Training uses `MAX_EXPLANATION_TOKENS = 256`, `exact_attention_grads` and no GRPO RL stage. A weak result at this scale is not evidence against paper-scale NLAs in general.

### Training curve and round-trip results

**Table 6.** Held-out AR FVE, AV loss (true vs shuffled vector) and round-trip metrics (150 held-out rows, `max_new=256`, gold text FVE `0.420` and cosine `0.795`) on the single-provider `deepseek/deepseek-flash` dataset.

| Share | AR rows | AR FVE | AV rows | AV loss true / shuffled | AV gain (nats) | Round-trip FVE (true / shuf) | Round-trip cos (true / shuf) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 25% | 3,410 | 0.298 | 3,593 | 2.891 / 3.196 | +0.305 | -0.149 / -0.524 | 0.581 / 0.438 |
| 50% | 6,818 | 0.376 | 7,172 | 2.758 / 3.164 | +0.406 | -0.004 / -0.554 | 0.642 / 0.435 |
| 100% | 13,652 | 0.449 | 14,377 | 2.604 / 3.120 | +0.517 | -0.140 / -0.726 | 0.666 / 0.421 |

- **Cleaner single-provider scaling.** Removing the Sonnet/Haiku style mix lifted AV true-vector gain sharply. At 100%, the single-provider AV reaches `+0.517` nats, up from `+0.385` combined and `+0.439` Sonnet-only in the mixed 2x run. Round-trip cosine reaches `0.666` against `0.421` shuffled (`+0.245`, up from `+0.216`). AR FVE (`0.298 -> 0.376 -> 0.449`) and AV gain (`+0.305 -> +0.406 -> +0.517`) both still climb cleanly at 32k rows.

### Pole readings on 60 stratified VERIFIED poles

We selected 60 layer-stratified VERIFIED Qwen2.5-0.5B neuron poles below layer 16 whose registry verdicts used `external/deepseek-flash`. They come from 129 DeepSeek-judged eligible poles out of 298 total below layer 16. The sample spans all 16 layers (0–15) and includes 24 positive and 36 negative poles.

**Table 7.** Readings of those 60 poles from the 100% DeepSeek AV (`max_new=256`, 3 top examples per pole for residual arms, signed `w_out` for both positive and negative poles).

| Comparison | Signal | Null | Paired diff (sd) | Paired `t` | Signal wins | Sign test `p` |
| --- | --- | --- | --- | --- | --- | --- |
| `w_out` vs `random_dir` (AR cosine) | 0.0114 | 0.0153 | -0.0040 (0.0677) | -0.46 | 29/60 | 0.897 |
| `top_token` vs `random_token` (AR cosine) | 0.0153 | -0.0028 | +0.0181 (0.0304) | 4.60 | 41/60 | 0.00622 |
| `top_token` vs `random_token` (word overlap) | 0.0485 | 0.0380 | +0.0106 (0.0150) | 5.46 | 40/60 | 5.7e-5 |

- **Top-token residual readings carry real semantic signal.** On 60 poles, `top_token` beats `random_token` cleanly in both AR re-encoding cosine (`p = 0.00622`, 41/60 wins) and lexical overlap with the verified agent explanation (`p = 5.7e-5`, 40/60 wins).
- **Raw `w_out` directions remain at the null.** Signed `w_out` directions still sit out of distribution for an AV trained on residual stream activations (`p = 0.897`, 29/60 wins).

### Held-out detection and fuzzing judge scores

We scored all four AV arms (`w_out`, `random_dir`, `top_token`, `random_token`) on each pole's stored held-out detection and fuzzing windows with `scripts/nla_score.py`. The run used `--judge-model deepseek/deepseek-flash`, matching the registry's agent scores (240 pairs, 480 calls, measured cost `$0.1360`). No reviewer saw the readings.

**Table 8.** Held-out balanced accuracy (detection and fuzzing) on 60 DeepSeek-paired poles.

| Arm | Detection (mean ± sd) | Fuzzing (mean ± sd) | Empty det / fuz picks | Mean det / fuz picks |
| --- | --- | --- | --- | --- |
| `w_out` | 0.502 ± 0.010 | 0.484 ± 0.093 | 50/60 / 51/60 | 0.20 / 0.25 |
| `random_dir` | 0.501 ± 0.016 | 0.481 ± 0.097 | 53/60 / 47/60 | 0.13 / 0.37 |
| `top_token` | 0.504 ± 0.021 | 0.497 ± 0.103 | 45/60 / 34/60 | 0.35 / 0.70 |
| `random_token` | 0.507 ± 0.030 | 0.482 ± 0.093 | 46/60 / 54/60 | 0.30 / 0.13 |
| **Agent (same judge)** | **0.635** | **0.597** | — | — |

**Table 9.** Paired comparisons across the 60 poles (exact two-sided sign test).

| Comparison | Metric | Signal / NLA | Null / Agent | Diff | Wins | Sign test `p` |
| --- | --- | --- | --- | --- | --- | --- |
| `w_out` vs `random_dir` | detection | 0.502 | 0.501 | +0.001 | 10/60 | 0.302 |
| `w_out` vs `random_dir` | fuzzing | 0.484 | 0.481 | +0.002 | 7/60 | 0.629 |
| `top_token` vs `random_token` | detection | 0.504 | 0.507 | -0.002 | 13/60 | 1 |
| `top_token` vs `random_token` | fuzzing | 0.497 | 0.482 | +0.015 | 19/60 | 0.281 |
| `w_out` vs agent | detection | 0.502 | 0.635 | -0.134 | 7/60 (`>=`) | 8.14e-13 |
| `w_out` vs agent | fuzzing | 0.484 | 0.597 | -0.113 | 15/60 (`>=`) | 1.31e-10 |
| `top_token` vs agent | detection | 0.504 | 0.635 | -0.131 | 8/60 (`>=`) | 6.4e-11 |
| `top_token` vs agent | fuzzing | 0.497 | 0.597 | -0.100 | 22/60 (`>=`) | 2.5e-7 |

### Takeaways and follow-up

- **At chance on held-out detection and fuzzing, matching the Patchscope baseline.** Neither `w_out` nor `top_token` beats its null on detection or fuzzing (`p >= 0.28` across all four paired tests). Both trail the agent's verified explanations by `0.10–0.13` balanced accuracy (`p <= 2.5e-7`). This mirrors the Patchscope readout baseline (`docs/analyses/patchscope-baseline.md`: detection `0.51`, fuzzing `0.52` against the agent's `0.60` and `0.62`).
- **Why even semantically informative `top_token` readings sit at chance.** The `top_token` readings carry real semantic signal (`p = 5.7e-5` word overlap and `p = 0.0062` AR cosine against `random_token`). However, the AV outputs a 3-feature passage summary of one prompt's residual state: domain, discourse structure and final-token constraints. The judge applies that narrow passage bundle literally to unrelated held-out corpus windows. It then marks almost every window inactive (50/60 empty detection lists for `w_out`, 45/60 for `top_token`, giving balanced accuracy `0.500`). In fuzzing, `top_token` triggers more selections than `random_token` (mean `0.70` vs `0.13` picks, non-empty on 26/60 vs 6/60 poles). Even there, the net lift (`+0.015`, `p = 0.281`) does not separate from the null.
- **Follow-up.** Issue #16287 tracks two next questions from this reduced-scale baseline. First, does distilling multiple `top_token` AV readings into a unit-level firing rule fix the passage-to-unit mismatch? Second, does scaling to ~10x data (~$28 with `deepseek/deepseek-flash`), full-weight SFT and GRPO RL lift detection and fuzzing above chance?
