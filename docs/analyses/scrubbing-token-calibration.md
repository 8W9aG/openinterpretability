# Does a token-level labeller make causal scrubbing separate VERIFIED from REJECTED?

This analysis answers [issue #15505](https://github.com/8W9aG/openinterpretability/issues/15505), a follow-up to #8747 and option 3.2 of #3210. In #8747, window-level detection labels did not separate VERIFIED from REJECTED records (AUROC 0.48–0.50). Here we test a token-level simulator that reads only the explanation and predicts a 0–10 strength at each token. We also store 6 significant digits on every KL instead of 6 decimal places.

The paired rows are in `scrubbing-token-calibration.jsonl`. The summary is in `scrubbing-token-calibration.json`. `scripts/scrubbing_token_calibration.py` writes both:

```bash
uv run python scripts/scrubbing_token_calibration.py run --device mps \
    --out docs/analyses/scrubbing-token-calibration.jsonl
uv run python scripts/scrubbing_token_calibration.py summarise \
    docs/analyses/scrubbing-token-calibration.jsonl \
    --out docs/analyses/scrubbing-token-calibration.json
```

## Method

**Sample.** We draw 200 scrubbed records from `docs/analyses/scrubbing-calibration.jsonl` with seed 15505. The draw is stratified into 50 VERIFIED and 50 REJECTED records for `openai-community/gpt2`, and 50 VERIFIED and 50 REJECTED records for `Qwen/Qwen2.5-0.5B`. All 200 sampled records belong to distinct poles.

**Token-level simulator.** For each record, `TokenSimulator` (`deepseek/deepseek-flash`, `reasoning_effort="none"`) reads only the natural-language explanation and the numbered tokens of the stored detection windows. It never sees activations. Following `openinterpretability/coverage_simulation.py`, it returns sparse integer ratings from 1 to 10 for firing tokens (unlisted tokens are 0). Each rating maps to pole strength via `value / 10 * max_activation`. Four broad poles exceeded `max_tokens` on 50-window prompts and fell back to 10-window chunks. Across all 200 records, the simulator predicted 10,476 firing tokens (mean 52.4 per record). On a measured 1-record check (`6,146` prompt tokens, `304` completion tokens, \$0.00221) and the 4 chunked records (`7` calls, `57,354` prompt tokens, `23,368` completion tokens, \$0.0288), total simulator spend across the 200 records was about \$0.45.

**Paired scrubbing at 6 significant digits.** For each record, `harness.scrubbing.causal_scrub` runs twice in float32 on MPS with the stored `scores.seed`. The first run uses the window-level detection label mean (`labeller="detection"`). The second run injects the token simulator's predicted strength at each window's site (`labeller="token_simulation"`). Both runs keep 6 significant digits (`:.6g`) on every KL and draw the exact same `same_kl` and `different_kl` values.

**Measures.** As in #8747, a lower ratio (`simulated / other-label` or `same / other-label`) should predict VERIFIED. Each AUROC is the chance that a VERIFIED record has the lower value (0.5 is chance). Each 95% interval comes from 2,000 bootstrap samples of the poles.

## Results

| Model | Records (V / R) | Window sim / other-label | Token sim / other-label | Same / other-label |
| --- | --- | --- | --- | --- |
| GPT-2 | 50 / 50 | 0.566 (0.455–0.680) | 0.571 (0.460–0.687) | 0.546 (0.432–0.664) |
| Qwen2.5-0.5B | 50 / 50 | 0.560 (0.448–0.677) | 0.552 (0.438–0.667) | 0.543 (0.433–0.664) |
| All | 100 / 100 | 0.567 (0.486–0.649) | 0.560 (0.481–0.639) | 0.545 (0.468–0.627) |

**The token-level labeller does not separate VERIFIED from REJECTED.** The pooled AUROC of `token_simulated / other-label` is 0.560 (0.481–0.639), matching the window-level ratio at 0.567 (0.486–0.649). Every 95% interval includes 0.5, and the upper bound stays well below the 0.70 gate bar from #8747.

**Storing 6 significant digits fixes the rounding bias.** In this 200-record sample, 152 records have `different_kl < 1e-4`. Under 6-decimal rounding (#8747), 25 of the 200 records tied (`same_kl == different_kl`), and the window-level `simulated / other-label` AUROC on these same 200 records was 0.483. At 6 significant digits, ties drop from 25 to 1, and the window-level ratio moves from 0.483 to 0.567.

**Token-level simulated KLs are much larger than window-level simulated KLs.**

| Group (pooled, n = 100 each) | Median window sim / diff | Median token sim / diff | Token KL < window KL | Median site Pearson r |
| --- | --- | --- | --- | --- |
| VERIFIED | 0.378 | 1.490 | 0% (0/100) | 0.252 (n = 82) |
| REJECTED | 0.471 | 1.638 | 1% (1/100) | 0.141 (n = 74) |

On 199 of 200 records, the token-level simulated KL exceeds the window-level simulated KL, and its median exceeds `different_kl` itself (1.490 and 1.638). Two effects drive this gap:

1. **Scale mismatch.** The window-level labeller injects the real mean site activation of each detection label, which is already calibrated to the pole's activations on those windows. The token-level labeller injects `value / 10 * max_activation` using the corpus-wide peak. When the simulator misses a peak token (predicting 0) or overshoots relative to `max_activation`, the injected value sits farther from the real activation than a swapped other-label window.
2. **Sparse zero predictions.** On 18 VERIFIED records and 26 REJECTED records, the simulator predicted 0 at every judged site (making Pearson `r` undefined).

**Site correlation carries modest signal before scaling.** Across all 200 records (treating constant zero predictions as `r = 0`), the Pearson correlation between predicted and real site strengths separates VERIFIED from REJECTED at AUROC 0.660 (median `r` 0.252 vs 0.141 among non-constant records). The explanation's token-level predictions align better with real activations on VERIFIED poles, but uncalibrated injection washes that signal out in the KL ratio.

## What this means

- **No gate.** Neither the window-level nor the token-level simulated KL ratio meets the 0.70 AUROC bar from #8747. Causal scrubbing stays a reported diagnostic, and `PROTOCOL_VERSION` does not change.
- **Keep 6 significant digits.** `CausalScrub` now rounds each KL to 6 significant digits (`SIG_DIGITS = 6`) so KLs below `1e-4` keep full precision.
- **Do not add token-level simulation to `open-interpretability score` by default.** It adds an LLM call per review without improving scrubbing separation.
