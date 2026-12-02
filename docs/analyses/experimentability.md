# Experimentability: ranking every pole of a model from one sweep

Issue #3961 asks for one cheap pass over a whole model, and a predicted chance of VERIFIED for every neuron pole. #3960's paper (`papers/verdict-prediction/`) found that such a prediction ranks attempts well. It also found that the prediction saves almost no experiments inside one `explain --run`. This analysis tests the other use: ranking all of a model's poles, where no plan has already chosen the targets.

The data are in `experimentability.jsonl`. They are predictions, not verdicts. They never enter the registry or `coverage_target`.

## Method

- **The sweep.** `open-interpretability sweep` reads the first 20,000 tokens of the explain corpus once, in windows of 128 tokens, with every MLP neuron hooked (`openinterpretability/sweep.py`). For each pole it records ten statistics:
  - the maximum activation, the share of tokens above a quarter of it, and the histogram's mean, spread and upper share.
  - the token R², the position R² and the correlation with the token's log frequency.
  - the output-weight norm, and the kurtosis of the output weights read through the unembedding.

  It took 41 seconds for pythia-70m's 24,576 poles and 99 seconds for GPT-2's 73,728, on the CPU, with a peak of 3 GB for GPT-2.
- **The labels.** Each studied unit's first attempt, and whether it ended VERIFIED (`scripts/verdict_dataset.py`, the registry on 2026-11-30). A first attempt is the planner's draw, so later choices don't censor its label. That gives 1,711 labelled first attempts on pythia-70m and GPT-2, with 368 VERIFIED.
- **The predictor.** CatBoost, regularised as #3960's tuning chose (`scripts/sweep_predict.py`). Its features are the sweep's, and the layer, the depth, the pole, the model and the agent family of the attempt. With the family as a feature, one model gives each pole a chance for each family.
- **Held-out scores.** Five folds grouped by unit. The same folds score the full scan's features (#3960's dataset) and a baseline of the unit facts alone.
- **The ranking.** The model fits on 80% of the labelled units. Venn–ABERS calibrates it on the other 20%. It then predicts every pole for each family. The chance per dollar divides by the family's mean cost per attempt, from #3960. That is \$1.57 for Claude in Claude Code, \$0.20 for DeepSeek and \$0.03 for Muse.

## Result

**The sweep predicts as well as each pole's own scan.** On held-out units, the sweep's features reach an AUC of 0.732, against 0.711 for the full scan's features and 0.682 for the unit facts alone. On pythia-70m alone, with 798 first attempts, they reach 0.720 against 0.717 and 0.645. A whole-model pass of about a minute carries the signal that a 13-minute scan per pole carries, at least for the first attempt. The sweep leaves out the lookahead measure, #3960's strongest feature. Its loss doesn't show here.

**The ranking separates poles by about ten to one.** Ranked by the held-out chance, the first attempts in the top tenth ended VERIFIED 48% of the time, and those in the bottom tenth 1.2%.

| Tenth of the ranking | First attempts | Ended VERIFIED | Mean predicted chance |
| --- | --- | --- | --- |
| 1 (highest) | 171 | 48.0% | 0.582 |
| 2 | 171 | 42.7% | 0.388 |
| 3 | 171 | 29.8% | 0.287 |
| 4 | 171 | 28.7% | 0.221 |
| 5 | 171 | 14.6% | 0.170 |
| 6 | 171 | 15.8% | 0.135 |
| 7 | 171 | 11.7% | 0.105 |
| 8 | 171 | 8.8% | 0.081 |
| 9 | 171 | 14.0% | 0.055 |
| 10 (lowest) | 171 | 1.2% | 0.024 |

The raw chances run below the observed rates in the middle of the ranking, which is why the ranking calibrates them with Venn–ABERS.

**Every pole, by agent family.** The calibrated chances over every pole of each model:

| Model | Family | Median chance | Poles at 0.5 or more | Expected VERIFIED per dollar |
| --- | --- | --- | --- | --- |
| pythia-70m | Claude | 0.275 | 16.8% | 0.20 |
| pythia-70m | DeepSeek | 0.209 | 6.2% | 1.25 |
| pythia-70m | Muse | 0.120 | 0.3% | 4.13 |
| GPT-2 | Claude | 0.275 | 28.8% | 0.22 |
| GPT-2 | DeepSeek | 0.263 | 17.0% | 1.48 |
| GPT-2 | Muse | 0.123 | 0.7% | 4.84 |

Per dollar, the order of the families reverses. Muse's attempts cost about a fiftieth of a Claude attempt in Claude Code, and pass less than half as often. The comparison is confounded, as #3960's paper says. The families worked on different units, under different protocol versions and at different times. A VERIFIED record from one family may also hold up less well than one from another.

## Limits

- **Optional stop labels (#8113).** Without `--draws`, the predictor trains only on audited first attempts and extrapolates on dead or default-on poles. Passing `--draws wiki/draws --draws wiki/stops` adds stop records as negative labels (see below).
- **First attempts only.** The label is the first attempt's verdict. A pole that passes on a retry counts as a failure here.
- **Three models in the predictor.** Bounded-memory sweeps (#8007) now cover `Qwen/Qwen2.5-0.5B` below 4 GB. `Qwen/Qwen2.5-1.5B` awaits its own sweep run.
- **Ties in the calibrated chances.** Venn–ABERS's isotonic steps give many poles the same chance, so the top of the ranking holds long ties.
- **Predictions, not measurements.** The prospective 60-pole batch below (#7989) measures how well the ranking holds on real experiments.

## Prospective 60-pole batch (#7989, 2026-12-01)

We ran a fresh `EleutherAI/pythia-70m` sweep (24,576 poles, 843 already studied excluded) and refitted `scripts/sweep_predict.py` on 843 first attempts (182 VERIFIED, held-out AUC 0.717). Because `pythia-70m` uses GELU, zero poles were strictly silent (`min max_activation = 0.098`, `min active_share = 0.00015`). However, 10,664 of 24,576 poles (43.4%) had `active_share > 0.50` (default-on). That left 23,733 eligible unstudied non-silent poles.

We drew 60 poles deterministically (`seed = 7989`). First, we drew a fixed simple random slice of 20 poles from all 23,733 eligible poles (`inclusion_prob = 20 / 23733`). Second, we drew the 40 highest-ranked remaining poles by calibrated DeepSeek chance, breaking Venn–ABERS ties with raw CatBoost probability (`inclusion_prob = 1.0`).

Every pole used the exact same pipeline: shared weekly corpus (`2026-W49`, #8209), fast lenses and attribution (#8214), two-call `deepseek/deepseek-flash` proposer (`reasoning_effort="none"`, #8208), and independent two-pass `claude-sonnet-5-5` reviewer (`probe_prompt` plus `token_check_prompt`). `evaluate_submission` scored every auditable submission deterministically. Predictions and batch outputs stay in `docs/analyses/experimentability-batch.jsonl`, separate from `wiki/experiments/` and `coverage_target`.

| Slice | Drawn | Auditable | VERIFIED (all drawn) | 95% Wilson CI | VERIFIED (auditable) | Med `bal_acc` | Proposer USD / VERIFIED | Total API USD / VERIFIED | Agent wall / VERIFIED |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Top-ranked | 40 | 38 (95.0%) | **9 (22.5%)** | 12.3%–37.5% | 9/38 (23.7%) | **0.800** | **$0.0221** | **$0.781** | **358.9 s** |
| Random slice | 20 | 12 (60.0%) | **1 (5.0%)** | 0.9%–23.6% | 1/12 (8.3%) | 0.666 | $0.0652 | $2.200 | 1,064.7 s |

### Key findings from the prospective batch

1. **Sweep ranking cuts cost per VERIFIED pole by ~3× and lifts quality strongly.** Top-ranked draws verified **4.5× more often** per draw than the random slice (22.5% vs 5.0%, Fisher exact *p* = 0.142). Two stages drove the gain. First, auditability rose from 60.0% to 95.0% (Fisher *p* = 0.0014). Second, auditable `balanced_accuracy` jumped from 0.666 to 0.800 median (Mann–Whitney *p* = 0.0015, specificity 0.333 → 0.750). Proposer spend dropped **3.0×** per VERIFIED pole ($0.0652 → **$0.0221**), and total API spend dropped **2.8×** ($2.200 → **$0.781**). Agent wall time per VERIFIED pole dropped **3.0×** (1,065 s → **359 s**).
2. **Ranking order generalizes cleanly, while raw calibration is overconfident.** On the 20 random-slice poles, prospective AUC reached **0.737** (Brier 0.1567) and **0.758** across all 60 poles, beating the 0.717 CV AUC. Among the 12 auditable random poles, prospective AUC reached **0.909** (Brier 0.1065). However, predicted chances ran far above observed rates. Random-slice predictions averaged 0.353 vs 0.050 observed (0.276 vs 0.083 auditable), and top-40 predictions averaged 0.800 vs 0.225. Two shifts explain the gap:
   - *Missing default-on labels (#8113):* `sweep_predict.py` never saw default-on stops during training. Seven of the 10 higher-ranked random poles hit default-on stops (`active_share > 0.50`), vs 1 of the bottom 10.
   - *Independent review shift (#8208):* Historical `verdicts.jsonl` DeepSeek labels came from self-reviewed `claude-ds` runs (~30% VERIFIED). This batch used a strictly independent two-pass `claude-sonnet-5-5` reviewer.
3. **Unbiased coverage estimates require the random slice or IPW.** From the fixed random slice alone (`n = 20`), estimated first-attempt coverage over all 23,733 eligible poles is **5.0% (95% CI 0.9%–23.6%)**. Among the 60% auditable pool, it is **8.3%**. Exact stratified Horvitz–Thompson inverse-propensity weighting across all 60 poles gives **5.03% (SE 4.99%)**, matching the random slice within 0.03 points. An unweighted average over all 60 poles (10/60 = 16.7%) would overstate true coverage by **3.3×**.

## Bounded-memory sweep with Qwen2.5-0.5B (#8007, 2026-12-01)

`open-interpretability sweep` folds count-1 tokens analytically into scalar sums and stores repeated-token sums in dense `float64` tensors. It runs Pass 2 in memory-bounded layer blocks (`--layers`, automatic 512 MB cap). Pass 1 streams per-layer maxima inside each hook without holding full activation tensors across layers. On `Qwen/Qwen2.5-0.5B` (20,000 tokens), singleton folding trims the distinct token table from 5,246 tokens to 2,214 repeated tokens.

Measured with `/usr/bin/time -l` on Apple Silicon MPS (`--tokens 20000`):

| Model | Poles | Peak RSS | Wall time |
| --- | ---: | ---: | ---: |
| `EleutherAI/pythia-70m` | 24,576 | 1.18 GB | 26.9 s |
| `openai-community/gpt2` | 73,728 | 1.51 GB | 75.4 s |
| `Qwen/Qwen2.5-0.5B` | 233,472 | **3.35 GB** | 257.5 s |

The `Qwen/Qwen2.5-0.5B` run included one-time corpus creation and stays well below the 4 GB cap. Refitting `scripts/sweep_predict.py` on the registry (`verdicts.jsonl`, 2026-12-01) with `Qwen/Qwen2.5-0.5B` added increases labelled first attempts from 1,771 (386 VERIFIED) to **2,809 (708 VERIFIED)** across 331,776 poles:

| Model set | First attempts | VERIFIED | Sweep AUC | Scan AUC | Layer AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pythia-70m` + `gpt2` | 1,771 | 386 | 0.737 | 0.722 | 0.677 |
| `Qwen/Qwen2.5-0.5B` alone | 1,038 | 322 | 0.727 | 0.762 | 0.698 |
| All three models | **2,809** | **708** | **0.748** | 0.752 | 0.702 |

Across all three models, held-out VERIFIED rate rises from **5.7%** in the bottom decile to **62.1%** in the top decile (mean predicted probability 0.625).

## Including dead and default-on draws (#8113, 2026-12-01)

Passing `--draws wiki/draws --draws wiki/stops` to `scripts/sweep_predict.py` joins 956 unique dead or default-on MLP neuron pole stops (not already audited) as negative labels (`verified = 0`). Because a stop happens before any agent runs, training expands each stop across all agent families with unit total weight (`1 / len(COST)` each). `scripts/verdict_calibration.py::venn_abers` also caches `(p0, p1)` by calibration rank interval `(bisect_left, bisect_right)` with exact parity (`max_diff = 0.0`). Ranking all 331,776 poles across three families (995,328 calibrated scores) now finishes in **49.5 s** instead of ~29 minutes.

Refitted across all 3,765 labelled units (2,809 audited first attempts plus 956 stops, 708 VERIFIED):

| Feature set | Units | VERIFIED | Held-out AUC | Brier | ECE | Audited-only AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sweep (`--draws`) | 3,765 | 708 | **0.819** | **0.1197** | **0.0124** | 0.741 |
| Unit facts (`layer`) | 3,765 | 708 | 0.789 | 0.1279 | 0.0245 | 0.696 |
| Full scan (audited only) | 2,809 | 708 | 0.752 | 0.1579 | 0.0161 | 0.752 |

Held-out VERIFIED rate rises from **0.80%** in the bottom decile (mean predicted 0.0065) to **58.0%** in the top decile (mean predicted 0.588), a **72.7×** separation. On the prospective `#7989` 20-pole random slice on `pythia-70m`, stop labels cut Brier score **2.7×** (`0.1073` → **`0.0391`**). Mean predicted probability drops from `0.293` to **`0.125`** toward the 0.050 observed rate. Random-slice AUC holds at **0.947**, and all-60 AUC rises from `0.642` to **`0.680`**.

## Reproduce

```bash
uv sync --extra predict
uv run open-interpretability sweep --model EleutherAI/pythia-70m --tokens 20000
uv run open-interpretability sweep --model openai-community/gpt2 --tokens 20000
uv run open-interpretability sweep --model Qwen/Qwen2.5-0.5B --tokens 20000
uv run python scripts/verdict_dataset.py --wiki wiki --out verdicts.jsonl
uv run python scripts/sweep_predict.py --sweep data/sweeps/EleutherAI--pythia-70m.jsonl \
  --sweep data/sweeps/openai-community--gpt2.jsonl \
  --sweep data/sweeps/Qwen--Qwen2.5-0.5B.jsonl --rows verdicts.jsonl \
  --draws wiki/draws --draws wiki/stops \
  --out sweep-predict.json --ranking ranking.jsonl
```

`experimentability.jsonl` holds the scores, the tenths, each model and family's summary, and the 25 highest-ranked poles of each.
