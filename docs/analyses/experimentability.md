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

- **The labels skip the poles that a scan stopped on.** Draws that ended dead or default-on have no experiment record, so the predictor never saw them. Its chance for such a pole is an extrapolation. A ranking for exploration should drop poles that the sweep shows to be silent, or add the draw records as failures.
- **First attempts only.** The label is the first attempt's verdict. A pole that passes on a retry counts as a failure here.
- **Two models.** Qwen2.5-0.5B's sweep needs about 4.7 GB for its running sums by token, so it waits for a memory change.
- **Ties in the calibrated chances.** Venn–ABERS's isotonic steps give many poles the same chance, so the top of the ranking holds long ties.
- **Predictions, not measurements.** The issue's batch of real experiments, with a fixed random slice that measures how well the ranking holds, is #7989.

## Reproduce

```bash
uv sync --extra predict
uv run open-interpretability sweep --model EleutherAI/pythia-70m --tokens 20000
uv run open-interpretability sweep --model openai-community/gpt2 --tokens 20000
uv run python scripts/verdict_dataset.py --wiki wiki --out verdicts.jsonl
uv run python scripts/sweep_predict.py --sweep data/sweeps/EleutherAI--pythia-70m.jsonl \
  --sweep data/sweeps/openai-community--gpt2.jsonl --rows verdicts.jsonl \
  --out sweep-predict.json --ranking ranking.jsonl
```

`experimentability.jsonl` holds the scores, the tenths, each model and family's summary, and the 25 highest-ranked poles of each.
