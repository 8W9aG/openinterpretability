# Registry coverage

Run on 2026-11-13 for issue #3371, with `open-interpretability coverage`. The question: how much of each model does the registry explain? This is the project's north star, total interpretability of open models, as one number. The rows are in `registry-coverage.jsonl`, one per model and layer.

## Method

For each MLP layer, mean-ablating every neuron raises the next-token loss. That rise is what the layer adds. The share of the rise that comes back is the layer's coverage. It comes back when the VERIFIED poles keep their real values and every other pole is mean-ablated:

recovered = (loss with every pole ablated − loss with the VERIFIED poles kept) / (loss with every pole ablated − clean loss)

- Each neuron has a positive part and a negative part, its two poles. Each part is replaced by its own mean over 64 windows of `corpus.jsonl`, unless that pole stands VERIFIED. Standing uses the site's rules, errata included.
- The loss is measured on 64 other windows of 128 tokens.
- The baseline keeps as many poles, drawn at random from the layer's poles that are not VERIFIED. It is the mean of 5 draws.
- Over a model, the share is weighted by each layer's loss rise: Σ(rise brought back) / Σ(rise).

## Results

| Model | VERIFIED poles | Share of all poles | Recovered | Random poles, same count |
| --- | --- | --- | --- | --- |
| GPT-2 | 172 | 0.23% | 0.60% | 0.64% |
| Qwen2.5-0.5B | 305 | 0.13% | 0.42% | 0.16% |
| Qwen2.5-1.5B | 39 | 0.008% | 0.01% | 0.00% |

- **The registry explains well under 1% of any model's MLP layers.** That is the size of the task. At this rate of VERIFIED poles, coverage needs a far higher rate, not more of the same.
- **On Qwen2.5-0.5B, VERIFIED poles bring back about 2.6 times as much as random ones.** The best layers are L14 (9 poles, 1.8% against −0.2% for random), L0 (19 poles, 1.1% against 0.4%) and L12 (12 poles, 1.1% against 0.2%).
- **On GPT-2, VERIFIED poles bring back no more than random ones.** L6 is the exception: 21 poles bring back 5.2% against −1.9% for random. Over the whole model, the two are equal.
- **Keeping some poles can make the loss worse than ablating all of them.** On GPT-2 L2, the 13 VERIFIED poles kept give a loss above the fully ablated layer (recovered −0.34). Partial restoration can move the layer's output to a place the next layers never see in training. So a negative share doesn't mean that the poles are wrong. The same effect is smaller on 8 more GPT-2 layers and on Qwen2.5-0.5B L7.
- **Qwen2.5-1.5B has too few VERIFIED poles to measure.** 39 poles over 28 layers give shares that round to zero.

## Limits

- **Mean ablation is a strong intervention.** It takes the layer off its normal path, and the negative shares show that partial restoration is not additive. Resample ablation, or replacing each VERIFIED pole with its simulated activation, would test the explanations, not only the units. That is the issue's second method, for a later run.
- **One layer at a time.** The share for the whole model is a weighted sum of single-layer shares. Ablating all layers at once destroys the model, so it can't measure coverage now.
- **Small samples.** 8,192 tokens, one corpus, one seed for the windows. The random baseline is 5 draws.
- **A unit is kept whole or not at all.** A VERIFIED pole keeps all of its activations, including those its explanation doesn't cover.

## What this means

- The metric works, and it gives the registry its first number for how much of a model it explains. It should be rerun at each release (`open-interpretability coverage --model M`) and shown on the site (a follow-up issue).
- On GPT-2, VERIFIED poles do no better than random ones at keeping the loss. One reading is that the registry favours poles that are easy to explain, not poles that matter to the loss. The planner could weight draws by each pole's effect on the loss.

## Resample ablation (#3487)

Run on 2026-12-04 for issue #3487, with `open-interpretability coverage --ablation resample`. Mean ablation puts a layer off its normal path, and partial restoration then gave negative shares. Resample ablation tests whether those shares come from the method.

- **Method.** Each pole that is not kept takes its value at a random token position of the 64 fit windows. One whole row of the layer is drawn for each test position, so the neurons keep their joint values as in the data. The ablated, kept-VERIFIED and kept-random runs use the same draws, so the three losses differ only in the kept poles. Everything else is as in *Method* above.
- **Data.** The rows are in `registry-coverage-ablations.jsonl`, one per model, layer and ablation. Mean ablation ran again on the same day, so both methods see the same VERIFIED poles. The site still reads `registry-coverage.jsonl`, which this run did not change.

| Model | VERIFIED poles | Mean: recovered | Mean: random | Resample: recovered | Resample: random | Negative layers, mean → resample |
| --- | --- | --- | --- | --- | --- | --- |
| Pythia-70m | 349 | 8.00% | 1.75% | 5.70% | 1.56% | 0 → 0 of 6 |
| GPT-2 | 251 | 8.40% | 0.25% | 6.01% | 0.17% | 7 → 4 of 12 |
| Qwen2.5-0.5B | 407 | 0.82% | 0.19% | 0.67% | 0.07% | 1 → 0 of 24 |

The shares are weighted by each layer's loss rise, as above. "Negative layers" counts the layers where keeping the VERIFIED poles gives a loss above the fully ablated layer.

- **Resample ablation removes the large negative shares.** GPT-2 L10 went from −0.909 under mean ablation to +0.073. Its 15 VERIFIED poles, kept alone, pushed the layer far from its normal output when the other poles sat at their means. The worst GPT-2 layer under resample ablation is L3, at −0.034. The four negative layers left are all within 0.034 of zero.
- **VERIFIED poles still beat random poles of the same count, under both methods.** The lead is about 3.7× on Pythia-70m, 35× on GPT-2 and 9.6× on Qwen2.5-0.5B under resample ablation. VERIFIED poles recover more than random ones in 5 of 6 Pythia layers, 8 of 12 GPT-2 layers and 18 of 24 Qwen2.5-0.5B layers.
- **The shares are smaller under resample ablation, for two different reasons.** On Pythia-70m and GPT-2, resampling gives each position the values of another context, so the fully ablated loss is higher. The summed rise is 39% and 47% larger than under mean ablation. The kept poles bring back about the same loss (within 6%), so their share of a larger rise is smaller. On Qwen2.5-0.5B, the summed rise is 28% smaller, and the kept poles bring back 40% less loss.
- **The order of the models does not change.** GPT-2 and Pythia-70m keep 6–8% of their MLP loss effect, and Qwen2.5-0.5B keeps under 1%.

**Limits.** Qwen2.5-1.5B is not measured: one ablation takes well over half an hour on this machine, and its mean-ablation shares round to zero. Each method has one seed for the windows and one draw of rows per layer. Like mean ablation, resample ablation keeps a VERIFIED pole's real activations, so it still tests the units and not the explanations. The issue's other method, replacing each VERIFIED pole with its simulated activation, is the test of the explanations.

## Simulated activations (#3487)

Run on 2026-12-04 for issue #3487, with `open-interpretability coverage --simulation`. The runs above keep each VERIFIED pole's real activations, so they test the units. This run gives each VERIFIED pole the activations that a simulator predicts from its explanation alone, so it tests the explanations.

- **Method.** `coverage --emit-simulation DIR` writes one prompt for each VERIFIED pole. The prompt has the pole's explanation and the 16 test windows, with each token numbered, and no activation. The `explanation-judge` subagent (claude-haiku-5-5) answers each prompt with the tokens where the pole fires, each with a value from 1 to 10. A pole's simulated activation at a token is value / 10 × the record's `max_activation`, with the pole's sign. It is 0 at each token that the answer does not list. `coverage --simulation DIR` then sets each VERIFIED pole to its simulated activation and ablates every other pole, as in the runs above. The code is in `openinterpretability/coverage_simulation.py`.
- **Data.** GPT-2 only: 251 VERIFIED poles, 251 answers. The answers are in `registry-coverage-simulation/openai-community--gpt2/`, one JSON file for each pole. The rows are in `registry-coverage-simulated.jsonl`, one per layer and ablation. Each row also has the real-activation share and the random share, measured on the same windows.
- **Sample.** 16 test windows of 128 tokens (2,048 tokens), not 64. Each prompt holds every test window, and 64 windows would give prompts of over 8,000 tokens. So the real-activation shares here are not the same as in the tables above.

| Ablation | Layers | Real activations | Simulated activations | Random poles, same count |
| --- | --- | --- | --- | --- |
| Resample | all 12 | 6.23% | 5.43% | 0.16% |
| Resample | L1–L11 | 2.12% | 0.41% | 0.07% |
| Mean | 11 (not L6) | 7.37% | 5.05% | 0.23% |
| Mean | L1–L11 (not L6) | −2.37% | −3.70% | −0.20% |

The shares are weighted by each layer's loss rise, as above. Under mean ablation, L6 has no loss rise on these windows (−0.0045), so it has no share.

- **L0 holds most of the effect, and its explanations keep most of it.** L0 gives 75% of the summed loss rise under resample ablation, and 90% under mean ablation. Its 23 VERIFIED poles bring back 7.6% of the L0 rise with real activations and 7.1% with simulated ones (resample). Under mean ablation the two are 8.5% and 6.1%.
- **After L0, the explanations keep about a fifth of what the units keep.** Under resample ablation, layers L1–L11 bring back 2.12% with real activations and 0.41% with simulated ones. That is still about 6 times the random share.
- **L10 is the exception.** Its 15 VERIFIED poles bring back 18.1% with real activations and 14.1% with simulated ones (resample).
- **The simulated share is below the random share in 8 of 12 layers (resample).** The real share is below it in 5 of 12. In those layers, setting a pole to a predicted activation, with 0 at every token that the answer leaves out, moves the layer further from its normal output than a random kept pole does.
- **Mean ablation is too noisy for the small layers on this sample.** After L0, the mean-ablation rises are 0.01–0.13 nats. Single poles then swing the share by tens of points: L3 is −0.523 with real activations and +0.038 with simulated ones, and L10 is −0.014 and −0.291. Use the resample rows for the comparison.

**Limits.**

- **One simulator, one pass.** Each pole has one answer from one model. A stronger simulator, or the mean of several answers, could predict more. Some answers say that their token numbers can be off by one.
- **The scale is fixed.** A value of 10 is the record's `max_activation`, and a token left out is 0. A pole whose real activation is often small and above 0 loses that part.
- **16 windows, one seed, GPT-2 only.** Pythia-70m and Qwen2.5-0.5B need 349 and 407 more answers.

**What this means.** On GPT-2, the registry's explanations keep most of what the units keep, but almost all of that is in L0. In the deeper layers, the explanations keep a small part of the units' effect. This is the gap between "the unit matters" and "the explanation says why". It is the measure that a better explanation would raise.
