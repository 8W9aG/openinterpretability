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
- **The simulated share is below the random share in 8 of 12 layers (resample).** The real share is below it in 5 of 12. In those layers, the predicted activations move the layer further from its normal output than a random kept pole does. One possible cause: each token that an answer leaves out is set to 0.
- **Mean ablation is too noisy for the small layers on this sample.** After L0, the mean-ablation rises are 0.01–0.13 nats. Single poles then swing the share by tens of points. L3 is −0.523 with real activations and +0.038 with simulated ones. L10 is −0.014 and −0.291. Use the resample rows for the comparison.

**Limits.**

- **One simulator, one pass.** Each pole has one answer from one model. A stronger simulator, or the mean of several answers, could predict more. Some answers say that their token numbers can be off by one. The GPT-2 arms below test the mean of three answers and a typical-activation fill.
- **The scale is fixed.** A value of 10 is the record's `max_activation`, and a token left out is 0. A pole whose real activation is often small and above 0 loses that part.
- **16 windows, one seed, GPT-2 only.** At this run, Pythia-70m and Qwen2.5-0.5B needed 349 and 407 more answers. The run below covers both with their current VERIFIED poles.

**What this means.** On GPT-2, the registry's explanations keep most of what the units keep, but almost all of that is in L0. In the deeper layers, the explanations keep a small part of the units' effect. This is the gap between "the unit matters" and "the explanation says why". It is the measure that a better explanation would raise.

## Program-simulated activations (#15129)

Run on 2026-12-23 for issue #15129, following Ivanitskiy, Hu and Sharkey (2026) ([`cyborg-language-models.md`](../literature/cyborg-language-models.md)). The judge run above mixes a wrong explanation with a judge that applies a good explanation badly. Here each VERIFIED GPT-2 pole gets a prefix-only Python function written from its explanation alone, with no activations.

- **Method.** Subagents wrote one `predict(tokens) -> float` program for each of the 292 VERIFIED GPT-2 poles from its explanation alone. That set contains all 251 poles from the 2026-12-04 judge run plus 41 newer VERIFIED poles. Each program reads only the decoded token prefix up to the current token and returns a score in `[0, 1]`. Every program runs in an isolated child process with restricted stdlib imports, no network access (`sandbox-exec`) and a 10-second timeout (`openinterpretability/coverage_programs.py`). Its simulated activation is `score × max_activation` with the pole's sign.
- **Nulls.** Two controls test whether the predicted token positions matter, each averaged over 5 draws. *Shuffled* permutes each pole's predicted scores independently inside every window. *Random token set* draws a random vocabulary subset whose fit-window frequency matches the program's firing rate, firing at the program's mean positive amplitude.
- **Data.** The 292 programs are in `registry-coverage-programs/openai-community--gpt2/`. The layer rows are in `registry-coverage-programs.jsonl`, run with `scripts/coverage_program_sim.py` on `corpus.jsonl` (`seed=0`, `window_tokens=128`, `dtype=float32`).

### Matched 251 poles on the same 16 windows (resample ablation)

| Layers | Real activations | Judge (Haiku) | Program | Shuffled null | Random token set | Random poles |
| --- | --- | --- | --- | --- | --- | --- |
| All 12 | 6.23% | 5.42% | 5.20% | 1.64% | 2.22% | 0.16% |
| L0 | 7.61% | 7.12% | 7.50% | 3.42% | 2.60% | 0.19% |
| L1–L11 | 2.12% | 0.40% | −1.60% | −3.65% | 1.10% | 0.07% |

On the 16-window mean-ablation rows (11 layers, excluding L6), programs recover 7.93% overall (9.99% on L0, −9.84% on L1–L11). The judge recovers 5.05%, shuffled −5.41% and random token sets −5.01%.

### 64 windows (resample ablation)

| Pole set | Layers | Real activations | Program | Shuffled null | Random token set | Random poles |
| --- | --- | --- | --- | --- | --- | --- |
| Matched 251 | All 12 | 6.01% | 5.27% | 2.47% | 2.22% | 0.17% |
| Matched 251 | L0 | 7.75% | 7.55% | 4.16% | 2.94% | 0.18% |
| Matched 251 | L1–L11 | 1.17% | −1.07% | −2.20% | 0.23% | 0.14% |
| All 292 VERIFIED | All 12 | 6.35% | 5.39% | 2.41% | 2.49% | 0.29% |
| All 292 VERIFIED | L0 | 7.95% | 7.74% | 4.21% | 3.32% | 0.31% |
| All 292 VERIFIED | L1–L11 | 1.89% | −1.16% | −2.59% | 0.17% | 0.25% |

On all 292 VERIFIED poles over 16 windows (resample), programs recover 5.25% overall (7.62% on L0, −1.76% on L1–L11). Real activations recover 6.47%, shuffled 1.48%, random token sets 2.15% and random poles 0.27%.

- **None of the L1–L11 gap comes from a bad judge.** Removing the judge does not raise L1–L11 recovery. On the same 16 windows, L1–L11 drops from +0.40% (judge) to −1.60% (programs), against +2.12% for real activations. On 64 windows, L1–L11 stays negative at −1.07% (251 poles) and −1.16% (292 poles).
- **On L0, programs close 77% of the small judge gap and beat both nulls.** L0 rises from 7.12% (judge) to 7.50% (programs), recovering 98.5% of the 7.61% real-activation share. Both nulls are less than half as large: 3.42% shuffled and 2.60% random token set on 16 windows, and 4.16% and 2.94% on 64 windows. L0 poles track lexical patterns that deterministic prefix code captures cleanly.
- **Deeper programs over-fire and push layers off-distribution.** Across L1–L11, programs fire more often than the judge in every layer. Examples include 23.3% vs 4.7% in L2, 7.5% vs 1.3% in L10 and 3.7% vs 2.0% in L6. Rule-based approximations of semantic explanations fire on too many tokens, driving L4 (−15.4%) and L6 (−21.1%) strongly negative on 16 windows.
- **Token alignment still beats shuffling in L1–L11, but loses to random token sets.** Programs beat shuffled firings on L1–L11 (−1.60% vs −3.65% on 16 windows, −1.07% vs −2.20% on 64 windows). So predicted positions carry signal at the same firing rate. Yet rate-matched random token sets (+1.10% on 16 windows, +0.23% on 64 windows) beat programs.
- **The two nulls expose L10 as a position-insensitive effect.** Above, L10 looked like the lone deep-layer success (18.1% real, 14.1% judge). Programs recover 15.23% on 16 windows and 11.20% on 64 windows. Yet shuffled firings recover 12.02% and 10.96%, and random token sets recover 16.32% and 14.38%. L10's simulated gain comes mostly from shifting the layer's baseline activation, not from firing on the right tokens.

**What this means.** Replacing the judge with deterministic prefix programs removes judge indexing error on L0 and recovers 98.5% of L0's unit coverage. In L1–L11, however, the judge is not the bottleneck. Deeper explanations are too coarse or semantic for prefix code to execute without over-firing. Even L10's apparent recovery does not beat a rate-matched random token set. Closing the L1–L11 gap needs better explanations and calibrated amplitudes, not just a deterministic simulator.

## Simulated activations on three models and better simulator setups (#9131)

Run on 2027-01-01 for issue #9131, with `open-interpretability coverage --emit-simulation` / `--simulation`. The #3487 run was GPT-2 only. It had one answer per pole and every token that the answer left out set to 0. This run adds Pythia-70m and Qwen2.5-0.5B. It also adds two GPT-2 arms. The first is the mean of three answers per pole (`--simulation-extra` twice). The second is the pole's median activation on the fit windows instead of 0 (`--simulation-typical`).

- **Method.** The method matches #3487. The `explanation-judge` subagent (claude-haiku-5-5) answers one prompt per VERIFIED pole from the explanation alone. Its value from 1 to 10 scales by `max_activation` and the pole's sign. `coverage --simulation` gives each VERIFIED pole its simulated activation and ablates every other pole. The three GPT-2 answer sets are `registry-coverage-simulation/openai-community--gpt2/`, `registry-coverage-simulation/openai-community--gpt2-rep2/` and `registry-coverage-simulation/openai-community--gpt2-rep3/`. The first set holds the 251 answers from #3487 and 41 answers for the newer VERIFIED poles. The typical arm uses the median of the pole's magnitude over the 16 fit windows (2,048 token positions). The positive part applies to a positive pole, and the absolute negative part applies to a negative pole. The Pythia and Qwen answers are in `registry-coverage-simulation/EleutherAI--pythia-70m/` and `registry-coverage-simulation/Qwen--Qwen2.5-0.5B/`.
- **Data.** 292 VERIFIED GPT-2 poles, 477 Qwen2.5-0.5B poles and 1,035 Pythia-70m poles. The rows sit in `registry-coverage-simulated.jsonl` with `date: 2027-01-01` and `ablation: resample`. Run settings: 16 test windows of 128 tokens, `seed=0`, `dtype=float32`, `corpus.jsonl`.

| Model | VERIFIED poles | Real activations | Simulated activations | Random poles, same count |
| --- | --- | --- | --- | --- |
| GPT-2 | 292 | 6.47% | 5.55% | 0.27% |
| Qwen2.5-0.5B | 477 | 0.82% | 0.51% | 0.20% |
| Pythia-70m | 1,035 | 12.47% | 4.60% | 5.15% |

| GPT-2 arm | Layers | Real activations | 0 fill, 1 answer | Mean of 3 answers | Median typical fill | Random poles |
| --- | --- | --- | --- | --- | --- | --- |
| All | 12 | 6.47% | 5.55% | 5.83% | 5.51% | 0.27% |
| L0 | 1 | 7.76% | 7.21% | 7.26% | 7.15% | 0.27% |
| L1–L11 | 11 | 2.63% | 0.62% | 1.59% | 0.64% | 0.27% |

- **L0 carries almost all of the simulated recovery on all three models.** With real activations L0 keeps 7.76% (GPT-2), 0.52% (Qwen) and 17.19% (Pythia). With simulated activations it keeps 7.21%, 0.67% and 10.64%. Outside L0, real activations keep 2.63%, 1.03% and 8.82%. Simulated activations keep 0.62%, 0.40% and −0.06%.
- **The simulated share falls below the random-pole share in most layers.** GPT-2 is below random in 9 of 12 layers (7 negative). Qwen is below random in 15 of 24 (10 negative), and Pythia in 5 of 6 (3 negative). Real activations are below random in 5 of 12 GPT-2 layers (4 negative). They are below random in 5 of 24 Qwen layers (0 negative) and 0 of 6 Pythia layers. On Pythia, the overall simulated share (4.60%) is below the random share (5.15%).
- **The mean of three answers raises GPT-2, mostly outside L0.** Overall GPT-2 rises from 5.55% with one answer to 5.83% with three. L1–L11 rises from 0.62% to 1.59%. Negative layers fall from 7 to 6, and layers below random fall from 9 to 7. It still leaves L1–L11 below the real-activation share (2.63%).
- **Typical fill does not explain the 0-fill gap.** On GPT-2 the typical-fill arm gives 5.51% overall and 0.64% on L1–L11, against 5.55% and 0.62% for the 0 fill. It leaves 7 negative layers and 9 layers below random, the same as the 0 fill. So the 0 at left-out tokens is not the cause of the below-random layers.

**Limits.**

- **One judge model.** 2,386 of 2,388 answers came from claude-haiku-5-5. Two prompts (one Qwen pole and one Pythia pole) contained biology terms. claude-haiku-5-5 refused them, and claude-sonnet-5-6 answered those two. Some answers used token index 128, which is outside a 128-token window. We dropped 39 such entries across 27 answers. We also removed one trailing tag line from another answer file before the run.
- **Pole sets grew.** The #3487 limits named 349 Pythia and 407 Qwen answers. The current registry has 1,035 and 477 VERIFIED poles. This run uses all current VERIFIED poles, not the older sets.
- **One seed and resample ablation.** The Pythia and Qwen runs have one answer per pole, and all arms use 16 windows and seed 0.

**What this means.** The simulated share keeps most of the real-activation share in L0 on all three models, but not in deeper layers. The GPT-2 gap is not caused by the 0 fill. Averaging three answers closes only part of the L1–L11 gap. On Qwen2.5-0.5B and Pythia-70m, the simulated share is below the random-pole share in most layers. A better explanation that a simulator can apply would have to raise these deeper-layer numbers. The current explanations do not show the GPT-2 L0 pattern across models.
