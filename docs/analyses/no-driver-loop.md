# Experiments without a driving session: paired measurement

Run on 2026-12-07 for issue #9215. The six per-run rows are in [`no-driver-loop.jsonl`](no-driver-loop.jsonl). Both arms ran in temporary scratch state and removed their records afterward, so none of the six records entered the registry. Reported, not gated.

The question: how much do tokens, reported cost, and wall time drop when `open-interpretability loop --ask` runs steps 1–9 directly instead of a driving Claude Code session?

## Method

- **Units.** Three unstudied `EleutherAI/pythia-70m` positive-pole neurons drawn with `random.Random(9215)`: `L1/N1793+`, `L1/N1571+`, and `L5/N197+`.
- **Shared settings.** Both arms used the same weekly corpus (`EleutherAI--pythia-70m-2026-W50.jsonl`), `--window-tokens 512`, `deepseek` (`deepseek-flash[1m]`) for proposer and reviewer, and Jev (`typesafe/jev-latest`) as judge. Both arms skipped the mock-reviewer step so the step lists matched.
- **Arms.**
  - *Driver (before):* one `open-interpretability claude-session --driver deepseek-flash[1m] --provider deepseek --tools experiment` running the printed `next --steps` commands.
  - *No-driver (after):* `experiment_run.Runner` running the same steps in-process, with `open-interpretability ask --provider deepseek` for `neuron-proposer`, `neuron-reviewer`, and the token check.
- **Order.** Arm order alternated across units (`no_driver` first on `L1/N1793+` and `L5/N197+`, `driver` first on `L1/N1571+`). Every layer scan hit the local scan cache after the first scan on that layer.
- **Accounting.** Token counts come from `loop_tokens.read_session` (`modelUsage` across the session and its subagents), summed over all `ask` sessions in the no-driver arm. Reported USD is `total_cost_usd` from Claude Code's JSON output.

## Results

| Unit | Arm | Sessions | Total tokens | Cache reads | Output tokens | Reported USD | Wall time (s) | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| L1/N1793+ | driver | 1 | 3,087,854 | 2,813,696 | 173,833 | $6.25 | 891.1 | NEEDS_REVISION |
| L1/N1793+ | no_driver | 3 | 1,989,636 | 1,631,744 | 208,418 | $6.77 | 2,215.8 | VERIFIED |
| L1/N1571+ | driver | 1 | 5,705,329 | 5,239,424 | 306,080 | $11.07 | 1,719.8 | VERIFIED |
| L1/N1571+ | no_driver | 3 | 3,581,039 | 3,227,392 | 193,840 | $7.26 | 1,395.8 | VERIFIED |
| L5/N197+ | driver | 1 | 4,482,601 | 4,191,744 | 165,988 | $6.87 | 967.5 | VERIFIED |
| L5/N197+ | no_driver | 3 | 2,352,589 | 2,044,800 | 150,469 | $5.57 | 840.1 | VERIFIED |

Totals across the three paired units:

| Metric | Driver (before) | No-driver (after) | Change |
| --- | ---: | ---: | ---: |
| Total tokens | 13,275,784 | 7,923,264 | −40.3% |
| Mean tokens / unit | 4,425,261 | 2,641,088 | −40.3% |
| Cache-read tokens | 12,244,864 | 6,903,936 | −43.6% |
| Output tokens | 645,901 | 552,727 | −14.4% |
| Reported USD | $24.20 | $19.60 | −19.0% |
| Wall time (s) | 3,578.4 | 4,451.7 | +24.4% |
| VERIFIED | 2 / 3 | 3 / 3 | +1 |

- **Tokens dropped on every unit:** −35.6% on `L1/N1793+`, −37.2% on `L1/N1571+`, and −47.5% on `L5/N197+`. Overall total tokens fell 40.3%, and cache reads fell 43.6%.
- **Why the saving is 40% here rather than 77% from #9159.** `deepseek-flash[1m]` uses long reasoning traces inside `neuron-proposer` and `neuron-reviewer` (150k–208k output tokens per experiment). That makes the subagents a larger share of total tokens than Haiku subagents were in #9159. Each `open-interpretability ask` call also starts a short wrapper session around the subagent.
- **Wall time.** The no-driver arm was 18.8% faster on `L1/N1571+` and 13.2% faster on `L5/N197+`. On `L1/N1793+`, the no-driver proposer took 23 requests and 2,215.8 s, which pulled the three-unit mean up.
- **Verdicts.** The no-driver arm verified 3 of 3 units, against 2 of 3 for the driver arm. The protocol and prompts did not change.

## Limits

- **Small sample.** Three units show a consistent token reduction, not a precise estimate of wall-time variance or verdict rate.
- **One provider.** The Anthropic Claude Code login had hit its weekly limit during the run, so both arms used `deepseek` (`deepseek-flash[1m]`). Providers with shorter subagent traces should see a larger fractional drop from removing the driver.
- **Reported USD.** Claude Code's `total_cost_usd` estimates cost with its built-in table rather than DeepSeek's list prices. Treat the USD column as a relative proxy alongside the exact token counts.
- **Model cache.** The standalone measurement harness did not enable `runner_cache.keep()`. Full `open-interpretability loop --ask` runs keep the model loaded across steps and iterations, which saves further wall time.

## Next

- Switch unattended loops to `scripts/experiment-loop.sh --ask <provider>` or `open-interpretability loop --ask <provider>` to drop driving-session tokens.
- Call the provider API directly for `neuron-proposer` and `neuron-reviewer` when tool use is not needed, to remove the remaining wrapper-session overhead of `ask`.
