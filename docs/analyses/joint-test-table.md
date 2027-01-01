# Joint test table: simulation, steering, and sister transfer over 200 units

Issue #15706. Built for latent class analysis of the probe verdict (#9057). Latent class models (Hui & Walter, 1980) estimate each test's sensitivity and specificity without a gold standard. They use multiple imperfect tests measured on the same units across populations with different prevalences.

The stored per-unit table is in [`joint-test-table.jsonl`](joint-test-table.jsonl) (200 rows), its summary in [`joint-test-table.json`](joint-test-table.json), and its JSON Schema in [`schema/joint-test-table-0.1.json`](../../schema/joint-test-table-0.1.json).

## Sample

200 GPT-2 small (`openai-community/gpt2`) positive MLP neuron poles, shuffled under opaque blinded identifiers (`j000`–`j199`) with seed `15706`:

- **80 untrained-null units:** all 40 units from [`untrained-null.jsonl`](untrained-null.jsonl) (seed 3202, 20 trained + 20 random-init `init_seed = 0`) and all 40 units from [`untrained-null-3794.jsonl`](untrained-null-3794.jsonl) (seed 3794, 20 trained + 20 random-init `init_seed = 1`). Together: 40 trained (18 early L0–5, 22 late L6–11) and 40 random-init (18 early, 22 late).
- **120 trained registry units:** drawn uniformly from non-sister positive GPT-2 poles in `wiki/experiments/openai-community--gpt2`. The draw excludes the 40 untrained-null `(layer, neuron)` pairs and errata set-asides. It stratifies into 60 early (L0–5) and 60 late (L6–11) poles without stratifying by verdict.
- **Totals:** 160 trained units (78 early, 82 late, with 65 `VERIFIED`, 81 `NEEDS_REVISION`, 14 `REJECTED`) and 40 untrained units (18 early, 22 late, with 5 `VERIFIED`, 23 `NEEDS_REVISION`, 12 `REJECTED`).

## Method

Each unit gets four tests on `corpus.jsonl`. DeepSeek Flash (`deepseek-flash`, `effort="none"` through `openinterpretability.ask_direct`) answers every LLM judge prompt blind to arm, source, and probe verdict:

1. **Probe verdict (`probe`).** Stored `VERIFIED` / `NEEDS_REVISION` / `REJECTED` outcome, balanced accuracy, specificity, and sensitivity from the untrained-null studies or registry records.
2. **Simulation and held-out explanation scores (`simulation`, `own_score`).** Drawn from 4,000 32-token windows cut from `corpus.jsonl` after holding out each unit's top-example documents:
   - Per-token simulation on 30 balanced windows (3 active windows per quantile across 5 quantiles + 15 inactive windows). Metrics: per-token Pearson *r*, window-peak Spearman ρ, window AUROC, and window balanced accuracy.
   - Held-out detection (up to 25 active + 25 inactive windows), fuzzing with matched-shape decoys, and `sentence-transformers/all-MiniLM-L6-v2` embedding AUROC.
3. **Steering reading (`steering`).** Uniform `steering_samples` run across all 200 units on 5 neutral prompts with greedy 24-token continuations. Conditions include baseline, ablated, clamped at 1×/2×/4× `max_activation`, matched random control at 1×/2×/4×, and prompting with the explanation text. `SteeringJudge` scores concept rates, lift over baseline and control, next-token KL, and fluency.
4. **Sister search and explanation transfer (`sister_transfer`).** Sister search runs `openinterpretability.harness.readouts.sister_passes.search` over `corpus.jsonl`:
   - **Trained arm (160 units):** searched against `Qwen/Qwen2.5-0.5B`.
   - **Untrained arm (40 units, init seeds 0 and 1):** searched against a fresh random-init GPT-2 (`init_seed = 2`), giving both arms an identical sister-search procedure.
   - For every unit, the pipeline scores the source explanation on the closest sister pole's held-out windows (detection, fuzzing, and `all-MiniLM-L6-v2` embedding AUROC).

## Reproduce

```bash
uv run python scripts/joint_test_table.py run --work-dir WORK_DIR --device auto
```

Individual stages (`sample`, `sisters`, `measure`, `judge`, `collect`, `schema`) are resumable under `--work-dir`.

## Coverage

Every primary test covers 99.5%–100% of the 200 units (exceeding the 90% target):

| Test metric | Units with result | Coverage | Notes |
| --- | ---: | ---: | --- |
| `probe_verdict` | 200 / 200 | 100.0% | Stored verdict and metrics |
| `simulation_window_ba` | 200 / 200 | 100.0% | Balanced accuracy & AUROC on 30 balanced windows |
| `simulation_pearson` | 143 / 200 | 71.5% | `null` on 57 units where judge predicted 0 firing tokens |
| `own_detection_ba` | 200 / 200 | 100.0% | Held-out window detection |
| `own_fuzzing_ba` | 200 / 200 | 100.0% | Matched-shape token fuzzing |
| `own_embedding_auroc` | 200 / 200 | 100.0% | `all-MiniLM-L6-v2` cosine AUROC |
| `steering_concept_rate` | 200 / 200 | 100.0% | Blinded steering judge + KL + fluency |
| `sister_search` | 200 / 200 | 100.0% | Trained → Qwen2.5-0.5B, untrained → random GPT-2 seed 2 |
| `transfer_detection_ba` | 200 / 200 | 100.0% | Source explanation on closest sister pole |
| `transfer_fuzzing_ba` | 199 / 200 | 99.5% | 1 sister pole had 0 active held-out windows |
| `transfer_embedding_auroc` | 200 / 200 | 100.0% | `all-MiniLM-L6-v2` on sister pole windows |

## Summary by arm and verdict

| Metric | Trained mean (n = 160) | Untrained mean (n = 40) | AUROC trained > untrained | Trained VERIFIED (n = 65) | Trained not VERIFIED (n = 95) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Probe `VERIFIED` rate | 40.6% | 12.5% | 0.641 | 100.0% | 0.0% |
| Probe balanced accuracy | 0.786 | 0.662 | 0.756 | 0.888 | 0.716 |
| Simulation Pearson *r* | 0.197 (n = 120) | 0.084 (n = 23) | 0.684 | 0.247 (n = 45) | 0.167 (n = 75) |
| Simulation Spearman ρ | 0.295 (n = 120) | 0.111 (n = 23) | 0.697 | 0.356 (n = 45) | 0.258 (n = 75) |
| Simulation window AUROC | 0.581 | 0.523 | 0.658 | 0.586 | 0.578 |
| Simulation window BA | 0.568 | 0.509 | 0.669 | 0.582 | 0.559 |
| Own detection BA | 0.556 | 0.524 | 0.675 | 0.568 | 0.548 |
| Own fuzzing BA | 0.567 | 0.531 | 0.664 | 0.570 | 0.565 |
| Own embedding AUROC | 0.550 | 0.490 | 0.683 | 0.560 | 0.543 |
| Steering best clamped rate | 0.114 | 0.005 | 0.630 | 0.095 | 0.126 |
| Steering lift over control | 0.063 | 0.000 | 0.569 | 0.071 | 0.057 |
| Sister correlation *r* | 0.313 | 0.151 | 0.899 | 0.313 | 0.313 |
| Mutual sister above rotated | 11.9% | 2.5% | 0.547 | 10.8% | 12.6% |
| Transfer detection BA | 0.578 | 0.527 | 0.627 | 0.607 | 0.557 |
| Transfer fuzzing BA | 0.598 (n = 159) | 0.518 | 0.707 | 0.618 | 0.584 (n = 94) |
| Transfer embedding AUROC | 0.557 | 0.506 | 0.633 | 0.581 | 0.541 |

### Early (L0–5) vs late (L6–11) layers

| Stratum | Units | Probe `VERIFIED` | Sim window BA | Own detection BA | Steering lift (control) | Sister *r* | Transfer detection BA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Trained early | 78 | 46.2% | 0.575 | 0.559 | 0.049 | 0.309 | 0.576 |
| Trained late | 82 | 35.4% | 0.561 | 0.554 | 0.076 | 0.317 | 0.579 |
| Untrained early | 18 | 11.1% | 0.522 | 0.531 | 0.000 | 0.165 | 0.518 |
| Untrained late | 22 | 13.6% | 0.499 | 0.517 | 0.000 | 0.139 | 0.534 |

## Limits

- **Untrained arm size.** The untrained population has 40 units (from #3202 and #3794), matching option 1.1. Stratifying the untrained arm by early (18) vs late (22) leaves small cell counts.
- **Single judge model and reasoning mode.** All LLM judge scores use `deepseek-flash` with `effort="none"`. Because simulation, detection, fuzzing, steering, and transfer share one judge family, #9057 should model residual dependence among LLM-judged tests. It can also compare them against judge-free metrics (`own_embedding_auroc`, `sister_pearson`, `transfer_embedding_auroc`).
- **Explanation text as steering target.** Most older GPT-2 records and all untrained-null units lack a separate `output_effect`, so uniform steering passes `explanation` for all 200 units.
- **Zero-prediction simulation rows.** On 57 units (40 trained, 17 untrained), the simulator predicted 0 firing tokens across all 30 windows. Per-token Pearson *r* and Spearman ρ are `null` for those rows, while window balanced accuracy (`0.5`) and window AUROC (`0.5`) stay defined for all 200 units.
- **Single model family.** All 200 source units are GPT-2 small positive poles.
