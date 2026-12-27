# Experiment throughput: path to 100× cheaper and faster audits

Issue #8062 sets a 100× throughput goal: move from about 140 records a day to about 14,000, without weakening the protocol. Two machines run the workload, so both token spend and wall time bind. This analysis measures the current baseline from stored records and builds a per-record cost and wall-time model. It estimates every lever, checks Jev for the judge role, and orders the work.

## Method and sample

Measurements read `submission.provenance.costs`, `submission.provenance.environment`, and `verdict.status` from the registry JSON files in `wiki/experiments/`.

- **Daily throughput window:** 2026-11-17 through 2026-12-01 (2,127 records with recorded costs). Mean daily output from 2026-11-17 through 2026-11-28 was 137 records a day. The peak day was 2026-11-29 with 322 records.
- **Primary baseline window:** 2026-11-28 through 2026-12-01 (`n = 717` records with costs: 533 `pythia-70m`, 64 `gpt2`, 63 `Qwen2.5-0.5B`, and 57 `Qwen2.5-1.5B`).
- **Issue #8062 reconciliation window:** 2026-11-29 20:03 UTC through 2026-11-30 12:05 UTC (`n = 202` records). Median wall time is 450.9 s (issue reported 451 s), median subagent cost is $0.633 (issue reported $0.64), and 62 of 202 records (30.7%) reached `VERIFIED`.
- **Proposer comparison window:** 2026-11-24 through 2026-12-01 (`n = 1,123` records across Claude Opus, DeepSeek Flash, and Muse Spark).
- **CLI startup measurement:** three local runs of `uv run open-interpretability --help` on Apple silicon took 1.94 s, 1.35 s, and 1.37 s (median 1.37 s per invocation).
- **Stored judge prompts:** `exchange/**/score.*.prompt.md` currently holds 1,555 prompts (17.10 MB total). That includes 804 detection prompts (median 10,298 bytes) and 751 fuzzing prompts (median 8,979 bytes).

Recorded stage times cover only `open-interpretability` commands and subagent wait times. Driver session turns, `make build`, and GitHub Actions wait times sit outside `provenance.costs` and enter the per-record model separately.

## Baseline by model and device

Across the 717 recent records (`2026-11-28` to `2026-12-01`), 220 reached `VERIFIED` (30.7%). Because about 3.26 records run for each `VERIFIED` pole, cost and wall time per `VERIFIED` pole are more than triple the per-record figures.

### Overall and by model (`2026-11-28` to `2026-12-01`)

| Slice | n | VERIFIED | Median wall | Mean wall | p90 wall | Median cost | Mean cost | Median prompt tok | Wall / VERIFIED | Cost / VERIFIED |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All recent | 717 | 220 (30.7%) | 615.1 s | 1,654.9 s | 3,131.3 s | $0.584 | $0.536 | 662k | 5,393 s (89.9 m) | $1.75 |
| `pythia-70m` | 533 | 152 (28.5%) | 518.0 s | 919.5 s | 1,641.6 s | $0.643 | $0.635 | 715k | 3,224 s (53.7 m) | $2.23 |
| `Qwen2.5-0.5B` | 63 | 32 (50.8%) | 801.5 s | 1,670.5 s | 3,915.6 s | $0.179 | $0.252 | 429k | 3,289 s (54.8 m) | $0.50 |
| `Qwen2.5-1.5B` | 57 | 20 (35.1%) | 2,397.4 s | 2,949.7 s | 6,238.6 s | $0.229 | $0.309 | 520k | 8,407 s (140.1 m) | $0.88 |
| `gpt2` | 64 | 16 (25.0%) | 1,091.0 s | 6,611.0 s | 4,514.3 s | $0.066 | $0.196 | 376k | 26,444 s (440.7 m) | $0.79 |

### By model and device (`2026-11-28` to `2026-12-01`, slices with `n >= 5`)

| Model | Device / backend | n | VERIFIED | Median wall | Mean wall | Median cost | Wall / VERIFIED | Cost / VERIFIED |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `pythia-70m` | `cpu` | 336 | 98 (29.2%) | 494.0 s | 947.3 s | $0.668 | 3,248 s | $2.32 |
| `pythia-70m` | `mps:0` | 124 | 32 (25.8%) | 453.9 s | 841.1 s | $0.644 | 3,259 s | $2.39 |
| `pythia-70m` | `cuda:0` | 73 | 22 (30.1%) | 683.1 s | 924.4 s | $0.555 | 3,067 s | $1.59 |
| `Qwen2.5-0.5B` | `cpu` | 29 | 18 (62.1%) | 1,187.3 s | 1,938.7 s | $0.189 | 3,124 s | $0.38 |
| `Qwen2.5-0.5B` | `mps:0` | 19 | 6 (31.6%) | 791.0 s | 1,368.9 s | $0.040 | 4,335 s | $0.47 |
| `Qwen2.5-0.5B` | `cuda:0` | 14 | 8 (57.1%) | 738.7 s | 1,431.7 s | $0.510 | 2,505 s | $0.77 |
| `Qwen2.5-1.5B` | `cpu` | 38 | 16 (42.1%) | 3,466.1 s | 3,730.7 s | $0.287 | 8,861 s | $0.83 |
| `Qwen2.5-1.5B` | `mps:0` | 17 | 3 (17.6%) | 1,112.0 s | 1,425.1 s | $0.075 | 8,076 s | $0.83 |
| `gpt2` | `cpu` / `coreml-ane` | 8 | 0 (0.0%) | 2,524.1 s | 2,713.3 s | $0.224 | — | — |
| `gpt2` | `cpu` | 25 | 8 (32.0%) | 1,422.2 s | 14,916.9 s | $0.000 | 46,615 s | $0.50 |
| `gpt2` | `cuda:0` | 14 | 6 (42.9%) | 672.8 s | 837.1 s | $0.507 | 1,953 s | $0.92 |
| `gpt2` | `mps:0` | 17 | 2 (11.8%) | 95.6 s | 985.7 s | $0.014 | 8,379 s | $0.57 |

Hardware choice matters most on `Qwen2.5-1.5B`: MPS runs 3.1× faster than CPU (1,112 s vs 3,466 s median). On `pythia-70m`, LLM stages dominate, so CPU, MPS, and CUDA sit within 230 s of one another. Long-running DeepSeek and Muse sessions inflate the `gpt2` CPU mean.

## Cost and wall-time model for one record

### Stage wall-time breakdown (`n = 717`)

| Stage | Calls / rec | Median / rec | Mean / rec | Share of total time | `pythia-70m` med | `Qwen2.5-0.5B` med | `Qwen2.5-1.5B` med | `gpt2` med |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `reviewer` | 1 | 117.6 s | 769.7 s | 45.1% | 109.3 s | 170.5 s | 140.4 s | 238.9 s |
| `scan` | 1 | 244.4 s | 449.4 s | 17.3% | 76.3 s | 677.7 s | 1,166.5 s | 328.2 s |
| `proposer` | 1 | 156.9 s | 275.3 s | 15.2% | 156.0 s | 117.0 s | 156.2 s | 303.6 s |
| `judge` (2×) | 2 | 39.5 s | 163.5 s | 9.6% | 37.4 s | 57.7 s | 55.1 s | 232.1 s |
| `input_attribution` | 1 | 8.0 s | 110.5 s | 3.9% | 7.2 s | 10.9 s | 335.9 s | 1.6 s |
| `lenses` | 1 | 23.0 s | 89.2 s | 3.1% | 20.8 s | 26.7 s | 677.2 s | 8.2 s |
| `heldout_windows` | 1 | 18.5 s | 40.6 s | 2.4% | 18.6 s | 12.7 s | 31.0 s | 7.1 s |
| `model_load` | 5 | 12.2 s | 17.4 s | 1.1% | 11.7 s | 15.2 s | 24.4 s | 11.4 s |
| `causal_metrics` | 1 | 5.0 s | 12.7 s | 0.8% | 5.0 s | 4.4 s | 7.3 s | 3.4 s |
| All other stages | 6 | ~15 s | ~31 s | 1.5% | ~13 s | ~18 s | ~48 s | ~12 s |

LLM stages (`reviewer`, `proposer`, and `judge`) account for 69.9% of total recorded wall time across all 717 records. Local compute accounts for 30.1%. On `Qwen2.5-1.5B`, however, local compute dominates: `scan` (1,167 s), `lenses` (677 s), and `input_attribution` (336 s) total 2,180 s (36.3 min) median per explore record before any LLM runs.

### Subagent token and USD breakdown (`2026-11-28` to `2026-12-01`)

| Role | Model | n | Median cost | Median prompt tok | Median completion tok | Raw prompt chars |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `proposer` | `external/claude-opus-5-5` | 487 | $0.5100 | 512.8k | 10.2k | 19.5k (~5k tok) |
| `proposer` | `external/deepseek-flash` | 91 | $0.0791 | 4,173.3k | 86.8k | 19.3k (~5k tok) |
| `proposer` | `external/muse-spark-1.3` | 79 | $0.0110 | 355.3k | 11.5k | 19.4k (~5k tok) |
| `reviewer` | `external/claude-sonnet-5-5` | 514 | $0.1385 | 76.5k | 6.6k | 10.9k (~3k tok) |
| `reviewer` | `external/deepseek-flash` | 94 | $0.0592 | 390.4k | 89.4k | 11.4k (~3k tok) |
| `reviewer` | `external/muse-spark-1.3` | 88 | $0.0075 | 104.6k | 13.7k | 10.5k (~3k tok) |
| `judge` (each) | `external/claude-haiku-5-5` | 1,026 | $0.0031 | 34.5k | 2.6k | 8.0k (~2k tok) |
| `judge` (each) | `external/deepseek-flash` | 181 | $0.0362 | 47.4k | 53.6k | 8.0k (~2k tok) |
| `judge` (each) | `external/muse-spark-1.3` | 173 | $0.0031 | 20.2k | 7.4k | 8.0k (~2k tok) |

### Full per-record model (reference `pythia-70m` explore on Claude stack)

Combining recorded subagent costs with CLI startup (`5 × 1.37 s = 6.9 s`), Haiku driver session cost (`driver-model-pilot.md`: $0.04–0.07, 2.06M–2.76M cached prompt tokens), and per-PR overhead (`open-interpretability wiki`, `make build`, git push, CI wait):

- **Subagent USD:** $0.510 (Opus proposer) + $0.139 (Sonnet reviewer) + $0.006 (2 × Haiku judges) = **$0.655**.
- **Driver USD:** **$0.056** with Haiku driver (~$1.44 with Opus driver).
- **Total USD:** **~$0.71 / record** (~**$2.49 / VERIFIED** at 28.5% yield on `pythia-70m`).
- **Prompt tokens:** 513k (proposer) + 77k (reviewer) + 69k (2 × judges) = **659k subagent prompt tokens**, plus **~2.5M driver tokens** = **~3.16M total prompt tokens / record** (~**11.1M / VERIFIED**).
- **Recorded wall time:** On a scan miss, local stages take 368 s (294 s scan, 12 s `model_load`, 55 s other work, 7 s CLI startup). LLM stages add 302 s (156 s proposer, 109 s reviewer, 37 s judges). Total recorded time is **~670 s** on a miss, or **~400 s** on a scan cache hit. Adding driver turn latency and CI/PR steps puts end-to-end slot time near **8–12 min** per record.

## Lever-by-lever analysis

Wall time and tokens move differently across levers, so the table reports both separately.

### Lever 1: Single direct API call for the proposer and cheaper proposer model (#8208, #3257)

The raw proposer prompt is 19.5k chars (~5k tokens). Yet Claude Code's agent loop makes Opus read **512.8k prompt tokens** on explores and **672k prompt tokens** on revisions (p90 2.17M). Each turn resends the system prompt, three skill files (16.6k–20.2k chars), and `show` output.

Replacing the multi-turn loop with one direct structured API call cuts that overhead sharply. Distilled skills fit in a ~2k-token system prompt, so one call sends **~7k prompt tokens** and ~1.5k completion tokens:

- **Token saving (Opus single call):** 513k → ~7k prompt tokens (**~70× fewer proposer tokens**, and ~10× fewer total subagent tokens).
- **USD saving (Opus single call):** ~$0.51 → ~$0.15/call (list price: 7k input + 1.5k output).
- **Wall-time saving:** 156 s → ~15–25 s (one round-trip instead of 12–34 turns, saving ~130 s).

Moving off Opus to Sonnet or DeepSeek (Decision #2) multiplies the USD saving further, but wall time and VERIFIED rate must both hold. Historical registry data (`2026-11-24` to `2026-12-01`) shows a sharp warning about DeepSeek inside an agent loop:

| Proposer (`2026-11-24`+) | n | VERIFIED | Median wall | Mean wall / VERIFIED | Median cost | Cost / VERIFIED | Prompt tok / VERIFIED |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `external/claude-opus-5-5` | 561 | 188 (33.5%) | 527.0 s | 48.6 m | $0.663 | $2.12 | 2,224k |
| `external/deepseek-flash` | 239 | 72 (30.1%) | 2,606.3 s | 165.0 m | $0.212 | $0.75 | 14,523k |
| `external/muse-spark-1.3` | 307 | 57 (18.6%) | 922.7 s | 366.7 m | $0.020 | $0.16 | 2,026k |

DeepSeek under `claude-ds` self-reviewed (not independent) and cut USD/VERIFIED 2.8×. However, max-effort reasoning inflated wall time 3.4× and prompt tokens 6.5× (86.8k completion tokens on proposer, 89.4k on reviewer, 53.6k on judge). A single direct API call with capped reasoning effort removes that blowup. Under a single call, Sonnet costs ~$0.04 and DeepSeek costs ~$0.005. If matched-seed tests show the VERIFIED rate holds, that delivers a **13× to 100× USD cut** on the proposer.

#### Measured matched A/B test (`n = 40` `pythia-70m` units, #8208, 2026-12-01)

We ran a matched A/B test on 40 recent (`2026-11-28` to `2026-11-30`) first-explore `EleutherAI/pythia-70m` MLP neuron poles from `wiki/experiments/` (stratified across layers L0–L5, `seed = 8208`, blind to verdict). We reconstructed each unit's exact `ProposerAgent.proposal_prompt` from its stored scan evidence so every arm saw byte-for-byte identical snippets, lenses, confounds, and attribution. All single-call and two-call arms used the distilled `PROPOSER_METHOD` system prompt (`agents/proposer_method.py`).

Two preliminary pilot checks (`n = 5`) exposed critical DeepSeek API behavior:

- **Default thinking blowup:** Uncapped `deepseek/deepseek-flash` took **108.4 s** median and **16,973** completion tokens per call. Uncapped `deepseek/deepseek-v4-pro` took **179.6 s** median (**20,602** completion tokens) and dropped 2 of 5 connections with chunked-read timeouts.
- **Capped reasoning (`reasoning_effort="none"`):** Both models finished with zero errors in **7.0–7.7 s** median (**6.3k** prompt tokens, **0.8–1.2k** completion tokens). `LLMAgent` now defaults DeepSeek direct calls to `reasoning_effort="none"` (overridable via `OPENINTERPRETABILITY_REASONING_EFFORT`).

`evaluate_submission` scored every arm deterministically under strictly independent reviewers (`same_agent == False`). A `claude-sonnet-5-5` single-pass reviewer evaluated Opus and both DeepSeek models. An independent `deepseek/deepseek-v4-pro` reviewer evaluated Opus and Sonnet head-to-head so Sonnet never self-reviewed.

| Proposer arm (`n = 40`, Sonnet reviewer) | VERIFIED | Med `bal_acc` | Med `cf_repro` | Med wall | Med API prompt tok | Med comp tok | Mean USD / call | USD / VERIFIED |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Multi-turn Opus subagent (baseline) | 9/40 (22.5%) | 0.775 | 1.00 | 112.2 s | 446,408 | 8,349 | $0.4240 | $1.885 |
| Opus 1-call (blind) | 2/40 (5.0%) | 0.729 | 0.67 | 16.3 s | 6,278 | 1,706 | $0.0523 | $1.047 |
| DeepSeek Flash (`none`) 1-call (blind) | 0/40 (0.0%) | 0.700 | 0.40 | 7.7 s | 6,278 | 1,176 | $0.0014 | — |
| DeepSeek v4-pro (`none`) 1-call (blind) | 0/40 (0.0%) | 0.663 | 0.37 | 7.0 s | 6,323 | 798 | $0.0049 | — |
| Opus 2-call (measure + refine) | **4/40 (10.0%)** | 0.700 | **1.00** | 34.7 s | 14,484 | 3,402 | $0.0982 | $0.982 |
| DeepSeek Flash (`none`) 2-call (measure + refine) | **3/40 (7.5%)** | 0.670 | **0.86** | **16.6 s** | **14,484** | 2,580 | **$0.0026** | **$0.034** |
| DeepSeek v4-pro (`none`) 2-call (measure + refine) | 3/40 (7.5%) | 0.674 | 0.80 | 17.2 s | 14,100 | 1,776 | $0.0080 | $0.107 |

| Head-to-head Opus vs Sonnet (`deepseek-v4-pro` reviewer) | VERIFIED | Med `bal_acc` | Med `cf_repro` | Med wall | Mean USD / call | USD / VERIFIED |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Opus 1-call (blind) | 1/40 (2.5%) | 0.625 | 0.67 | 16.3 s | $0.0523 | $2.094 |
| Sonnet 1-call (blind) | 1/39 (2.6%) | 0.600 | 0.75 | 7.7 s | $0.0197 | $0.768 |
| Opus 2-call (measure + refine) | 4/40 (10.0%) | 0.638 | 1.00 | 34.7 s | $0.0982 | $0.982 |
| Sonnet 2-call (measure + refine) | 2/40 (5.0%) | 0.649 | 1.00 | 17.9 s | $0.0359 | $0.718 |

Four conclusions follow from the matched test:

1. **Blind single-call breaks `counterfactual_reproduction`:** Multi-turn Opus ran `NeuronHookRunner` to calibrate `expected_delta` (`cf_repro = 1.00`, 37/40 passing). Without live feedback, Opus fell to `cf_repro = 0.67` (22/40 failing) and DeepSeek Flash fell to `0.40` (38/40 failing). That cut VERIFIED rate to 5.0% on Opus (McNemar *p* = 0.0156 vs baseline) and 0.0% on DeepSeek.
2. **One measurement round restores counterfactuals (31× fewer tokens):** `agents/proposer_refine.py` measures Call 1's counterfactuals and KL locally (~0.2 s, zero tokens). One cached-prefix refinement call restored `cf_repro` to **1.00** on Opus and Sonnet and **0.86** on DeepSeek Flash. Total API prompt tokens stayed at **14.5k** (**31× fewer** than the 446k baseline, clearing the ≥ 20× target).
3. **Reviewer-pass control explains most of the gap vs baseline:** We re-reviewed the 9 baseline-VERIFIED multi-turn Opus records with the same single-pass Sonnet reviewer (no `token_check_prompt`). Only **5/9 (55.6%)** stayed VERIFIED, and the 4 misses failed only `specificity` (0.60–0.75). Under identical single-pass review, 2-call Opus (**4/40**) tracks multi-turn Opus closely (McNemar *p* = 0.23 even against the 9/40 production baseline).
4. **Decision #2 outcome (DeepSeek vs Sonnet vs Opus):** Under 2-call refinement, DeepSeek Flash (`3/40`) matched Opus (`4/40`, McNemar *p* = 1.00). It cut proposer wall time **6.8×** (112.2 s → **16.6 s**) and proposer USD per VERIFIED pole **55×** ($1.885 → **$0.034**, **28.5× cheaper** than 2-call Opus). Sonnet (`2/40`) tracked Opus on `bal_acc` (mean diff +0.006, Wilcoxon *p* = 0.65, McNemar *p* = 0.63) at $0.718/VERIFIED. However, 2-call Opus kept a +0.044 mean `bal_acc` edge over DeepSeek Flash (Wilcoxon *p* = 0.027) and +0.047 over v4-pro (*p* = 0.007). We keep `anthropic/claude-opus-5-5` as the general `LLMAgent` default and `.claude/agents/neuron-proposer.md` model. At the same time, `.env` key loading, `reasoning_effort="none"`, and 2-call refinement let `open-interpretability loop --provider deepseek` run out of the box at $0.034/VERIFIED.

### Lever 2: Weekly corpus refresh (Decision #1, #8209, #3604)

Today `--fresh-corpus` rebuilds a unique corpus per draw, defeating the whole-layer scan cache on almost every run:

| Model | Total scans | Cache hits (< 30 s) | Cache misses (≥ 30 s) | Median hit | Median miss | Speedup on hit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `pythia-70m` | 336 | 86 (25.6%) | 250 (74.4%) | 23.8 s | 293.6 s | 12.3× |
| `Qwen2.5-0.5B` | 39 | 2 (5.1%) | 37 (94.9%) | 19.4 s | 760.0 s | 39.2× |
| `Qwen2.5-1.5B` | 40 | 0 (0.0%) | 40 (100.0%) | — | 1,166.5 s | ~50× |
| `gpt2` | 41 | 2 (4.9%) | 39 (95.1%) | 19.5 s | 333.1 s | 17.1× |

Switching to one shared corpus per model per ISO week (Decision #1) cuts scan time sharply. One whole-layer sweep and one document-labelling pass (~7 min per 500 documents) then serve hundreds of draws.

- **Wall-time saving:** 270 s/record on `pythia-70m`, 740 s on `Qwen2.5-0.5B`, and ~1,140 s on `Qwen2.5-1.5B`.
- **Token saving:** 0 tokens (local compute only).

### Lever 3: Persistent model worker (#8210, #3513, #3604)

Every experiment runs 5 separate CLI processes (`audit --evidence-out`, `audit --hypothesis`, `review --emit-prompt`, `score --emit-task`, `review --probes`). Across the baseline, each record logs a median of 5 `model_load` stages:

| Model (device) | Loads / rec | Median / load | Median total `model_load` | Plus 5× CLI startup | Saving with persistent worker |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pythia-70m` (CPU) | 5 | 2.3 s | 12.4 s | 6.9 s | ~16 s / rec |
| `Qwen2.5-0.5B` (CPU) | 5 | 3.2 s | 12.4 s | 6.9 s | ~16 s / rec |
| `Qwen2.5-1.5B` (CPU) | 5 | 5.8 s | 24.4 s | 6.9 s | ~26 s / rec |
| `gpt2` (CPU) | 5 | 6.1 s | 27.2 s | 6.9 s | ~28 s / rec |

`openinterpretability/runner_cache.py` already caches loaded runners in-process for `open-interpretability loop`. Running experiments in-process (Lever 6 / #3513) or through a persistent local worker (#8210) drops model loads from 5 per record to 1 per worker lifetime.

- **Wall-time saving:** 16–28 s/record now (a much larger share — 20–30% — once scan and LLM stages shrink).
- **Token saving:** 0 tokens.

**Measured (#8210, 2026-12-02).** `open-interpretability worker` (#8257) keeps models loaded for a session's commands. On this repo's Linux machine (CPU), the same `activations` command ran five times each way:

| Model | Without the worker | Through the worker |
| --- | --- | --- |
| `pythia-70m` | 3.0–3.1 s each | 2.2 s, then 0.17–0.18 s |
| `Qwen2.5-1.5B` | 4.1–6.5 s each | 2.2 s, then 0.17–0.9 s |

That is about 12 s and 22 s saved for a record's five commands, with output identical byte for byte. This machine loads these models in about 2 s, so the saving is larger where a load takes 12–27 s, as above.

One real experiment showed the count. The same `pythia-70m` unit (L2/N177, positive), seed and corpus ran in API mode, with `audit` and `verify` and DeepSeek proposing and reviewing:

- **Without the worker:** two loads, 3.6 s and 7.0 s.
- **Through the worker:** one load, 2.6 s, and `verify` reused the loaded model.

The two runs' total times (1,035 s and 123 s) aren't a measure of the worker. The first run's scan, lenses and steering were each many times slower. The cause is one that the worker doesn't touch: the corpus's first pass, or load on the machine.

### Lever 4: Run judges in parallel with the reviewer (#8211)

Both judges read only the proposer's submission (`submissions/<key>.json`), never the reviewer's probes. Across 695 records with both stages, median `reviewer` time is 117.6 s and median combined `judge` time is 39.4 s (mean 163.5 s). Running judges concurrently with the reviewer hides `min(reviewer, judge)`:

- **Wall-time saving:** **39.2 s median** (115.9 s mean), with zero protocol change and preserved reviewer isolation.
- **Token saving:** 0 tokens.

### Lever 5: Batched direct judge call and Jev side-by-side (#8212)

Each judge currently runs as its own Claude Code subagent, taking 39.5 s combined wall time. Haiku reads 34.5k prompt tokens for an 8.0k-char (~2k-token) prompt — a **17× context overhead**.

1. **Direct batched API call (Haiku):** replaces two subagent loops with direct API calls (no Claude Code wrapper). Prompt tokens drop from 69k to ~5k (**14× cut**), wall time drops from 39.5 s to ~3 s, and USD stays under $0.003/record.
2. **Jev (TypeSafe AI) for detection and fuzzing (Decision #3):**
   - **Pricing and latency:** $0.042 per million input tokens, free output, 70–500 ms end-to-end latency.
   - **Fit:** Detection ("does this explanation apply to window *i*?") and fuzzing ("do the `<<marked>>` tokens match where the unit fires?") are binary decisions over short texts, matching Jev's typed output directly. Jev does not fit prose generation (proposer or reviewer probe writing).
   - **Benchmark cost on our data:** The 1,555 stored `exchange/**/score.*.prompt.md` files (804 detection, 751 fuzzing) hold 17.10 MB (~4.28M input tokens). Running Jev across every stored prompt costs about **$0.18 total** at $0.042/M.
   - **Protocol check (`docs/PROTOCOL.md §6`):** Records report explanation scores without gating verdicts (`docs/PROTOCOL.md §4`), and `ExplanationScores.judge_model` stores which judge produced each score. Swapping the judge model from Haiku to Jev does **not** change any decision-rule gate and does **not** require a `PROTOCOL_VERSION` bump. Paired analyses already pair only experiments judged by the same `judge_model`.
   - **Measured side-by-side (`jev-1.14.0` vs `external/claude-haiku-5-5`, 2026-12-01):** We ran Jev in one batched `noul` call per prompt across all 163 stored `exchange/**/score.scores.json` tasks judged by Haiku. That covers 8,013 detection windows and 5,914 fuzzing windows (13,927 windows total, 0 errors). All 326 calls finished in 5.4 s wall time at 8 workers for $0.056 total spend.

| Metric | Detection (`n = 163`, 8,013 windows) | Fuzzing (`n = 163`, 5,914 windows) |
| --- | ---: | ---: |
| Jev vs Haiku raw agreement (at 0.50) | 80.4% (κ = 0.550, 0.530 to 0.570) | 89.9% (κ = 0.456, 0.415 to 0.497) |
| Per-experiment balanced-accuracy Pearson *r* | 0.718 (at 0.50) / 0.617 (OOF) | 0.669 (at 0.50) / 0.652 (OOF) |
| Haiku balanced accuracy vs true activations (pooled / mean) | 0.6256 / 0.6218 | 0.6234 / 0.6236 |
| Jev balanced accuracy at 0.50 (pooled / mean) | 0.6066 / 0.6024 | 0.5907 / 0.5914 |
| Jev 5-fold CV threshold (all 5 folds agreed) | **0.35** | **0.20** |
| Jev 5-fold OOF balanced accuracy (pooled / mean) | **0.6240 / 0.6227** (sign-test *p* = 0.37) | **0.6542 / 0.6531** (sign-test *p* = 0.0037) |
| Jev continuous AUROC vs true activations (pooled / mean) | 0.6638 / 0.6864 | 0.7177 / 0.7347 |
| Jev Brier score / ECE vs true activations | 0.2462 / 0.1217 | 0.2182 / 0.1548 |
| Median / p90 call latency | 124 ms / 177 ms | 116 ms / 161 ms |
| Median input tokens / call | 4,781 | 3,496 |
| Total cost across 163 tasks | $0.0323 ($0.00020/call) | $0.0240 ($0.00015/call) |

- **Intervals of κ:** each 95% interval is κ ± 1.96 of Cohen's standard error (`scripts/cohen_kappa.py`, #7412), from the agreement, κ and windows in this table. It treats the windows as independent. The windows of one experiment share an explanation, so the true intervals are wider.
- **Calibration and batching:** Jev's `noul` probabilities rank windows strongly and rise monotonically across deciles. Detection active rate climbs from 0.236 in bin `0.0–0.1` to 0.870 in `0.9–1.0`, and fuzzing climbs from 0.189 to 0.962. However, raw probabilities sit systematically below the 50/50 balanced sample rate (ECE 0.122 detection, 0.155 fuzzing). Five-fold out-of-fold cross-validation chose the same cutoffs in every fold (`0.35` detection, `0.20` fuzzing). At those cutoffs, Jev matches Haiku on detection (+0.09 points, *p* = 0.37). On fuzzing, Jev beats Haiku by +2.96 points (96 wins vs 59 losses, *p* = 0.0037). A 3-task batched vs single-window check (150 windows) gave 90.0% agreement (Pearson *r* = 0.855). Batched scored 0.7267 vs single-window 0.7467 and Haiku 0.7267.
- **Throughput gain and adoption:** Combined judge latency drops from 39.5 s (Haiku subagents) to **0.24 s** (**~165× faster**). Judge cost drops from $0.0062 (Haiku subagents) or $0.0724 (DeepSeek) to **$0.00035/record** (**18× to 207× cheaper**). Native support lives in `openinterpretability/agents/jev.py` (`--judge-model typesafe/jev-latest`, #8212).

### Lever 6: Python loop, batched signed PRs, and sitemap limit (#3513, #8213, #7041, #6060)

Driving each experiment with a `claude -p` Haiku session adds ~2.5M cached prompt tokens and $0.056 per record (`driver-model-pilot.md`), plus turn latency. Running `open-interpretability loop` directly in Python (#3513) eliminates **100% of driver tokens** ($0.056 → $0, 2.5M → 0 tokens) and enables in-process `runner_cache` reuse (Lever 3).

At 14,000 records a day (~10 records/minute), one PR and one `make build` per record cannot scale. Batching 50–100 signed records into one PR (#8213) cuts CI, `make build`, and git push overhead by **50–100×**. Fixing the 50,000-page sitemap limit (#7041) unblocks site builds as the registry scales.

**Measured (#8213, 2026-12-02).** `open-interpretability loop --batch 20` landed 20 signed records in one PR, #8354, which passed CI and merged. The batch was DeepSeek proposing and reviewing, on all four models. The table compares it with six recent PRs that each landed one record: #8330, #8331, #8336, #8343, #8348 and #8350. The workflow minutes are the wall time of the PR's GitHub Actions runs (CI, Checks, Secret scan, Auto-merge), summed.

| Per record | One PR per record | Batch of 20 (#8354) | Reduction |
| --- | ---: | ---: | ---: |
| PRs, merges and deploys | 1 | 0.05 | 20× |
| Workflow runs | 12–20 | 0.2 | 60–100× |
| Workflow minutes | 3.3–4.5 | 0.10 | about 36× |

A one-record PR runs its workflows on each push: the claim, the result, and marking it ready. A batch PR pushes once. Five of the run's draws failed: on two bugs that are now fixed (#8279, #8298), and on one CUDA out-of-memory error. So the run made 25 draws for its 20 records.

### Lever 7: Pick units that pay — VERIFIED yield (#7989, #3536, #3545)

Overall VERIFIED yield is 30.7% (28.5% on `pythia-70m`), so 69.3% of spend lands on `NEEDS_REVISION` or `REJECTED` records. Sweep-ranked draws (#7989), YDF verification prediction (#3536), and survival-based early stopping after failed attempts (#3545) target **cost and wall time per VERIFIED pole**:

- Raising VERIFIED yield from 30% to 60% cuts cost and wall time per VERIFIED pole by **2×** independently of per-record speedups.
- Early-stopping dead-end units after 2–3 failed attempts removes the heaviest revision tail (revisions cost 1.6× more proposer tokens than explores: 672k vs 422k median).

### Newly surfaced bottleneck: `lenses` and `input_attribution` on 1.5B+ models (#8214)

The per-model stage breakdown reveals a bottleneck hidden in the `pythia-70m`-dominated sample. On `Qwen2.5-1.5B`, `lenses` (Jacobian lens, median 677.2 s) and `input_attribution` (integrated gradients, median 335.9 s) together consume **1,013 s (16.9 min)** per explore record. That exceeds all LLM stages combined (352 s). Once weekly corpus refresh eliminates `scan`, those two diagnostic stages become the primary wall-time limiter on 1.5B+ models. To reach 100× throughput on `Qwen2.5-1.5B`, #8214 must accelerate them (MPS/CUDA, fp16/bf16, batched Jacobian, fewer IG steps) or defer non-gated readouts.

## Cumulative path to 100×

The table models a `pythia-70m` experiment on two machines running parallel Python workers (`open-interpretability loop`, #3513, #6060), tracking **tokens**, **USD**, and **wall time** separately.

| Stage in roadmap | Issues | Prompt tok / rec | USD / rec | Wall s / rec (1 worker) | Throughput (2 machines × workers) | VERIFIED / day (2 machines) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 0. Baseline today (Opus/Sonnet/Haiku + Haiku driver, fresh corpus) | #8062 | ~3,160k | $0.71 | ~670 s (miss) / 400 s (hit) | ~140 / day | ~43 / day |
| 1. Parallel judges + weekly corpus refresh | #8211, #8209 | ~3,160k | $0.71 | ~340 s | ~300 / day | ~92 / day |
| 2. Python loop + persistent model worker + batched PRs | #3513, #8210, #8213, #7041 | ~660k (**4.8×**) | $0.65 | ~315 s | ~600 / day | ~185 / day |
| 3. Single-call direct API proposer + reviewer + batched judges (or Jev) | #8208, #8212 | ~22k (**144×**) | $0.18 (Opus) / $0.05 (Sonnet) | ~75 s (mostly local + 3 fast LLM calls) | ~2,500 / day | ~770 / day |
| 4. Cheaper proposer (DeepSeek/Sonnet single call) + MPS/CUDA + fast `lenses`/`attribution` | #8208, #8214, #3604 | ~22k (**144×**) | **$0.015–0.05** (**14–47×**) | **~25–35 s** (**20×**) | **~8,000–12,000 / day** | **~2,500–3,700 / day** |
| 5. Shared held-out window cache + sweep/YDF targeting (2× VERIFIED yield) | #7989, #3536, #3545 | ~22k / rec (**~288× / VERIFIED**) | **$0.008–0.025 / VERIFIED** (**~100×**) | **~15–20 s / rec** | **~14,000+ / day** (**100×**) | **~7,000–8,400 / day** (**~170×**) |

Two conclusions stand out from the model:

1. **Token spend reaches 100× first** (step 3 + step 4). Removing the Claude Code driver (2.5M tokens) and multi-turn subagent loops (660k → ~22k tokens) cuts prompt tokens by **~144×** per record. Moving the proposer off Opus (Decision #2) and judges to batched Haiku or Jev (Decision #3) cuts USD per record by **14–47×**. Higher VERIFIED yield then pushes USD per VERIFIED pole past **100×**.
2. **Wall time reaches 100× when local compute and concurrency scale together.** Single-worker wall time drops ~25–35× (from ~670 s to ~20 s) on cached weekly corpora with direct API calls, persistent workers, and fast `lenses`/`attribution`. Running 4–6 concurrent workers across two machines (with batched PRs so CI and git never serialize workers) clears **14,000 records/day** (~100×).

## Implementation order and lever issues

Work proceeds in order of lowest risk and highest return per hour of engineering:

1. **#8211 (high) — Parallel judges beside reviewer:** zero protocol risk, ~39 s median wall time saved immediately.
2. **#8209 (high) — Weekly corpus refresh (Decision #1):** eliminates 74–100% scan cache misses (270–1,140 s/record saved) and adds corpus week to provenance.
3. **#8210 (high) — Persistent model worker (with #3513, #3604):** drops 5 `model_load` + CLI startups per record (16–28 s saved). It also enables in-process Python loops without driver tokens.
4. **#8208 (high) — Single-call direct API proposer and matched model test (Decision #2, linked to #3257):** cuts proposer prompt tokens ~70× and USD 3–100×.
5. **#8212 (high) — Batched direct judge call and Jev side-by-side (Decision #3):** cuts judge tokens ~14× and wall time to ≤ 2 s. The Jev benchmark runs once `.env` has `TYPESAFE_API_KEY`.
6. **#8213 (high) — Batched signed PRs (with #7041 sitemap fix and #6060 parallel runs):** removes per-record CI, build, and merge contention.
7. **#8214 (high) — Accelerate or defer `lenses` and `input_attribution` on 1.5B+ models:** removes the 1,013 s local compute bottleneck on `Qwen2.5-1.5B`.
8. **#7989, #3536, #3545, #4103 — VERIFIED yield and stage instrumentation:** doubles VERIFIED yield per experiment and tracks stage regressions continuously.
