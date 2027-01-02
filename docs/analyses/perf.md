# Performance baseline

Issue #3265 asks for performance tests on memory, compute and wall time. `scripts/perf_bench.py` measures fixed workloads and compares them with `perf-baseline.json`. It runs on CI, in the *Benchmarks* workflow (`benchmarks.yml`), nightly and before each release (#3808). There each run is compared with the median of the last 7 runs on the same runner. Those runs have the same OS, architecture, CPU count, device and host type. The host type is the kernel's flavour, `aws` or `azure`, because AWS hosts run about 1.6 times as fast as Azure hosts (#14222). Each ledger row also records the runner's CPU model from `/proc/cpuinfo`. A later analysis will use this field to check whether it explains the spread of Azure times (#14233). Then it is added to `benchmark-ledger.jsonl` through a pull request that merges by itself (`scripts/benchmark_ledger.py`, #4011). The workflow opens that pull request with the `LEDGER_TOKEN` secret, so its CI runs without approval (#4215). So the ledger is a record of the library's performance through time, and no local run needs a quiet machine. `make perf` still runs it locally, in about 90 seconds, against a baseline from that machine.

## What it measures

Each workload is one `open-interpretability` command on GPT-2 small, with no LLM call:

| Workload | Command | What it stands for |
| --- | --- | --- |
| scan | `audit --evidence-out` on L5/N1019 positive, over a 20,000-token sample of `corpus.jsonl`, in 512-token windows | The scan of an explore draw, at a tenth of its default 200,000 tokens |
| review | `reevaluate` of one fixed L5/N1019 record: its stored probes under the current policy | A review's measurements. `reproduce` would refuse the record once the protocol moves past its own, so `reevaluate` keeps working after a protocol bump (#3808) |
| build (`--build` only) | `build` of the whole site | The site build that CI and a release run |

Each command runs in a child process under `/usr/bin/time`, so the measurement doesn't change the code that it measures. Three measures come back:

- **Wall time** in seconds.
- **CPU time** in seconds: user plus system. Above wall time, it shows how many cores a workload uses.
- **Peak memory** in MB. On macOS this is the *peak memory footprint*, and on Linux the maximum resident set size. On macOS the resident set also counts the clean pages of memory-mapped weight files. In #3262 it moved the other way from the footprint, so the footprint is the measure of memory pressure.

The workloads run on the CPU by default, because the GPU's speed depends on what else is using it. `--device mps` or `--device cuda` measures a GPU instead, against a baseline written on that device.

## Baseline

Written on 2026-11-14 on an Apple-silicon Mac with 10 cores, macOS 15.6, Python 3.12 and torch 2.14.1, on the CPU. On CI the ledger replaces this baseline (#4011). The review row was measured as `reproduce` then:

| Workload | Wall time | CPU time | Peak memory |
| --- | --- | --- | --- |
| scan | 57 s | 130 s | 1,390 MB |
| reproduce | 30 s | 52 s | 1,325 MB |
| build | 58 s | 157 s | 3,979 MB |

The build's time is with its on-disk memo warm (`labinacan.site.disk_memo`), as on a machine that has built the site before. A first build takes longer.

**Noise.** Three runs of scan and reproduce gave wall times of 56–58 s and 23–31 s, and peak memory within 2% of each other. So a run warns at 1.5 times the baseline for wall and CPU time, and at 1.2 times for peak memory (`TOLERANCE`). A smaller regression in time needs several runs to see.

## How to use it

- **Before and after a change that could cost time or memory:** run `make perf` on both commits on one machine. It prints each measure and a warning for each one past its tolerance.
- **A new baseline:** `uv run python scripts/perf_bench.py --write --build`, on a machine with nothing else running. A baseline from another machine or device gets a warning only, because its timings aren't comparable.
- **In a script:** `--strict` exits 1 on a regression.

`make perf` takes the heavy lock (`openinterpretability/core/heavy_lock.py`) when it is turned on, so another heavy job can't overlap the timings. On CI the workflow builds `corpus.jsonl` from its pinned source and checks its SHA-256. Runner timings vary between runs, so a time regression needs to show in more than one run before it counts.

## Stage times

Each record keeps its stages' wall times and its LLM calls (`submission.provenance.costs`). `scripts/stage_times.py` reads the newest records and gives each stage's median and spread. The agent stages are split by the product that answered (#4103). The 500 newest records with costs, from 2026-11-29 to 2026-12-02:

| Stage | n | Median | 10th–90th percentile | Median completion tokens |
| --- | ---: | ---: | ---: | ---: |
| `proposer (deepseek-flash)` | 75 | 702.0 s | 135.8–1,479.6 s | 81,326 |
| `reviewer (deepseek-flash)` | 76 | 673.3 s | 395.7–1,512.9 s | 89,268 |
| `judge (deepseek-flash)` | 147 | 331.2 s | 39.8–970.7 s | 53,022 |
| `scan` | 279 | 319.7 s | 23.4–1,031.9 s | — |
| `reviewer (muse-spark-1.3)` | 86 | 170.5 s | 107.4–395.8 s | 14,630 |
| `proposer (claude-opus-5-5)` | 305 | 151.0 s | 91.0–276.3 s | 10,316 |
| `proposer (muse-spark-1.3)` | 77 | 127.0 s | 51.7–348.9 s | 8,927 |
| `reviewer (claude-sonnet-5-5)` | 318 | 99.1 s | 50.3–160.4 s | 6,282 |
| `judge (muse-spark-1.3)` | 173 | 60.7 s | 27.0–145.7 s | 7,049 |
| `heldout_windows` | 483 | 17.4 s | 2.2–63.6 s | — |
| `judge (claude-haiku-5-5)` | 636 | 16.8 s | 11.2–28.3 s | 2,638 |
| `lenses` | 249 | 12.7 s | 0.6–120.4 s | — |
| `specificity` | 138 | 6.7 s | 2.1–15.9 s | — |
| `input_attribution` | 249 | 5.0 s | 0.3–122.0 s | — |
| `causal_metrics` | 500 | 3.9 s | 0.4–16.2 s | — |
| `manifold` | 249 | 2.7 s | 0.6–14.7 s | — |
| `model_load` | 2375 | 2.2 s | 1.6–4.9 s | — |
| `embedding` | 483 | 1.1 s | 0.5–2.5 s | — |
| `patchscope` | 415 | 1.0 s | 0.1–7.4 s | — |
| `probe_measurement` | 500 | 0.8 s | 0.3–3.2 s | — |
| `steering` | 415 | 0.8 s | 0.1–3.6 s | — |
| `counterfactuals` | 457 | 0.4 s | 0.2–1.6 s | — |
| `remeasure` | 483 | 0.4 s | 0.2–1.4 s | — |
| `wiring` | 957 | 0.2 s | 0.0–2.2 s | — |
| `gates` | 500 | 0.0 s | 0.0–0.0 s | — |

The agent stages take most of the time. DeepSeek Flash is the slowest product in every role. As proposer it takes a median of 702 s, against 151 s for Claude Opus and 127 s for Muse Spark. It also writes about 8 times as many completion tokens. A Claude Haiku judge takes a median of 17 s. On these records the scan's median is 320 s, but it spans 23 s to 17 minutes, by model and device. To refresh the table:

```bash
uv run python scripts/stage_times.py --last 500
```

## Limits

- **One pole and one record.** A change that affects only another kind of unit, such as an attention head or a dictionary latent, isn't measured.
- **GPT-2 small only.** Costs that grow with the model's size, such as Qwen2.5-1.5B's memory, are not measured. The sister search's own measurements are in `sister-neurons.md`.
- **Agent stages are wall time, not model time.** A proposer, reviewer or judge stage runs from the prompt to the answer file. It includes queueing on a busy machine and an agent's own tool calls. So it measures what the loop waits for, not the model's speed alone.
- **CPU options.** Threads, half precision, a fused GELU and compiling to C++ are compared in `cpu-acceleration.md` (#3268).
