# Parallel batch concurrency with one shared model worker

Run on 2026-12-07 for issue #9224. The run aggregates are in [`parallel-batches.json`](parallel-batches.json). Reported, not gated.

The question: what concurrency gives the highest experiment throughput and lowest failure rate when parallel slots share one model worker?

## Method

Each level ran `open-interpretability loop --provider deepseek --judge-model typesafe/jev-latest --no-until-verified --max 8 --parallel K` on `Qwen/Qwen2.5-0.5B` for `K` in `{2, 4, 6, 8}`. One shared worker (`model_worker.shared_worker`) served every `audit`, `review`, `score`, and `verify` call. Each run sampled free memory (`harness.runtime.memory.available_bytes`) every 5 seconds.

The first sweep uncovered a startup race at 4, 6, and 8 slots. Parallel slots called `loop_worktree()` and `configure_git_signing()` at the same instant and crashed on `.git/config: File exists` (2/4 at 4 slots, 3/6 at 6 slots, 3/8 at 8 slots). Adding an `fcntl.flock` lock (`oi-worktree.lock`) inside `loop_worktree()` removed every startup crash (0/18 across 4, 6, and 8 slots).

## Results

Post-lock throughput, failure rate, and minimum free memory across concurrency levels:

| Slots | Startup crashes | Ran | Landed (`ok`) | Failed | Failure rate | Wall time (s) | Landed / h | Min free RAM (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 0 / 2 | 6 | 6 | 0 | 0.0% | 975.9 | 22.1 | 17.06 |
| 4 | 0 / 4 | 7 | 5 | 2 | 28.6% | 1206.9 | 14.9 | 10.42 |
| 6 | 0 / 6 | 6 | 4 | 2 | 33.3% | 1375.8 | 10.5 | 10.41 |
| 8 | 0 / 8 | 3 | 2 | 1 | 33.3% | 3323.6 | 2.2 | 11.47 |

## Findings

1. **Memory is no longer the limit.** One shared worker served every slot at all four levels. Free memory stayed above 10.4 GiB (well above `SLOT_MIN_FREE_GIB = 4`).
2. **A single serial worker caps scaling past 2 slots on 0.5B models.** Uncached `Qwen/Qwen2.5-0.5B` scans dominate wall time. Extra slots queue behind the one worker instead of overlapping CPU and API wait.
3. **Git and `evidence/` push contention grows with slot count.** At 2 slots, 0 of 6 experiments failed. At 4 to 8 slots, 28.6% to 33.3% failed, mostly from concurrent `evidence/` branch pushes (`other pushes kept landing first`) and `git push -u` collisions.
4. **Measured default: `DEFAULT_PARALLEL = 2`.** Two slots delivered the highest landed throughput (22.1 experiments per hour) and a 0% failure rate. Raising concurrency to 4 or higher requires serializing `evidence/` pushes and adding a multi-worker pool when memory allows.
