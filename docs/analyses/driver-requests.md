# Driving session requests: before and after #9249

Run on 2026-12-07 for issue #9216. The redacted trajectory aggregates from `open-interpretability trajectories --json` are in [`driver-requests.json`](driver-requests.json). Reported, not gated.

The question: did failed calls and requests per experiment drop after PR #9249? PR #9249 removed manual worker setup, added `SESSION_RULES` in place of skill re-reads, and fixed `next --continue`.

## Method

- **Baseline (before #9249).** 37 experiment driver sessions mined from the experiment loop on 2026-12-04 (reported in #9216). Top-level driver transcripts averaged 140 calls (median 114), 11.6 failed calls (median 9), 82.9 requests (median 78), and 6.7M tokens per experiment.
- **After #9249.** 3 consecutive experiment driver sessions run on `089ffca8` via `scripts/experiment-loop.sh --provider deepseek --proposer external/deepseek-flash --reviewer external/deepseek-flash --max 3` with Jev (`typesafe/jev-latest`) as judge. Each session ran in a dedicated worktree so `open-interpretability trajectories` mined only those transcripts.

## Results

Top-level driver transcripts per experiment (same scope as the 37-session baseline):

| Session | Draw | Unit | Calls | Failed | Requests | Driver tokens | Wall time (min) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `explore` | `Qwen2.5-0.5B/L15/N3455+` | 57 | 2 | 60 | 2,742,108 | 18.9 |
| 2 | `revise` | `Qwen2.5-0.5B/L17/N1479+` | 61 | 0 | 65 | 3,991,351 | 32.7 |
| 3 | `explore` | `Qwen2.5-0.5B/L22/N1684+` | 106 | 8 | 112 | 7,290,862 | 36.6 |

Comparison against the 2026-12-04 baseline (top-level driver per experiment):

| Metric | Baseline (`n=37`) | After #9249 (`n=3`) | Change |
| --- | ---: | ---: | ---: |
| Mean calls | 140.0 | 74.7 | −46.6% |
| Median calls | 114 | 61 | −46.5% |
| Mean failed calls | 11.6 | 3.3 | −71.3% |
| Median failed calls | 9 | 2 | −77.8% |
| Mean requests | 82.9 | 79.0 | −4.7% |
| Median requests | 78 | 65 | −16.7% |
| Mean driver tokens | 6.7M | 4.67M | −30.2% |
| Median driver tokens | — | 3.99M | — |

Across all 13 transcripts (3 drivers plus 10 subagents), `trajectories` recorded 403 calls, 21 failed calls, 0 retries, and 0 strays from the skill:

- **Worker and allowlist failures:** 0 failures on `audit`, `review`, `worker`, or `export` (down from 16/226 `audit`, 14/423 `review`, and 6/6 `export` in the baseline).
- **Skill re-reads:** 0 reads of `choose-next-experiment/SKILL.md` or `land-experiment/SKILL.md`.
- **Background bookkeeping:** 1 `Monitor` call and 1 `TaskStop` call across the 3 sessions (both in Session 1 while waiting on a scan).

## Caveats

- **Small sample and different driver model.** This check ran 3 sessions driven by `deepseek/deepseek-flash[1m]` while the 37-session baseline used Claude drivers.
- **Session 3 outlier.** Session 3 (`L22/N1684+`, VERIFIED) accounted for 8 of the 10 driver failures and 112 of the 237 driver requests because the driver unexpectedly ran `pytest` and `make test` on `tests/test_head_audit.py`. Sessions 1 and 2 averaged 62.5 requests and 1.0 failed call.
- **Superseding path.** Issue #9215 (`open-interpretability loop --ask`) removes the driving session altogether and reduces total tokens by a further 40.3% ([`no-driver-loop.md`](no-driver-loop.md)).
