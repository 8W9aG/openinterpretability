# Fresh-session loops: tokens per outcome

Measured on 2026-12-03 for #8415, the follow-up of #8393. #8393 replaced the long `/loop /next-issue` session with `scripts/issue-loop.sh`, one fresh headless `claude -p` session per issue. Its target: tokens per merged issue and per landed experiment at least 5× lower than a long `/loop` session, with no fall in the merge rate.

## Result

| Run | Sessions | Merged | Tokens | Per merged PR | Against baseline |
| --- | --- | --- | --- | --- | --- |
| Baseline: `/loop /next-issue`, one Opus session, 30 hours | 1 | 16 PRs | 340.5M | 21.3M | 1× |
| `issue-loop.sh`, all sessions | 27 | 16 issues | 96.5M | 6.0M | 3.5× lower |
| `issue-loop.sh`, Sonnet driver | 6 | 6 | 21.0M | 3.5M | 6.1× lower |
| `issue-loop.sh`, Opus driver | 21 | 10 | 75.4M | 7.5M | 2.8× lower |

"Tokens" is every token that the sessions read or wrote: input, cache reads, cache writes and output, subagents included. Cache reads are 96–99% of it in every row. "Per merged PR" divides all the run's tokens, those of sessions that merged nothing included, by the PRs that merged. Each issue-loop session merges at most one PR, so there one merged issue is one merged PR.

- **The 5× target holds with the Sonnet driver, not with Opus.** All sessions together are 3.5× lower than the baseline. The Sonnet sessions are 6.1× lower and the Opus sessions 2.8× lower. Sonnet is the script's default driver. The run used Opus for its second part, from 02:05 UTC. The two arms worked different issues, so this is not a matched comparison: #8414 holds the matched pilot, 5 issues with each driver.
- **The merge rate went up.** The baseline merged 16 PRs in 30 hours, 0.53 an hour, and 16 of the 17 PRs that it opened. The issue loop merged 16 issues in 8.8 hours, 1.8 an hour. Every PR that it opened merged.
- **A request reads 6.7× less context.** The baseline's mean context was 525k tokens a request (336.2M cache reads in 640 requests). The issue loop's was 78k (93.8M in 1,204 driver requests).
- **Sessions that merge nothing cost 8% of the run.** 11 of the 27 sessions merged nothing, for 7.6M tokens together. 7 of them stopped at a `**Question**` to the maintainer, which is the skill's intended stop. 1 closed its issue in triage. 3 found only #3253, which another agent held, and so worked nothing. #8617 fixed this: `next_issue.py` now skips an issue that a claim branch holds.
- **The cost of one issue varies by 13×.** A merged issue took 1.5M to 19.6M tokens. The median was 3.4M. The longest session, #3219, made 189 requests.

## The baseline, recounted

#8393 gave 1,859 main requests and 1.05B cache-read tokens for the `/loop /next-issue` session in the 30 hours to 2026-12-02 16:00 UTC. Those figures count each request about 3 times. A transcript writes one line per content block of a reply (thinking, text, each tool call), and each line repeats the reply's `usage`. Counted once per message ID, the session made 640 main requests and 38 subagent requests in that window:

| Part | Requests | Cache read | Cache write | Output |
| --- | --- | --- | --- | --- |
| Main session (Opus) | 640 | 336.2M | 1.78M | 0.42M |
| Subagents (Sonnet 21, Haiku 10, Opus 7) | 38 | 1.68M | 0.35M | 0.04M |

The mean context per request, about 525k, agrees with #8393's 560k, because the duplicates inflate the requests and the tokens equally. The session opened 17 PRs in the window, from its `gh pr create` results. 16 merged (#8220 to #8388) and #8375 closed. The baseline is therefore 340.5M tokens for 16 merged PRs. With #8393's uncorrected 1.05B, the ratios above would be about 3 times larger, and every arm would pass 5×.

## The experiment loops

Two `scripts/experiment-loop.sh` runs worked in the same window, from 23:27 UTC on 2026-12-02 to 07:25 UTC on 2026-12-03:

| Worktree | Driver | Sessions | Landed | Tokens | Per landed experiment | Largest context |
| --- | --- | --- | --- | --- | --- | --- |
| `../openinterpretability-loop` | DeepSeek Flash | 21 | 21 | 208.4M | 9.9M | 192k |
| `../openinterpretability-loop-2` | Muse Spark 1.3 | 26 | 24 | 81.8M | 3.4M | not reported |

Neither run used a Claude token: no Claude model appears in their `modelUsage`. #8393 gives no `/loop /land-experiment` figure for this repository, and this project's transcripts hold no such session, so there is no baseline to set a ratio against. Against the Claude plan, the experiment loops cost nothing. Muse Spark's events give no `usage` per request, so its largest context is unknown.

## Compaction

`CLAUDE_CODE_AUTO_COMPACT_WINDOW=200000` takes effect in `claude -p`. The loop scripts set it (`openinterpretability/claude_sessions.py`, `session_env`).

- **It compacts.** 4 issue sessions wrote a `compact_boundary` event with `trigger: auto`, at 167k to 170k tokens of context. Each compacted to 22k to 26k. The driver's own window is 1M, so without the variable these sessions would not have compacted.
- **No context passed 200k.** The largest context of a request was 167k in the issue loop and 192k in the DeepSeek loop. The DeepSeek loop never compacted.
- **Compaction lost no state that the work needed.** All 4 compacted sessions merged their PR (#8472, #8560, #8582, #8604). None of their issues has a second `**Plan**`, a second claim or a second PR from the session. Each compaction took 37 to 49 seconds.

## Method

- **Sessions.** Every `logs/loop/<stamp>-<i>.json` in the main checkout, 74 sessions, from 23:27 UTC on 2026-12-02 to 08:28 UTC on 2026-12-03. The session's worktree and driver come from the `init` event in `<stamp>-<i>.events.jsonl`. Tokens are the sum over the result's `modelUsage`, which `uv run open-interpretability loop-tokens` also reads. The outcome is the `RESULT:` line, which `loop-tokens` also reads: `#<n> <url> merged` is a merged issue. This session (#8415) is not in the count.
- **Requests and context.** From the `assistant` events of the main thread (`parent_tool_use_id` null), counted once per message ID. The context of a request is its input, cache-read and cache-write tokens.
- **Baseline.** `~/.claude/projects/-home-sackfield-dev-openinterpretability/e5aa0770-94cc-4d7a-a3df-334f6019d0f0.jsonl` and its `subagents/` folder, events with a timestamp from 2026-12-01T10:00Z to 2026-12-02T16:00Z, counted once per message ID. The PRs are the `/pull/<n>` links in the results of its `gh pr create` calls. Their states come from `gh pr view`.
- **Window.** #8415 asked for one day. This page measures 8.8 hours of the issue loop. `scripts/issue-loop.sh` merged at 19:25 UTC on 2026-12-02 (#8416). Its first session started at 23:47 UTC. The window holds 16 merged issues, the same count as the baseline's merged PRs. So the per-outcome ratio has the same sample size. The rate per hour comes from a shorter run. A run through the night can differ from a run through the maintainer's day.
- **A count that `loop-tokens` gets wrong.** A session that waits on a background task ends a turn and gets a `result` event each time it waits. The `.json` keeps only the last one. Its `modelUsage` adds up over the whole session, so the tokens above are right. But its `num_turns` counts only the last turn, so `loop-tokens` prints 3 requests for a session that made 54. #8621 fixed this for sessions written after it: the `.json` now keeps the sum of `num_turns` over every `result` event. The sessions in this page came before the fix, so the requests in this page come from the events.
