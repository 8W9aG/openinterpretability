# Friction in agent sessions: what the loop transcripts show

Run on 2026-12-03, for #3258 (part 3). It is the first mining of the Claude Code transcripts that the loops leave on one machine. It looks at process failures only: failed commands, refused tools and repeated reads. It never looks at verdicts, because tuning the instructions toward VERIFIED outcomes is the Goodhart risk that the issue names.

## Method

- **Sessions.** Every transcript in the Claude Code project folders of three loop worktrees on one machine: two experiment loops (`land-experiment`) and one issue loop (`next-issue`). That is 830 transcripts, drivers and their subagents, from 2026-12-02 and 2026-12-03.
- **Command.** `uv run open-interpretability trajectories <the three project folders> --top 15 --json`. It writes only aggregates, with paths and secrets redacted. [`agent-trajectories.json`](agent-trajectories.json) is that output. No raw transcript is in the repository.
- **Failure classes.** A separate pass read the text of 1,074 error results and sorted them by the harness's message. That pass was by hand, so only its counts are below.

## Results

The sessions made 17,961 tool calls. 1,412 of them failed, and 72 were retries of a call that had failed.

| Class of failure | Results | Share |
|---|---:|---:|
| A tool or command that the session's permissions refuse | 684 | 64% |
| A foreground `sleep`, which the harness blocks | 77 | 7% |
| `McpTaskCheck` on a subagent, which is not an MCP task | 62 | 6% |
| A command that exits non-zero | 58 | 5% |
| A path that doesn't exist | 52 | 5% |
| A CLI usage error | 25 | 2% |
| Other | 116 | 11% |

So most failures are not errors in the work. They are instructions that tell an agent to do what its session refuses.

The commands that fail most (from the JSON):

- **`uv run python`: 285 of 296 calls fail.** The experiment loop denies it (`claude_sessions.DENIED_TOOLS`): a session reads untrusted text, so it gets no free Python. But `neuron-proposer.md` told the proposer to check its answer with `uv run python -c …` (79 refusals of that one command) and to measure with `uv run python`.
- **The worker setup: about 50 refusals.** `choose-next-experiment` said `uv run open-interpretability worker &` and `export OPENINTERPRETABILITY_WORKER=…`. The loop allows `uv run open-interpretability` but not `&`, `export` or a redirection.
- **Waiting for subagents: 62 `McpTaskCheck` calls (all fail) and 135 `sleep` calls by drivers.** A background subagent tells its driver when it finishes, so neither is needed.

The files that most transcripts read count a unit's `exchange/` files as one kind (`exchange/*/review.probes.json`). First is `interpretability-illusions-review/SKILL.md`, by 279 transcripts, 305 times, 2.0 million characters in all. `neuron-reviewer.md` tells every reviewer to read it, and 26 reviewers read it again in the token-check round.

Strays from the skill (the draw's steps that no call ran):

- `open-interpretability ask`: 22 sessions.
- `open-interpretability score`: 14 sessions.
- `gh pr ready`: 10 sessions.

A second pass read the 52 drivers whose draw printed both `ask --provider deepseek` and `score --judge-model typesafe/jev-latest` (part 4 of #3258):

- **`ask` and `score`: a real stray.** 20 of the 52 never ran `ask`, and 26 never ran the Jev `score`. In 15, the driver started a local `neuron-reviewer` and two `explanation-judge` subagents, as the generic recipe in `choose-next-experiment` says, and scored with `score --task`. Every subagent runs on the driver's provider, so such a review is not the independent review that `--reviewer-provider` asked for.
- **The token check was missing from the printed steps whenever a judge model scored.** Drivers that ran it improvised a second `ask` on `review.check.prompt.md`.
- **`gh pr ready`: not a stray of the skill.** 7 of the 10 sessions stopped before they posted, at the turn limit or cut off. The others committed and stopped.

## Changes

These ship with this page (#3258). None of them changes what a proposer, reviewer or judge sees about a unit, so they can't move verdicts and need no A/B.

1. `open-interpretability show` checks a proposer's hypothesis draft against its schema and summarises it. `neuron-proposer.md` uses it in place of `uv run python -c`. It and `answer-proposer.md` say that a loop session denies `uv run python`.
2. The session launcher sets `OPENINTERPRETABILITY_WORKER` to the worker's default socket. `choose-next-experiment` starts the worker with Bash's background option, with no `&` or `export`.
3. `choose-next-experiment` says that a subagent reports when it finishes, so a driver doesn't call `sleep` or `McpTaskCheck`.
4. `trajectories` also redacts the home directory in a Claude Code project folder's name (`-home-<user>-…`). It counts the files in each unit's `exchange/` folder by kind, so the aggregates name no unit's folder, which is not published.
5. Part 4: `next --steps` prints the token check on every review path. With `--reviewer-provider`, the check is an `ask` on `review.check.prompt.md`. The `ask` and Jev steps say not to start local reviewer or judge subagents in their place. `choose-next-experiment` still describes only the subagent recipe. A loop session can't edit `.claude/`, so that change waits for the maintainer.

## Limits

- **One machine, two days.** The sessions are one maintainer's loops, mostly on Pythia-70M. Another machine's permissions or models can fail in other ways.
- **Tokens per call are estimates.** The API reports tokens per request, and a request with more than one call gives each call an equal part.
- **Not yet measured after the change.** Run the same command over the sessions after this change and compare the failure counts.

## Next

- Distil the illusions checklist into the reviewer's prompt, as `proposer_method.py` does for the proposer. Done in #8812 (`reviewer_method.py`), with the A/B in `reviewer-method-ab.md`. The subagent's file still tells it to read the skill, until a session that can edit `.claude/` changes it.
- Re-mine after these changes and compare the failure counts and the strays.
- Say in `choose-next-experiment` that the printed `ask` and judge steps replace the subagents.
