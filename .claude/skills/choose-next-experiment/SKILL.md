---
name: choose-next-experiment
description: Decide which experiment to run next, using `open-interpretability next`. The draw is random. It balances exploration of new neurons against follow-ups on studied ones, and resists many agents piling onto one neuron. Use when an agent starts new work in this repo without an assigned neuron. Also use when it asks "what should I do next?", or finishes an experiment and continues.
---

# Choosing the next experiment

The registry improves through two kinds of work:

- **exploration:** auditing neurons nobody has looked at.
- **exploitation:** following up on neurons already studied, i.e. revising, independently re-reviewing, replicating, challenging, or auditing the other pole.

Both matter, and so do null results. A REJECTED or NEEDS_REVISION verdict is data, and studying a neuron again is legitimate. This skill prevents two failure modes. In the first, every agent converges on the same "best" experiment (a thundering herd). In the second, agents only ever polish a few favourite neurons.

## Procedure

1. **Start from a fresh `main`.** Run `git pull`. The planner reads every experiment in `wiki/experiments/`, so stale state means stale choices.
2. **Ask the planner, with fresh randomness:**
   ```bash
   uv run open-interpretability next --top 5 --steps
   ```
   If it says that new experiments are paused (exit 75), stop at once. To check a pause, run `open-interpretability pause --status`, never a bare `pause`, which sets one when none stands (#6839). Claim nothing, and don't try to work around the pause. A measurement needs a quiet machine. In an unattended loop, end with `RESULT: none paused`.

   `--steps` prints every step of the draw below as exact commands, with the key, branch, paths (`exchange/<key>/`) and corpus filled in. Follow them in order rather than re-deriving them from this skill. Add `--proposer`/`--reviewer` for API-key models (the default is the subagents). By default, a new scan uses that model's shared weekly `mixed` corpus so later draws hit the layer scan cache. Add `--corpus` for a fixed corpus, or `--fresh-corpus` for a per-draw corpus from the draw's seed. A review of an existing record always rebuilds the corpus that the record scanned. Don't pass `--seed` unless you are reproducing a previous choice, and never reuse another agent's seed. Don't lower `--epsilon` or `--temperature` unless the user asks.
3. **Accept the draw.** Don't re-run until you get an experiment you like better. That is cherry-picking, and it brings the herd back. You may re-draw only if the chosen experiment is infeasible. For example, an independent review needs a reviewer model different from the proposer, and none is available. Say why in the PR description. Any scan can stop because the unit never fires or is *default-on* (active on at least half its tokens, protocol 0.8). Most of GPT-2's negative poles are default-on. Such a stop is a result, not a cherry-pick. The scan writes a record: `wiki/draws/` for a random draw, `wiki/stops/` for a chosen unit. Commit it, note the unit in the PR, land the PR and draw again.
4. **Claim it at once.** Create a branch and a draft PR before doing any work, so other agents' planners down-weight the neuron. The planners read open PR titles and branches with `gh`:
   ```bash
   KEY=Qwen--Qwen2.5-0.5B-L11-N4255-positive        # slug with "/" → "-" (planner.claim_key)
   git switch -c "experiment/$KEY"
   git add wiki/ledger/<day>/<entry>.json                   # the path `next --steps` printed
   git commit -m "Claim $KEY"
   git push -u origin HEAD
   gh pr create --draft --title "experiment: $KEY (<kind>)" --body "open-interpretability next seed: <seed>"
   ```
   For `explore`, run `open-interpretability audit --random` first. The neuron it picks becomes the key. `open-interpretability next --steps` writes the draw's ledger entry and prints its path. The claim commits it, so the draw reaches `main` whatever the run does.
5. **Read the history.** Before writing anything, run `uv run open-interpretability wiki` (the indexes are generated, not committed). Then run `uv run open-interpretability show wiki/experiments/<slug>`. It prints a compact summary of every experiment on the unit (verdict, failed gates and probes, scores, Discussion). Use `show` for any record or `ev.json` instead of opening the JSON, which runs to hundreds of KB. `--full` uncuts it. Revisions must address the failed gates and failed probes recorded there.
6. **Run the experiment** using the table below and the skills the planner lists.
7. **Post the result, whatever it is.** Run `open-interpretability wiki`, then `make check`, then mark the PR ready. An experiment branch changes only `wiki/`, so its code is the same as on `main`, and CI skips "Lint and tests" for it. Run `make lint test` too only if the branch changes a file outside `wiki/`. Commit `wiki/`. The gitignore keeps the generated `README.md` indexes out. If `verify` printed "Signed as …", commit the `<id>.json.sig` next to the record: CI then skips reproducing it. A failed hypothesis gets committed exactly like a verified one. Never abandon a claimed experiment silently. If you stop, say why in the PR and land it with only its ledger entry (`wiki/ledger/`, which the claim commits). Don't close it: the entry is how a dropped draw still counts (`open-interpretability ledger`).
8. **Keep going if the draw is until verified.** One draw in four runs until verified (#4485). Then `next --steps` prints "Until verified: yes, at most N turns" and the rule for the next turn. After you post, read the verdict. If it is VERIFIED or STOPPED, or this was turn N, the draw is done. Otherwise run `uv run open-interpretability next --continue <slug>`. It prints the unit's next turn (`revise` or `new_hypothesis`) with no claim step. Run those steps on the same branch and PR, post again, and repeat. The proposer of each turn sees the earlier turns, through the record that each turn supersedes. The reviewer sees none of them. A draw counts once in the ledger, however many turns it takes. Accept the mode as drawn: `--no-until-verified` is for the user to choose, not you.

## Proposer and reviewer without API keys

To run experiments with no driving session, use `uv run open-interpretability loop --ask <provider>` (or `scripts/experiment-loop.sh --ask <provider>`). Each agent answers in its own `open-interpretability ask` session, and Jev scores the explanation by default (#9215). Pass `--proposer-provider <provider>` to `open-interpretability next --steps` to print the same `ask` steps. If a run stops mid-way, resume it with `uv run open-interpretability loop --resume exchange/<key>`, which skips finished steps. Circuit and explanation draws still need a driving session.

In an interactive Claude Code session, use the `neuron-proposer`, `neuron-reviewer` and `explanation-judge` subagents with the two-step commands instead of an LLM API.

Start the model worker once per session, before the first experiment (#8210). Each step below then loads its model once in the worker, not once per command:

```bash
uv run open-interpretability worker   # with Bash's run_in_background; it stops after 60 idle minutes
```

Start it with the Bash tool's `run_in_background` option. Don't add `&`, a redirection or an `export`: a loop session refuses them (#3258). Stop it after the session's last experiment writes its record, before you post the result:

```bash
uv run open-interpretability worker --stop
```

A headless session waits for its background tasks before it exits. So a worker that runs on keeps the session open until the harness kills it, 10 minutes after its start (#9223). Don't stop it between experiments of one session: the next experiment's steps would load their models again. A loop session or `explain --run` already sets `OPENINTERPRETABILITY_WORKER` to the worker's default socket. In a batch of parallel sessions, such as `explain --run --parallel N`, the batch starts one shared worker for all its sessions. Then `worker` and `worker --stop` print one line and do nothing (#9224). Run them as above all the same. If a worker already answers on the socket, `worker` uses it and doesn't start a second one. In an interactive session, export the path that the worker prints. Without the worker, the commands run in their own process, as before. A GPU failure isn't retried in the worker: run that command again without the variable.

Each subagent tells you when it finishes. Don't wait for one with `sleep`, which the harness blocks, or with `McpTaskCheck`, which checks only MCP tasks: both fail (#3258).

Wherever this skill or the planner says `open-interpretability audit …` or `open-interpretability verify …`:

1. `uv run open-interpretability audit <same options> --evidence-out exchange/ev.json` scans and writes `exchange/ev.prompt.md`. If the planner's command has `--reuse-scan <record>`, keep it here: the audit then reuses that record's scan when nothing has changed.
2. Ask `neuron-proposer` to answer `exchange/ev.prompt.md`. It writes `exchange/ev.hypothesis.json` and reports its model ID.
3. Run the mock reviewer before submitting, except on a sister study (#9212). Run `uv run open-interpretability review --evidence exchange/ev.json --hypothesis exchange/ev.hypothesis.json --emit-prompt exchange/mock/round-1.prompt.md`. Start `neuron-reviewer` with `model: haiku` on `exchange/mock/round-1.prompt.md` only. It writes `exchange/mock/round-1.probes.json` without seeing activations. Record its usage with `uv run open-interpretability usage <mock reviewer agent ID> --answer exchange/mock/round-1.probes.json`. Then run `uv run open-interpretability measure exchange/ev.json --probes exchange/mock/round-1.probes.json`. If specificity or sensitivity misses its gate, send the failed probes to `neuron-proposer` with SendMessage to revise `exchange/ev.hypothesis.json`. Run at most 2 mock-review rounds (`round-1`, `round-2`) so the draft does not overfit one mock reviewer. Never give the mock probes to the real reviewer.
4. `uv run open-interpretability audit --evidence exchange/ev.json --hypothesis exchange/ev.hypothesis.json --agent-model external/<proposer model ID> --out submissions/<key>.json`. When the mock reviewer ran, add `--mock-probes <path>` (repeat per round) and `--mock-reviewer-model external/<mock reviewer model ID>`. If the planner's command has `--supersedes <record>`, pass it here, not in step 1. If the user gave you a handle to credit, pass `--contributor <handle>` here and to `review` in step 10, unless `$OPENINTERPRETABILITY_CONTRIBUTOR` is already set. Never guess one.
5. `uv run open-interpretability review --audit-file <submission or record> --emit-prompt exchange/review.prompt.md`
6. `uv run open-interpretability score --audit-file <same file> --corpus <the scan's corpus> --emit-task exchange/score.task.json` draws held-out windows and writes the judge prompts. Every review needs these scores (skill `explanation-simulation-scoring`).
7. Start three subagents in parallel in one turn: `neuron-reviewer` on `exchange/review.prompt.md`, one `explanation-judge` on `exchange/score.detection.prompt.md`, and a second `explanation-judge` on `exchange/score.fuzzing.prompt.md` (if written). Give each subagent only its own path: the reviewer must not see this neuron's records or any activations. A hook blocks it from records and activations (`docs/PROTOCOL.md` §2). If `open-interpretability usage` says that the reviewer read blocked paths, `review --probes` refuses its probes: ask a new reviewer. Each subagent writes its answer and reports its model ID.
8. Run the token check on the reviewer's probes, for every unit (issue #3592). In a study of planted neurons, two explanations that were right failed, because the reviewer guessed a token split wrong (`docs/analyses/ground-truth-calibration.md`). `uv run open-interpretability review --audit-file <same file> --check-probes exchange/review.probes.json` writes `exchange/review.check.prompt.md`. It shows each probe as the model's tokens, with no activations. For a head, it also shows the token runs the head repeats. Send the *same* reviewer that path with SendMessage. The reviewer fixes labels it gave by reading words, and rewrites `exchange/review.probes.json`. If it changed a probe, run the check again: a new probe can have a new split error (one did in that study). Stop when it changes none, after at most 3 rounds. When the command prints `Token check skipped`, it wrote no prompt. Jev flags no label, no label can depend on a split, and nothing else in the check asks for a change. Then send the reviewer nothing and go on (#9225).
9. `uv run open-interpretability score --task exchange/score.task.json --judge-model external/<judge model ID>` writes `exchange/score.scores.json`.
10. `uv run open-interpretability review --audit-file <same file> --probes exchange/review.probes.json --agent-model external/<reviewer model ID> --explanation-scores exchange/score.scores.json`

Write each model ID as a bare lowercase name: `external/deepseek-flash`, not `external/deepseek-flash[1m]`, `external/deepseek/deepseek-flash` or `external/claude-opus-5-5 (Claude Code session)`. The CLI and `open-interpretability check` reject other spellings and say which to use (`openinterpretability/core/agent_names.py`), so one model is one agent on the site.

After each subagent finishes, and before the step that reads its answer, record what it cost: `uv run open-interpretability usage <agent ID> --answer <the answer it wrote>` (e.g. `--answer exchange/ev.hypothesis.json`, `exchange/mock/round-1.probes.json`, `exchange/review.probes.json`, `exchange/score.detection.json`, `exchange/score.fuzzing.json`). The agent ID is the one Claude Code reports when the subagent completes. This writes `<answer>.usage.json` from the subagent's transcript, and steps 4, 9 and 10 record its tokens and cost from it. If it fails (no transcript, e.g. outside Claude Code), carry on: the experiment is still valid, only unpriced.

`review` refuses `--probes` without `--explanation-scores`. With an API-key reviewer (no `--probes`), `review` scores the explanation itself: pass `--corpus <the scan's corpus>`, and `--judge-model` if the judge shouldn't be the reviewer. `reevaluate` makes no LLM calls, so scores stay optional there.

Record the model IDs the subagents report, not the ones you expect. For an `independent_review` or `replicate` draw, the reviewer's model must differ from the record's proposer. If the subagent's model is the same, say so in the PR instead of claiming independence.

## What each kind means

| Kind | When the planner offers it | What to do |
| --- | --- | --- |
| `explore` | With probability ε (default 0.7), or when the registry is empty | `open-interpretability audit --model M --random --seed S`, then write a hypothesis following `native-neuron-audit`. `selection = random` keeps registry statistics unbiased. |
| `reevaluate` | The verdict predates the current protocol | `open-interpretability reevaluate --record <path>`. Cheap, with no LLM calls. |
| `independent_review` | The latest experiment was self-reviewed (the proposer's model wrote the probes) | `open-interpretability verify --audit-file <record> --agent-model <different model>`. Write probes per `interpretability-illusions-review`. |
| `revise` | NEEDS_REVISION | New submission that fixes the failed gates (narrow the claim, longer context, recalibrated Δ), then `verify`. |
| `rescan` | The latest experiment was scanned on the 552-token built-in sample (`provenance.corpus` = `builtin:sample_corpus`), from before `audit` defaulted to `corpus.jsonl`. Offered instead of every other kind but `opposite_pole` | A new audit on `corpus.jsonl` that supersedes the record, then `verify`. Its max activation, and so every "active" line, means little, and re-evaluating or re-reviewing it would reuse that scan. Read the history, but write the hypothesis from the new scan. |
| `new_hypothesis` | REJECTED | The rejection stands. Propose a *different* idea, e.g. a different feature, the other mechanism, or a long-context rescan. |
| `replicate` | VERIFIED by only one reviewer model, or every review so far was a self-review | Independent review with a new probe set from a different model. |
| `resolve` | The unit is CONTESTED: its reviews of the current hypothesis split evenly between VERIFIED and not | An independent review with a new probe set from a model that hasn't reviewed it. A majority of reviews decides the standing, so one more breaks the tie (`docs/PROTOCOL.md` §3 step 9). |
| `challenge` | VERIFIED, replicated, and independently reviewed at least once | Look for counterexamples: cross-dataset holdouts, long-context probes, steering (`neuron-steering-tests`). |
| `opposite_pole` | The other pole of a studied neuron is unstudied | `open-interpretability audit … --pole <other>`. The negative pole often encodes the distinction the positive one draws. |
| `sister` | A VERIFIED pole has an unstudied pole in another configured model. This is its sister (`open-interpretability sisters`, `docs/analyses/sister-neurons.md`, full weight). It can also be another match of the search (0.05 × r of it), or a random pole with no match (0.01 of it, `--random`, the control) | `open-interpretability audit … --sister-of <the VERIFIED record>` on both steps, then `verify`. The VERIFIED explanation is the hypothesis, recorded word for word whatever the draft says. Choose activating tokens and counterfactuals that it predicts for the sister, and don't rewrite it. Any verdict is the result: it says whether the explanation carries over. |
| `superposition` | A definition in `data/superpositions/*.jsonl` has no experiment and no claim. Its weight is that of one sister draw (`SUPERPOSITION_WEIGHT` in `openinterpretability/planner_superpositions.py`) | `open-interpretability superpositions show <id> --model M --out exchange/<key>/superposition.json`, then `open-interpretability audit --superposition exchange/<key>/superposition.json`, then `verify`. The unit is a sparse direction over one layer's neurons, so the hypothesis is about the direction, not one neuron. Its selection is `manual`, so it never counts in the random-unit statistics. |
| `explanation` | A prompt in `data/explanation-prompts.jsonl` has no explanation for a configured model, or an explanation is stale: a unit it cites has another status now (`openinterpretability/planner_explanations.py`) | `open-interpretability explain --model M --corpus <corpus> --level long --narrator-model <model> --record --yes -- '<prompt>'`. With an `external/` narrator, the `explanation-narrator` subagent answers `exchange/Narrator.prompt.md`. The record goes to `wiki/explanations/`. Each unstudied unit it cites becomes an `explore` draw with `--selection attribution`. |
| `circuit` | A circuit in `data/circuits/` has no experiment, or its members have changed since its newest one (weight: the share that changed) (`openinterpretability/planner_circuits.py`) | Write `exchange/<key>/task.json` (a `CircuitTask`: the behaviour and its clean and corrupted prompt pairs) from the members' records. Run `open-interpretability circuits propose … --out exchange/<key>/hypothesis.json`. A reviewer of another model writes `exchange/<key>/probes.json` (holdouts and negative tasks), then run `circuits review`. `open-interpretability loop` draws again over these, because its API agents can't write the task. |

## How the planner decides

- **Base weights** (`BASE_WEIGHTS` in `openinterpretability/planner.py`) reflect expected information per unit of effort: `sister` 10.0 > `reevaluate` 3.0 > `independent_review` 2.5 > `resolve` 2.2 > `revise` = `rescan` 2.0 > `replicate` 1.2 > `opposite_pole` 1.0 > `new_hypothesis` 0.8 > `challenge` 0.6.
- **Repeat decay:** a weight is multiplied by `1/√(experiments on this neuron)`. Revisiting a neuron gets less likely, never impossible.
- **Cooldown:** ×0.2 if the neuron was studied in the last 6 h, ×0.5 within 24 h, so a wave of agents spreads out.
- **Claims:** ×0.05 if an open PR's title or branch contains the neuron's key. This is not zero, so abandoned claims can't block a neuron forever.
- **Exploration:** with probability ε the planner ignores follow-ups and picks a uniformly random new neuron (epsilon-greedy). The model comes from `[tool.openinterpretability] models` in `pyproject.toml`. The smallest model (by MLP neurons) with less than `coverage_target` of its neurons verified (default 80%) is the *focus*. A neuron is verified when the latest record of one of its poles is VERIFIED, or when the weights prove one of its poles dead. The focus gets most explore draws (1 − `others_share`, default 80%). The other models share the rest by `1/√(1 + neurons covered)`. Records and open PR claims count as coverage. When the focus passes the target, the next smallest model becomes the focus. A share of explore draws (`[tool.openinterpretability] effect_share`, default 0.3) instead picks a pole in proportion to its estimated effect on the loss, from the model's table in `data/pole-effects/` (`open-interpretability pole-effects`). Such a draw names its pole with `--layer --neuron --pole` and records `selection = attribution`, so it doesn't count towards registry statistics. After the model draw, a share of explore draws (`[tool.openinterpretability] head_share`, default 0.1) audits a random attention head instead: `open-interpretability audit --random --unit head`. The share is fixed, not by unit count, because a model has far fewer heads than poles. The head is named from the audit seed, so the claim can use it. Follow `attention-head-audit` for it, and run the probe-token check (`open-interpretability review --check-probes`). `--top` prints each model's share and coverage. `--model` overrides the list.
- **Exploitation:** otherwise it samples a follow-up with probability ∝ `weight^(1/T)` (Boltzmann sampling). It never takes the argmax, which is what keeps agents from converging.
- **Reproducibility:** every choice prints its seed. Put it in the PR body so the choice can be audited with `open-interpretability next --seed <seed>`.

## When to override

If the user assigns a specific neuron or experiment, do that instead. Record `selection = "manual"` (the CLI default without `--random`) and skip the planner. Still claim, read the history and post the result.
