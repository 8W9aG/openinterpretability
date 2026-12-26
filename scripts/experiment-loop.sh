#!/usr/bin/env bash
# Run experiments back to back, each in a fresh headless Claude Code session, until
# the iteration limit is reached or `claude` fails (e.g. the usage limit is hit).
# With --skill next-issue it works issues instead, one per session (#8393). A fresh
# session re-reads tens of thousands of tokens a request, not the hundreds of thousands
# that a days-long `/loop` session re-reads.
#
# Claude drives the workflow (land-experiment: plan, claim, audit, review, post a PR and
# mark it ready; auto-merge.yml merges it once CI passes); the proposer and reviewer LLMs are whatever you pass here. A model
# `external/<name>` means the driving Claude session answers that agent itself.
#
# Runs in a separate git worktree on a fresh origin/main each iteration, so your
# own checkout is never touched. Usage: scripts/experiment-loop.sh --help

set -euo pipefail

usage() {
  cat <<'EOF'
Usage: scripts/experiment-loop.sh [options]

With no agent option, discounted dsh can drive the default DeepSeek pair. Otherwise run --ask
on the pair that `open-interpretability provider pair` chooses from the API keys it finds
(docs/providers.md). The options --proposer, --reviewer, --provider, --reviewer-provider and
--ask name an agent, and so does $OPENINTERPRETABILITY_AGENT_MODEL. The options --driver,
--harness, --max-turns, --budget and --daily-budget need a driving session, so they also
turn the choice off. With no key or no judge model, a Claude session drives, with the
defaults below.

  --harness NAME       claude, agy, codex or dsh ($DSH_BIN). dsh uses deepseek-flash,
                       full access and an independent reviewer. With a reviewer,
                       experiments prefer discounted dsh, then agy, trusted codex and claude. agy is
                       Google's Antigravity CLI ($AGY_BIN): it reads .agents/skills,
                       .agents/agents and .agents/hooks.json, approves every tool call,
                       and marks its records agent_product=antigravity-loop. codex is
                       OpenAI's Codex CLI ($CODEX_BIN): it reads .agents/skills and
                       .codex/agents, approves every tool call with no sandbox, and marks
                       its records agent_product=codex-loop. Its reviewer must not be an
                       external/ model that the session answers: give --reviewer <a LiteLLM
                       model> or --reviewer-provider (docs/providers.md, #9621)
  --skill NAME         land-experiment (default) or next-issue: what each session does.
                       scripts/issue-loop.sh uses --skill next-issue. It tries discounted dsh, agy,
                       then codex if it trusts the repo, then claude. Set --harness,
                       --provider or --driver to skip this selection.
  --proposer MODEL     LiteLLM model or external/<name> for `open-interpretability audit`
                       (default: $OPENINTERPRETABILITY_AGENT_MODEL, else anthropic/claude-opus-5-5)
  --reviewer MODEL     LiteLLM model or external/<name> for `open-interpretability verify`
                       (default: same as the proposer; records are then not independent)
  --driver MODEL       Model for the selected CLI. agy and codex use their own defaults.
                       Claude uses claude-haiku-5-5 for experiments and claude-sonnet-5-5
                       for next-issue. Give '' for Claude's own default.
  --provider NAME      Drive each session with another provider's model: deepseek, zai,
                       haiku, gemini, grok or anthropic (`open-interpretability provider list`;
                       docs/providers.md). The driver defaults to the profile's model.
  --corpus PATH        Scan corpus (default: each model's shared weekly `mixed` corpus)
  --max N              Stop after N experiments; 0 = until claude fails (default: 0)
  --epsilon P          Exploration probability passed to `open-interpretability next` (default: 0.7)
  --worktree DIR       Worktree to run in. Default: the first that no live loop holds of
                       ../<repo>-loop, ../<repo>-loop-2, -3 … (../<repo>-issue-loop… for
                       next-issue), created if missing. Each loop locks its worktree
                       while it runs, so two loops never share one
  --max-turns N        Turn limit per session (default: 0, no limit)
  --budget USD         Stop once this loop has spent USD or more (default: no cap)
  --daily-budget USD   Stop once all loops together have spent USD or more today, UTC,
                       going by the logs in <repo>/logs/loop/ (default: no cap)
  --one-heavy-job      Queue model loads and `make test` behind a machine-wide lock, so
                       loops in other checkouts don't run them at the same time (opt-in;
                       openinterpretability/core/heavy_lock.py)
  --memory-cap         Let a model load go ahead only when it fits in the free memory, and
                       make it wait until then; loads that fit run side by side (opt-in;
                       #3604). It replaces --one-heavy-job
  --reviewer-provider NAME
                       Review in a Claude Code session under this provider (`open-interpretability
                       ask`), so another model reviews; the reviewer is then external/<its model>
  --ask PROVIDER       Run experiments with no driving session (`open-interpretability loop --ask`),
                       with each agent answering in its own `ask` session under PROVIDER (#9215).
                       Combine with --reviewer-provider, --judge, --max, --epsilon, --corpus,
                       --worktree, --one-heavy-job and --memory-cap (land-experiment only)
  --judge MODEL        The judge that scores each explanation: auto (default) is Jev
                       (typesafe/jev-latest) when a TypeSafe key is found, else the subagent
                       judges; 'none' keeps the subagents; or any judge model
  --idle-wait SECONDS  After a session that ends with RESULT: none, wait SECONDS before the
                       next session, and double the wait after each further none, up to
                       3600. Any other result resets it. 0 turns it off (default: 300)
  --stop               Ask the loop with these --skill/--worktree options to stop once its
                       current session ends, then exit at once
  -h, --help           Show this help

Budgets count the dollars that `open-interpretability costs --usd` reports: priced LLM calls and
each session's own cost. The loop checks them between experiments, never during one, so
the experiment that crosses a cap still finishes and posts. Calls with no price are not
counted, and the loop warns when there are some.

To stop this one loop after its current session, press Ctrl+C once (twice stops it now),
or run: scripts/experiment-loop.sh --stop
(scripts/issue-loop.sh --stop for an issue loop; add --worktree DIR if you gave one).
To stop every loop on this machine after its current experiment, create the stop file:
  touch "${XDG_CACHE_HOME:-$HOME/.cache}/openinterpretability/stop"   (or $OPENINTERPRETABILITY_STOP_FILE)
Remove it before you start a loop again.

Logs go to <repo>/logs/loop/: per experiment, the session's stderr and result (.log),
its `claude --output-format json` result (.json), and the costs ledger every openinterpretability
command appends to (.costs.jsonl). After each experiment the loop prints what it cost
and a running total (`open-interpretability costs`), and the session's tokens
(`open-interpretability loop-tokens`, which also sums them per landed experiment and per
merged issue). Set CLAUDE_BIN if `claude` is not on PATH.
EOF
}

REPO=$(git rev-parse --show-toplevel)
# lock_file, take_worktree, holds_lock, check_lock and recover_worktree.
# shellcheck source=scripts/loop-worktree.sh
source "$REPO/scripts/loop-worktree.sh"
# next_idle and idle_rest: the wait after a session with nothing to do (#10218).
# shellcheck source=scripts/loop-idle.sh
source "$REPO/scripts/loop-idle.sh"
# check_harness: the checks and settings of each --harness (#8430, #9621).
# shellcheck source=scripts/loop-harness.sh
source "$REPO/scripts/loop-harness.sh"
# STAMPED and stamp_lines: a UTC time first on each line that the loop prints (#8850).
# shellcheck source=scripts/loop-stamp.sh
source "$REPO/scripts/loop-stamp.sh"
PROPOSER=${OPENINTERPRETABILITY_AGENT_MODEL:-anthropic/claude-opus-5-5}
REVIEWER=""
DRIVER=claude-haiku-5-5 # lands as reliably as larger drivers at a fraction of the cost
SKILL=land-experiment
HARNESS=claude FIXED="" PROPOSER_GIVEN=${OPENINTERPRETABILITY_AGENT_MODEL:-}
CORPUS=""
MAX=0
EPSILON=0.7
WORKTREE=""
MAX_TURNS=0
BUDGET=""
DAILY_BUDGET=""
CLAUDE_BIN=${CLAUDE_BIN:-claude}
PROVIDER=""
DRIVER_GIVEN=""
REVIEWER_PROVIDER=""
ASK_PROVIDER=""
JUDGE=auto
STOP=""
IDLE_WAIT=300 # seconds after the first RESULT: none (#10218)
IDLE_CAP=3600 # the longest wait between idle sessions
IDLE=0        # the wait after the last session

# Choose the agents from the keys (#10128), unless an option names one or needs a driving
# session. `loop --ask` has no budget, so a spending cap must keep the session.
CHOOSE=1
[[ -n ${OPENINTERPRETABILITY_AGENT_MODEL:-} ]] && CHOOSE=""
for arg in "$@"; do
  case $arg in
    --proposer | --reviewer | --provider | --reviewer-provider | --ask) CHOOSE="" ;;
    --driver | --harness | --max-turns | --budget | --daily-budget) CHOOSE="" ;;
  esac
done

while [[ $# -gt 0 ]]; do
  case $1 in
    --skill) SKILL=$2; shift 2 ;;
    --harness) HARNESS=$2; FIXED=1; shift 2 ;;
    --proposer) PROPOSER=$2; PROPOSER_GIVEN=1; shift 2 ;;
    --reviewer) REVIEWER=$2; shift 2 ;;
    --driver) DRIVER=$2; DRIVER_GIVEN=1; FIXED=1; shift 2 ;;
    --provider) PROVIDER=$2; FIXED=1; shift 2 ;;
    --corpus) CORPUS=$2; shift 2 ;;
    --max) MAX=$2; shift 2 ;;
    --epsilon) EPSILON=$2; shift 2 ;;
    --worktree) WORKTREE=$2; shift 2 ;;
    --max-turns) MAX_TURNS=$2; shift 2 ;;
    --budget) BUDGET=$2; shift 2 ;;
    --daily-budget) DAILY_BUDGET=$2; shift 2 ;;
    --one-heavy-job) export OPENINTERPRETABILITY_HEAVY_LOCK=1; shift ;;
    --memory-cap) export OPENINTERPRETABILITY_HEAVY_LOCK=memory; shift ;;
    --reviewer-provider) REVIEWER_PROVIDER=$2; shift 2 ;;
    --ask) ASK_PROVIDER=$2; shift 2 ;;
    --judge) JUDGE=$2; shift 2 ;;
    --idle-wait) IDLE_WAIT=$2; shift 2 ;;
    --stop) STOP=1; shift ;;
    -h | --help) usage; exit 0 ;;
    *) echo "unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done
REVIEWER=${REVIEWER:-$PROPOSER}
case $SKILL in
  land-experiment) TOOLS=experiment; SUFFIX=loop ;;
  next-issue) TOOLS=issue; SUFFIX=issue-loop
    [[ -z $DRIVER_GIVEN ]] && DRIVER=claude-sonnet-5-5 ;; # issue work writes code and papers
  *) echo "unknown --skill: $SKILL (land-experiment or next-issue)" >&2; exit 2 ;;
esac
BASE_WORKTREE="$(dirname "$REPO")/$(basename "$REPO")-$SUFFIX"
if [[ -n $STOP ]]; then
  WORKTREE=${WORKTREE:-$BASE_WORKTREE} # mark this loop's worktree; the loop stops after its session
  marker=$(own_stop_marker)
  [[ -n $marker ]] || { echo "no loop worktree at $WORKTREE" >&2; exit 1; }
  touch "$marker"
  echo "The loop in $WORKTREE stops once its current session ends."
  exit 0
fi
choose_discounted_pair
if [[ -z $ASK_PROVIDER && -n $REVIEWER_PROVIDER ]]; then # a Claude Code session under that provider reviews
  REVIEWER="external/$(uv run --quiet open-interpretability provider model "$REVIEWER_PROVIDER")"
fi
select_experiment_harness
# `next --steps` writes the subagent flow for external/ models, one command for API models.
STEP_MODELS=""
[[ $PROPOSER != external/* && ( $HARNESS != dsh || -n $PROPOSER_GIVEN ) ]] && STEP_MODELS+=" --proposer $PROPOSER"
[[ $REVIEWER != external/* ]] && STEP_MODELS+=" --reviewer $REVIEWER"
[[ -n $REVIEWER_PROVIDER ]] && STEP_MODELS+=" --reviewer-provider $REVIEWER_PROVIDER"
STEP_MODELS+=" --judge $JUDGE"

check_harness
exec > >(trap '' INT; stamp_lines) 2> >(trap '' INT; stamp_lines >&2)
export CLAUDE_BIN # read by `open-interpretability claude-session`, which launches each session
# A provider's profile sets the environment and the model, so `--model` is passed once.
if [[ -n $PROVIDER && -z $DRIVER_GIVEN ]]; then
  DRIVER=$(uv run --quiet open-interpretability provider model "$PROVIDER")
fi
# Records name the product that drove them (RunEnvironment.agent_product, issue #3235).
export OPENINTERPRETABILITY_AGENT_PRODUCT="${OPENINTERPRETABILITY_AGENT_PRODUCT:-claude-code-loop}"
command -v gh >/dev/null || { echo "gh is required to claim and post experiments" >&2; exit 1; }
CORPUS_OPTION=""
if [[ -n $CORPUS ]]; then
  [[ -f $CORPUS ]] || { echo "corpus not found: $CORPUS" >&2; exit 1; }
  CORPUS="$(cd "$(dirname "$CORPUS")" && pwd)/$(basename "$CORPUS")"
  CORPUS_OPTION=" --corpus $CORPUS"
fi
if [[ $SKILL == land-experiment && -n $CHOOSE ]]; then
  if pair=$(uv run --quiet open-interpretability provider pair --judge "$JUDGE"); then
    read -r ASK_PROVIDER REVIEWER_PROVIDER <<<"$pair"
  else
    echo "No default pair, so a Claude session ($DRIVER) drives each experiment." >&2
  fi
fi
if [[ $SKILL == land-experiment && -z $ASK_PROVIDER && $REVIEWER == "$PROPOSER" ]]; then
  echo "warning: proposer and reviewer are both $PROPOSER, so every review will be badged" \
    "self-reviewed; pass --reviewer <another model> for independent reviews" >&2
fi

# Hold a worktree while this loop runs, never one that a live loop holds (#8433), and let it
# go when the loop exits.
WORKTREE=$(take_worktree "$BASE_WORKTREE" "$WORKTREE") || exit 1
LOCK=$(lock_file "$WORKTREE")
trap 'holds_lock "$LOCK" && rm -f "$LOCK"' EXIT
echo "Worktree: $WORKTREE"

# A --stop left from before this run is stale: this run starts afresh.
rm -f "$(own_stop_marker)"
if [[ -n $ASK_PROVIDER ]]; then
  [[ $SKILL == land-experiment ]] || { echo "--ask is only for --skill land-experiment" >&2; exit 2; }
  loop_args=(--ask "$ASK_PROVIDER" --max "$MAX" --epsilon "$EPSILON" --worktree "$WORKTREE")
  [[ -n $REVIEWER_PROVIDER ]] && loop_args+=(--ask-reviewer "$REVIEWER_PROVIDER")
  [[ -n $CORPUS ]] && loop_args+=(--corpus "$CORPUS")
  [[ $JUDGE != auto && $JUDGE != none ]] && loop_args+=(--judge-model "$JUDGE")
  [[ -n ${OPENINTERPRETABILITY_HEAVY_LOCK:-} ]] && loop_args+=(--one-heavy-job)
  # Run from the worktree's fresh origin/main so a stale main checkout never drives the loop (#15144).
  refresh_worktree "$WORKTREE" 0 || exit 1
  (cd "$WORKTREE" && uv run open-interpretability loop "${loop_args[@]}")
  exit $?
fi

LOG_DIR="$REPO/logs/loop"
mkdir -p "$LOG_DIR"
STOP_HINT="$0 --stop"
[[ $0 != *issue-loop.sh && $SKILL == next-issue ]] && STOP_HINT+=" --skill next-issue"
[[ $WORKTREE != "$BASE_WORKTREE" ]] && STOP_HINT+=" --worktree $WORKTREE"
echo "To stop after the current session: press Ctrl+C, or run $STOP_HINT"

prompt() {
  if [[ $SKILL == next-issue ]]; then issue_prompt; return; fi
  cat <<EOF
Run exactly one experiment end to end and post it, then stop. You are in an unattended
loop: don't ask questions; make the call that the steps describe and note it in the PR
description.

- Plan with: uv run open-interpretability next --top 5 --epsilon $EPSILON --steps$CORPUS_OPTION$STEP_MODELS
  and follow the steps it prints. Accept the draw: draw again only when it can't run.
- Proposer: pass --agent-model $PROPOSER to every \`open-interpretability audit\`.
- Reviewer: pass --agent-model $REVIEWER to every \`open-interpretability verify\`, replacing any
  <model …> placeholder in the planner's commands. If the draw needs a reviewer
  different from the record's proposer and $REVIEWER is the same model, re-draw once
  and say why in the PR.
- Corpus: use the corpus that each printed step names. Don't replace it. A review of an
  existing record must read the corpus that the record scanned.
- If a model is external/<name>, the printed steps name the neuron-proposer,
  neuron-reviewer and explanation-judge subagents that answer the prompts. Every review
  needs explanation scores. Record the model IDs they report.
- Post the result whatever the verdict. Build, then mark the PR ready and stop. Don't wait
  for CI and don't merge: auto-merge.yml merges it once CI passes (#5826). If you have to
  abandon it, say why in the PR and land it with only its ledger entry (wiki/ledger/).
  Don't close it.
- If \`open-interpretability next\` says new experiments are paused, stop at once: claim nothing,
  and end with RESULT: none paused. To check a pause, run \`open-interpretability pause --status\`.
  A bare \`open-interpretability pause\` sets one.
- Finish on a clean working tree. End your reply with one line:
  RESULT: <slug> <verdict> <PR url> <merged|open>   (or RESULT: none <reason>)
EOF
}

issue_prompt() {
  cat <<'EOF'
Work exactly one issue with the next-issue skill, then stop. It hands over to
work-an-issue, and a release takes the issue's place when one is due. You are in an
unattended loop, in a fresh session: nobody answers questions here.

- When the work needs the maintainer's decision, post a **Question** comment as the
  skill says, leave the issue, and end the session. Don't wait for a reply.
- Wait for CI with one blocking call: gh pr checks <number> --watch --fail-fast --interval 60.
  If the call times out, run it once more. Don't poll in a loop, and don't sleep while a
  check is pending.
- Run long jobs (make mutation, make test) in the foreground, so that one call waits for
  them. Don't start background jobs that outlive the session.
- Finish on a clean working tree, with the loop's worktree back on a detached origin/main.
  End your reply with one line:
  RESULT: #<number> <PR url> <merged|open>   (or RESULT: none <reason>)
EOF
}

# Wait while `open-interpretability pause` is in force (exit 75); any other failure doesn't wait.
wait_while_paused() {
  local said="" code
  while true; do
    code=0
    (cd "$WORKTREE" && uv run --quiet open-interpretability pause --status >/dev/null 2>&1) || code=$?
    [[ $code -ne 75 ]] && return 0
    stop_requested && return 0 # check_limits stops the loop
    if [[ -z $said ]]; then
      echo "[$1] $(cd "$WORKTREE" && uv run --quiet open-interpretability pause --status 2>/dev/null)"
      said=1
    fi
    sleep 60
  done
}

# The kill switch: while this file exists, no loop on the machine starts an experiment.
# The stop file's folder may still have the old name (openinterpretability/core/legacy_names.py).
stop_file() {
  echo "${OPENINTERPRETABILITY_STOP_FILE:-$(uv run --quiet python -c 'from openinterpretability.experiment_loop import stop_file; print(stop_file())')}"
}
stop_requested() { [[ -e $(stop_file) ]]; }

# True when the cap $2 is set and the dollars spent, $1, reach it.
over_budget() { [[ -n $2 ]] && awk -v spent="$1" -v cap="$2" 'BEGIN { exit !(spent >= cap) }'; }

# Dollars reported by the ledgers and --session files given; 0 if none can be read.
spent() {
  local out
  out=$(cd "$WORKTREE" && uv run --quiet open-interpretability costs --usd "$@" 2>/dev/null) || out=0
  echo "${out:-0}"
}

# Every loop's ledgers and sessions logged today (UTC), as `open-interpretability costs` arguments.
# openinterpretability/loop_budget.py's todays_logs reads the same files: change both together.
todays_logs() {
  local f day
  day=$(date -u +%Y%m%d)
  for f in "$LOG_DIR/$day"T*.costs.jsonl; do [[ -e $f ]] && echo "$f"; done
  for f in "$LOG_DIR/$day"T*-[0-9]*.json; do [[ -e $f ]] && printf '%s\n' --session "$f"; done
}

# Ctrl+C: the first lets the running session finish, then stops; the second stops it now.
STOP_SOON=""
SESSION=""
on_interrupt() {
  if [[ -z $STOP_SOON ]]; then
    STOP_SOON=1
    echo "Stopping after this session (Ctrl+C again to stop now)." >&2
    return
  fi
  echo "Stopping now." >&2
  [[ -n $SESSION ]] && kill -INT -- "-$SESSION" 2>/dev/null
  exit 130
}

# Wait for the session in background job $1, and set `status` to its exit code. A trapped
# Ctrl+C interrupts `wait` (status > 128) while the session goes on, so wait until it ends.
# Not run in $( ): a subshell can't wait for this shell's jobs.
wait_for_session() {
  while true; do
    status=0
    wait "$1" || status=$?
    kill -0 "$1" 2>/dev/null || break
  done
}

# Stop between experiments when the stop file exists or a budget is spent.
check_limits() { # $1: the iteration about to start, or that just ended
  if stop_requested; then
    echo "[$1] stop file $(stop_file) exists; stopping. Remove it to run loops again."
    exit 0
  fi
  local marker
  marker=$(own_stop_marker)
  if [[ -n $marker && -e $marker ]]; then
    rm -f "$marker"
    echo "[$1] asked to stop (--stop); stopping."
    exit 0
  fi
  local args=() s f total today
  if [[ -n $BUDGET && ${#LEDGERS[@]} -gt 0 ]]; then
    args=("${LEDGERS[@]}")
    for s in "${SESSIONS[@]}"; do args+=(--session "$s"); done
    total=$(spent "${args[@]}")
    if over_budget "$total" "$BUDGET"; then
      echo "[$1] this loop spent \$$total, at or over --budget \$$BUDGET; stopping."
      exit 0
    fi
  fi
  if [[ -n $DAILY_BUDGET ]]; then
    args=()
    while IFS= read -r f; do args+=("$f"); done < <(todays_logs) # bash 3.2 has no mapfile
    today=0
    [[ ${#args[@]} -gt 0 ]] && today=$(spent "${args[@]}")
    if over_budget "$today" "$DAILY_BUDGET"; then
      echo "[$1] loops spent \$$today today (UTC), at or over --daily-budget \$$DAILY_BUDGET; stopping."
      exit 0
    fi
  fi
}

# `open-interpretability costs` from the worktree's checkout, which has the latest harness.
costs() { (cd "$WORKTREE" && uv run --quiet open-interpretability costs "$@") || true; }

# The session's final message, from its JSON result.
session_result() {
  (cd "$WORKTREE" && uv run --quiet python -c \
    'import json, sys; print(json.load(open(sys.argv[1])).get("result", ""))' "$1") 2>/dev/null || true
}

LEDGERS=()
SESSIONS=()
report() { # $1: iteration, $2: its ledger, $3: its session result
  echo "[$1] cost of this experiment:"
  costs "$2" --session "$3" | sed "s/^/[$1]   /"
  if [[ ${#LEDGERS[@]} -gt 1 ]]; then
    local args=("${LEDGERS[@]}") s
    for s in "${SESSIONS[@]}"; do args+=(--session "$s"); done
    echo "[$1] running total over ${#LEDGERS[@]} experiments:"
    costs "${args[@]}" | sed "s/^/[$1]   /"
  fi
}

i=0
trap on_interrupt INT
while [[ $MAX -eq 0 || $i -lt $MAX ]]; do
  i=$((i + 1))
  if [[ -n $STOP_SOON ]]; then echo "[$i] stopping, as Ctrl+C asked."; exit 0; fi
  check_lock "$LOCK" "$i" || exit 1
  check_limits "$i"
  stem="$LOG_DIR/$(date -u +%Y%m%dT%H%M%SZ)-$i"
  log="$stem.log" ledger="$stem.costs.jsonl" session="$stem.json"
  LEDGERS+=("$ledger")
  SESSIONS+=("$session")
  echo "[$i] starting; log: $log"

  # Every experiment starts from the latest registry, detached so no branch is reused.
  git -C "$WORKTREE" fetch --quiet origin main
  recover_worktree "$WORKTREE" "$i" || exit 1
  git -C "$WORKTREE" switch --quiet --detach origin/main
  # Build the venv now, so its output doesn't bury the session's first `open-interpretability next`.
  (cd "$WORKTREE" && uv sync --quiet) || true
  # Configure worktree-scoped SSH commit and tag signing when a signing key exists (#3174).
  (cd "$WORKTREE" && uv run --quiet python -c \
    'from pathlib import Path; from openinterpretability.signing import configure_git_signing; configure_git_signing(Path.cwd())') || true
  if [[ $SKILL == land-experiment ]]; then wait_while_paused "$i"; fi # pauses hold experiments only
  check_lock "$LOCK" "$i" || exit 1
  check_limits "$i"

  # One launcher for this script and `explain --run` (openinterpretability/claude_sessions.py):
  # the allowed tools, claude's arguments, the provider wrapper and the costs ledger. The
  # session runs in its own process group, so Ctrl+C reaches this script alone (#8433).
  set -m
  (cd "$WORKTREE" && prompt | uv run --quiet open-interpretability claude-session \
    --driver "$DRIVER" --max-turns "$MAX_TURNS" --provider "$PROVIDER" --tools "$TOOLS" \
    --harness "$HARNESS" \
    --result "$session" --log "$log" --ledger "$ledger") &
  SESSION=$!
  set +m
  wait_for_session "$SESSION"
  SESSION=""
  # Record the model that really drove the session, not the name Claude Code saw.
  echo "driver: provider=${PROVIDER:-anthropic} model=${DRIVER:-claude default}" | stamp_lines >>"$log"
  if [[ -n $PROVIDER && -s $session ]]; then # an aborted session writes no result
    (cd "$WORKTREE" && uv run --quiet open-interpretability provider annotate "$PROVIDER" "$session") || true
  fi
  session_result "$session" | stamp_lines >>"$log"
  report "$i" "$ledger" "$session"
  if [[ -s $session ]]; then
    (cd "$WORKTREE" && uv run --quiet open-interpretability loop-tokens "$session" | sed "s/^/[$i] /") || true
  fi
  if [[ $status -ne 0 ]]; then
    echo "[$i] claude exited with an error (usage limit?); stopping. See $log" >&2
    exit 1
  fi
  result=$(last_result "$log")
  echo "[$i] ${result:-done (no RESULT line)}"
  IDLE=$(next_idle "$result" "$IDLE")
  [[ -n $BUDGET || -n $DAILY_BUDGET ]] && (cd "$WORKTREE" && uv run --quiet open-interpretability costs --usd \
    "$ledger" --session "$session" 2>&1 >/dev/null | sed "s/^/[$i] warning: budget skips /") || true
  [[ $MAX -ne 0 && $i -ge $MAX ]] || idle_rest "$((i + 1))" "$IDLE" # no wait after the last
done
echo "Reached --max $MAX; stopping."
