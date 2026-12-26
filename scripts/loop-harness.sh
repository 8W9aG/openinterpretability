# shellcheck shell=bash
# The checks and settings of each --harness of scripts/experiment-loop.sh, which sources this
# file. It reads REPO, HARNESS, PROVIDER, DRIVER_GIVEN, SKILL, REVIEWER and REVIEWER_PROVIDER, and
# sets DRIVER and OPENINTERPRETABILITY_AGENT_PRODUCT.
# shellcheck disable=SC2034 # DRIVER is read by the script that sources this file

codex_trusted() {
  uv run --quiet python -c 'import sys; from pathlib import Path; from openinterpretability.codex_sessions import trusted; sys.exit(not trusted(Path(sys.argv[1])))' "$1"
}

# Check that the harness's CLI exists and that the options suit it. Exit 1 when the CLI is
# missing, and 2 for an option that it can't take.
check_harness() {
  case $HARNESS in
    claude) command -v "$CLAUDE_BIN" >/dev/null || { echo "claude not found; set CLAUDE_BIN" >&2; exit 1; } ;;
    agy)
      command -v "${AGY_BIN:-agy}" >/dev/null || { echo "agy not found; set AGY_BIN" >&2; exit 1; }
      [[ -n $PROVIDER ]] && { echo "--provider is for Claude Code; agy has its own models" >&2; exit 2; }
      [[ -z $DRIVER_GIVEN ]] && DRIVER="" # agy's own default model
      export OPENINTERPRETABILITY_AGENT_PRODUCT=antigravity-loop ;; # marks every record (#8430)
    codex)
      command -v "${CODEX_BIN:-codex}" >/dev/null || { echo "codex not found; set CODEX_BIN" >&2; exit 1; }
      [[ -n $PROVIDER ]] && { echo "--provider is for Claude Code; codex has its own models" >&2; exit 2; }
      [[ -z $DRIVER_GIVEN ]] && DRIVER="" # codex's own default model
      # A Codex hook can't tell a reviewer subagent's calls from others, so no subagent of the
      # session may review (#9621): the review runs outside it, with no access to the records.
      if [[ $SKILL == land-experiment && $REVIEWER == external/* && -z $REVIEWER_PROVIDER ]]; then
        echo "--harness codex can't isolate a reviewer subagent: give --reviewer <a LiteLLM model>" \
          "or --reviewer-provider <name> (docs/providers.md)" >&2
        exit 2
      fi
      if [[ $SKILL == land-experiment && $REVIEWER == openai/* ]]; then
        echo "warning: Codex proposes with an OpenAI model, so give a reviewer from another provider" >&2
      fi
      # Codex ignores .codex/agents in a folder that it does not trust. Trust is a lasting
      # change to the user's own Codex config, so the user makes it, not this script.
      if ! codex_trusted "$REPO"; then
        echo "codex does not trust $REPO, so it would ignore .codex/agents. Run this there once:" \
          "codex exec --trust \"Reply OK.\" (docs/providers.md)" >&2
        exit 1
      fi
      export OPENINTERPRETABILITY_AGENT_PRODUCT=codex-loop ;; # marks every record (#9621)
    *) echo "unknown --harness: $HARNESS (claude, agy or codex)" >&2; exit 2 ;;
  esac
}
