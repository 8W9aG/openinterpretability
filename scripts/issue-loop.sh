#!/usr/bin/env bash
# Work issues back to back, one fresh headless Claude Code session each (#8393).
# This is scripts/experiment-loop.sh with --skill next-issue: the same --max,
# --max-turns, budget, stop-file and logs/loop/ options. Usage: scripts/issue-loop.sh --help
# The driver defaults to Claude Opus 5.5 (#8511). A later --driver replaces it. With
# --provider or --harness, no default is passed, so those options choose their own model.
set -euo pipefail
default=(--driver claude-opus-5-5)
for arg in "$@"; do
  case $arg in --provider | --harness) default=() ;; esac
done
exec "$(dirname "$0")/experiment-loop.sh" --skill next-issue ${default[@]+"${default[@]}"} "$@"
