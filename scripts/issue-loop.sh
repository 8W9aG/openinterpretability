#!/usr/bin/env bash
# Work issues back to back, one fresh headless Claude Code session each (#8393).
# This is scripts/experiment-loop.sh with --skill next-issue: the same driver, --max,
# --max-turns, budget, stop-file and logs/loop/ options. Usage: scripts/issue-loop.sh --help
set -euo pipefail
exec "$(dirname "$0")/experiment-loop.sh" --skill next-issue "$@"
