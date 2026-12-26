#!/usr/bin/env bash
# Work one issue per session. All other options come from experiment-loop.sh.
set -euo pipefail
scripts=$(dirname "$0")
for arg in "$@"; do
  case $arg in
    --provider | --harness | --driver | -h | --help | --stop)
      exec "$scripts/experiment-loop.sh" --skill next-issue "$@" ;;
  esac
done

# shellcheck source=scripts/loop-harness.sh
source "$scripts/loop-harness.sh"
if discounted_dsh; then
  harness=dsh
else
  harness=$(auto_harness "$(git rev-parse --show-toplevel)")
fi
exec "$scripts/experiment-loop.sh" --skill next-issue --harness "$harness" "$@"
