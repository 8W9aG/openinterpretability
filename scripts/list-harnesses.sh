#!/usr/bin/env bash
# List the CLIs that the loops can run, and how to install each missing one (#15866).
# `make install` ends with this list. scripts/loop-harness.sh chooses between them.
set -euo pipefail

# Print one line: the harness $1, then the path of its binary $2, or the advice $3.
show() {
  local path
  if path=$(command -v "$2"); then
    printf '  %-7s installed: %s\n' "$1" "$path"
  else
    printf '  %-7s missing.   %s\n' "$1" "$3"
  fi
}

dsh=${DSH_BIN:-dsh}
if [[ -z ${DSH_BIN:-} && -x $PWD/.venv/dsh/dsh ]]; then dsh="$PWD/.venv/dsh/dsh"; fi
echo "Loop harnesses (docs/providers.md):"
show dsh "$dsh" "Run: make install"
show agy "${AGY_BIN:-agy}" "Run: curl -fsSL https://antigravity.google/cli/install.sh | bash"
show codex "${CODEX_BIN:-codex}" "Run: curl -fsSL https://chatgpt.com/codex/install.sh | sh"
show claude "${CLAUDE_BIN:-claude}" "Run: curl -fsSL https://claude.ai/install.sh | bash"
echo "Log in to agy, codex and claude once each. dsh needs DEEPSEEK_API_KEY."
