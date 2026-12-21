#!/usr/bin/env bash
# Run a command under a memory cap, and report its peak memory (#4592).
#
#   scripts/capped.sh CAP WARN -- COMMAND [ARG...]
#
# CAP and WARN are sizes such as 13G. CAP may be "infinity", which only measures: no
# cap and no swap limit. CAPPED_SWAP (default 0) is the swap that the command may use
# on top of CAP. Otherwise the command runs in a transient systemd scope
# with MemoryMax=CAP and MemorySwapMax=CAPPED_SWAP. Then the kernel kills only the command when it goes
# above the cap, not the GitHub runner agent. A killed agent reports nothing, and the
# job waits about 45 minutes before it fails with no reason in its log.
#
# The scope's cgroup counts the command and every process that it forks, so the
# peak is the total of the build and its workers. The peak that counts is process
# memory ("anon"), sampled each second, since the file cache can be reclaimed. After the command ends, the script:
# - prints the peak, also to the step summary on GitHub. When the command used swap, it
#   also prints the peak of process memory and swap, sampled together (#4805). The two
#   separate peaks can fall at different times, so their sum is only an upper limit;
# - writes a warning when the peak is above WARN;
# - writes an error and exits 137 when the kernel killed a process for memory. A killed
#   worker usually makes the build exit 1 (BrokenProcessPool), so the script reads the
#   cgroup's oom_kill count, not the exit code.
#
# Without systemd-run or passwordless sudo (macOS, a container), the command runs
# with no cap and no report.
#
# The command keeps the caller's exported environment (HF_TOKEN and GITHUB_TOKEN among
# it). sudo resets the environment, so it goes through a file that only this user can read.
# The scope sources the file and removes it before the command starts, so no secret is on
# a command line (#4795).
set -uo pipefail

if [ $# -lt 4 ] || [ "$3" != -- ]; then
  echo "usage: $0 CAP WARN -- COMMAND [ARG...]" >&2
  exit 2
fi
cap=$1 warn=$2
shift 3

if ! command -v systemd-run >/dev/null 2>&1 || ! sudo -n true 2>/dev/null; then
  echo "capped.sh: no systemd-run or sudo here, so the command runs with no memory cap." >&2
  exec "$@"
fi

report=$(mktemp)
envfile=$(mktemp)
chmod 600 "$envfile"
export -p > "$envfile"
# Runs inside the scope: the command, then the scope's own cgroup counters. The single
# quotes are on purpose: the inner shell expands these, not this one.
# shellcheck disable=SC2016
inner='
. "$CAPPED_ENVFILE"
rm -f "$CAPPED_ENVFILE"
cgroup=/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)
# memory.peak counts the file cache too, which the kernel can reclaim. So a sampler
# keeps the largest "anon" (process memory) once a second. The kernel can move process
# memory to swap, and then "anon" drops. So the sampler also keeps the largest sum of
# "anon" and the swap in use, read in the same second (#4805).
# The build writes its current phase to CAPPED_PHASE_FILE (builder.environment.mark_phase).
# The sampler also appends one line for each sample: the phase, process memory, and
# process memory with swap, separated by tabs. capped.sh takes the peak of each phase
# from these lines after the command (#4805). The scope script uses no bash array:
# systemd-run expands each dollar sign and brace in its arguments, so an array lookup
# becomes empty.
export CAPPED_PHASE_FILE="$CAPPED_REPORT.phase"
echo "before the first phase" > "$CAPPED_PHASE_FILE"
(
  most=0 both=0
  while sleep 1; do
    anon=$(awk "/^anon /{print \$2}" "$cgroup/memory.stat" 2>/dev/null)
    swapped=$(cat "$cgroup/memory.swap.current" 2>/dev/null)
    sum=$(( ${anon:-0} + ${swapped:-0} ))
    if [ "${anon:-0}" -gt "$most" ]; then most=$anon; echo "$most" > "$CAPPED_REPORT.anon"; fi
    if [ "$sum" -gt "$both" ]; then both=$sum; echo "$both" > "$CAPPED_REPORT.both"; fi
    phase=$(cat "$CAPPED_PHASE_FILE" 2>/dev/null)
    [ -n "$phase" ] || phase=unknown
    printf "%s\t%s\t%s\n" "$phase" "${anon:-0}" "$sum" >> "$CAPPED_REPORT.samples"
  done
) &
sampler=$!
"$@"
status=$?
kill "$sampler" 2>/dev/null
peak=$(cat "$CAPPED_REPORT.anon" 2>/dev/null || echo 0)
total=$(cat "$cgroup/memory.peak" 2>/dev/null || echo 0)
swap=$(cat "$cgroup/memory.swap.peak" 2>/dev/null || echo 0)
both=$(cat "$CAPPED_REPORT.both" 2>/dev/null || echo 0)
kills=$(awk "/^oom_kill /{print \$2}" "$cgroup/memory.events" 2>/dev/null)
echo "$status $peak ${kills:-0} $swap $total $both" > "$CAPPED_REPORT"
exit "$status"'

limits=(-p MemoryMax="$cap" -p MemorySwapMax="${CAPPED_SWAP:-0}")
[ "$cap" = infinity ] && limits=()
sudo systemd-run --scope --quiet "${limits[@]}" \
  --uid "$(id -u)" --gid "$(id -g)" \
  env "PATH=$PATH" "HOME=$HOME" "CAPPED_REPORT=$report" "CAPPED_ENVFILE=$envfile" \
  bash -c "$inner" capped "$@"
status=$?

read -r inner_status peak kills swap total both < "$report" 2>/dev/null || true
# The peak of each phase, in the order the phases started: phase, process memory, and
# process memory with swap, separated by tabs.
phases=$(awk -F '\t' '
  !($1 in anon) { order[++n] = $1; anon[$1] = 0; both[$1] = 0 }
  $2 > anon[$1] { anon[$1] = $2 }
  $3 > both[$1] { both[$1] = $3 }
  END { for (i = 1; i <= n; i++) printf "%s\t%s\t%s\n", order[i], anon[order[i]], both[order[i]] }
' "$report.samples" 2>/dev/null)
rm -f "$report" "$report".* "$envfile"
gib() { awk -v b="$1" 'BEGIN { printf "%.1f GiB", b / 1073741824 }'; }
summary() { [ -n "${GITHUB_STEP_SUMMARY:-}" ] && echo "$1" >> "$GITHUB_STEP_SUMMARY"; }

if [ -z "${peak:-}" ]; then
  # The report is missing: the scope went above its cap, and systemd stopped all of it,
  # the inner shell too. A scope stops on an out-of-memory kill (OOMPolicy=stop).
  echo "::error::The command ran out of memory: it went above its $cap cap, and systemd stopped it (exit $status)."
  summary "**Out of memory:** the command went above its $cap cap."
  exit 137
fi

line="Peak memory: $(gib "$peak") (the command and its workers, sampled each second),"
line="$line cap $cap. With the file cache: $(gib "${total:-0}")."
if [ "${swap:-0}" -gt 0 ]; then
  line="$line Peak swap: $(gib "$swap")."
  line="$line Peak memory with swap: $(gib "${both:-0}") (process memory and swap, sampled together)."
fi
echo "$line"
summary "$line"
# The peak of each phase of the build, so a memory cut can aim at the phase that holds
# the peak (#4805). Only a command that writes CAPPED_PHASE_FILE has more than one phase.
if [ -n "$phases" ]; then
  echo "Peak memory of each phase (process memory, then with swap), in the order they ran:"
  summary $'\n| Phase | Peak memory | Peak memory with swap |\n|---|---|---|'
  while IFS=$'\t' read -r name anon sum; do
    printf '  %s  %s  %s\n' "$(gib "$anon")" "$(gib "$sum")" "$name"
    summary "| $name | $(gib "$anon") | $(gib "$sum") |"
  done <<< "$phases"
fi
if [ "${kills:-0}" -gt 0 ]; then
  echo "::error::The command ran out of memory: it went above its $cap cap, and the kernel killed $kills process(es)."
  summary "**Out of memory:** the command went above its $cap cap."
  exit 137
fi
if [ "$peak" -gt "$(numfmt --from=iec "$warn")" ]; then
  echo "::warning::Peak memory $(gib "$peak") is above $warn, close to the $cap cap."
fi
exit "${inner_status:-$status}"
