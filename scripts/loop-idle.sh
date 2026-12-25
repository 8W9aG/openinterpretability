# shellcheck shell=bash
# The wait between sessions of scripts/experiment-loop.sh, which sources this file (#10218).
# It reads IDLE_WAIT, IDLE_CAP, STOP_SOON and WORKTREE, and calls the loop's stop_requested.

# This loop's own stop marker, in its worktree's git folder, so `git status` stays clean.
# `open-interpretability loop` (--ask) reads the same name: experiment_loop_helpers.STOP_MARKER.
own_stop_marker() {
  local dir
  dir=$(git -C "$WORKTREE" rev-parse --absolute-git-dir 2>/dev/null) || return 0
  echo "$dir/loop-stop"
}

# The wait in seconds after a session whose RESULT line is $1, when the wait before it was $2.
# A session with nothing to do (RESULT: none) makes the loop wait, longer each time, so an
# idle loop doesn't start session after session (#10218). A pause has its own wait
# (wait_while_paused), so `none paused` adds none. Any other result resets the wait.
next_idle() {
  case $1 in
    "RESULT: none paused"*) echo 0 ;;
    "RESULT: none"*)
      local wait=$(($2 * 2))
      [[ $2 -eq 0 ]] && wait=$IDLE_WAIT
      [[ $wait -gt $IDLE_CAP ]] && wait=$IDLE_CAP
      echo "$wait" ;;
    *) echo 0 ;;
  esac
}

# Wait $2 seconds before iteration $1 starts, in steps of at most 60 s. Stop waiting at once
# on the stop file, this loop's --stop or a Ctrl+C. check_limits then stops the loop.
idle_rest() {
  [[ $2 -gt 0 ]] || return 0
  echo "[$1] the last session had nothing to do; waiting $(($2 / 60)) min $(($2 % 60)) s before the next"
  local left=$2 step marker
  marker=$(own_stop_marker)
  while [[ $left -gt 0 ]]; do
    if stop_requested || [[ -n $STOP_SOON ]] || [[ -n $marker && -e $marker ]]; then return 0; fi
    step=$((left < 60 ? left : 60))
    sleep "$step" || true # a Ctrl+C ends the sleep early; STOP_SOON is then set
    left=$((left - step))
  done
}
