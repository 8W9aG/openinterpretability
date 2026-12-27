# shellcheck shell=bash
# The time stamps of scripts/experiment-loop.sh, which sources this file (#8850). Every line
# that the loop prints, and every line that it appends to a session's log, starts with the
# UTC time, in the format of openinterpretability/core/runtime/session_lines.py (TIME_FORMAT).

# A line that starts with a stamp. A session's lines come stamped with the time each event
# was read, so stamp_lines gives them no second stamp. The loop runs the stamper with Ctrl+C
# ignored, so that the first Ctrl+C still lets the session finish (on_interrupt).
STAMPED='^[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z '
stamp_lines() {
  local line
  while IFS= read -r line || [[ -n $line ]]; do
    if [[ $line =~ $STAMPED ]]; then
      printf '%s\n' "$line"
    else
      printf '%s %s\n' "$(date -u +%FT%TZ)" "$line"
    fi
  done
}

# The last RESULT line of the session log $1, without its stamp; "" when there is none.
last_result() {
  grep -E "${STAMPED}RESULT:" "$1" | tail -n 1 | sed -E "s/${STAMPED}//" || true
}
