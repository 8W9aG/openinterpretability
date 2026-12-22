# shellcheck shell=bash
# The worktree functions of scripts/experiment-loop.sh, which sources this file: which loop
# holds a worktree (#8433), and how a dirty one is recovered (#9674). $REPO is the checkout
# that started the loop.

# The lock that says which loop holds a worktree: its PID, in the worktree's git folder.
lock_file() { # $1: the worktree
  local dir
  dir=$(git -C "$1" rev-parse --absolute-git-dir 2>/dev/null) || return 0
  echo "$dir/loop.pid"
}

# The PID of the live loop that holds worktree $1, if any. A dead loop's lock doesn't hold.
holder() {
  local lock pid
  lock=$(lock_file "$1")
  [[ -n $lock && -f $lock ]] || return 0
  pid=$(cat "$lock")
  [[ -n $pid && $pid != "$$" ]] && kill -0 "$pid" 2>/dev/null && echo "$pid"
  return 0
}

# The first worktree no live loop holds: $1, then $1-2, $1-3, … (#8433).
free_worktree() {
  local n=1 candidate=$1
  while [[ -n $(holder "$candidate") ]]; do
    n=$((n + 1))
    candidate="$1-$n"
  done
  echo "$candidate"
}

# Choose a worktree, create it if it is missing, lock it for this loop and print it. $1 is the
# base name to choose from. $2 is the worktree that the user gave, or empty. One file lock
# covers all the steps, so loops that start together never take the same worktree (#9943).
# The lock is on descriptor 9, and it goes when the subshell ends, even if the loop is killed.
take_worktree() {
  local common
  common=$(cd "$REPO" && cd "$(git rev-parse --git-common-dir)" && pwd -P) || return 1
  (
    # macOS has no flock(1). The lock belongs to the open file, so it outlives this python3.
    python3 -c 'import fcntl; fcntl.flock(9, fcntl.LOCK_EX)' || exit 1
    worktree=${2:-$(free_worktree "$1")}
    pid=$(holder "$worktree")
    [[ -z $pid ]] || { echo "worktree $worktree is in use by the loop with PID $pid" >&2; exit 1; }
    if [[ ! -d $worktree ]]; then
      git -C "$REPO" fetch --quiet origin main >&2 || exit 1
      git -C "$REPO" worktree add --detach "$worktree" origin/main >&2 || exit 1
    fi
    lock=$(lock_file "$worktree")
    [[ -n $lock ]] || { echo "$worktree is not a git worktree" >&2; exit 1; }
    echo "$$" >"$lock" || exit 1 # $$ is the loop's PID, in a subshell too
    echo "$worktree"
  ) 9>"$common/loop-worktree.guard"
}

# True while the lock file $1 names this loop.
holds_lock() { [[ $(cat "$1" 2>/dev/null) == "$$" ]]; }

# Fail when the lock file $1 no longer names this loop: two sessions in one worktree switch
# branches under each other (#9943). $2 is the iteration.
check_lock() {
  holds_lock "$1" && return 0
  echo "[$2] $1 no longer names this loop (PID $$); stopping, so that two loops don't share a worktree" >&2
  return 1
}

# True when $1 is a checkout that a person works in: the main one, or the one that started
# the loop ($REPO). A linked worktree has its own git folder, apart from the common one.
persons_checkout() {
  local dir common
  dir=$(git -C "$1" rev-parse --absolute-git-dir) || return 0
  common=$(cd "$1" && cd "$(git rev-parse --git-common-dir)" && pwd -P) || return 0
  [[ $(cd "$dir" && pwd -P) == "$common" ]] && return 0
  [[ $(cd "$1" && pwd -P) == "$(cd "$REPO" && pwd -P)" ]]
}

# Make the loop's worktree $1 ready for `git switch`, whatever a dead session left in it
# (#9674). $2 is the iteration. Changes go to a stash, and the log names its commit.
recover_worktree() {
  local tag sha="" try op
  if [[ -n $(git -C "$1" status --porcelain) ]]; then
    if persons_checkout "$1"; then
      echo "[$2] $1 is dirty and is not a loop's own worktree; stopping so nothing is lost" >&2
      return 1
    fi
    tag="loop-auto-stash $(date -u +%Y%m%dT%H%M%SZ) $(basename "$1") $$"
    # `git stash` refuses unmerged paths, so stage them as they are, conflict markers included.
    if [[ -n $(git -C "$1" ls-files --unmerged) ]]; then git -C "$1" add --all || true; fi
    # All worktrees share one stash, so another loop can hold its lock: try again. Find the
    # entry by its tag, because another session can push one after it.
    for try in 1 2 3; do
      git -C "$1" stash push --quiet --include-untracked -m "$tag" >&2 || true
      sha=$(git -C "$1" stash list --format='%H %gs' | awk -v tag="$tag" 'index($0, tag) { print $1; exit }')
      [[ -n $sha ]] && break
      [[ $try -lt 3 ]] && sleep 1
    done
    if [[ -n $sha ]]; then
      echo "[$2] warning: worktree $1 was dirty; its changes are in stash $sha ($tag)." \
        "To restore them: git stash apply $sha" >&2
    fi
  fi
  # Abort after the stash, because an abort drops a half-resolved conflict. A clean worktree
  # can be in the middle of a rebase too, and `git switch` refuses then.
  persons_checkout "$1" && return 0
  for op in merge rebase cherry-pick revert am; do
    git -C "$1" "$op" --abort >/dev/null 2>&1 || git -C "$1" "$op" --quit >/dev/null 2>&1 || true
  done
  if [[ -n $(git -C "$1" status --porcelain) ]]; then
    echo "[$2] warning: could not stash everything in $1; resetting these files:" >&2
    git -C "$1" status --porcelain >&2
    git -C "$1" reset --quiet --hard || true
    git -C "$1" clean --quiet -fd || true
  fi
}

# Fetch origin/main, recover worktree $1, detach it at origin/main and sync its venv (#15144).
refresh_worktree() { # $1: worktree, $2: iteration label
  git -C "$1" fetch --quiet origin main
  recover_worktree "$1" "$2" || return 1
  git -C "$1" switch --quiet --detach origin/main
  (cd "$1" && uv sync --quiet) || true
}
