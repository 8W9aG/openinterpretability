"""Loops pick a free worktree by themselves, and lock it (#8433)."""

import os
import subprocess
from pathlib import Path

import pytest

from tests.conftest import STAMP

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (ROOT / "scripts" / "experiment-loop.sh").read_text()
FUNCTIONS = (ROOT / "scripts" / "loop-worktree.sh").read_text()
# The loop script sources these.
SOURCED = ("loop-worktree.sh", "loop-idle.sh", "loop-harness.sh", "loop-stamp.sh")


def _bash(body: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["/bin/bash", "-c", FUNCTIONS + body], cwd=cwd,
                          capture_output=True, text=True)  # fmt: skip


def _repo(path: Path) -> Path:
    subprocess.run(["git", "init", "-q", str(path)], check=True)
    return path


def test_a_free_worktree_skips_those_live_loops_hold(tmp_path):
    base = _repo(tmp_path / "r-loop")
    _repo(tmp_path / "r-loop-2")
    live = subprocess.Popen(["sleep", "30"])
    try:
        (base / ".git" / "loop.pid").write_text(f"{live.pid}\n")
        out = _bash(f'holder {base}; echo "|"; free_worktree {base}', tmp_path)
        assert out.stdout.split() == [str(live.pid), "|", f"{base}-2"]
        # A second live loop on -2 sends the third to -3, which doesn't exist yet.
        (tmp_path / "r-loop-2" / ".git" / "loop.pid").write_text(f"{live.pid}\n")
        assert _bash(f"free_worktree {base}", tmp_path).stdout.strip() == f"{base}-3"
    finally:
        live.kill()
        live.wait()
    # A dead loop's lock doesn't hold: the first worktree is free again.
    assert _bash(f"holder {base}; free_worktree {base}", tmp_path).stdout.strip() == str(base)


def test_a_loop_never_counts_its_own_lock_or_a_missing_one(tmp_path):
    base = _repo(tmp_path / "r-loop")
    out = _bash(f'echo "$$" > {base}/.git/loop.pid; holder {base}; echo end', tmp_path)
    assert out.stdout.strip() == "end"  # its own PID
    (base / ".git" / "loop.pid").write_text("")
    assert _bash(f"holder {base}; echo end", tmp_path).stdout.strip() == "end"  # empty
    assert _bash(f"lock_file {tmp_path / 'none'}; echo end", tmp_path).stdout.strip() == "end"
    assert _bash(f"lock_file {base}", tmp_path).stdout.strip() == f"{base}/.git/loop.pid"


def _loop_repo(tmp_path: Path) -> Path:
    """A checkout with the loop's scripts and an ``origin`` to make worktrees from."""
    main = _repo(tmp_path / "r")
    (main / "scripts").mkdir()
    for name in SOURCED:
        (main / "scripts" / name).write_text((ROOT / "scripts" / name).read_text())
    _git(main, "add", "-A")
    _git(main, "commit", "-qm", "base")
    _git(main, "branch", "-M", "main")
    _git(main, "remote", "add", "origin", str(main))
    _git(main, "fetch", "-q", "origin")
    return main


def _start_loop(main: Path, *args: str) -> subprocess.Popen:
    """Start the real script up to its first session. It holds its worktree until stdin closes."""
    head = SCRIPT[: SCRIPT.index("if [[ -n $ASK_PROVIDER ]]; then")]
    stubs = (
        'gh() { :; }\nuv() { [[ "$*" == *default_model* ]] && { echo p/m; return; }; return 1; }\n'
    )
    return subprocess.Popen(
        ["/bin/bash", "-c", stubs + head + "read -r _ || true\n", "loop", *args],
        cwd=main, env={**os.environ, "CLAUDE_BIN": "true"}, text=True,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )  # fmt: skip


def _worktree_line(loop: subprocess.Popen) -> str:
    """The worktree that ``loop`` prints once it holds it. Empty if it stopped first."""
    for line in loop.stdout:
        line = STAMP.sub("", line)  # the loop stamps each line with the time (#8850)
        if line.startswith("Worktree: "):
            return line.removeprefix("Worktree: ").strip()
    return ""


DEAD_PID = 99_999_999  # above every system's highest PID, so never a live process


@pytest.mark.parametrize("state", ["missing", "dead lock"])
def test_loops_that_start_together_each_get_their_own_worktree(tmp_path, state):
    main = _loop_repo(tmp_path)
    names = [str(tmp_path / f"r-loop{n}") for n in ("", "-2", "-3", "-4")]
    if state == "dead lock":
        for name in names:
            _git(main, "worktree", "add", "-q", "--detach", name)
            (Path(_git(Path(name), "rev-parse", "--absolute-git-dir")) / "loop.pid").write_text(
                f"{DEAD_PID}\n"
            )
    loops = [_start_loop(main) for _ in names]
    try:
        taken = [_worktree_line(loop) for loop in loops]
        assert sorted(taken) == sorted(names)
        locks = [
            Path(_git(Path(tree), "rev-parse", "--absolute-git-dir")) / "loop.pid" for tree in taken
        ]
        assert [int(lock.read_text()) for lock in locks] == [loop.pid for loop in loops]
    finally:
        errors = [loop.communicate(timeout=60)[1] for loop in loops]
    assert [loop.returncode for loop in loops] == [0] * len(loops), errors
    assert not any(lock.exists() for lock in locks)  # each loop let its worktree go


def test_a_given_worktree_that_a_live_loop_holds_is_refused(tmp_path):
    main = _loop_repo(tmp_path)
    tree = str(tmp_path / "busy")
    first = _start_loop(main, "--worktree", tree)
    try:
        assert _worktree_line(first) == tree
        out, err = (second := _start_loop(main, "--worktree", tree)).communicate(timeout=60)
        assert second.returncode == 1 and f"in use by the loop with PID {first.pid}" in err
        assert "Worktree:" not in out
        lock = Path(_git(Path(tree), "rev-parse", "--absolute-git-dir")) / "loop.pid"
        assert int(lock.read_text()) == first.pid  # the refused loop left the lock alone
    finally:
        first.communicate(timeout=60)


def _take(main: Path, given: Path, before: str = "") -> subprocess.CompletedProcess:
    """Take the worktree ``given`` as the script does."""
    return _bash(f'{before}\nREPO={main}\ntake_worktree {main}-loop "{given}"\n', given.parent)


def test_a_worktree_that_cannot_be_taken_stops_the_loop(tmp_path):
    main = _loop_repo(tmp_path)
    tree, plain = tmp_path / "new", tmp_path / "plain"
    plain.mkdir()
    out = _take(main, plain)
    assert (out.returncode, out.stdout) == (1, "") and "is not a git worktree" in out.stderr
    out = _take(main, tree, "python3() { return 1; }")  # no file lock, so take nothing
    assert (out.returncode, out.stdout) == (1, "") and not tree.exists()
    out = _take(tmp_path / "none", tree)  # no repository
    assert (out.returncode, out.stdout) == (1, "")
    _git(main, "update-ref", "-d", "refs/remotes/origin/main")
    out = _take(main, tree, 'git() { [[ $3 == fetch ]] || command git "$@"; }')
    assert (out.returncode, out.stdout) == (1, "")  # `git worktree add` failed
    _git(main, "remote", "set-url", "origin", str(tmp_path / "gone"))
    out = _take(main, tree)
    assert (out.returncode, out.stdout) == (1, "") and not tree.exists()  # the fetch failed


def test_a_loop_that_lost_its_lock_stops_before_it_touches_the_worktree(tmp_path):
    lock = tmp_path / "loop.pid"
    out = _bash(f'echo "$$" >{lock}; check_lock {lock} 2 && echo held', tmp_path)
    assert out.stdout.strip() == "held" and out.stderr == ""
    for change in (f"echo 1 >{lock}", f"rm {lock}"):  # another loop's PID, and no lock
        out = _bash(f"{change}; check_lock {lock} 2 || echo lost", tmp_path)
        assert (
            out.stdout.strip() == "lost" and f"[2] {lock} no longer names this loop" in out.stderr
        )
    body = SCRIPT[SCRIPT.index("while [[ $MAX -eq 0") :]
    check = '  check_lock "$LOCK" "$i" || exit 1\n'
    assert body.count(check) == 2  # before the reset of the worktree, and before the session
    assert body.index(check) < body.index("recover_worktree") < body.rindex(check)
    assert body.rindex(check) < body.index("claude-session")


def test_the_stop_hint_names_a_worktree_that_is_not_the_base_one():
    assert '[[ $WORKTREE != "$BASE_WORKTREE" ]] && STOP_HINT+=" --worktree $WORKTREE"' in SCRIPT


def _ctrl_c_loop(tmp_path: Path) -> str:
    """A loop of three 2-second sessions, run as the script runs its sessions."""
    start = SCRIPT.index("# Ctrl+C: the first lets")
    end = SCRIPT.index("# Stop between experiments when the stop file exists")
    session = tmp_path / "session.sh"
    session.write_text(f'sleep 2\necho "$1" >> {tmp_path}/done\n')
    return (
        SCRIPT[start:end]
        + f"""
trap on_interrupt INT
i=0
while [[ $i -lt 3 ]]; do
  i=$((i + 1))
  if [[ -n $STOP_SOON ]]; then echo "[$i] stopping, as Ctrl+C asked."; exit 0; fi
  set -m
  (bash {session} "$i") &
  SESSION=$!
  set +m
  wait_for_session "$SESSION"
  SESSION=""
  echo "[$i] session ended: $status"
done
"""
    )


def _run_with_interrupts(tmp_path: Path, presses: int) -> subprocess.CompletedProcess:
    import signal
    import time

    proc = subprocess.Popen(["/bin/bash", "-c", _ctrl_c_loop(tmp_path)], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            start_new_session=True)  # fmt: skip
    time.sleep(0.7)  # the first session is running
    for _ in range(presses):  # Ctrl+C reaches the terminal's foreground process group
        os.killpg(proc.pid, signal.SIGINT)
        time.sleep(0.3)
    out, err = proc.communicate(timeout=20)
    return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)


def test_one_ctrl_c_lets_the_session_finish_then_stops(tmp_path):
    out = _run_with_interrupts(tmp_path, 1)
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "done").read_text() == "1\n"  # the running session finished
    assert out.stdout.splitlines() == ["[1] session ended: 0", "[2] stopping, as Ctrl+C asked."]
    assert "Stopping after this session (Ctrl+C again to stop now)." in out.stderr


def test_a_second_ctrl_c_stops_the_session_now(tmp_path):
    out = _run_with_interrupts(tmp_path, 2)
    assert out.returncode == 130
    assert not (tmp_path / "done").exists()  # the session was stopped before it finished
    assert "Stopping now." in out.stderr


def test_an_aborted_session_skips_the_steps_that_read_its_result():
    assert "if [[ -n $PROVIDER && -s $session ]]; then" in SCRIPT
    assert "  if [[ -s $session ]]; then\n" in SCRIPT


def test_the_loop_configures_worktree_signing():
    assert "configure_git_signing(Path.cwd())" in SCRIPT


def _git(tree: Path, *args: str, check: bool = True) -> str:
    """Run git in ``tree`` with a fixed identity, and return what it prints."""
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "commit.gpgsign=false"]
    out = subprocess.run(["git", *identity, *args], cwd=tree, capture_output=True, text=True)
    assert not check or out.returncode == 0, out.stderr
    return out.stdout.strip()


def _loop_tree(tmp_path: Path) -> tuple[Path, Path]:
    """A main checkout, and a loop's worktree on a branch that conflicts with origin/main."""
    main = _repo(tmp_path / "r")
    (main / "a.txt").write_text("base\n")
    (main / "b.txt").write_text("base\n")
    _git(main, "add", "-A")
    _git(main, "commit", "-qm", "base")
    tree = tmp_path / "r-loop"
    _git(main, "worktree", "add", "-q", "-b", "work", str(tree))
    (tree / "a.txt").write_text("work\n")
    _git(tree, "commit", "-qam", "work")
    (main / "a.txt").write_text("upstream\n")
    _git(main, "commit", "-qam", "upstream")
    _git(main, "update-ref", "refs/remotes/origin/main", "HEAD")
    return main, tree


def _recover(main: Path, tree: Path, before: str = "") -> subprocess.CompletedProcess:
    """Recover ``tree`` and switch it to origin/main, as one iteration of the loop does."""
    body = f"""
set -euo pipefail
REPO={main}
WORKTREE={tree}
i=1
sleep() {{ :; }}
{before}
recover_worktree "$WORKTREE" "$i" || exit 1
git -C "$WORKTREE" switch --quiet --detach origin/main
echo continued
"""
    return _bash(body, main)


def _assert_on_main(out: subprocess.CompletedProcess, main: Path, tree: Path) -> None:
    assert out.returncode == 0 and out.stdout.strip() == "continued", out.stderr
    assert _git(tree, "status", "--porcelain") == ""
    assert _git(tree, "rev-parse", "HEAD") == _git(main, "rev-parse", "origin/main")
    assert _git(tree, "branch", "--show-current") == ""  # detached


def test_a_dirty_worktree_is_stashed_and_the_loop_goes_on(tmp_path):
    main, tree = _loop_tree(tmp_path)
    (tree / "a.txt").write_text("modified\n")
    (tree / "b.txt").write_text("staged\n")
    _git(tree, "add", "b.txt")
    (tree / "new").mkdir()
    (tree / "new" / "c.txt").write_text("untracked\n")
    (main / "b.txt").write_text("a person's edit\n")
    out = _recover(main, tree)
    _assert_on_main(out, main, tree)
    sha = _git(main, "rev-parse", "refs/stash")
    assert f"git stash apply {sha}" in out.stderr and "loop-auto-stash" in out.stderr
    assert _git(main, "show", f"{sha}:a.txt") == "modified"
    assert _git(main, "show", f"{sha}^2:b.txt") == "staged"
    assert _git(main, "show", f"{sha}^3:new/c.txt") == "untracked"
    assert (main / "b.txt").read_text() == "a person's edit\n"  # the main checkout is untouched


def test_a_clean_worktree_makes_no_stash(tmp_path):
    main, tree = _loop_tree(tmp_path)
    out = _recover(main, tree)
    _assert_on_main(out, main, tree)
    assert out.stderr == "" and _git(main, "stash", "list") == ""


@pytest.mark.parametrize("operation", ["merge", "rebase", "cherry-pick"])
def test_an_interrupted_operation_is_stashed_then_aborted(tmp_path, operation):
    main, tree = _loop_tree(tmp_path)
    work = _git(tree, "rev-parse", "work")
    _git(tree, operation, "origin/main", check=False)
    assert "a.txt" in _git(tree, "ls-files", "--unmerged")
    (tree / "a.txt").write_text("half resolved\n")
    _assert_on_main(_recover(main, tree), main, tree)
    assert _git(main, "show", "refs/stash:a.txt") == "half resolved"
    assert _git(main, "rev-parse", "work") == work  # the branch keeps its commits


def test_a_clean_worktree_in_the_middle_of_a_rebase_is_recovered(tmp_path):
    main, tree = _loop_tree(tmp_path)
    _git(tree, "rebase", "origin/main", check=False)
    _git(tree, "reset", "-q", "--hard")
    assert _git(tree, "status", "--porcelain") == ""
    _assert_on_main(_recover(main, tree), main, tree)
    assert _git(main, "stash", "list") == ""


# The first $FAILS calls of `git stash push` fail; every other call is git's. The file $CALLS
# counts the calls. It is in the test's tmp_path, because `make test` fails on a file that a
# test leaves in the temporary folder (#9983).
STASH_FAILS = """
git() {
  if [[ ${3:-} == stash && ${4:-} == push ]]; then
    echo x >>"$CALLS"
    [[ $(wc -l <"$CALLS") -gt $FAILS ]] || return 1
  fi
  command git "$@"
}
"""


def test_a_stash_that_another_loop_locked_is_tried_again(tmp_path):
    main, tree = _loop_tree(tmp_path)
    (tree / "a.txt").write_text("modified\n")
    out = _recover(main, tree, f"FAILS=2 CALLS={tmp_path}/calls" + STASH_FAILS)
    _assert_on_main(out, main, tree)
    assert _git(main, "show", "refs/stash:a.txt") == "modified"


def test_a_worktree_that_cannot_be_stashed_is_reset_and_its_files_are_named(tmp_path):
    main, tree = _loop_tree(tmp_path)
    (tree / "a.txt").write_text("modified\n")
    (tree / "c.txt").write_text("untracked\n")
    out = _recover(main, tree, f"FAILS=3 CALLS={tmp_path}/calls" + STASH_FAILS)
    _assert_on_main(out, main, tree)
    assert "could not stash everything" in out.stderr
    assert " M a.txt" in out.stderr and "?? c.txt" in out.stderr


def test_a_persons_checkout_is_never_stashed(tmp_path):
    main, tree = _loop_tree(tmp_path)
    for checkout, repo in ((main, tree), (tree, tree)):  # the main one, and the loop's starter
        (checkout / "b.txt").write_text("a person's edit\n")
        out = _recover(repo, checkout)
        assert out.returncode == 1 and "not a loop's own worktree" in out.stderr
        assert (checkout / "b.txt").read_text() == "a person's edit\n"
    assert _git(main, "stash", "list") == ""


def test_the_loop_recovers_its_worktree_before_it_switches():
    call = SCRIPT.index('  recover_worktree "$WORKTREE" "$i" || exit 1\n')
    assert call < SCRIPT.index('git -C "$WORKTREE" switch --quiet --detach origin/main')
    rcall = FUNCTIONS.index('  recover_worktree "$1" "$2" || return 1\n')
    assert rcall < FUNCTIONS.index('git -C "$1" switch --quiet --detach origin/main', rcall)


def test_ask_mode_updates_and_runs_from_worktrees_origin_main(tmp_path):
    origin = _loop_repo(tmp_path / "origin")
    main = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(origin), str(main)], check=True)
    # Advance origin/main ahead of the caller's stale checkout (#15144).
    (origin / "fresh.txt").write_text("new\n")
    _git(origin, "add", "fresh.txt")
    _git(origin, "commit", "-qm", "advance origin")
    newest = _git(origin, "rev-parse", "HEAD")
    corpus = main / "rel.jsonl"
    corpus.write_text('{"text": "hi"}\n')
    trace = tmp_path / "uv.log"
    stubs = f'gh() {{ :; }}\nuv() {{ echo "$PWD|$*" >> "{trace}"; return 0; }}\n'
    done = subprocess.run(
        ["/bin/bash", "-c", stubs + SCRIPT, "loop", "--ask", "deepseek", "--corpus", "rel.jsonl"],
        cwd=main,
        env={**os.environ, "CLAUDE_BIN": "true"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert done.returncode == 0, done.stderr
    tree = main.parent / f"{main.name}-loop"
    assert _git(tree, "rev-parse", "HEAD") == newest
    assert (tree / "fresh.txt").read_text() == "new\n"
    lines = trace.read_text().splitlines()
    assert f"{tree.resolve()}|sync --quiet" in lines
    loop_line = [line for line in lines if "|run open-interpretability loop " in line]
    assert len(loop_line) == 1
    assert loop_line[0].startswith(f"{tree.resolve()}|")
    assert f"--corpus {corpus.resolve()}" in loop_line[0]
