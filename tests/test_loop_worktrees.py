"""Loops pick a free worktree by themselves, and lock it (#8433)."""

import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (ROOT / "scripts" / "experiment-loop.sh").read_text()


def _functions() -> str:
    """The script's worktree functions, as bash source."""
    start = SCRIPT.index("lock_file() {")
    return SCRIPT[start : SCRIPT.index("REPO=$(git rev-parse --show-toplevel)")]


def _bash(body: str, cwd: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["/bin/bash", "-c", _functions() + body], cwd=cwd,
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


def test_a_given_worktree_that_a_live_loop_holds_is_refused(tmp_path):
    tree = _repo(tmp_path / "busy")
    live = subprocess.Popen(["sleep", "30"])
    try:
        (tree / ".git" / "loop.pid").write_text(f"{live.pid}\n")
        head = SCRIPT[: SCRIPT.index("case $HARNESS in")]
        out = subprocess.run(["/bin/bash", "-c", head + "echo reached\n", "loop", "--worktree",
                              str(tree)], cwd=ROOT, capture_output=True, text=True,
                             env={**os.environ})  # fmt: skip
        assert out.returncode == 1 and f"in use by the loop with PID {live.pid}" in out.stderr
        assert "reached" not in out.stdout
    finally:
        live.kill()
        live.wait()


def test_the_loop_locks_its_worktree_and_lets_it_go_on_exit():
    assert 'echo "$$" >"$LOCK"' in SCRIPT
    assert """trap '[[ $(cat "$LOCK" 2>/dev/null) == "$$" ]] && rm -f "$LOCK"' EXIT""" in SCRIPT
    assert 'WORKTREE=$(free_worktree "$BASE_WORKTREE")' in SCRIPT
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
