"""Spend caps, the stop file and the idle wait of scripts/experiment-loop.sh.

The tests also cover `open-interpretability costs --usd`.
"""

import json
import os
import subprocess
from pathlib import Path

from click.testing import CliRunner

from openinterpretability.cli import cli

SCRIPTS = Path(__file__).parents[1] / "scripts"
SCRIPT = (SCRIPTS / "experiment-loop.sh").read_text()
IDLE = (SCRIPTS / "loop-idle.sh").read_text()  # sourced by the loop (#10218)
FUNCTIONS = ("stop_file", "stop_requested", "over_budget", "spent", "todays_logs", "check_limits",
             "own_stop_marker", "next_idle", "idle_rest")  # fmt: skip


def _functions() -> str:
    """The script's limit functions, as bash source."""
    out = []
    for name in FUNCTIONS:
        text = SCRIPT if f"{name}() {{" in SCRIPT else IDLE
        start = text.index(f"{name}() {{")
        one_line = text.index("\n", start)
        end = (
            one_line + 1
            if text[start:one_line].rstrip().endswith("}")
            else text.index("\n}\n", start) + 3
        )
        out.append(text[start:end])
    return "\n".join(out)


def run(tmp_path, body: str, spend: str = "0", **env) -> subprocess.CompletedProcess:
    """Run ``body`` in /bin/bash (3.2 on macOS) after the limit functions, with stubs."""
    stub = (
        f'uv() {{ echo "{spend}"; }}\n'
        f"WORKTREE={tmp_path}\nLOG_DIR={tmp_path}/logs\n"
        'LEDGERS=() SESSIONS=() BUDGET="" DAILY_BUDGET=""\n'
        'IDLE_WAIT=300 IDLE_CAP=3600 STOP_SOON=""\nsleep() { echo "slept $1"; }\n'
        "set -euo pipefail\n"
    )
    environ = {**os.environ, "OPENINTERPRETABILITY_STOP_FILE": str(tmp_path / "stop"), **env}
    return subprocess.run(
        ["/bin/bash", "-c", stub + _functions() + "\n" + body],
        capture_output=True,
        text=True,
        env=environ,
    )


def test_over_budget_needs_a_cap_and_compares_dollars(tmp_path):
    out = run(
        tmp_path,
        'for a in "0.5 1" "1 1" "2.5 1" "9 \'\'"; do eval over_budget $a && echo y || echo n; done',
    )
    assert out.stdout.split() == ["n", "y", "y", "n"]


def test_stop_file_stops_before_the_next_experiment(tmp_path):
    assert run(tmp_path, "check_limits 3; echo went-on").stdout.strip() == "went-on"
    (tmp_path / "stop").touch()
    out = run(tmp_path, "check_limits 3; echo went-on")
    assert out.returncode == 0 and "stop file" in out.stdout and "went-on" not in out.stdout


def test_loop_budget_counts_only_after_an_experiment(tmp_path):
    body = (
        "BUDGET=1; check_limits 1; echo first; "
        "LEDGERS=(a); SESSIONS=(b); check_limits 2; echo second"
    )
    out = run(tmp_path, body, spend="1.25")
    assert "first" in out.stdout and "second" not in out.stdout and "--budget $1" in out.stdout


def test_daily_budget_reads_todays_logs(tmp_path):
    logs = tmp_path / "logs"
    logs.mkdir()
    out = run(tmp_path, "DAILY_BUDGET=5; check_limits 1; echo went-on", spend="9")
    assert "went-on" in out.stdout  # no logs today: nothing spent
    day = subprocess.run(["date", "-u", "+%Y%m%d"], capture_output=True, text=True).stdout.strip()
    (logs / f"{day}T000000Z-1.costs.jsonl").write_text("")
    (logs / f"{day}T000000Z-1.json").write_text("{}")
    listed = run(tmp_path, "todays_logs").stdout.split("\n")
    assert listed[0].endswith("-1.costs.jsonl") and listed[1] == "--session"
    out = run(tmp_path, "DAILY_BUDGET=5; check_limits 1; echo went-on", spend="9")
    assert "went-on" not in out.stdout and "--daily-budget $5" in out.stdout


def test_costs_usd_sums_priced_calls_and_sessions(tmp_path):
    ledger = tmp_path / "l.jsonl"
    calls = [
        {"agent": "proposer", "model": "m", "cost_usd": 0.25},
        {"agent": "judge", "model": "x"},
    ]
    ledger.write_text(json.dumps({"command": "audit", "seconds": 1, "llm_calls": calls}) + "\n")
    session = tmp_path / "s.json"
    session.write_text(json.dumps({"total_cost_usd": 1.5}))
    out = CliRunner().invoke(cli, ["costs", "--usd", str(ledger), "--session", str(session)])
    assert out.exit_code == 0 and out.stdout.strip() == "1.7500"
    assert "1 unpriced" in out.stderr
    assert CliRunner().invoke(cli, ["costs", "--usd"]).stdout.strip() == "0.0000"


def test_a_loops_own_stop_marker_stops_only_that_loop_and_is_cleared(tmp_path):
    tree = tmp_path / "tree"
    subprocess.run(["git", "init", "-q", str(tree)], check=True)
    marker = run(tmp_path, f"WORKTREE={tree}; own_stop_marker").stdout.strip()
    assert marker.endswith("/.git/loop-stop")
    assert run(tmp_path, f"WORKTREE={tree}; check_limits 2; echo went-on").stdout.strip() == (
        "went-on"
    )
    Path(marker).touch()
    out = run(tmp_path, f"WORKTREE={tree}; check_limits 2; echo went-on")
    assert out.returncode == 0 and out.stdout.strip() == "[2] asked to stop (--stop); stopping."
    assert not Path(marker).exists()  # one stop per --stop
    assert run(tmp_path, "own_stop_marker").stdout == ""  # WORKTREE is not a git folder


def _waits(results: list[str], idle_wait: int = 300) -> list[int]:
    """The waits that next_idle gives after each session's RESULT line, in order."""
    lines = "\n".join(f'w=$(next_idle "{r}" "$w"); echo "$w"' for r in results)
    out = run(Path("/nonexistent"), f"IDLE_WAIT={idle_wait}; w=0\n{lines}")
    assert out.returncode == 0, out.stderr
    return [int(w) for w in out.stdout.split()]


def test_idle_sessions_wait_longer_each_time_up_to_the_cap():
    none = "RESULT: none nothing eligible"
    assert _waits([none] * 6) == [300, 600, 1200, 2400, 3600, 3600]


def test_any_other_result_or_a_pause_resets_the_idle_wait():
    none = "RESULT: none nothing eligible"
    merged = "RESULT: #10218 https://github.com/o/r/pull/1 merged"
    paused = "RESULT: none paused"
    assert _waits([none, none, merged, none]) == [300, 600, 0, 300]
    assert _waits([none, paused, none]) == [300, 0, 300]  # a pause has its own wait
    assert _waits([none, "", none]) == [300, 0, 300]  # no RESULT line


def test_an_idle_wait_of_zero_never_waits():
    assert _waits(["RESULT: none nothing eligible"] * 3, idle_wait=0) == [0, 0, 0]


def test_the_idle_rest_sleeps_in_steps_and_says_why(tmp_path):
    out = run(tmp_path, "idle_rest 4 130")
    lines = out.stdout.splitlines()
    assert lines[0] == "[4] the last session had nothing to do; waiting 2 min 10 s before the next"
    assert lines[1:] == ["slept 60", "slept 60", "slept 10"]
    assert run(tmp_path, "idle_rest 4 0").stdout == ""


def test_a_stop_ends_the_idle_rest_at_once(tmp_path):
    out = run(tmp_path, "STOP_SOON=1; idle_rest 4 600")  # Ctrl+C
    assert "slept" not in out.stdout
    (tmp_path / "stop").touch()
    out = run(tmp_path, "idle_rest 4 600; check_limits 4; echo went-on")
    assert "slept" not in out.stdout and "stop file" in out.stdout and "went-on" not in out.stdout


def test_a_loops_own_stop_ends_the_idle_rest(tmp_path):
    tree = tmp_path / "tree"
    subprocess.run(["git", "init", "-q", str(tree)], check=True)
    (tree / ".git" / "loop-stop").touch()
    out = run(tmp_path, f"WORKTREE={tree}; idle_rest 4 600")
    assert "slept" not in out.stdout
    assert (tree / ".git" / "loop-stop").exists()  # check_limits clears it and stops


def test_the_loop_waits_after_each_session_but_not_after_its_last():
    assert 'source "$REPO/scripts/loop-idle.sh"' in SCRIPT
    assert 'IDLE=$(next_idle "$result" "$IDLE")' in SCRIPT
    assert '[[ $MAX -ne 0 && $i -ge $MAX ]] || idle_rest "$((i + 1))" "$IDLE"' in SCRIPT
    default = SCRIPT.split("IDLE_WAIT=", 1)[1].split()[0]
    assert "--idle-wait SECONDS" in SCRIPT and f"(default: {default})" in SCRIPT
    assert "--idle-wait) IDLE_WAIT=$2" in SCRIPT


def test_the_ask_loop_reads_the_scripts_stop_marker_and_a_stale_one_goes_first():
    # #13536: the --ask branch hands over to `open-interpretability loop`, which reads the
    # marker by the name STOP_MARKER. A stale marker goes before that hand-over.
    from openinterpretability.loops.experiment_loop_helpers import STOP_MARKER

    assert f'echo "$dir/{STOP_MARKER}"' in IDLE  # own_stop_marker lives in loop-idle.sh
    cleanup = SCRIPT.index('rm -f "$(own_stop_marker)"')
    assert cleanup < SCRIPT.index("if [[ -n $ASK_PROVIDER ]]; then\n  [[ $SKILL")
