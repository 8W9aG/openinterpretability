"""One fresh session per issue, and tokens per loop outcome (#8393)."""

import json
import os
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.loops.loop_tokens import read_session, session_files, summary
from openinterpretability.sessions.claude_sessions import (
    COMPACT_ENV,
    ISSUE_ALLOWED_TOOLS,
    ISSUE_DENIED_TOOLS,
    Session,
    session_env,
)

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (ROOT / "scripts" / "experiment-loop.sh").read_text()


def _options(
    *args: str,
    uv: str = "echo p/m",
    show: str = "$SKILL|$DRIVER|$TOOLS|${WORKTREE:-$BASE_WORKTREE}",
    **env: str,
) -> subprocess.CompletedProcess:
    """Run the script's option handling only, and print what it chose.

    The script takes a worktree after this part, so a live loop on this machine cannot
    change the result (#8471). ``DSH_BIN`` names no file unless ``env`` sets it, so an
    installed ``dsh`` cannot change the result either (#16220).
    """
    head = f"uv() {{ {uv}; }}\n" + SCRIPT[: SCRIPT.index("\ncheck_harness\n")]
    body = head + f'echo "{show}"\n'
    return subprocess.run(["/bin/bash", "-c", body, "loop", *args], cwd=ROOT,
                          env={**os.environ, "DSH_BIN": "/missing", **env},
                          capture_output=True, text=True, timeout=60)  # fmt: skip


def test_the_issue_skill_uses_the_models_own_default_the_issue_tools_and_its_own_worktree():
    skill, driver, tools, worktree = _options("--skill", "next-issue").stdout.strip().split("|")
    assert (skill, driver, tools) == ("next-issue", "", "issue")
    assert worktree.endswith("-issue-loop")
    out = _options("--skill", "next-issue", "--driver", "claude-opus-5-5", "--worktree", "/w")
    assert out.stdout.strip() == "next-issue|claude-opus-5-5|issue|/w"  # a given driver wins
    skill, driver, tools, worktree = _options().stdout.strip().split("|")
    assert (skill, driver, tools) == ("land-experiment", "", "experiment")
    assert worktree.endswith("-loop") and not worktree.endswith("-issue-loop")


@pytest.mark.parametrize("available, chosen", [(0, "dsh||zai|"), (1, "agy|||1")])
def test_an_installed_dsh_drives_the_default_pair_only_at_a_discount(tmp_path, available, chosen):
    dsh = tmp_path / "dsh"
    dsh.write_text("#!/bin/sh\n")
    dsh.chmod(0o755)
    uv = f"""case "$*" in
      *default_model*) echo p/m ;;
      *dsh_sessions*) return {available} ;;
      *"provider pair"*) echo deepseek zai ;;
    esac"""
    out = _options(uv=uv, show="$HARNESS|$ASK_PROVIDER|$REVIEWER_PROVIDER|$CHOOSE",
                   DSH_BIN=str(dsh), AGY_BIN="/bin/bash",
                   OPENINTERPRETABILITY_AGENT_MODEL="")  # fmt: skip
    assert out.stdout.strip() == chosen, out.stderr


def test_an_unknown_skill_stops_the_script():
    out = _options("--skill", "release")
    assert out.returncode == 2 and "unknown --skill: release" in out.stderr


def _wrapper_args(tmp_path: Path, *args: str) -> list[str]:
    """Run scripts/issue-loop.sh with a stub loop, and return what it passes on."""
    wrapper = tmp_path / "issue-loop.sh"
    wrapper.write_text((ROOT / "scripts" / "issue-loop.sh").read_text())
    (tmp_path / "loop-harness.sh").write_text((ROOT / "scripts/loop-harness.sh").read_text())
    (tmp_path / "experiment-loop.sh").write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    (tmp_path / "experiment-loop.sh").chmod(0o755)
    out = subprocess.run(["/bin/bash", str(wrapper), *args], capture_output=True, text=True)
    return out.stdout.splitlines()


def test_issue_loop_prefers_agy_then_trusted_codex_then_claude(tmp_path, monkeypatch):
    assert (ROOT / "scripts" / "issue-loop.sh").stat().st_mode & 0o111
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    monkeypatch.setenv("AGY_BIN", "/bin/bash")
    monkeypatch.setenv("CODEX_BIN", "/bin/bash")
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/bash\n[[ "$*" == *codex_sessions* && "$TRUST" == yes ]]\n')
    uv.chmod(0o755)
    monkeypatch.setenv("TRUST", "yes")
    base = ["--skill", "next-issue", "--harness"]
    assert _wrapper_args(tmp_path, "--max", "2") == [*base, "agy", "--max", "2"]
    monkeypatch.setenv("AGY_BIN", str(tmp_path / "missing"))
    assert _wrapper_args(tmp_path) == [*base, "codex"]
    monkeypatch.setenv("TRUST", "no")
    assert _wrapper_args(tmp_path) == [*base, "claude"]
    monkeypatch.setenv("TRUST", "yes")
    monkeypatch.setenv("CODEX_BIN", str(tmp_path / "missing"))
    assert _wrapper_args(tmp_path) == [*base, "claude"]


def test_issue_loop_skips_selection_for_explicit_options_help_and_stop(tmp_path, monkeypatch):
    monkeypatch.setenv("AGY_BIN", "/bin/bash")
    for option in ("--driver", "--provider", "--harness"):
        args = ["--max", "2", option, "x"]
        assert _wrapper_args(tmp_path, *args) == ["--skill", "next-issue", *args]
    for option in ("--help", "-h", "--stop"):
        assert _wrapper_args(tmp_path, option) == ["--skill", "next-issue", option]


def test_the_issue_prompt_asks_for_one_issue_one_blocking_ci_wait_and_a_result_line():
    start = SCRIPT.index("prompt() {")
    end = SCRIPT.index("# Wait while `open-interpretability pause` is in force")
    body = SCRIPT[start:end] + "SKILL=next-issue; prompt; echo ---; SKILL=land-experiment\nprompt\n"
    out = subprocess.run(["/bin/bash", "-c", body], capture_output=True, text=True).stdout
    issue, experiment = out.split("---\n")
    assert "Work exactly one issue with the next-issue skill" in issue
    assert "gh pr checks <number> --watch" in issue and "RESULT: #<number>" in issue
    assert "Run exactly one experiment" in experiment and "next-issue" not in experiment
    assert "skill" not in experiment  # the printed steps are complete (#9216)


def test_the_loop_waits_on_a_pause_only_for_experiments_and_passes_the_tools():
    assert 'if [[ $SKILL == land-experiment ]]; then wait_while_paused "$i"; fi' in SCRIPT
    assert '--tools "$TOOLS"' in SCRIPT and "open-interpretability loop-tokens" in SCRIPT


def test_an_issue_session_may_run_bash_but_not_touch_secrets_or_force_push():
    command = Session("m", 3, tools="issue").command({"CLAUDE_BIN": "/c"})
    assert command[-len(ISSUE_ALLOWED_TOOLS) :] == list(ISSUE_ALLOWED_TOOLS)
    denied = command[command.index("--disallowedTools") + 1 :][: len(ISSUE_DENIED_TOOLS)]
    assert denied == list(ISSUE_DENIED_TOOLS)
    assert {"Bash(gh secret:*)", "Bash(git push --force:*)"} <= set(denied)
    assert "Bash(gh pr merge:*)" not in denied  # an issue session lands its own PR


def test_the_cli_passes_the_tool_profile(tmp_path, monkeypatch):
    seen = {}

    class _Stub:
        def __init__(self, *args, **kwargs):
            seen["args"], seen["kwargs"] = args, kwargs

        def run(self, *args):
            return 0

    monkeypatch.setattr("openinterpretability.cli.cli_claude_session.Session", _Stub)
    args = ["claude-session", "--tools", "issue", "--result", str(tmp_path / "r"),
            "--log", str(tmp_path / "l"), "--ledger", str(tmp_path / "c")]  # fmt: skip
    assert CliRunner().invoke(cli, args, input="x").exit_code == 0
    assert seen["args"][-1] == "issue"
    assert CliRunner().invoke(cli, [*args, "--no-watch"], input="x").exit_code == 0
    assert seen["kwargs"] == {"stream": False, "harness": "claude"}
    bad = CliRunner().invoke(cli, [*args[:1], "--tools", "other", *args[3:]], input="x")
    assert bad.exit_code == 2


def test_every_session_gets_a_context_cap():
    assert session_env({}, Path("c"))[COMPACT_ENV] == "200000"


def _session(path: Path, result: str, turns: int = 4, **models) -> Path:
    usage = {m: dict(zip(("inputTokens", "cacheReadInputTokens", "cacheCreationInputTokens",
                          "outputTokens"), v, strict=True)) for m, v in models.items()}  # fmt: skip
    path.write_text(json.dumps({"result": result, "num_turns": turns, "modelUsage": usage}))
    return path


def test_tokens_sum_every_model_and_name_the_outcome(tmp_path):
    a = _session(tmp_path / "20261202T100000Z-1.json", "done\nRESULT: #12 https://g/pull/9 merged",
                 haiku=(10, 1000, 100, 50), opus=(5, 500, 50, 25))  # fmt: skip
    s = read_session(a)
    assert (s.requests, s.input, s.cache_read, s.cache_write, s.output) == (4, 15, 1500, 150, 75)
    assert s.outcome == "issue" and s.total == 1740
    (tmp_path / "bad.json").write_text("not json")
    (tmp_path / "list.json").write_text("[]")
    assert read_session(tmp_path / "bad.json") is None
    assert read_session(tmp_path / "list.json") is None
    assert read_session(tmp_path / "missing.json") is None
    empty = read_session(_session(tmp_path / "e.json", "RESULT: none paused", 0))
    assert empty.total == 0 and empty.outcome == "none"


def test_session_files_take_files_and_each_folders_numbered_results(tmp_path):
    _session(tmp_path / "20261202T100000Z-2.json", "")
    _session(tmp_path / "20261202T090000Z-1.json", "")
    (tmp_path / "20261202T090000Z-1.costs.jsonl").write_text("")
    (tmp_path / "notes.json").write_text("{}")
    names = [p.name for p in session_files([tmp_path])]
    assert names == ["20261202T090000Z-1.json", "20261202T100000Z-2.json"]
    assert session_files([tmp_path / "notes.json"]) == [tmp_path / "notes.json"]
    both = session_files([tmp_path / "notes.json", tmp_path])
    assert [p.name for p in both] == ["notes.json", *names]


def test_the_summary_gives_tokens_per_landed_experiment_and_merged_issue(tmp_path):
    files = [
        _session(tmp_path / "x-1.json", "RESULT: a/L1/N2-positive VERIFIED https://g/pull/1 open",
                 h=(0, 3000, 0, 0)),
        _session(tmp_path / "x-2.json", "RESULT: b/L1/N3-negative REJECTED https://g/pull/2 open",
                 h=(0, 1000, 0, 0)),
        _session(tmp_path / "x-3.json", "RESULT: #5 https://g/pull/3 merged", h=(0, 7000, 0, 0)),
        _session(tmp_path / "x-4.json", "RESULT: #6 https://g/pull/4 open", h=(0, 500, 0, 0)),
    ]  # fmt: skip
    lines = summary([read_session(f) for f in files])
    assert lines == ["4 sessions, 16 requests, 11.5k tokens",
                     "per landed experiment (2): 2.0k tokens",
                     "per merged issue (1): 7.0k tokens",
                     "landed nothing (1): 0.5k tokens"]  # fmt: skip
    assert summary([]) == ["0 sessions, 0 requests, 0.0k tokens"]


def test_the_command_prints_each_session_then_the_totals(tmp_path):
    _session(tmp_path / "x-1.json", "RESULT: #5 https://g/pull/3 merged", h=(0, 2000, 0, 0))
    one = CliRunner().invoke(cli, ["loop-tokens", str(tmp_path / "x-1.json")])
    assert one.exit_code == 0
    assert one.output == ("x-1.json: issue, 4 requests, 2.0k tokens "
                          "(cache read 2.0k, write 0.0k, output 0.0k)\n")  # fmt: skip
    _session(tmp_path / "x-2.json", "RESULT: none paused", h=(0, 1000, 0, 0))
    both = CliRunner().invoke(cli, ["loop-tokens", str(tmp_path)]).output.splitlines()
    assert len(both) == 2 + 3 and both[2] == "2 sessions, 8 requests, 3.0k tokens"
    quiet = CliRunner().invoke(cli, ["loop-tokens", "-q", str(tmp_path / "x-1.json")]).output
    assert quiet.splitlines()[0] == "1 sessions, 4 requests, 2.0k tokens"


def test_the_command_reads_logs_loop_by_default(tmp_path, monkeypatch):
    (tmp_path / "logs" / "loop").mkdir(parents=True)
    _session(tmp_path / "logs" / "loop" / "x-1.json", "RESULT: none x", h=(0, 1000, 0, 0))
    monkeypatch.chdir(tmp_path)
    out = CliRunner().invoke(cli, ["loop-tokens", "-q"]).output
    assert out.splitlines()[0] == "1 sessions, 4 requests, 1.0k tokens"


def test_outcome_reads_only_a_real_landing():
    from openinterpretability.loops.loop_tokens import outcome

    assert outcome("") == outcome(None) == "none"
    assert outcome("none abandoned https://g/pull/3") == "none"  # a reason may name the PR
    assert outcome("a/L1/N2-positive VERIFIED") == "none"  # no PR, nothing landed
    assert outcome("something else") == "none"
    assert outcome("#5 https://g/pull/3 open") == "none"


def test_missing_fields_count_as_zero_and_tokens_print_in_thousands(tmp_path):
    from openinterpretability.loops.loop_tokens import SessionTokens

    path = tmp_path / "x-1.json"
    path.write_text(
        json.dumps({"result": "RESULT: none x", "modelUsage": {"h": {"outputTokens": 7}}})
    )
    s = read_session(path)
    assert (s.requests, s.input, s.cache_read, s.cache_write, s.output) == (0, 0, 0, 0, 7)
    assert "1.1k tokens" in SessionTokens("a", 1, 0, 1050, 0, 0, "none").line()


def test_sessions_that_landed_nothing_are_summed_not_averaged():
    from openinterpretability.loops.loop_tokens import SessionTokens

    s = [SessionTokens("a", 1, 0, 1000, 0, 0, "none"), SessionTokens("b", 1, 0, 500, 0, 0, "none")]
    assert summary(s)[-1] == "landed nothing (2): 1.5k tokens"
    e = [
        SessionTokens("a", 1, 0, 1000, 0, 0, "issue"),
        SessionTokens("b", 1, 0, 500, 0, 0, "issue"),
    ]
    assert summary(e)[-1] == "per merged issue (2): 0.8k tokens"


def _head(*args: str, show: str, path: str | None = None) -> subprocess.CompletedProcess:
    """Run the script up to its tool checks, then print ``show``.

    ``path``, when given, is put first on ``PATH``, so that a stub there replaces a tool.
    """
    head = SCRIPT[: SCRIPT.index("\ncheck_harness\n")]
    env = {**os.environ, "PATH": f"{path}{os.pathsep}{os.environ['PATH']}"} if path else None
    body = head + f'echo "{show}"\n'
    return subprocess.run(["/bin/bash", "-c", body, "loop", *args], cwd=ROOT,
                          capture_output=True, text=True, env=env, timeout=60)  # fmt: skip


def _stub_uv(tmp_path: Path) -> Path:
    """Write a stub ``uv`` that answers ``provider model <name>`` as the CLI does.

    The real ``uv run`` started a whole CLI, and on CI it synced .venv while other xdist
    workers used it (#8556). The stub returns the name that the CLI gives, found in-process.
    """
    zai = CliRunner().invoke(cli, ["provider", "model", "zai"]).output.strip()
    stub = tmp_path / "uv"
    stub.write_text(
        '#!/bin/bash\n[[ "$*" == *default_model* ]] && echo p/m\n'
        f'[[ "$*" == *"provider model zai" ]] && echo "{zai}"\nexit 0\n'
    )
    stub.chmod(0o755)
    return tmp_path


def test_the_loop_passes_the_judge_and_a_reviewing_provider_to_next(tmp_path):
    plain = _head(show="$STEP_MODELS|$REVIEWER", path=str(_stub_uv(tmp_path))).stdout.strip()
    assert plain == "--proposer p/m --reviewer p/m --judge auto|p/m"
    out = _head("--proposer", "external/deepseek-flash", "--reviewer-provider", "zai",
                "--judge", "none", show="$STEP_MODELS|$REVIEWER",
                path=str(_stub_uv(tmp_path))).stdout.strip()  # fmt: skip
    assert out == "--reviewer-provider zai --judge none|external/glm-5.3-flash[1m]"


def test_no_test_subprocess_syncs_the_environment():
    assert os.environ["UV_NO_SYNC"] == "1"  # tests/conftest.py (#8556)


def test_stop_marks_the_loops_worktree_and_exits(tmp_path):
    tree = tmp_path / "tree"
    subprocess.run(["git", "init", "-q", str(tree)], check=True)
    out = _head("--stop", "--worktree", str(tree), show="not reached")
    assert out.returncode == 0 and "stops once its current session ends" in out.stdout
    assert (tree / ".git" / "loop-stop").exists() and "not reached" not in out.stdout
    missing = _head("--stop", "--worktree", str(tmp_path / "none"), show="not reached")
    assert missing.returncode == 1 and "no loop worktree" in missing.stderr


def test_the_loop_clears_a_stale_stop_and_prints_how_to_stop():
    assert 'rm -f "$(own_stop_marker)"' in SCRIPT
    assert 'echo "To stop after the current session: press Ctrl+C, or run $STOP_HINT"' in SCRIPT


def _stamper(body: str, stdin: str = "") -> subprocess.CompletedProcess:
    """Source the loop's ``scripts/loop-stamp.sh`` (#8850), then run ``body``."""
    part = (ROOT / "scripts" / "loop-stamp.sh").read_text()
    return subprocess.run(["/bin/bash", "-c", part + "\n" + body], cwd=ROOT, input=stdin,
                          capture_output=True, text=True, timeout=60)  # fmt: skip


def test_the_loop_stamps_each_of_its_lines_once():
    from tests.conftest import STAMP

    lines = "[1] starting\n2026-12-03T14:05:12Z | from the session\n  indented\nno newline"
    out = _stamper("stamp_lines", lines).stdout.splitlines()
    assert len(out) == 4 and all(STAMP.match(line) for line in out)
    assert out[0].endswith("Z [1] starting") and out[2].endswith("Z   indented")
    assert out[1] == "2026-12-03T14:05:12Z | from the session"  # its own stamp, not a second
    assert out[3].endswith("Z no newline")  # a last line with no newline is kept


def test_the_loop_finds_the_last_result_in_a_stamped_log(tmp_path):
    log = tmp_path / "s.log"
    log.write_text("2026-12-03T14:05:12Z RESULT: none a\n2026-12-03T14:05:13Z x\n"
                   "2026-12-03T14:05:14Z RESULT: none b\nRESULT: unstamped\n")  # fmt: skip
    found = _stamper(f'set -euo pipefail; echo "[$(last_result {log})]"')
    assert found.stdout == "[RESULT: none b]\n"  # the last stamped one, with no stamp
    log.write_text("2026-12-03T14:05:12Z no result\n")
    assert _stamper(f'set -euo pipefail; echo "[$(last_result {log})]"').stdout == "[]\n"


def test_the_loop_sends_all_its_output_through_the_stamper():
    assert "exec > >(trap '' INT; stamp_lines) 2> >(trap '' INT; stamp_lines >&2)" in SCRIPT
    assert SCRIPT.count('| stamp_lines >>"$log"') == 2  # what it appends to the log, too
    assert 'result=$(last_result "$log")' in SCRIPT


def test_issue_loop_discount_overrides_agy_only_when_available(tmp_path, monkeypatch):
    monkeypatch.setenv("DSH_BIN", "/bin/bash")
    monkeypatch.setenv("AGY_BIN", "/bin/bash")
    monkeypatch.setenv("PATH", f"{tmp_path}:/usr/bin:/bin")
    uv = tmp_path / "uv"
    uv.write_text('#!/bin/bash\n[[ "$*" == *dsh_sessions* && "$DISCOUNT" == yes ]]\n')
    uv.chmod(0o755)
    monkeypatch.setenv("DISCOUNT", "yes")
    assert _wrapper_args(tmp_path) == ["--skill", "next-issue", "--harness", "dsh"]
    assert _wrapper_args(tmp_path, "--driver", "x") == ["--skill", "next-issue", "--driver", "x"]
    monkeypatch.setenv("DISCOUNT", "no")
    assert _wrapper_args(tmp_path)[-1] == "agy"
