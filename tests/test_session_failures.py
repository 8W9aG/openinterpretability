"""Refusals and authentication errors end a session and move the loop on (#15753)."""

import json
from pathlib import Path

from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.core.runtime import session_failures as sf


def write(path: Path, data) -> Path:
    path.write_text(data if isinstance(data, str) else json.dumps(data))
    return path


def test_refusal_by_stop_reason_and_by_text(tmp_path):
    assert sf.classify(write(tmp_path / "r.json", {"stop_reason": "refusal"})) == (
        "refusal",
        "stop_reason is refusal",
    )
    said = {"is_error": True, "result": "This request violates our usage policy.\nmore"}
    assert sf.classify(write(tmp_path / "r.json", said)) == (
        "refusal",
        "This request violates our usage policy.",
    )


def test_refusal_text_in_a_good_session_is_not_a_failure(tmp_path):
    said = {"is_error": False, "result": "I read the usage policy page. RESULT: none x"}
    assert sf.classify(write(tmp_path / "r.json", said)) is None


def test_auth_by_status_text_and_stderr(tmp_path):
    assert sf.classify(write(tmp_path / "r.json", {"is_error": True, "api_error_status": 403})) == (
        "auth",
        "HTTP 403",
    )
    assert sf.classify(write(tmp_path / "r.json", {"is_error": True, "result": "Invalid API key"}))
    assert sf.classify(write(tmp_path / "r.json", {"api_error_status": 401})) is None  # no error
    log = write(tmp_path / "l.log", "Error: failed to authenticate")
    assert sf.classify(tmp_path / "none.json", log) == (
        "auth",
        "stderr names an authentication error",
    )
    assert sf.classify(write(tmp_path / "bad.json", "[1]"), log) is not None
    assert sf.classify(tmp_path / "none.json", tmp_path / "missing.log") is None
    assert sf.classify(tmp_path / "none.json") is None
    assert sf.classify(write(tmp_path / "ok.json", {"result": "ok"}), log) is None


def test_next_harness_follows_the_order():
    both = ["agy", "codex", "claude"]
    assert sf.next_harness("agy", both) == "codex"
    assert sf.next_harness("agy", ["agy", "claude"]) == "claude"
    assert sf.next_harness("codex", ["codex"]) is None
    assert sf.next_harness("claude", both) is None
    assert sf.next_harness("x", both) is None


def test_record_appends_lines(tmp_path):
    sf.record(tmp_path / "d", "auth", "HTTP 401", "agy", "m")
    path = sf.record(tmp_path / "d", "refusal", "no", "codex")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["kind"] for r in rows] == ["auth", "refusal"]
    assert (rows[0]["harness"], rows[0]["driver"]) == ("agy", "m")
    assert rows[0]["time"].endswith("Z")


def run(tmp_path, data, harness, monkeypatch, bins=("agy", "codex", "claude")):
    folder = tmp_path / "bin"
    folder.mkdir(exist_ok=True)
    for name in bins:
        exe = folder / name
        exe.write_text("#!/bin/sh\n")
        exe.chmod(0o755)
    monkeypatch.setenv("PATH", str(folder))
    for name in ("AGY", "CODEX", "CLAUDE"):
        monkeypatch.delenv(f"{name}_BIN", raising=False)
    result = write(tmp_path / "s.json", data)
    log = write(tmp_path / "s.log", "")
    args = ["session-failure", str(result), str(log), "--harness", harness,
            "--log-dir", str(tmp_path / "logs")]  # fmt: skip
    return CliRunner().invoke(cli, args)


def test_command_falls_back_and_logs(tmp_path, monkeypatch):
    out = run(tmp_path, {"stop_reason": "refusal"}, "agy", monkeypatch)
    assert out.exit_code == 3 and out.output.strip() == "refusal codex"
    assert (tmp_path / "logs" / sf.FAILURES_LOG).exists()


def test_command_skips_a_missing_harness_and_reports_the_end(tmp_path, monkeypatch):
    data = {"is_error": True, "api_error_status": 401}
    out = run(tmp_path, data, "agy", monkeypatch, bins=("agy", "claude"))
    assert out.output.strip() == "auth claude"
    out = run(tmp_path, data, "claude", monkeypatch)
    assert out.exit_code == 3 and out.output.strip() == "auth none"


def test_command_is_quiet_on_success(tmp_path, monkeypatch):
    out = run(tmp_path, {"result": "RESULT: none x"}, "agy", monkeypatch)
    assert out.exit_code == 0 and out.output == ""
    assert not (tmp_path / "logs").exists()


def test_ask_fails_fast_on_a_refusal(tmp_path, monkeypatch):
    from openinterpretability.sessions import claude_sessions, providers

    prompt = tmp_path / "p.prompt.md"
    prompt.write_text("hi")

    class Profile:
        model = "m"
        driver = "m"

    monkeypatch.setattr(providers, "load", lambda name: Profile())

    def fake_run(self, prompt_text, cwd, result, log, ledger, echo=None):
        result.write_text(json.dumps({"stop_reason": "refusal", "result": "No."}))
        return 0

    monkeypatch.setattr(claude_sessions.Session, "run", fake_run)
    monkeypatch.chdir(tmp_path)
    out = CliRunner().invoke(
        cli, ["ask", "--provider", "deepseek", "--agent", "neuron-proposer", str(prompt)]
    )
    assert out.exit_code == sf.ASK_EXIT
    assert "Do not retry" in out.output
    assert (tmp_path / sf.FAILURES_LOG).exists()


def test_details_are_exact_and_cut(tmp_path):
    path = tmp_path / "r.json"
    err = {"is_error": True, "result": "\n  Invalid API key · Please run /login\nmore"}
    assert sf.classify(write(path, err)) == ("auth", "Invalid API key · Please run /login")
    err = {"is_error": True, "result": "x" * 500 + " usage policy"}
    kind, detail = sf.classify(write(path, err))
    assert kind == "refusal" and detail == "x" * 200
    assert sf._first_line("") == ""
    assert sf._first_line("  a  \n b") == "a  "


def test_each_phrase_needs_an_error(tmp_path):
    path = tmp_path / "r.json"
    for text in ("Invalid API key", "authentication_error", "401 Unauthorized", "content policy"):
        assert sf.classify(write(path, {"is_error": False, "result": text})) is None
        assert sf.classify(write(path, {"is_error": True, "result": text})) is not None
    assert sf.classify(write(path, {"is_error": True, "result": "network down"})) is None
    assert sf.classify(write(path, {"is_error": True, "result": "invalid api key"}))[0] == "auth"
    assert sf.classify(write(path, {"is_error": True, "result": "Usage Policy"}))[0] == "refusal"


def test_stderr_is_read_only_when_there_is_no_result(tmp_path):
    log = write(tmp_path / "l.log", "ok\nauthentication_error\n")
    assert sf.classify(tmp_path / "none.json", log)[0] == "auth"
    assert sf.classify(write(tmp_path / "e.json", "{}"), log)[0] == "auth"
    assert sf.classify(write(tmp_path / "e.json", {"result": "x"}), log) is None
    assert sf.classify(tmp_path / "none.json", write(tmp_path / "q.log", "all fine")) is None


def test_record_row_and_file(tmp_path):
    import re

    folder = tmp_path / "a" / "b"
    path = sf.record(folder, "refusal", "d", "codex", "drv")
    sf.record(folder, "auth", "e", "claude")
    assert path == folder / "failures.jsonl" and sf.FAILURES_LOG == "failures.jsonl"
    text = path.read_text()
    assert text.endswith("}\n") and text.count("\n") == 2
    row = json.loads(text.splitlines()[0])
    assert set(row) == {"time", "kind", "detail", "harness", "driver"}
    assert (row["kind"], row["detail"], row["harness"], row["driver"]) == (
        "refusal", "d", "codex", "drv",
    )  # fmt: skip
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", row["time"])
    assert json.loads(text.splitlines()[1])["driver"] == ""


def test_stderr_with_bad_bytes_is_read(tmp_path):
    log = tmp_path / "l.log"
    log.write_bytes(b"\xff\xfe authentication_error")
    assert sf.classify(tmp_path / "none.json", log)[0] == "auth"


def test_record_time_is_utc(tmp_path, monkeypatch):
    import time
    from datetime import UTC, datetime

    monkeypatch.setenv("TZ", "Pacific/Auckland")
    time.tzset()
    try:
        row = json.loads(sf.record(tmp_path, "auth", "d", "agy").read_text())
    finally:
        monkeypatch.undo()
        time.tzset()
    stamp = datetime.strptime(row["time"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)
    assert abs((datetime.now(UTC) - stamp).total_seconds()) < 120
