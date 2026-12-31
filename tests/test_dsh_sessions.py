"""DeepSeek loop launch, isolation and per-step prices (#15756)."""

import json
import os
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest
from click.testing import CliRunner

from openinterpretability.agents import dsh_sessions as dsh
from openinterpretability.cli import cli
from openinterpretability.cli.cli_costs import read_ledger, reported_usd
from openinterpretability.loops.loop_tokens import read_session
from openinterpretability.sessions import providers

ROOT = Path(__file__).resolve().parents[1]
PEAK = datetime(2026, 12, 28, 1, tzinfo=UTC)
OFF = PEAK.replace(hour=4)


def test_discount_and_key(tmp_path, monkeypatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.setattr(providers, "dotenv_paths", lambda: [tmp_path / ".env"])
    monkeypatch.setattr(providers.shutil, "which", lambda name: None)
    assert not dsh.available(OFF)
    with pytest.raises(ValueError, match="requires DEEPSEEK_API_KEY"):
        dsh.command(dsh.DEFAULT, {})
    (tmp_path / ".env").write_text('DEEPSEEK_API_KEY="from-file"\n')
    assert not dsh.available(PEAK)
    assert dsh.available(OFF)
    assert dsh.available(PEAK.replace(day=26))
    env = {}
    args = dsh.command("deepseek-v4-pro", env)
    assert env == {"DEEPSEEK_API_KEY": "from-file"}
    assert args == [
        "dsh",
        "headless",
        "--patch",
        str(ROOT / "openinterpretability/data/deepseek-v4-pro.yml"),
        "--json",
        "--permission-mode",
        "danger-full-access",
        "--approval-policy",
        "never",
        "-",
    ]
    monkeypatch.setenv("DEEPSEEK_API_KEY", "override")
    dsh.command(dsh.DEFAULT, env)
    assert env["DEEPSEEK_API_KEY"] == "override"
    with pytest.raises(ValueError, match="Unsupported dsh model: other"):
        dsh.command("other", {})


def test_headless_cli(tmp_path, monkeypatch):
    binary = tmp_path / "dsh"
    binary.write_text("""#!/bin/bash
[[ $DEEPSEEK_API_KEY == fake-key && $OPENINTERPRETABILITY_AGENT_PRODUCT == dsh-loop ]] || exit 9
[[ $3 == */deepseek-flash.yml && $(cat) == 'my task' ]] || exit 8
echo '{"type":"tool_call","tool":"read","input":"file"}'
echo '{"type":"text","text":"working"}'
echo '{"type":"status","phase":"step_end","usage":{"inputTokens":2,"outputTokens":3}}'
echo '{"type":"final","text":"RESULT: issue"}'
""")
    binary.chmod(0o755)
    monkeypatch.setenv("DSH_BIN", str(binary))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fake-key")
    result = tmp_path / "r.json"
    ledger = tmp_path / "r.costs.jsonl"
    run = CliRunner().invoke(
        cli,
        [
            "claude-session",
            "--harness",
            "dsh",
            "--tools",
            "issue",
            "--log",
            str(tmp_path / "log"),
            "--ledger",
            str(ledger),
            "--result",
            str(result),
        ],
        input="my task",
    )
    assert run.exit_code == 0, run.output
    assert "read file" in run.output and "working" in run.output and "RESULT: issue" in run.output
    assert "fake-key" not in run.output + result.read_text() + ledger.read_text()
    assert read_session(result).total == 5
    assert json.loads(result.read_text())["result"] == "RESULT: issue"


@pytest.mark.parametrize(("model", "usd"), [("deepseek-flash", 2.259), ("deepseek-v4-pro", 7.986)])
def test_prices_cross_boundary(tmp_path, model, usd):
    result = tmp_path / "r.json"
    ledger = tmp_path / "ledger"
    steps = [
        '{"type":"status","phase":"step_start"}',
        '{"type":"status","phase":"step_end","usage":{"inputTokens":1000000,"outputTokens":1000000,"cacheReadTokens":1000000}}',
    ]
    lines = ["bad", "[]", *steps, *steps, '{"type":"final","text":"Done"}']
    shown = []
    times = iter([PEAK, PEAK, OFF, OFF, OFF])
    dsh.follow(lines, result, ledger, shown.append, model, lambda: next(times))
    assert shown == ["2026-12-28T04:00:00Z Done"]
    assert result.with_suffix(".events.jsonl").read_text().splitlines() == lines
    data = json.loads(result.read_text())
    assert data["duration_ms"] == 10800000 and data["num_turns"] == 2
    assert data["usage"] == dict(
        input_tokens=2000000, output_tokens=2000000, cache_read_input_tokens=2000000
    )
    assert read_session(result).total == 6000000
    entries = read_ledger([ledger])
    assert entries[0]["command"] == "dsh" and entries[0]["seconds"] == 10800
    call = entries[0]["llm_calls"][0]
    assert (call["agent"], call["model"], call["prompt_tokens"]) == ("driver", model, 4000000)
    assert data["ledger_cost_usd"] == usd and data["harness"] == "dsh"
    assert data["modelUsage"] == {
        model: dict(inputTokens=2000000, outputTokens=2000000, cacheReadInputTokens=2000000)
    }
    assert reported_usd(entries, [data]) == (usd, 0)


@pytest.mark.parametrize("lines", [[], ['{"type":"status","phase":"step_end"}']])
def test_missing_usage_is_unknown(tmp_path, lines):
    result = tmp_path / "r.json"
    ledger = tmp_path / "ledger"
    dsh.follow(lines, result, ledger, print, dsh.DEFAULT)
    entries = read_ledger([ledger])
    assert entries[0]["llm_calls"] == [dict(agent="driver", model=dsh.DEFAULT, cost_usd=None)]
    assert reported_usd(entries, [json.loads(result.read_text())]) == (0, 1)


def test_review_and_selection(tmp_path):
    script = (ROOT / "scripts/experiment-loop.sh").read_text().split("\ncheck_harness\n")[0]
    script += (
        '\ncheck_harness\necho "$HARNESS|$DRIVER|$PROPOSER|$OPENINTERPRETABILITY_AGENT_PRODUCT"'
    )
    uv = tmp_path / "uv"
    uv.write_text(
        '#!/bin/bash\ncase "$*" in\n'
        '  *"provider pair"*) echo "deepseek haiku";;\n'
        '  *"provider model"*) echo "$6";;\n'
        '  *) exit "$PEAK";;\nesac\n'
    )
    uv.chmod(0o755)

    def run(*args, peak="0", binary="/bin/bash"):
        env = dict(
            os.environ,
            DSH_BIN=binary,
            AGY_BIN="/bin/bash",
            PEAK=peak,
            PATH=f"{tmp_path}:{os.environ['PATH']}",
        )
        return subprocess.run(
            ["bash", "-c", script, "loop", *args], cwd=ROOT, env=env, text=True, capture_output=True
        )

    assert run().stdout.strip() == "dsh|deepseek-flash|external/deepseek-flash|dsh-loop"
    explicit = ["--harness", "dsh"]
    for args in (
        [],
        ["--reviewer", "external/x"],
        ["--reviewer", "deepseek/d"],
        ["--reviewer-provider", "deepseek"],
    ):
        out = run(*explicit, *args)
        assert out.returncode == 2 and "independent" in out.stderr
    reviewer = ["--reviewer", "openai/gpt-5"]
    assert run(*reviewer).stdout.strip() == "dsh|deepseek-flash|external/deepseek-flash|dsh-loop"
    assert run(*reviewer, peak="1").stdout.startswith("agy|")
    assert run(*explicit, *reviewer, "--driver", "deepseek-v4-pro", peak="1").stdout.startswith(
        "dsh|deepseek-v4-pro|"
    )
    assert run(*explicit, "--skill", "next-issue").returncode == 0
    assert "dsh not found" in run(*explicit, binary="/missing").stderr
    assert "--provider is for Claude" in run(*explicit, "--provider", "x").stderr
