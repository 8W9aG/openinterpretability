"""`open-interpretability ask`: an agent answers under another provider (#8425)."""

import json
import sys

from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.cli_ask import ask_prompt

FAKE = """#!{python}
import json, os, sys
open(os.environ["SEEN"], "w").write(json.dumps({{
    "args": sys.argv[1:], "prompt": sys.stdin.read(), "base": os.environ.get("ANTHROPIC_BASE_URL"),
    "ledger": os.environ.get("OPENINTERPRETABILITY_COSTS_LOG")}}))
print('{{"result": "RESULT: ex/review.probes.json"}}')
sys.exit(0)
"""


def test_ask_runs_the_agent_in_a_session_under_the_provider(tmp_path, monkeypatch):
    claude = tmp_path / "claude"
    claude.write_text(FAKE.format(python=sys.executable))
    claude.chmod(0o755)
    monkeypatch.setenv("CLAUDE_BIN", str(claude))
    monkeypatch.setenv("SEEN", str(tmp_path / "seen.json"))
    monkeypatch.setenv("MUSE_API_KEY", "k")
    monkeypatch.delenv("OPENINTERPRETABILITY_COSTS_LOG", raising=False)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "ex").mkdir()
    (tmp_path / "ex" / "review.prompt.md").write_text("review this")
    args = ["ask", "--provider", "muse", "--agent", "neuron-reviewer", "ex/review.prompt.md"]
    out = CliRunner().invoke(cli, args)
    assert out.exit_code == 0, out.output
    assert out.output == "model: external/muse-spark-1.3-contributor\n"
    seen = json.loads((tmp_path / "seen.json").read_text())
    assert seen["base"] == "https://api.meta.ai"  # the provider's own API
    assert seen["prompt"] == ask_prompt(
        "neuron-reviewer", tmp_path.joinpath("ex/review.prompt.md").relative_to(tmp_path)
    )
    assert seen["args"][seen["args"].index("--model") + 1] == "muse-spark-1.3-contributor"
    assert seen["args"][seen["args"].index("--max-turns") + 1] == "40"
    assert seen["ledger"] == "ex/review.costs.jsonl"
    assert (tmp_path / "ex" / "review.session.json").exists()
    assert (tmp_path / "ex" / "review.session.log").exists()


def test_ask_refuses_an_unknown_provider(tmp_path):
    prompt = tmp_path / "p.md"
    prompt.write_text("x")
    out = CliRunner().invoke(cli, ["ask", "--provider", "nope", "--agent", "a", str(prompt)])
    assert out.exit_code == 2 and "unknown provider" in out.output
