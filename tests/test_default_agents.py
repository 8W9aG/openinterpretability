"""The default proposer and reviewer, chosen from the keys that are available (#10128)."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.cli.runs import cli_loop_helpers as clh
from openinterpretability.sessions import default_agents as da
from openinterpretability.sessions import providers
from tests.conftest import STAMP

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (ROOT / "scripts" / "experiment-loop.sh").read_text()
NOT_INDEPENDENT = "the review is not independent"


@pytest.fixture
def keys(monkeypatch):
    """Set which providers have a key. No real key, ``.env``, keychain or login is read."""

    def have(*names):
        monkeypatch.setattr(da, "_has_key", lambda name: name in names)

    monkeypatch.setenv("TYPESAFE_API_KEY", "k")
    return have


@pytest.fixture
def loop_args(monkeypatch):
    seen = {}

    def run_loop(proposer, reviewer, plan_next, *args, **kw):
        seen.update(proposer=proposer, reviewer=reviewer, **kw)
        return 0

    monkeypatch.setattr("openinterpretability.cli.runs.cli_loop.run_loop", run_loop)
    return seen


@pytest.mark.parametrize("have, pair, independent", [
    (("deepseek", "zai", "haiku", "groq"), ("deepseek", "zai"), True),
    (("deepseek",), ("deepseek", "deepseek"), False),
    (("zai",), ("zai", "zai"), False),
])  # fmt: skip
def test_a_plain_loop_runs_the_pair_that_the_keys_allow(keys, loop_args, have, pair, independent):
    keys(*have)
    out = CliRunner().invoke(cli, ["loop"])
    assert out.exit_code == 0, out.output
    asks = loop_args["asks"]
    assert (asks.proposer, asks.reviewer, asks.judge) == (*pair, "typesafe/jev-latest")
    assert asks.mock == ""  # the mock review is the proposer's provider
    assert f"Agents: {pair[0]} proposes, {pair[1]} reviews (" in out.output
    assert (NOT_INDEPENDENT not in out.output) == independent


@pytest.mark.parametrize("have", [(), ("groq",), ("haiku",)])
def test_no_key_stops_the_loop_and_names_the_variables(keys, loop_args, have):
    keys(*have)  # Groq and Haiku are not default proposers
    out = CliRunner().invoke(cli, ["loop"])
    assert out.exit_code == 2 and loop_args == {}
    with pytest.raises(click.UsageError) as stopped:
        clh._default_pair()
    assert stopped.value.message == (
        "no API key for a default proposer: set $DEEPSEEK_API_KEY or $ZAI_API_KEY, "
        "or give --ask, --provider, or --proposer and --reviewer"
    )


def test_the_reason_names_both_lists():
    first = "deepseek is the first of deepseek, zai with a key; "
    assert da.choose(lambda name: True).reason == (
        first + "zai is the first of zai, deepseek with a key and another model"
    )
    assert da.choose(lambda name: name == "deepseek").reason == (
        first + "no other reviewer has a key, so the review is not independent"
    )


def test_no_default_uses_the_deprecated_muse_model_or_a_claude_model():
    assert "muse" not in da.PROPOSERS + da.REVIEWERS  # deprecated about 2026-12-16 (#13183)
    assert "muse" not in providers.profiles()
    assert "haiku" not in da.PROPOSERS + da.REVIEWERS  # Claude stalls research loops (#15751)
    assert "anthropic" not in da.PROPOSERS + da.REVIEWERS
    assert da._model("zai") != da._model("deepseek")  # an independent reviewer


def test_a_profile_that_needs_no_key_has_one_through_the_login(monkeypatch):
    monkeypatch.setattr(providers, "key", lambda p: None)
    assert da._has_key("haiku")  # key_required = false: Claude Code's own login
    assert not da._has_key("deepseek")
    monkeypatch.setattr(providers, "key", lambda p: "k")
    assert da._has_key("deepseek")


def test_with_the_login_alone_no_default_proposer_has_a_key(monkeypatch):
    monkeypatch.setattr(providers, "key", lambda p: None)
    with pytest.raises(ValueError, match="no API key for a default proposer"):
        da.choose()
    monkeypatch.setattr(providers, "key", lambda p: "k" if p.name == "deepseek" else None)
    assert (da.choose().proposer, da.choose().reviewer) == ("deepseek", "deepseek")


def test_a_reviewer_with_the_proposers_model_is_passed_over(monkeypatch):
    monkeypatch.setattr(da, "_model", lambda name: "same")
    pair = da.choose(lambda name: True)
    assert (pair.proposer, pair.reviewer) == ("deepseek", "deepseek")
    assert NOT_INDEPENDENT in pair.reason


def test_an_option_always_wins(keys, loop_args):
    keys("deepseek", "zai")
    out = CliRunner().invoke(cli, ["loop", "--ask", "zai"])
    assert out.exit_code == 0 and "Agents:" not in out.output
    assert (loop_args["asks"].proposer, loop_args["asks"].reviewer) == ("zai", "zai")
    out = CliRunner().invoke(cli, ["loop", "--proposer", "a/p", "--reviewer", "b/r"])
    assert out.exit_code == 0 and loop_args["asks"] is None and loop_args["proposer"] == "a/p"
    for args in (["--proposer", "a/p"], ["--reviewer", "b/r"], ["--batch", "2"]):
        out = CliRunner().invoke(cli, ["loop", *args])
        assert out.exit_code == 2 and "give --proposer and --reviewer" in out.output
    out = CliRunner().invoke(cli, ["loop", "--ask-reviewer", "zai"])
    assert out.exit_code == 2 and "--ask-reviewer needs --ask" in out.output


def test_the_judge_mock_and_session_options_work_on_the_chosen_pair(keys, loop_args):
    keys("deepseek", "zai")
    args = ["--judge-model", "j/m", "--ask-mock-reviewer", "zai", "--ask-session-proposer"]
    assert CliRunner().invoke(cli, ["loop", *args]).exit_code == 0
    asks = loop_args["asks"]
    assert (asks.proposer, asks.reviewer, asks.judge) == ("deepseek", "zai", "j/m")
    assert asks.mock == "zai" and asks.session


def test_provider_pair_prints_the_names_alone_on_standard_output(keys):
    keys("deepseek", "zai")
    out = CliRunner().invoke(cli, ["provider", "pair"])
    assert out.exit_code == 0 and out.stdout == "deepseek zai\n"
    assert "Agents: deepseek proposes, zai reviews" in out.stderr


def test_provider_pair_fails_with_no_key_or_no_judge(keys):
    keys("deepseek")
    out = CliRunner().invoke(cli, ["provider", "pair", "--judge", "none"])
    assert out.exit_code == 1 and out.stdout == "" and "no judge model" in out.stderr
    keys()
    out = CliRunner().invoke(cli, ["provider", "pair"])
    assert out.exit_code == 1 and out.stdout == "" and "no API key" in out.stderr


def _script(*args: str, pair: str = "deepseek zai", **env: str) -> tuple[str, str]:
    """Run the script's option handling with a stub ``uv``, and return its choice and stderr.

    The stub answers ``provider pair`` with ``pair``, and fails when that is empty.
    """
    head = SCRIPT[: SCRIPT.index("# Hold a worktree while this loop runs")]
    stub = (
        'gh() { :; }\nuv() { [[ "$*" == *default_model* ]] && { echo p/m; return; }\n'
        '  [[ "$*" == *"provider pair --judge "* ]] || return 0\n'
        f'  echo "asked: $*" >&2; [[ -n "{pair}" ]] && echo "{pair}"; }}\n'
    )
    clean = {k: v for k, v in os.environ.items() if k != "OPENINTERPRETABILITY_AGENT_MODEL"}
    body = stub + head + 'echo "$ASK_PROVIDER|$REVIEWER_PROVIDER"\n'
    done = subprocess.run(
        ["/bin/bash", "-c", body, "loop", *args],
        cwd=ROOT,
        env={**clean, "CLAUDE_BIN": "true", "AGY_BIN": "true", "DSH_BIN": "/missing", **env},
        capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    return STAMP.sub("", done.stdout.strip()), done.stderr  # the loop stamps each line (#8850)


def test_the_script_uses_the_same_pair():
    chosen, err = _script("--max", "1", "--judge", "j/m")
    assert chosen == "deepseek|zai" and "--judge j/m" in err
    assert "self-reviewed" not in err  # that warning is about the models of a driving session


def test_the_script_keeps_the_claude_session_when_there_is_no_pair():
    chosen, err = _script(pair="")
    assert chosen == "|" and "a agy session drives each experiment" in err  # AGY_BIN is set


@pytest.mark.parametrize("args, chosen", [
    (["--proposer", "a/p"], "|"),
    (["--reviewer", "b/r"], "|"),
    (["--provider", "zai"], "|"),
    (["--reviewer-provider", "muse"], "|muse"),
    (["--ask", "muse"], "muse|"),
    (["--driver", "claude-opus-5-5"], "|"),
    (["--harness", "agy"], "|"),
    (["--max-turns", "5"], "|"),
    (["--budget", "5"], "|"),
    (["--daily-budget", "5"], "|"),
    (["--skill", "next-issue"], "|"),
])  # fmt: skip
def test_an_option_that_names_an_agent_or_needs_a_session_wins_in_the_script(args, chosen):
    out, err = _script(*args)
    assert out == chosen and "asked:" not in err


def test_the_agent_model_variable_names_an_agent_in_the_script():
    out, err = _script(OPENINTERPRETABILITY_AGENT_MODEL="a/m")
    assert out == "|" and "asked:" not in err


def test_no_default_model_is_a_claude_model():
    """Every agent default derives from the default pair, and none names Claude (#15752)."""
    from openinterpretability.agents.base import DEFAULT_MODEL
    from openinterpretability.sessions import claude_sessions

    assert da.default_model() == "deepseek/deepseek-flash"
    assert da.default_external() == "external/" + da._model("zai")
    for name in (da.default_model(), da.default_external()):
        assert "claude" not in name
    assert "claude" not in DEFAULT_MODEL or os.environ.get("OPENINTERPRETABILITY_AGENT_MODEL")
    assert claude_sessions.DRIVER == ""  # claude's own default
