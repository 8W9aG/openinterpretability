"""Tests for scripts/track_prompts.py and data/tracked-prompts.json (#4327)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from openinterpretability.planning.planner import configured_models

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "track_prompts", ROOT / "scripts" / "track_prompts.py"
)
assert spec and spec.loader
tp = importlib.util.module_from_spec(spec)
sys.modules["track_prompts"] = tp
spec.loader.exec_module(tp)


def test_every_configured_model_has_a_tracked_prompt():
    prompts = tp.tracked(ROOT / tp.PROMPTS)
    assert tp.missing(prompts, list(configured_models())) == []


def test_comments_are_not_models(tmp_path):
    path = tmp_path / "p.json"
    path.write_text('{"_comment": "x", "m": ["a prompt"]}')
    assert tp.tracked(path) == {"m": ["a prompt"]}


def test_the_command_records_without_an_llm_or_a_pr():
    args = tp.command("org/m", "The sun rises in the", "cpu")
    assert args[:4] == ["uv", "run", "open-interpretability", "explain"]
    assert {"--record", "--no-land"} <= set(args)
    assert "--quiet" not in args  # the stage lines show which stage is slow (#8340)
    assert not {"--run", "--complete", "--level"} & set(args)
    assert args[args.index("--model") + 1] == "org/m"
    assert args[args.index("--device") + 1] == "cpu"


def test_main_records_on_the_cpu_by_default_and_times_each_prompt(monkeypatch):
    from click.testing import CliRunner

    calls = []
    monkeypatch.setattr(tp, "tracked", lambda: {"org/m": ["p one"], "org/n": ["p two"]})
    monkeypatch.setattr(
        "openinterpretability.planning.planner.configured_models", lambda: ["org/m"]
    )
    monkeypatch.setattr(tp.subprocess, "run", lambda args, check: calls.append((args, check)))
    result = CliRunner().invoke(tp.main, ["--model", "org/m"])
    assert result.exit_code == 0, result.output
    assert calls == [(tp.command("org/m", "p one", "cpu"), True)]  # only --model's prompts
    assert "org/m: p one: " in result.output and result.output.rstrip().endswith(" s")
