"""Tests for scripts/track_prompts.py and data/tracked-prompts.json (#4327)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from openinterpretability.planner import configured_models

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
    assert {"--record", "--no-land", "--quiet"} <= set(args)
    assert not {"--run", "--complete", "--level"} & set(args)
    assert args[args.index("--model") + 1] == "org/m"
    assert args[args.index("--device") + 1] == "cpu"
