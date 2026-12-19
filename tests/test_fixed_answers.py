"""The before and after units of scripts/fixed_answers.py (#5240)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
spec = importlib.util.spec_from_file_location("fixed_answers", SCRIPTS / "fixed_answers.py")
fa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fa)


def _record(tmp_path, answer=" legs"):
    units = [{"unit": f"L0/H{i}", "attribution": a} for i, a in enumerate([1, -6, 3, 4, 5, 2])]
    path = tmp_path / "explanations" / "org--m" / "abc"
    path.mkdir(parents=True)
    (path / "1.json").write_text(json.dumps({"prompt": "p", "answer": answer, "units": units}))
    return {
        "problem": {"model_name": "org/m"},
        "evidence": [
            {"prompt": "p", "before": " legs", "explanation": "abc/1", "coverage": 0.9,
             "patched_coverage": 0.8, "patched_units": ["L2/H4"]},
            {"prompt": "q", "before": " legs", "explanation": "abc/2", "patched_coverage": None},
        ],
    }  # fmt: skip


def test_sample_takes_the_top_units_by_size_and_skips_unsampled_prompts(tmp_path):
    (one,) = fa.read_sample(_record(tmp_path), tmp_path)
    assert one["before"] == ["L0/H1", "L0/H4", "L0/H3", "L0/H2", "L0/H5"]
    assert one["after"] == ["L2/H4"]
    assert (one["coverage"], one["patched_coverage"]) == (0.9, 0.8)


def test_sample_refuses_an_explanation_of_another_answer(tmp_path):
    with pytest.raises(ValueError, match="abc/1 does not explain 'p'"):
        fa.read_sample(_record(tmp_path, answer=" wheels"), tmp_path)


def test_rows_count_neurons_in_the_share_but_give_rows_to_heads_only():
    a = {"before": ["L1/H0", "L5/N8+"], "after": ["L2/H4", "L5/N8+"],
         "coverage": 1.0, "patched_coverage": 0.8}  # fmt: skip
    b = {**a, "after": ["L2/H4", "L1/H0"], "patched_coverage": 0.9}
    *heads, summary = fa.rows([a, b], {"L2/H4", "L0/H0"})
    assert [(h["unit"], h["before"], h["after"], h["edited"]) for h in heads] == [
        ("L2/H4", 0, 2, True), ("L1/H0", 2, 1, False)]  # fmt: skip
    assert summary["edited_share_before"] == 0 and summary["edited_share_after"] == 0.5
    assert summary["prompts"] == 2 and summary["edited_heads"] == 2 and summary["shared"] == 1
    assert summary["coverage_after"] == 0.85 and summary["coverage_after_min"] == 0.8
