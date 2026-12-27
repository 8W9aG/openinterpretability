"""The corrected verified rate (scripts/corrected_verified_rate.py, #9046)."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import corrected_verified_rate as cv  # noqa: E402


@pytest.mark.parametrize(
    ("audit", "expected"),
    [
        (None, True),
        ("--model m --layer 1", True),
        ("--selection random --model m", True),
        ("--model m --selection attribution --window-tokens 128", False),
    ],
)
def test_is_random(audit, expected):
    assert cv.is_random(audit) is expected


def test_correct_divides_by_completeness():
    rng = np.random.default_rng(0)
    full = cv.correct(20, 100, 16, 16, rng, draws=20_000)
    half = cv.correct(20, 100, 8, 16, rng, draws=20_000)
    assert full["observed"] == 0.2
    assert half["corrected"]["median"] > 1.7 * full["corrected"]["median"]
    assert full["corrected"]["low"] < full["corrected"]["median"] < full["corrected"]["high"]
    # Full completeness leaves the completeness term uncertain, so corrected > observed.
    assert full["corrected"]["median"] > full["observed"]


def test_analyse_skips_models_without_a_run(tmp_path):
    (tmp_path / cv.RUNS["EleutherAI/pythia-70m"]).write_text(
        json.dumps({"all": {"verified": 12, "units": 16}})
    )
    counts = {
        "EleutherAI/pythia-70m": [10, 40],
        "Qwen/Qwen2.5-1.5B": [5, 20],
        "openai-community/gpt2": [1, 2],
    }
    result = cv.analyse(counts, tmp_path, draws=1000)
    assert list(result["models"]) == ["EleutherAI/pythia-70m"]
    assert result["models"]["EleutherAI/pythia-70m"]["completeness"]["rate"] == 0.75
    # gpt2 has a run configured but no file here; the 1.5B model has no run at all.
    assert set(result["no_completeness"]) == {"Qwen/Qwen2.5-1.5B", "openai-community/gpt2"}
