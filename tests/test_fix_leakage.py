"""The no-leakage rule of a benchmark fix (#15498)."""

import json

import pytest

from openinterpretability.capability.definitions import ARC_EASY
from openinterpretability.fix.leakage import (
    check_no_leak,
    family_prompts,
    guard_benchmark,
    leaked,
    normalise,
)


def test_normalise_folds_case_and_white_space():
    assert normalise("  A\tB\n c ") == "a b c"


def test_leaked_finds_equal_and_containing_prompts_only():
    prompts = ["The Cat  sat", "Say: the cat sat.", "the cat", "a dog"]
    assert leaked(prompts, ["the cat sat"]) == ["The Cat  sat", "Say: the cat sat."]


def test_empty_context_matches_nothing():
    assert leaked(["anything"], ["", "   "]) == []


def test_family_prompts_take_train_and_retain_rows_only(tmp_path):
    rows = [{"table": "metadata"}, {"table": "prompt", "prompt": "a", "split": "train"},
            {"table": "prompt", "prompt": "b", "split": "heldout"},
            {"table": "wording", "prompt": "w", "split": "train"},
            {"table": "prompt", "prompt": "c", "split": "retain"}]  # fmt: skip
    file = tmp_path / "f.jsonl"
    file.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    assert family_prompts(file) == ["a", "c"]


def test_check_no_leak_passes_clean_prompts():
    check_no_leak(["a dog"], ARC_EASY, ["the cat sat"])


def test_check_no_leak_names_the_count_and_first_three():
    prompts = [f"q{i} leak" for i in range(5)]
    contexts = [f"q{i} leak" for i in range(5)]
    with pytest.raises(
        ValueError, match=r"5 prompt\(s\) come from arc-easy: 'q0 leak', 'q1 leak', 'q2 leak'$"
    ):
        check_no_leak(prompts, ARC_EASY, contexts)


def _family(tmp_path, prompt):
    file = tmp_path / "f.jsonl"
    row = {"table": "prompt", "prompt": prompt, "split": "train"}
    file.write_text(json.dumps(row), encoding="utf-8")
    return file


def test_guard_writes_the_target_when_the_family_is_clean(tmp_path):
    out = tmp_path / "deep" / "plan"
    guard_benchmark(_family(tmp_path, "a dog"), ARC_EASY, ["the cat"], out)
    guard_benchmark(_family(tmp_path, "a dog"), ARC_EASY, ["the cat"], out)  # the folder exists
    assert (out / "benchmark.json").read_text() == '{"benchmark": "arc-easy"}'


def test_guard_writes_nothing_when_a_prompt_leaks(tmp_path):
    out = tmp_path / "plan"
    with pytest.raises(ValueError, match="come from arc-easy"):
        guard_benchmark(_family(tmp_path, "The cat"), ARC_EASY, ["the cat"], out)
    assert not out.exists()
