"""Answer review checks before any measure, and the units of a model without heads."""

from types import SimpleNamespace

import pytest
import torch

from openinterpretability.answers import answer_review
from openinterpretability.answers.answer_review import (
    _came_out,
    _patched_share,
    answer_token,
    check_claim,
    every_unit,
)
from tests.conftest import FakeTokenizer
from tests.test_answer_records import _claim


def test_an_answer_of_two_tokens_has_no_token_id():
    runner = SimpleNamespace(tokenizer=FakeTokenizer())
    with pytest.raises(ValueError, match="the answer 'ef' is 2 tokens, not one"):
        answer_token(runner, "ef")
    assert answer_token(runner, "e") == FakeTokenizer().encode("e")[0]


def test_a_claim_with_a_long_answer_and_a_bad_label_lists_both_problems():
    problems = check_claim(FakeTokenizer(), _claim(answer="ef", route=["L0/H1", "L1/F3"]))
    assert problems[0] == "the answer 'ef' is not one token"
    assert len(problems) == 2 and "not a unit label: 'L1/F3'" in problems[1]


def test_every_unit_without_head_means_is_only_neuron_poles():
    means = SimpleNamespace(neurons={0: torch.zeros(2)}, heads={})
    units = every_unit(SimpleNamespace(n_heads=4), means)
    assert units == [(0, 0, "positive"), (0, 0, "negative"), (0, 1, "positive"), (0, 1, "negative")]


def test_came_out_matches_top_token_against_kept_and_changed(monkeypatch):
    tok = FakeTokenizer()
    target = tok.encode("a")[0]
    other = tok.encode("b")[0]
    preds = {"p_kept_ok": target, "p_kept_bad": other, "p_chg_ok": other, "p_chg_bad": target}
    monkeypatch.setattr(answer_review, "top_token", lambda _runner, p: preds[p])
    prompts = [
        SimpleNamespace(prompt="p_kept_ok", expect="kept"),
        SimpleNamespace(prompt="p_kept_bad", expect="kept"),
        SimpleNamespace(prompt="p_chg_ok", expect="changed"),
        SimpleNamespace(prompt="p_chg_bad", expect="changed"),
    ]
    tops: dict[str, str] = {}
    got = _came_out(SimpleNamespace(tokenizer=tok), target, prompts, tops)
    assert got == {"p_kept_ok": True, "p_kept_bad": False, "p_chg_ok": True, "p_chg_bad": False}
    t_str, o_str = tok.decode([target]), tok.decode([other])
    assert tops == {"p_kept_ok": t_str, "p_kept_bad": o_str, "p_chg_ok": o_str, "p_chg_bad": t_str}


def test_patched_share_divides_by_gap_and_returns_none_when_gap_is_tiny(monkeypatch):
    seen = []

    def fake_hooks(runner, corrupted, units):
        seen.append((runner, corrupted, units))
        return ("HOOKS",)

    monkeypatch.setattr(answer_review, "patch_hooks", fake_hooks)

    def lp(*, hooks=None):
        assert hooks == ("HOOKS",)
        return -1.0

    units = [(0, 1, "positive")]
    assert _patched_share(lp, "R", 2.0, "corrupt", 4.0, units) == pytest.approx(0.75)
    assert _patched_share(lp, "R", 2.0, "corrupt", 1e-9, units) is None
    assert seen == [("R", "corrupt", units), ("R", "corrupt", units)]
