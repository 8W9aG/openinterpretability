"""Word strengths in ``harness.specificity`` when tokens and strengths do not line up."""

from __future__ import annotations

import re
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from openinterpretability.core.schemas import WordStrength
from openinterpretability.harness.scoring import specificity


class WordTokenizer:
    """One token for each word or punctuation mark."""

    def __call__(self, text, return_offsets_mapping=False):
        if return_offsets_mapping is not True:
            return {}
        return {"offset_mapping": [m.span() for m in re.finditer(r"\w+|[^\w\s]", text)]}


@dataclass(frozen=True)
class ShortUnit:
    """Strength 1 on every token, with one strength too few when the text holds ``short``."""

    short: str
    skip_first: bool = False

    def strengths(self, runner, text):
        n = len(runner.tokenizer(text, return_offsets_mapping=True)["offset_mapping"])
        return torch.ones(1, n - 1 if self.short in text else n)


def test_word_strength_is_none_when_strengths_and_tokens_differ_in_length():
    runner = SimpleNamespace(tokenizer=WordTokenizer())
    unit = ShortUnit("odd")
    assert specificity.word_strength(runner, unit, "Here is a word: {}.", "odd") is None
    assert specificity.word_strength(runner, unit, "Here is a word: {}.", "even") == 1.0


def test_measure_leaves_out_words_that_no_carrier_measures():
    runner = SimpleNamespace(tokenizer=WordTokenizer())
    found = specificity.measure(runner, ShortUnit("odd"), ["odd", "even"])
    assert found == [WordStrength(word="even", strength=1.0)]


def test_word_strength_exact_span_and_skip_first_boundaries():
    class BoundaryUnit:
        skip_first = True

        def strengths(self, runner, text):
            # Tokens of "({}.": "(", word, "." -> indices 0, 1, 2
            return torch.tensor([[9.0, 1.0 / 3.0, 9.0]])

    class TouchingBeforeUnit:
        skip_first = False

        def strengths(self, runner, text):
            # "(" at i=0 ends at b==start; must not match b > start.
            return torch.tensor([[9.0, 1.0 / 3.0, 9.0]])

    runner = SimpleNamespace(tokenizer=WordTokenizer())
    assert specificity.word_strength(runner, BoundaryUnit(), "({}.", "cat") == pytest.approx(
        1.0 / 3.0
    )
    assert specificity.word_strength(runner, TouchingBeforeUnit(), "({}.", "cat") == pytest.approx(
        1.0 / 3.0
    )

    class ConstUnit:
        skip_first = False

        def strengths(self, runner, text):
            n = len(runner.tokenizer(text, return_offsets_mapping=True)["offset_mapping"])
            return torch.full((1, n), 1.0 / 3.0)

    measured = specificity.measure(runner, ConstUnit(), ["cat"])
    assert measured == [WordStrength(word="cat", strength=0.333333)]


def test_specificity_exact_thresholds_boundaries_and_rounding(monkeypatch):
    # 7 category and 7 sibling words so fractions (3/7, 1/7, auroc) distinguish 6 vs 7 decimals.
    inside = ["Alpha", "b", "c", "d", "e", "f", "g"]
    outside = ["s1", "s2", "s3", "s4", "s5", "s6", "s7"]
    scale = 2.0
    line = specificity.ACTIVATION_THRESHOLD * scale
    scores = {
        "Alpha": line,  # exact boundary: >= line, not > line
        "b": line + 0.5,
        "c": line + 0.6,
        "d": line * 0.75,  # strictly between ACTIVATION_THRESHOLD / scale and * scale
        "e": 0.0,
        "f": 0.0,
        "g": 0.0,
        "s1": line,  # exact boundary on siblings
        "s2": line * 0.75,
        "s3": 0.0,
        "s4": 0.0,
        "s5": 0.0,
        "s6": 0.0,
        "s7": 0.0,
    }
    calls = {}

    def fake_holdouts(lex, synset, skip, limit=None):
        calls["holdouts"] = (skip, limit)
        return inside

    def fake_siblings(lex, synset, skip, limit=None):
        calls["siblings"] = (skip, limit)
        return ["sib.n.01"], outside

    monkeypatch.setattr(specificity.wordnet, "holdouts", fake_holdouts)
    monkeypatch.setattr(specificity.wordnet, "sibling_words", fake_siblings)
    monkeypatch.setattr(
        specificity,
        "measure",
        lambda runner, unit, words: [WordStrength(word=w, strength=scores[w]) for w in words],
    )
    lex = SimpleNamespace(lemma=lambda s: "cat")
    got = specificity.specificity(None, None, lex, "cat.n.01", "proposer", scale, exclude=["Peak"])
    assert got is not None
    assert calls["holdouts"] == ({"peak"}, specificity.MAX_WORDS)
    assert calls["siblings"] == (
        {"peak"} | {w.lower() for w in inside},
        specificity.MAX_WORDS,
    )
    assert got.category_active == round(3 / 7, 6)
    assert got.siblings_active == round(1 / 7, 6)
    assert got.auroc == round(
        specificity.auroc([scores[w] for w in inside], [scores[w] for w in outside]), 6
    )

    # Exact MIN_WORDS boundary on both sides must not return None.
    monkeypatch.setattr(specificity.wordnet, "holdouts", lambda *a: inside[:5])
    monkeypatch.setattr(
        specificity.wordnet, "sibling_words", lambda *a: (["sib.n.01"], outside[:5])
    )
    assert specificity.specificity(None, None, lex, "cat.n.01", "proposer", scale) is not None
