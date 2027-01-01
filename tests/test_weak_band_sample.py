"""The scan samples weak-band windows from across the corpus (#9072)."""

from __future__ import annotations

from openinterpretability.core.analysis.examples import WEAK_BAND_TOP, WEAK_SAMPLE
from openinterpretability.core.schemas import ReviewPolicy
from openinterpretability.harness.scanning.scan import Piece, TopExamples
from openinterpretability.harness.scanning.weak_band import (
    WEAK_AFTER,
    WEAK_BEFORE,
    weak_band_sample,
)
from tests.conftest import FakeTokenizer

LINE = ReviewPolicy().activation_threshold
SCALE = 10.0
TOK = FakeTokenizer()


def _weak(fraction_of_band: float) -> float:
    """A strength inside the weak band: 0 is the line and 1 the band's top."""
    low, high = LINE * SCALE, WEAK_BAND_TOP * SCALE
    return low + fraction_of_band * (high - low)


def _top(*rows: tuple[Piece, list[float]], skip_first: bool = False) -> tuple[TopExamples, list]:
    """A TopExamples over ``rows``, with its strongest example taken as by settle."""
    top = TopExamples()
    for piece, values in rows:
        top.add(piece, [1 + i % 20 for i in range(len(values))], values)
    return top, top.top(TOK, 1, skip_first=skip_first)


def test_only_windows_whose_peak_is_in_the_band_are_sampled():
    on_line, under, at_top = LINE * SCALE, LINE * SCALE - 1e-6, WEAK_BAND_TOP * SCALE
    top, examples = _top(
        (Piece(0, 0, 1, "a"), [0.0, SCALE]),
        (Piece(1, 0, 1, "b"), [0.0, on_line]),
        (Piece(2, 0, 1, "c"), [under, 0.0]),
        (Piece(3, 0, 1, "d"), [at_top, 0.0]),
        (Piece(4, 0, 1, "e"), [_weak(0.5), 0.0]),
    )
    sample = weak_band_sample(top, TOK, examples)
    assert [ex.max_activation for ex in sample] == [_weak(0.5), on_line]  # strongest first
    assert [ex.max_token_index for ex in sample] == [0, 1]


def test_a_window_that_overlaps_a_top_example_or_an_earlier_sample_is_not_taken():
    top, examples = _top(
        (Piece(0, 0, 4, "a"), [0.0, SCALE]),
        (Piece(0, 2, 6, "a"), [_weak(0.5), 0.0]),  # overlaps the top example
        (Piece(1, 0, 4, "b"), [_weak(0.4), 0.0]),
        (Piece(1, 2, 6, "b"), [_weak(0.3), 0.0]),  # overlaps the window before it
    )
    sample = weak_band_sample(top, TOK, examples)
    assert len(sample) == 1
    assert sample[0].max_activation in (_weak(0.4), _weak(0.3))


def test_the_sample_is_seeded_and_holds_at_most_n_windows():
    rows = [(Piece(d, 0, 1, "x"), [_weak(d / 40), 0.0]) for d in range(1, 31)]
    top, examples = _top((Piece(0, 0, 1, "t"), [SCALE]), *rows)
    first = weak_band_sample(top, TOK, examples)
    assert len(first) == WEAK_SAMPLE
    assert first == weak_band_sample(top, TOK, examples)
    other = weak_band_sample(top, TOK, examples, seed=1)
    assert {ex.max_activation for ex in first} != {ex.max_activation for ex in other}
    assert len(weak_band_sample(top, TOK, examples, n=2)) == 2


def test_each_sample_is_cut_to_its_peak():
    values = [0.0] * 100
    values[50] = _weak(0.5)
    top, examples = _top((Piece(0, 0, 1, "t"), [SCALE]), (Piece(1, 0, 1, "x"), values))
    (ex,) = weak_band_sample(top, TOK, examples)
    ids = [1 + i % 20 for i in range(100)][50 - WEAK_BEFORE : 51 + WEAK_AFTER]
    assert ex.text == TOK.decode(ids)
    assert ex.tokens == [TOK.decode([i]) for i in ids]
    assert len(ex.activations) == WEAK_BEFORE + 1 + WEAK_AFTER
    assert ex.max_token_index == WEAK_BEFORE
    assert ex.activations[WEAK_BEFORE] == round(_weak(0.5), 5)


def test_a_first_token_floor_leaves_out_first_tokens():
    top, examples = _top(
        (Piece(0, 0, 1, "t"), [0.0, SCALE]),
        (Piece(1, 0, 1, "a"), [_weak(0.5), 0.0]),  # in the band only at its first token
        (Piece(2, 0, 1, "b"), [SCALE * 2, _weak(0.2)]),  # in the band after its first token
        (Piece(3, 0, 1, "c"), [_weak(0.9)]),  # no token after its first
        skip_first=True,
    )
    sample = weak_band_sample(top, TOK, examples, skip_first=True)
    assert [(ex.max_activation, ex.max_token_index) for ex in sample] == [(_weak(0.2), 1)]


def test_a_unit_that_never_fires_has_no_sample():
    top, examples = _top((Piece(0, 0, 1, "t"), [0.0]))
    assert weak_band_sample(top, TOK, examples) == []
    assert weak_band_sample(top, TOK, []) == []
