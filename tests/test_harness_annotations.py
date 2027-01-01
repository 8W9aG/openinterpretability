"""Token labels and the label confound (harness/annotations.py)."""

import torch

from openinterpretability.core.analysis.confounds import NO_MATCH
from openinterpretability.harness.scanning.annotations import (
    LabelAccumulator,
    MatchTagger,
    Span,
    TokenLabels,
    activation_bins,
)
from openinterpretability.harness.scanning.scan import Piece
from tests.test_annotations import CharTokenizer, WordTagger


def test_a_match_that_ends_the_text_leaves_no_gap_after_it():
    tagger = MatchTagger("digits", lambda text: [(3, 5, "digit")])
    assert tagger.spans(0, "ab 12") == [Span(3, 5, "digit"), Span(0, 3, NO_MATCH)]


def test_a_piece_that_starts_past_the_documents_tokens_is_unlabelled():
    labels = TokenLabels(CharTokenizer(), ["ab cd"], [WordTagger()])
    piece = Piece(0, 9, 11, "ab")  # the document has only 5 tokens
    assert labels.of(piece, torch.tensor([0, 1]))["word"].tolist() == [-1, -1]


def test_no_labelled_tokens_give_an_empty_confound():
    confound = LabelAccumulator().finalize(["en", "de"], line=1.0)
    assert confound.r2 == 0.0 and confound.mutual_information_bits == 0.0
    assert (confound.labelled_tokens, confound.unlabelled_tokens, confound.levels) == (0, 0, [])


def test_with_no_positive_strength_every_value_is_in_bin_zero():
    assert activation_bins(torch.tensor([0.0, -1.0, 0.0])).tolist() == [0, 0, 0]


def test_document_labels_none_align_edges_bins_and_entropy():
    import math

    import pytest

    from openinterpretability.harness.scanning.annotations import DocumentLabels, _entropy, align

    assert DocumentLabels("lang", [None]).spans(0, "hello") == []

    # 1-char overlap on last span and zero-overlap adjacent to span 0.
    spans = [Span(0, 2, "a"), Span(2, 3, "b")]
    assert align([(2, 3), (3, 5)], spans) == ["b", None]
    # Tie goes to earlier span in the input order.
    assert align([(0, 2)], [Span(0, 2, "first"), Span(0, 2, "second")]) == ["first"]

    # bucketize right=True places a value equal to an edge into the upper bin.
    assert activation_bins(torch.tensor([1.0, 2.0, 3.0]), bins=2).tolist() == [1, 2, 2]

    # Miller-Madow entropy keeps count == 1 and applies (k - 1) / (2 * total).
    expected = -(0.25 * math.log(0.25) + 0.75 * math.log(0.75)) + 1 / 8
    assert _entropy(torch.tensor([0.0, 1.0, 3.0]), 4) == pytest.approx(expected)


def test_token_labels_shift_and_offsets_require_flag():
    def strict_tok(text, **kwargs):
        assert kwargs.get("return_offsets_mapping") is True
        return {"offset_mapping": [(i, i + 1) for i in range(len(text))]}

    labels = TokenLabels(strict_tok, ["ab cd"], [WordTagger()])
    assert labels._offsets("ab") == [(0, 1), (1, 2)]
    assert labels._shift(Piece(0, 0, 2, "zz"), "ab cd") is None
    assert labels._shift(Piece(0, 1, 3, "b "), "ab cd") == 1
    assert labels._shift(Piece(0, 5, 7, "ab"), "ab cd") is None

    # Empty ids still return a long tensor.
    empty = labels.of(Piece(0, 0, 0, ""), torch.zeros(0, dtype=torch.long))["word"]
    assert empty.dtype is torch.long and empty.numel() == 0

    # Fast document-label shortcut requires exactly one full-text span starting at 0.
    class MultiSpan:
        name = "m"

        def spans(self, doc, text):
            return (
                [Span(2, len(text), "tail"), Span(0, 2, "head")]
                if doc == 0
                else [Span(0, 2, "head")]
            )

    tl = TokenLabels(CharTokenizer(), ["abcd", "abcd"], [MultiSpan()])
    ids = torch.tensor([0, 97, 98, 99, 100])
    # Doc 0 has 2 spans where span 0 ends at len(text); doc 1 has 1 partial span.
    p0 = tl.of(Piece(0, 0, 4, "abcd"), ids)["m"]
    p1 = tl.of(Piece(1, 0, 4, "abcd"), ids)["m"]
    assert tl.names["m"][p0[1]] == "head" and tl.names["m"][p0[3]] == "tail"
    assert p1[3] == -1 and p1[4] == -1


def test_r2_and_label_accumulator_finalize_boundaries():
    import pytest

    from openinterpretability.harness.scanning.annotations import _r2, mutual_information

    # Fractional R^2 with unseen label (n=0), singleton label (n=1), and multi-token label (n=3).
    values = torch.tensor([1.0, 1.0, 2.0, 3.0], dtype=torch.float64)
    n = torch.tensor([0.0, 1.0, 3.0], dtype=torch.float64)
    s = torch.tensor([0.0, 1.0, 6.0], dtype=torch.float64)
    assert _r2(values, n, s) == pytest.approx(3 / 11)

    # Constant values (total == 0), tiny variance (< 1), exact 1e-12 boundary, and >1 clamp.
    assert _r2(torch.tensor([2.0, 2.0]), torch.tensor([2.0]), torch.tensor([4.0])) == 0.0
    assert _r2(
        torch.tensor([0.0, 0.5]), torch.tensor([1.0, 1.0]), torch.tensor([0.0, 0.5])
    ) == pytest.approx(1.0)
    tiny = torch.tensor([0.0, 1e-6, 0.0, 1e-6], dtype=torch.float64)
    assert _r2(tiny, torch.tensor([2.0, 2.0]), torch.tensor([0.0, 2e-6])) == 0.0
    assert _r2(torch.tensor([0.0, 1.0]), torch.tensor([1.0, 1.0]), torch.tensor([0.0, 2.0])) == 1.0

    # Check descending order, zero-count skipping, line boundaries, and 6-decimal rounding.
    acc = LabelAccumulator()
    lbl = torch.tensor([1, 2, 2, 2])
    val = torch.tensor([2.0, 2.0, 3.0, 6.0], dtype=torch.float64)
    acc.update(lbl, val)
    c_zero = acc.finalize(["unused", "a", "b"], line=0.0)
    assert [lv.active for lv in c_zero.levels] == [0, 0]

    c = acc.finalize(["unused", "a", "b"], line=2.0)
    assert [lv.label for lv in c.levels] == ["b", "a"]
    assert [lv.count for lv in c.levels] == [3, 1]
    assert [lv.active for lv in c.levels] == [3, 1]
    assert c.levels[0].mean_strength == round(11 / 3, 6)
    want_r2 = _r2(
        val,
        torch.tensor([0.0, 1.0, 3.0], dtype=torch.float64),
        torch.tensor([0.0, 2.0, 11.0], dtype=torch.float64),
    )
    want_mi = mutual_information(val, lbl, 3)
    assert c.r2 == round(want_r2, 6) and round(want_r2, 6) != round(want_r2, 7)
    assert c.mutual_information_bits == round(want_mi, 6) and round(want_mi, 6) != round(want_mi, 7)

    # Only label 0 exceeds line -> active bincount still covers label 1 through minlength=size.
    acc2 = LabelAccumulator()
    acc2.update(torch.tensor([0, 1]), torch.tensor([5.0, 0.5]))
    c2 = acc2.finalize(["a", "b"], line=2.0)
    assert {lv.label: lv.active for lv in c2.levels} == {"a": 1, "b": 0}
