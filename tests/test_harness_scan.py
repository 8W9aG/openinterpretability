import pytest
import torch

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.harness.scanning import scan
from openinterpretability.harness.scanning.scan import (
    Batch,
    Piece,
    TopExamples,
    batches,
    cut_pieces,
    default_stride,
    scan_neuron,
    top_activating_examples,
)
from tests.conftest import FakeTokenizer


def test_an_empty_document_gives_no_windows():
    pieces = list(cut_pieces(FakeTokenizer(), ["", "abc"], window_tokens=2, stride=1))
    assert [(p.doc, p.start, p.end) for p in pieces] == [(1, 0, 2), (1, 1, 3)]
    assert [p.fresh for p in pieces] == [None, 1]


def test_no_pieces_give_no_batches(toy_runner):
    assert list(batches(toy_runner, [])) == []


def test_a_piece_with_no_strengths_is_not_a_candidate():
    top = TopExamples()
    top.add(Piece(0, 0, 1, ""), [], [])
    top.add(Piece(1, 0, 1, "a"), [3], [0.5])
    assert [piece.doc for piece, _, _ in top.candidates] == [1]


def test_scan_neuron_needs_a_tokenizer(toy_model):
    with pytest.raises(ValueError, match="requires a tokenizer"):
        scan_neuron(NeuronHookRunner(toy_model), ["abc"], 1, 0, "positive")


def test_default_stride_top_examples_update_and_top_activating_examples(monkeypatch):
    # default_stride halves window_tokens with integer floor division and minimum 1.
    assert default_stride(1) == 1
    s5 = default_stride(5)
    assert s5 == 2 and type(s5) is int
    assert default_stride(6) == 3

    # TopExamples.update forwards masked ids and strengths per piece.
    p0, p1 = Piece(0, 0, 2, "ab"), Piece(1, 0, 1, "c")
    ids = torch.tensor([[10, 11, 0], [20, 0, 0]])
    mask = torch.tensor([[True, True, False], [True, False, False]])
    batch = Batch(pieces=[p0, p1], encoded={}, ids=ids, mask=mask, counted=mask, positions=ids)
    strengths = torch.tensor([[0.25, 0.75, 9.0], [0.5, 8.0, 7.0]])
    top = TopExamples()
    top.update(batch, strengths)
    assert top.candidates == [
        (p0, [10, 11], [0.25, 0.75]),
        (p1, [20], [0.5]),
    ]

    # top_activating_examples forwards pole, default k=20, explicit k, and batch_tokens.
    seen = []

    def fake_scan(runner, texts, layer, neuron_idx, pole, *, k, batch_tokens):
        seen.append((runner, texts, layer, neuron_idx, pole, k, batch_tokens))
        return type("R", (), {"examples": ["ex"], "values": [1.0]})()

    monkeypatch.setattr(scan, "scan_neuron", fake_scan)
    assert top_activating_examples("r", ["t"], 1, 2, "negative") == (["ex"], [1.0])
    assert top_activating_examples("r", ["t"], 1, 2, "positive", k=7, batch_tokens=128) == (
        ["ex"],
        [1.0],
    )
    assert seen == [
        ("r", ["t"], 1, 2, "negative", 20, scan.BATCH_TOKENS),
        ("r", ["t"], 1, 2, "positive", 7, 128),
    ]


def test_chunk_rows_rejects_mismatched_pieces_and_lengths():
    import pytest

    z = torch.zeros(2, dtype=torch.long)
    bad = scan.Chunk([Piece(0, 0, 2, "ab")], [1, 1], z, z, z.bool(), torch.zeros(2, 1))
    with pytest.raises(ValueError):
        list(bad.rows())


def test_adjacent_pieces_do_not_overlap():
    left = Piece(0, 0, 4, "abcd")
    right = Piece(0, 4, 8, "efgh")
    assert not left.overlaps(right)
    assert not right.overlaps(left)
