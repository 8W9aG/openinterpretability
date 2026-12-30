"""Tests for held-out ARC ranking and paired comparisons."""

from types import SimpleNamespace

import pytest
import torch

from scripts.arc_anneal import transfer as t


def test_score_components():
    """The first score, body and stop belong to the same option."""
    d = dict(
        events=torch.tensor(
            [[0, 0, 0, 0, 0], [2, 3, 5, 6, 7], [0] * 5, [0, 0, 0, 1, 1], [0, 0, 1, 0, 1]]
        ),
        values=torch.tensor([-2.0, -3.0, -1.0, -4.0, -2.0]),
        right=torch.tensor([0]),
    )
    assert t.components(d).tolist() == [
        [[-5.0, -2.5, -2.0, -1.0, 2.0], [-4.0, -4.0, -4.0, -2.0, 1.0]]
    ]
    x, mask = t.features(d, d)
    assert mask.all() and not x[..., 9:].any()


def test_fit_masks_padding_and_respects_option_order():
    """Padding never wins and permutation changes the index with the option."""
    x = torch.tensor([[[-1.0], [-3.0], [0.0]], [[-4.0], [-1.0], [-2.0]]], dtype=torch.double)
    mask = x[..., 0] != 0
    y = torch.tensor([0, 1])
    w = t.fit(x, mask, y)
    assert t.predict(x, mask, w).tolist() == [0, 1]
    assert t.predict(x.flip(1), mask.flip(1), w).tolist() == [2, 1]


def test_paired_requires_all_controls():
    """Ties and an equally good blind model both prevent a pass."""
    yes = torch.ones(6, dtype=torch.bool)
    no = ~yes
    assert t.paired(yes, no) == dict(gained=6, lost=0, p=0.03125)
    assert t.paired(yes, yes)["p"] == 1
    choices = dict(full=yes, blind=yes, base=no, swapped=no)
    assert not t.summarize(choices, yes, {})["passed"]
    choices["blind"] = no
    assert t.summarize(choices, yes, {})["passed"]


def test_overlap_and_bad_inputs(tmp_path):
    """Reject punctuation duplicates, corrupt datasets and empty options.

    Args:
        tmp_path: Temporary input directory.
    """
    assert t.normalized(SimpleNamespace(context="Hot? ICE")) == "hotice"
    bad = tmp_path / "bad"
    bad.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Unexpected ARC"):
        t.questions("test", bad)
    with pytest.raises(ValueError, match="nonempty"):
        t.answer(None, "Stem", ["yes", ""], {})


def test_reversed_inputs_change_the_answer():
    """A constant answer gets at most one member of every pair."""
    from scripts.arc_anneal.reversal import pairs

    rows = pairs()
    assert len(rows) == 24
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        assert a.options == b.options
        assert a.context != b.context and a.right != b.right
    assert sum(q.right for q in rows[::2]) == 6


def test_estimate_infers_a_new_exponent():
    """A division simulator reverses the second coefficient."""
    from scripts.arc_anneal.physics import estimate

    observations = [(x**2 / y, x, y) for x in (1, 2, 4) for y in (1, 2, 4)]
    assert estimate(observations) == pytest.approx((1, -2, 1))
    with pytest.raises(ValueError, match="positive"):
        estimate([(0, 1, 1)])
    with pytest.raises(ValueError, match="independently"):
        estimate([(1, 1, 1)] * 4)


def test_direction_and_abstention():
    """Use a fitted relation only for two supported choices."""
    from scripts.arc_anneal.physics import choose, direction, learn
    from scripts.arc_anneal.physics_testbed import assisted, fresh
    from scripts.arc_anneal.reversal import pairs

    fitted = learn()
    for rows in (pairs(), fresh()):
        out, count = assisted(rows, torch.zeros(len(rows), dtype=torch.long), fitted)
        assert count == 24
        assert out.tolist() == [q.right for q in rows]
    stem = "At constant mass, if volume increases, what happens to density?"
    assert choose(stem, ["decreases", "increases"], fitted) == 0
    assert choose(stem, ["yes", "no"], fitted) is None
    assert direction(stem.replace("volume", "temperature"), fitted) is None
    row = SimpleNamespace(context="Why?", options=("increases", "decreases"))
    out, count = assisted([row], torch.tensor([1]), fitted)
    assert not count and out.tolist() == [1]
