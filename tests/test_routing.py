"""Check attention edge restrictions and projection clamps."""

import json

import pytest
import torch

from scripts.knowledge import routing as r
from tests.test_premise import Words, tiny


def test_masks():
    """Partition only cross-boundary edges, even with unequal lengths."""
    bank = r.masks(torch.tensor([2, 1]), torch.tensor([3, 2]), 5, "cpu")
    assert torch.equal(bank["full"][0, 0].isfinite(), torch.ones(5, 5).tril().bool())
    for row, (start, end) in enumerate([(2, 3), (1, 2)]):
        for i in range(5):
            for j in range(5):
                cross = j < start <= i
                for key, allowed in [("stem", i <= end), ("question", i > end), ("none", False)]:
                    assert bool(bank[key][row, 0, i, j].isfinite()) == (
                        j <= i and (not cross or allowed)
                    )
    assert r.schedule(16, 2) == ["none"] * 8 + ["full"] * 4 + ["none"] * 4


def test_splice():
    """Keep donor and query positions intact."""
    out = torch.arange(18).view(6, 3, 1)
    expected = out.clone()
    expected[4, :1] = out[2, :1]
    expected[5, :2] = out[3, :2]
    r.splice(torch.tensor([1, 2]), "full", torch.tensor([0, 1]))(None, None, out)
    assert torch.equal(out, expected)


def test_protocol(monkeypatch, tmp_path):
    """Exercise both evaluation stages with real attention."""
    model = tiny()
    monkeypatch.setattr(r.p, "ROOT", tmp_path)
    monkeypatch.setattr(r.p, "PAIRS", "\n".join(r.p.PAIRS.strip().splitlines()[:2]))
    monkeypatch.setattr(r.p, "load", lambda *_: (model, Words()))
    r.main()
    for key in (r.p.L, r.p.Q):
        data = json.loads((tmp_path / f"premise-routing-{key.split('/')[-1]}.json").read_text())
        for trial in data["validation"]:
            assert trial["rollback"] == trial["original"]["swap"]
            for src, dst in [
                (trial["all"], trial["original"]["swap"]),
                (trial["clean"], trial["original"]["true"]),
                (trial["true"]["none"], trial["swap"]["none"]),
            ]:
                for a, b in zip(src, dst, strict=True):
                    assert [x["a"] for x in a] == pytest.approx([x["a"] for x in b], abs=1e-5)
    assert all(not x._forward_hooks and not x._forward_pre_hooks for x in model.modules())


def test_alignment(monkeypatch):
    """Refuse mismatched query or premise boundaries."""
    monkeypatch.setattr(r.p, "prepare", lambda t, rows, arm, f: ([[int(arm == "bare")]], [], None))
    with pytest.raises(ValueError, match="stem"):
        r.inputs(None, [], "swap", 0)
    monkeypatch.setattr(
        r, "inputs", lambda t, rows, arm, f: ([], [], torch.tensor(arm == "swap"), None)
    )
    with pytest.raises(ValueError, match="lengths"):
        r.transfer(None, None, [], 0, [])


def test_country_split():
    """Select exactly the changed country or its complement within the assertion."""
    idx = r.differences([[1, 2, 3, 4]], [[1, 5, 3, 4]])
    for region, values in [("country", [0, 1, 0, 2]), ("rest", [1, 0, 1, 2])]:
        out = torch.arange(3).view(3, 1, 1).expand(-1, 4, -1).clone()
        r.splice(torch.tensor([3]), region, idx)(None, None, out)
        assert out[2, :, 0].tolist() == values
    with pytest.raises(ValueError):
        r.differences([[1, 2]], [[2, 3]])
