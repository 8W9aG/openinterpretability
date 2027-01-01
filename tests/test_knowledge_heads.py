"""Check isolated query reads and leakage controls."""

import json

import pytest
import torch

from scripts.knowledge import heads as h
from tests.test_premise import Words, tiny


def test_switch():
    """Switch individual query heads even when memory is shared."""
    x = torch.arange(48).reshape(4, 3, 4).float()
    q = h.query(None, None, x)
    assert torch.equal(q[:3], x[:3])
    assert torch.equal(q[3], x[2])
    y = h.memory(torch.tensor([[True], [True], [False]]), torch.tensor([[False], [True], [False]]))(
        None, None, x
    )
    assert torch.equal(y[2, :2], x[0, :2])
    assert torch.equal(y[3, 1], x[1, 1])
    assert torch.equal(y[3, 0], x[0, 0])
    assert torch.equal(y[3, 2], x[2, 2])
    (z,) = h.mix(torch.tensor([0.0, 1.0]))(None, (x,))
    assert torch.equal(z[2, :, :2], x[2, :, :2])
    assert torch.equal(z[2, :, 2:], x[3, :, 2:])


def test_choice():
    """One lost control excludes a better transfer and ties prefer fewer heads."""
    yes = dict(old=True, new=False, top=0)
    no = dict(old=False, new=True, top=1)
    empty = dict(own=[[yes] * 3], away=[[yes] * 3])
    good = dict(own=[[no] * 3], away=[[yes] * 3])
    bad = dict(own=[[no] * 3], away=[[yes, no, yes]])
    assert h.counts(empty, bad) == (1, 0, 1, 1)
    assert h.choose({0: empty, 1: bad}) == 0
    assert h.choose({0: empty, 1: bad, 4: good, 2: good}) == 2
    mask = h.select(torch.tensor([[0.0, 2.0], [3.0, 1.0]]), 2)
    assert mask.tolist() == [[0.0, 1.0], [1.0, 0.0]]
    for name, plan in h.controls(mask).items():
        if name.startswith("random"):
            assert torch.equal(plan.sum(1), mask.sum(1))


def test_run(tmp_path, monkeypatch):
    """Match the previous all-head intervention and replay the clean run."""
    m, t = tiny(), Words()
    monkeypatch.setattr(h.p, "ROOT", tmp_path)
    monkeypatch.setattr(h.p, "PAIRS", "\n".join(h.p.PAIRS.strip().splitlines()[:2]))
    monkeypatch.setattr(h, "CITIES", h.CITIES[:4])
    monkeypatch.setattr(h.p, "load", lambda *_: (m, t))
    h.main()
    data = json.loads((tmp_path / "premise-heads-fresh.json").read_text())
    assert len(data["plans"]) == 9
    assert data["rows"][0][0] == "Toulouse"
    for result in data["results"]:
        assert result["before"] == result["after"]
        for plan, ref in [("none", "before"), ("all", "reference")]:
            for row, want in zip(result["trials"][plan]["own"], result[ref], strict=True):
                assert [q["gap"] for q in row] == pytest.approx(
                    [q["b"] - q["a"] for q in want], abs=1e-5
                )
    assert all(not x._forward_hooks and not x._forward_pre_hooks for x in m.modules())


def test_guardrails(monkeypatch):
    """Refuse nonfinite gradients or logits and misaligned inputs."""
    m, t = tiny(), Words()
    batch = h.examples(t, h.p.panel(0)[:2], 1, False)
    monkeypatch.setattr(
        h,
        "forward",
        lambda _, part, gates: gates.sum() * torch.full((len(part[0]), 512), torch.nan),
    )
    with pytest.raises(ValueError, match="gradients"):
        h.rank(m, t, [batch, batch])
    with pytest.raises(ValueError, match="logits"):
        h.evaluate(m, t, [batch, batch], torch.ones(2, 2))
    monkeypatch.setattr(
        h.r, "inputs", lambda t, rows, arm, f: ([], [], torch.tensor(arm == "swap"), None)
    )
    with pytest.raises(ValueError, match="Unaligned"):
        h.examples(t, [], 1, False)


def test_individual_pruning():
    """Discard the harmful head while retaining a productive set."""
    scores = torch.arange(16.0).view(4, 4)
    chosen, ok = h.prune(scores, lambda mask: (int(mask[0, 0]), -int(mask.sum()), 0))
    assert ok and chosen.sum() == 15 and not chosen[0, 0]
    fallback, ok = h.prune(scores, lambda mask: (1, -3, 0))
    assert not ok and fallback.sum() == 16
