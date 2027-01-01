"""Ensure held-out labels cannot select gains or change other heads."""

import json

import pytest
import torch

from scripts.knowledge import read_fit as r
from tests.test_premise import Words, tiny


def test_selection():
    """Ignore lower-loss fits that lose an original success."""
    trace = [
        dict(hits=[2], loss=2),
        dict(hits=[1, 3, 4], loss=0.1),
        dict(hits=[2, 3], loss=1),
        dict(hits=[2, 4], loss=0.8),
    ]
    assert r.pick(trace) == 3
    m = r.matrix(torch.eye(2), torch.tensor([3.0, 4.0]))
    assert m[:, 0, 0, :].tolist() == [[3.0, 0.0], [0.0, 4.0]]


def test_holdout():
    """Never reuse an earlier city or target pair in the third panel."""
    assert not set(r.BLIND) & set(r.f.CITIES + r.w.CITIES + r.g.CITIES)
    new = r.f.targets(r.f.panel(r.BLIND, 15))
    for a, b, c in zip(new, r.f.targets(r.f.fresh()), r.f.targets(r.w.fresh()), strict=True):
        assert len({a[2], a[3], b[3], c[3]}) == 4


def test_study(monkeypatch, tmp_path):
    """Learn only the selected multipliers and retain the unmodified base model."""
    m, t = tiny(), Words()
    original = {k: v.clone() for k, v in m.state_dict().items()}
    monkeypatch.setattr(r.p, "ROOT", tmp_path)
    monkeypatch.setattr(r.p, "load", lambda *_: (m, t))
    monkeypatch.setattr(r.p, "PAIRS", "\n".join(r.p.PAIRS.strip().splitlines()[:2]))
    monkeypatch.setattr(r.g, "CITIES", r.g.CITIES[:4])
    monkeypatch.setattr(r, "BLIND", r.BLIND[:4])
    monkeypatch.setattr(r.f, "CITIES", r.f.CITIES[:4])
    monkeypatch.setattr(r.w, "CITIES", r.w.CITIES[:4])
    r.p.write("heads-search", dict(selected=[[0, 1]]))
    r.p.write("relation-dev", dict(rule=dict(layer=0, cutoff=-3)))
    r.main()
    record = json.loads((tmp_path / "premise-read-fit.json").read_text())
    assert record["heads"] == [[0, 1]]
    assert len(record["trace"]) == 25
    assert record["trace"][0]["values"] == [3.0]
    assert record["choice"] == r.pick(record["trace"])
    assert all(torch.equal(v, original[k]) for k, v in m.state_dict().items())
    data = json.loads((tmp_path / "premise-read-blind.json").read_text())
    assert data["clean"] == data["rollback"]
    assert data["fitted"][::8] == data["uniform"][::8]
    runs = json.loads((tmp_path / "premise-read-checks.json").read_text())
    assert len(runs["shuffles"]) == 5
    assert all(row["order"] == [0] for row in runs["shuffles"])
    assert data["fitted"][6:8] == data["clean"][6:8]


def test_bad_gradient(monkeypatch):
    """Refuse to continue optimisation after a nonfinite gradient."""
    m = tiny()
    monkeypatch.setattr(r.s.h, "forward", lambda _m, _b, g: g.sum() * torch.full((1, 2), torch.nan))
    with pytest.raises(ValueError, match="gradient"):
        r.observe(
            m,
            ([[1]],),
            torch.ones(1, dtype=torch.bool),
            torch.eye(2),
            torch.ones(2, requires_grad=True),
            torch.tensor([1]),
        )


def test_saved_comparisons():
    """Recalculate head assignment controls and unchanged winners from the raw runs."""
    d = json.loads((r.p.ROOT / "premise-read-blind.json").read_text())
    checks = json.loads((r.p.ROOT / "premise-read-checks.json").read_text())
    assert d["clean"] == d["rollback"]
    assert d["active"] == ([True, True] + [False] * 6) * 24
    for i, active in enumerate(d["active"]):
        if not active:
            assert d["clean"][i]["top"] == d["fitted"][i]["top"]
    joint = r.f.hits(d["fitted"], 8)
    assert r.f.hits(d["baseline"], 8) < joint
    assert len(joint) == 20 and len(r.f.hits(d["reference"], 2)) == 15
    assert not r.f.hits(d["wrong"], 2)
    for row in checks["shuffles"]:
        assert sorted(row["order"]) == list(range(15))
        assert len(r.f.hits(row["answers"], 2)) < len(joint)
