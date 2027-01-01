"""Test the gated final-token country read."""

import json

import torch

from scripts.knowledge import final_read as f
from tests.test_premise import Words, tiny


def test_switches():
    """Check real ends, padding, unselected heads and a closed gate."""
    inputs = [[2, 3], [3, 4, 5], [5]]
    active = torch.tensor([True, True, False])
    mask = torch.tensor([[0, 1]])
    result = f.weights(inputs, active, mask, 2.5, 1)
    assert not result[..., 0].any()
    assert result[0, :, :, 1].tolist() == [[1, 2.5, 0], [1, 1, 2.5], [0, 0, 0]]
    assert f.weights(inputs, active, mask, 1, 1).equal(f.w.switches(inputs, active, mask, "all"))
    assert f.weights(inputs, active, mask, 1, 0).equal(f.w.switches(inputs, active, mask, "last"))


def test_choice():
    """Prefer gains retaining all baseline wins, breaking ties toward smaller gains."""
    yes, no = {"new": True}, {"new": False}
    base = [yes, yes, yes, no, no, no, no, no]
    more = [yes] * 4 + [no] * 4
    lost = [no, no] + [yes] * 6
    assert f.choose({1: base, 2.5: more, 3: lost, 2: more}) == 2
    assert f.choose({1: base, 2: base}) == 1


def test_country_controls():
    """Each country gets a new partner, and rotation changes only the donor."""
    rows = f.targets(f.fresh())
    old = f.targets(f.w.fresh())
    assert len({r[0] for r in rows}) == 24
    assert not {r[0] for r in rows} & {r[0] for r in old}
    for row, prior, bad in zip(rows, old, f.rotate(rows), strict=True):
        assert row[2] == prior[2]
        assert row[3] != prior[3] and len({row[2], row[3], bad[3]}) == 3
        assert row[:3] + row[4:] == bad[:3] + bad[4:]


def test_roundtrip(tmp_path, monkeypatch):
    """Compare the unmodified label controls and check hook cleanup on a real decoder."""
    m, t = tiny(), Words()
    monkeypatch.setattr(f.p, "ROOT", tmp_path)
    monkeypatch.setattr(f.p, "load", lambda *_: (m, t))
    monkeypatch.setattr(f.p, "PAIRS", "\n".join(f.p.PAIRS.strip().splitlines()[:2]))
    for module in (f, f.g, f.w):
        monkeypatch.setattr(module, "CITIES", module.CITIES[:4])
    f.p.write("heads-search", dict(selected=[[0, 1]]))
    f.p.write("relation-dev", dict(rule=dict(layer=0, cutoff=-3)))
    f.main()
    dev = json.loads((tmp_path / "premise-read-dev.json").read_text())
    assert len(dev["trials"]) == len(f.GAINS)
    for key in ("replay", "fresh"):
        result = json.loads((tmp_path / f"premise-read-{key}.json").read_text())
        assert result["gain"] == dev["gain"]
        assert result["clean"] == result["rollback"]
        assert result["active"] == ([True] * 6 + [False] * 2) * 4
        for i in range(4):
            assert (
                result["clean"][8 * i + 6 : 8 * i + 8] == result["amplified"][8 * i + 6 : 8 * i + 8]
            )
        assert len(result["wrong"]) == len(result["reference"]) == len(result["last"]) == 8


def test_split_choice():
    """Prefer the smallest intervention preserving existing joint wins."""
    yes, no = {"new": True}, {"new": False}
    rows = [
        dict(setting=[16, 3, 3], answers=[yes, no, no, no]),
        dict(setting=[15, 4, 1], answers=[yes, yes, no, no]),
        dict(setting=[13, 3, 1], answers=[yes, yes, no, no]),
        dict(setting=[15, 3, 1], answers=[no, yes, yes, yes]),
    ]
    assert f.best(rows, [yes] * 4) == (13, 3, 1)
    assert f.best(rows, [yes, no, no, no]) == (16, 3, 3)
