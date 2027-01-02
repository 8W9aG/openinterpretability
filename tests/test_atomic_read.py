"""Check disjoint training, mixed request routing and rollback."""

import json

import pytest
import torch

from scripts.knowledge import atomic_eval as e
from scripts.knowledge import atomic_read as a
from tests.test_premise import Words, tiny


def test_split():
    """Exercise each training element and question without using test facts."""
    test = a.r.PAIRS["element"] + a.FRESH
    assert {x.lower() for x, _ in test}.isdisjoint(x.lower() for x, _ in a.TRAIN)
    assert {y for _, y in test}.isdisjoint(y for _, y in a.TRAIN)
    pairs = set()
    for step in range(48):
        for person, shown, old, new, _, tasks in a.examples(step):
            assert old != new and person == shown
            assert dict(a.TRAIN)[new] == tasks[0][1]
            pairs.add((new, tasks[0][0]))
    assert len(pairs) == 36


def test_order():
    """Request text alone selects the appropriate matrix in a shuffled batch."""
    geo, atomic = torch.eye(2), torch.ones(2, 2)
    records, batch = e.mixed(Words(), a.FRESH, a.r.PAIRS["country"], 0)
    routes, overrides, gains = e.policy(records, geo, atomic)
    assert len(batch[0]) == 20
    assert routes[1, :6].tolist() == [False, True] * 3
    assert routes[1, 10:16].tolist() == [False, True] * 3
    assert not routes[0, 19] and overrides[0, 11]
    assert torch.equal(gains[:, 1, 0], geo)
    assert torch.equal(gains[:, 11, 0], atomic)
    swapped = e.policy(records[2:] + records[:2], geo, atomic)
    assert torch.equal(swapped[2], gains.roll(10, 1))


def test_training_error(monkeypatch):
    """Stop before saving invalid gains."""
    monkeypatch.setattr(
        a.r.e.s.h, "forward", lambda _m, _b, g: g.sum() * torch.full((6, 512), torch.nan)
    )
    with pytest.raises(ValueError, match="Nonfinite atomic gradient"):
        a.fit(tiny(), Words(), torch.eye(2), steps=1)


def test_run(tmp_path, monkeypatch):
    """Verify mixed batches retain the previous geography path and shared direct answers."""
    model, tok = tiny(), Words()
    monkeypatch.setattr(a.r.p, "ROOT", tmp_path)
    monkeypatch.setattr(a.r.p, "load", lambda *_: (model, tok))
    monkeypatch.setattr(a.r, "PAIRS", {key: pairs[:2] for key, pairs in a.r.PAIRS.items()})
    monkeypatch.setattr(a, "FRESH", a.FRESH[:2])
    a.r.p.write("heads-search", dict(selected=[[0, 1]]))
    a.r.p.write("relation-dev", dict(rule=dict(layer=0, cutoff=-3)))
    a.r.p.write("varied-fit", dict(gains=[[0.0, 2.0], [0.0, 0.0]]))
    fit = a.fit
    monkeypatch.setattr(a, "fit", lambda *args: fit(*args, steps=1))
    a.main()
    trained = json.loads((tmp_path / "premise-atomic-fit.json").read_text())
    assert trained["gains"] == [[0, 3], [0, 0]]
    assert len(trained["trace"]) == 1
    e.main()
    for key in ("replay", "fresh"):
        data = json.loads((tmp_path / f"premise-atomic-{key}.json").read_text())
        assert data["clean"] == data["rollback"]
        assert len(data["separate"]["rows"]) == 40
        assert data["separate"]["rows"] == data["shared"]["rows"]
        for i in (0, 20):
            assert data["frozen"]["rows"][i : i + 10] == data["separate"]["rows"][i : i + 10]
            assert data["separate"]["active"][i + 10 : i + 16] == [True] * 6
            assert not any(data["separate"]["active"][i + 18 : i + 20])
    e.main(True)
    extra = json.loads((tmp_path / "premise-atomic-wording-replay.json").read_text())
    assert extra["records"][2][-1][1][0] == e.REPHRASED[0][1]
    assert extra["records"][0][-1][1][0] == a.r.forms("country")[0][1]


def test_saved():
    """Check the main claims against individual predictions and controls."""
    for key, wins, geography in (("replay", 24, 21), ("fresh", 11, 11)):
        data = json.loads((a.r.p.ROOT / f"premise-atomic-{key}.json").read_text())
        assert data["clean"] == data["rollback"]
        rows = data["separate"]["rows"]
        geo = number = joint = 0
        for i in range(0, len(rows), 20):
            assert rows[i : i + 10] == data["frozen"]["rows"][i : i + 10]
            for j in (0, 2, 4):
                geo += rows[i + j]["hit"] and rows[i + j + 1]["hit"]
                number += rows[i + j + 11]["hit"]
                joint += rows[i + j + 10]["hit"] and rows[i + j + 11]["hit"]
            for j in (6, 7, 8, 9, 16, 17, 18, 19):
                assert rows[i + j]["top"] == data["clean"][i + j]["top"]
        assert (joint, geo, number) == (wins, geography, 3 * len(rows) // 20)
