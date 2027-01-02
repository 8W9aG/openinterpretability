"""Check that a second read requires an open capital request and a country copy."""

import json

import torch

from scripts.knowledge import copy_read as c
from tests.test_premise import Words, tiny


def test_trigger():
    """Keep closed, unrelated and non-copy winners intact."""
    model, tok = tiny(), Words()
    assert c.correct(model, tok, [], [], []) == ([], [])
    prompts = [("Capital of that nation:", "France")] * 3 + [("Country:", "France")]
    rows = [dict(top=700, second=701, copy=i != 2) for i in range(4)]
    flags = [True, False, True, True]
    final, second = c.correct(model, tok, prompts, flags, rows)
    data = torch.tensor(c.p.tokenize(tok, ["The capital of France is"]))
    expected = int(model(data).logits[0, -1].argmax())
    assert final == [expected, 700, 700, 700]
    assert second == [701, 700, 700, 700]
    assert c.correct(model, tok, prompts, [False] * 4, rows) == ([700] * 4, [700] * 4)


def test_experiment(tmp_path, monkeypatch):
    """Run all conditions on one city with hooks and a deterministic open threshold."""
    model, tok = tiny(), Words()
    monkeypatch.setattr(c.p, "ROOT", tmp_path)
    monkeypatch.setattr(c.p, "load", lambda *_: (model, tok))
    monkeypatch.setattr(c.t, "DONORS", c.t.DONORS[:1])
    c.p.write("heads-search", dict(selected=[[0, 1]]))
    c.p.write("relation-dev", dict(rule=dict(layer=0, cutoff=-10)))
    c.main()
    cross = json.loads((tmp_path / "premise-copy-cross.json").read_text())
    assert len(cross) == 8
    assert all(len(case["rows"]) == 1 for case in cross.values())
    for j, tail in enumerate((c.t.FORMS["labels"][1],) * 2 + c.HELD):
        data = json.loads((tmp_path / f"premise-copy-{j}.json").read_text())
        assert data["records"][0][-1][1][0] == tail
        assert data["clean"] == data["rollback"]
        assert data["active"][-2:] == [False, False]
        assert len(data["gold"]) == 2
        assert data["rows"][0]["margin"] == 0
        assert "margin" not in data["rows"][4]
        assert data["final"][-2:] == [row["top"] for row in data["clean"][-2:]]


def test_saved_controls():
    """Check rollback, target preservation and aggregate transfer on the saved runs."""
    before = after = 0
    for j in range(6):
        data = json.loads((c.p.ROOT / f"premise-copy-{j}.json").read_text())
        assert data["clean"] == data["rollback"]
        assert len(data["rows"]) == len(data["final"]) == 128
        for i, (row, token) in enumerate(zip(data["rows"], data["final"], strict=True)):
            if i % 8 >= 2:
                assert token == data["clean"][i]["top"]
            if token != row["top"]:
                assert data["active"][i] and row["copy"] and i % 8 == 1
        joint = {
            i
            for i in range(16)
            if data["final"][8 * i : 8 * i + 2] == data["gold"][2 * i : 2 * i + 2]
        }
        original = c.f.hits(data["rows"], 8)
        assert original <= joint
        if j >= 2:
            before += len(original)
            after += len(joint)
    assert after > before
