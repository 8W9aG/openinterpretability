"""Check frozen gain routing and the vocabulary split."""

import json

import pytest
import torch

from scripts.knowledge import transfer_read as t
from tests.test_premise import Words, tiny


def test_cross():
    """Change only the donor and own targets when moving between vocabulary sets."""
    familiar = {word for row in t.p.panel(0) for word in row[1:]}
    unseen = {word for pair in t.DONORS for word in pair}
    assert len(unseen) == 32
    assert unseen.isdisjoint(familiar)
    for form in t.FORMS.values():
        known = t.panel(False, form)
        new = t.panel(True, form)
        for i, (a, b) in enumerate(zip(known, new, strict=True)):
            assert a[:3] == b[:3] and a[4] == b[4]
            assert a[3] in familiar and b[3] == t.DONORS[i // 2][0]
            assert tuple(x[0] for x in b[-1][:2]) == tuple(form)
            if i % 2:
                assert a[-1] == b[-1]
            else:
                assert tuple(x[2] for x in b[-1][:2]) == t.DONORS[i // 2]
                assert a[-1][2:] == b[-1][2:]


def test_head_order():
    """Reject a different set of heads even if the fit is available."""
    with pytest.raises(ValueError, match="Saved head order"):
        t.frozen(torch.eye(2))


def test_run(tmp_path, monkeypatch):
    """Exercise the full cross on one donor and force a closed classifier."""
    model = tiny()
    monkeypatch.setattr(t.p, "ROOT", tmp_path)
    monkeypatch.setattr(t.p, "load", lambda *_: (model, Words()))
    monkeypatch.setattr(t, "DONORS", t.DONORS[:1])
    t.p.write("heads-search", dict(selected=[[0, 1]]))
    t.p.write("relation-dev", dict(rule=dict(layer=0, cutoff=10)))
    t.p.write("read-fit", dict(heads=[[0, 1]], choice=1, trace=[{}, dict(values=[2.0])]))
    assert t.frozen(torch.tensor([[0, 1], [0, 0]])).tolist() == [2.0]
    t.main()
    files = list(tmp_path.glob("premise-transfer-*.json"))
    assert len(files) == 6
    for path in files:
        result = json.loads(path.read_text())
        assert not any(result["active"])
        assert result["clean"] == result["rollback"]
        assert result["original"] == result["fitted"]
        assert len(result["typed"]) == len(result["forced"]) == 2
        assert result["typed"] != result["forced"]


def test_saved_panels():
    """Recount joint wins, copied countries and protected changes from raw predictions."""
    copies = 0
    for group, counts in (("known", (13, 0, 15)), ("new", (15, 0, 14))):
        for name, wins in zip(t.FORMS, counts, strict=True):
            path = t.p.ROOT / f"premise-transfer-{group}-{name}.json"
            data = json.loads(path.read_text())
            assert data["clean"] == data["rollback"]
            assert len(t.f.hits(data["fitted"], 8)) == wins
            assert data["active"] == ([True, True] + [False] * 6) * 16
            for i, (a, b) in enumerate(zip(data["fitted"], data["clean"], strict=True)):
                if i % 8 >= 2:
                    assert a["top"] == b["top"]
            if name == "labels":
                assert not t.f.hits(data["forced"], 2)
                for answer, row in zip(data["fitted"][1::8], data["records"][::2], strict=True):
                    copies += answer["token"].strip() == row[3]
    assert copies == 31
