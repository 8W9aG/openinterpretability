"""Test the fixed split, classifier overrides and paired scoring."""

import json

import torch

from scripts.knowledge import joint_eval as a
from scripts.knowledge import joint_read as j
from tests.test_premise import Words, tiny


def test_split():
    """Keep each family balanced and all held-out forms unseen in the fit."""
    train, held = j.split()
    assert (train, held) == j.split()
    assert len(set(train + held)) == 24
    assert set(held).isdisjoint(j.r.TRAIN + a.e.c.HELD + a.e.FRESH)
    for family in j.FORMS:
        group = {"\n" + q for q in family}
        assert len(group.intersection(train)) == len(group.intersection(held)) == 3
    forms = j.r.TRAIN + train
    for start in (0, 54):
        rows = [row for step in range(start, start + 54) for row in j.r.examples(step, True, forms)]
        assert len({(row[0], row[-1][0][0]) for row in rows}) == 432
        assert {row[3] for row in rows}.isdisjoint(x for x, _ in a.e.t.DONORS)


def test_classify():
    """Make punctuation visible without overriding a subject mismatch or a veto."""
    tasks = [
        (q, None, None)
        for q in ("Capital?", "Capital letter:", "Capitalism", "Investment capital:")
    ]
    routes = j.classify([("Lyon", "LYON", tasks), ("Lyon", "Paris", tasks)])
    assert routes[0].tolist() == [True, True, False, True] * 2
    assert routes[1].tolist() == [True, True, False, True] + [False] * 4
    assert routes[2].tolist() == [False, True, False, True] * 2


def test_counts():
    """Require a joint success and count changed protected winners separately."""
    rows = [dict(top=i, new=True) for i in range(5)]
    clean = [dict(top=i) for i in range(5)]
    clean[-1]["top"] = 10
    data = dict(
        forms=["one", "two"],
        records=[[[1, 2, 3, 4]], [[5]]],
        clean=clean,
        trial=dict(rows=rows, active=[True, True, False, False, True]),
    )
    assert a.summary(data, "trial") == dict(
        wins=[[0], [0]], opened=[1, 0], country=1, controls=2, exposed=1, changed=1
    )
    rows[0]["new"] = False
    assert a.summary(data, "trial")["wins"] == [[], []]


def test_run(tmp_path, monkeypatch):
    """With the neural gate shut, only explicit capital requests can open."""
    model, tok = tiny(), Words()
    monkeypatch.setattr(j.p, "ROOT", tmp_path)
    monkeypatch.setattr(j.p, "load", lambda *_: (model, tok))
    monkeypatch.setattr(a.e.t, "DONORS", a.e.t.DONORS[:1])
    j.p.write("heads-search", dict(selected=[[0, 1]]))
    j.p.write("relation-dev", dict(rule=dict(layer=0, cutoff=3)))
    j.p.write("varied-fit", dict(gains=[[0.0, 2.0], [0.0, 0.0]]))
    fit = j.r.fit

    def brief(*args, **kwargs):
        """Run the refinement path for one update."""
        assert kwargs["steps"] == 108
        kwargs["steps"] = 1
        return fit(*args, **kwargs)

    monkeypatch.setattr(j.r, "fit", brief)
    j.main()
    fitted = json.loads((tmp_path / "premise-joint-fit.json").read_text())
    assert len(fitted["trace"]) == 1
    assert torch.tensor(fitted["gains"])[0, 1] == 2
    a.main()
    data = json.loads((tmp_path / "premise-joint-eval.json").read_text())
    assert data["clean"] == data["rollback"]
    for name in ("prior", "gains", "gate", "both"):
        report = a.summary(data, name)
        assert report["opened"] == [int(name in ("gate", "both"))] * 18
        assert report["controls"] == 27
        assert report["exposed"] == report["changed"] == 0


def test_archived_results():
    """Verify the comparison against raw winners, including losses hidden by totals."""
    data = json.loads((j.p.ROOT / "premise-joint-eval.json").read_text())
    assert data["clean"] == data["rollback"]
    assert tuple(data["forms"][:12]) == j.split()[1]
    baseline = a.summary(data, "prior")["wins"]
    for key, hits, lost, opens in (
        ("prior", 136, 0, 166),
        ("gate", 153, 0, 192),
        ("gains", 127, 11, 166),
        ("both", 147, 11, 192),
    ):
        report = a.summary(data, key)
        assert report["controls"] == 432
        assert report["changed"] == report["exposed"] == 0
        assert report["country"] == 15
        assert sum(report["opened"][:12]) == opens
        wins = report["wins"][:12]
        assert sum(map(len, wins)) == hits
        assert sum(len(set(x) - set(y)) for x, y in zip(baseline[:12], wins, strict=True)) == lost
