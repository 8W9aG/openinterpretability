"""Check independent recall, identity matching and transfer denominators."""

import json

import pytest

from scripts.knowledge import known_eval as e
from tests.test_premise import Words, tiny


def test_pairing():
    """No fresh replacement repeats its previous pairing or names its target in the request."""
    tok = Words()
    for i in range(8):
        records, batch, probes, answers = e.mixed(tok, i)
        assert len(batch[0]) == 40
        assert len(probes) == len(answers) == 6
        for index, kind in enumerate(e.k.KINDS):
            row = records[2 * index]
            assert row[3] == e.r.PAIRS[kind][i ^ 3][0]
            assert row[3] not in (row[2], e.r.PAIRS[kind][i ^ 1][0])
            assert row[3] not in row[-1][1][0]
            assert {x[1] for x in e.k.forms(kind)}.isdisjoint(e.k.PROBES[kind])
        assert answers == [e.n.NAMES["book"][i ^ 3]] * 3 + [e.n.NAMES["company"][i ^ 3]] * 3


def test_qualification(tmp_path, monkeypatch):
    """A direct answer must win two requests to qualify, including for full names."""
    monkeypatch.setattr(e.r.p, "ROOT", tmp_path)
    monkeypatch.setattr(e.r.p, "load", lambda *_: (tiny(), Words()))
    monkeypatch.setattr(e.r, "PAIRS", {key: val[:1] for key, val in e.r.PAIRS.items()})
    monkeypatch.setattr(e.r, "plain", lambda *_: [dict(hit=True), dict(hit=True), dict(hit=False)])
    monkeypatch.setattr(
        e.n, "ordinary", lambda *_: [dict(hit=True), dict(hit=False), dict(hit=False)]
    )
    e.k.main()
    data = json.loads((tmp_path / "premise-known-facts.json").read_text())
    assert data["country"][0]["known"] and data["element"][0]["hits"] == 2
    assert not data["company"][0]["known"] and data["book"][0]["hits"] == 1
    assert data["book"][0]["answers"] == ["Jane Austen"]


def test_counts():
    """A fact counts as consistent only if both answers win on every form."""
    cases = {
        "a": dict(recall=2, arms=dict(separate=[[True, True], [True, False], [False, True]])),
        "b": dict(recall=1, arms=dict(separate=[[True, True]] * 3)),
    }
    assert e.totals(cases, 2, "separate") == dict(
        facts=1, questions=3, entity=2, fact=2, joint=1, consistent=0
    )
    assert e.totals(cases, 1, "separate")["consistent"] == 1
    assert e.totals(cases, 3, "separate")["questions"] == 0


def test_archive(tmp_path, monkeypatch):
    """Use the earlier raw generations to check score alignment and incomplete panels."""
    rows = json.loads((e.r.p.ROOT / "premise-name-eval.json").read_text())
    facts = {
        key: [dict(entity=entity, hits=i % 4) for i, (entity, _) in enumerate(pairs)]
        for key, pairs in e.r.PAIRS.items()
    }
    with pytest.raises(ValueError, match="Duplicate"):
        e.score(facts, rows + rows[:1])
    with pytest.raises(ValueError, match="Incomplete"):
        e.score(facts, rows[:-1])
    monkeypatch.setattr(e.r.p, "ROOT", tmp_path)
    e.r.p.write("known-facts", facts)
    e.r.p.write("name-eval", rows)
    monkeypatch.setattr(e.n, "evaluate", lambda _: rows[::-1])
    e.main()
    report = json.loads((tmp_path / "premise-known-report.json").read_text())
    assert report["fresh"] == report["replay"]
    panel = report["fresh"]
    assert panel["rollback"] and panel["controls"] == 128 and panel["changed"] == 0
    for kind, wins in zip(e.k.KINDS, (21, 24, 0, 9), strict=True):
        cases = panel["cases"][kind]
        assert e.totals(cases, 0, "separate")["joint"] == wins
        assert e.totals(cases, 2, "literal")["facts"] == 4
    assert panel["cases"]["company"]["Amazon"]["recall"] == 0
