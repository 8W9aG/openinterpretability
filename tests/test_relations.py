"""Check matched relation swaps and control behaviour on a tiny decoder."""

import json

import pytest
import torch

from scripts.knowledge import relations as r
from tests.test_premise import Words, tiny


def test_panels():
    """Each person has three request pairs, two same-person and two other-person controls."""
    for kind, pairs in r.PAIRS.items():
        rows = r.panel(kind)
        assert len(rows) == 16
        for i, row in enumerate(rows[::2]):
            assert row[2] == pairs[i][0]
            assert row[3] == pairs[i ^ 1][0]
            assert [x[1] for x in row[-1]] == [*pairs[i ^ 1]] * 3 + [None, None]
            other = rows[2 * i + 1]
            assert other[0] != other[1]
            assert all(label is None for _, label, _ in other[-1])
            assert all(q.endswith(" ") == (kind == "element") for _, q in r.forms(kind))


def test_alignment(monkeypatch):
    """Refuse an unstable prefix or a switched token outside the assertion."""
    tok = Words()
    rows = r.panel("book")[:1]
    monkeypatch.setattr(r.e.s.h.r, "differences", lambda x, y: torch.full((len(x),), 1000))
    with pytest.raises(ValueError, match="Unaligned selection"):
        r.encode(tok, "book", rows)
    monkeypatch.setattr(r.p, "tokenize", lambda _, texts: [[len(text)] for text in texts])
    with pytest.raises(ValueError, match="Unstable assertion"):
        r.encode(tok, "book", rows)


def test_score():
    """Numbers have a separate space in the question and words take a leading space."""

    def tokenizer(texts, add_special_tokens):
        """Use exact strings so a wrong boundary fails."""
        return {"input_ids": [[{" Jane": 1, "11": 2}[s]] for s in texts]}

    tokenizer.decode = lambda ids: str(ids[0])
    rows = r.score(tokenizer, torch.tensor([[1, 3, 0], [0, 2, 1], [3, 0, 1]]), ["Jane", "11", None])
    assert rows[0]["hit"] and rows[0]["deficit"] == 0
    assert not rows[1]["hit"] and rows[1]["deficit"] == 1
    assert rows[2] == dict(top=0, token="0")


def test_run(tmp_path, monkeypatch):
    """Compare a shut classifier with explicit roles while holding decoder weights fixed."""
    model, tok = tiny(), Words()
    monkeypatch.setattr(r.p, "ROOT", tmp_path)
    monkeypatch.setattr(r.p, "load", lambda *_: (model, tok))
    monkeypatch.setattr(r, "PAIRS", {"element": r.PAIRS["element"][:2]})
    r.p.write("heads-search", dict(selected=[[0, 1]]))
    r.p.write("relation-dev", dict(rule=dict(layer=0, cutoff=3)))
    r.p.write("varied-fit", dict(gains=[[0.0, 2.0], [0.0, 0.0]]))
    r.main()
    data = json.loads((tmp_path / "premise-relations-element.json").read_text())
    assert data["clean"] == data["rollback"]
    assert len(data["literal"]) == 20 and len(data["probe"]["rows"]) == 6
    assert data["probe"]["prompts"][0].startswith("Element: Oxygen")
    assert not any(data["frozen"]["active"])
    for key in ("typed", "shared"):
        assert data[key]["active"] == ([True] * 6 + [False] * 4) * 2
        assert data[key]["rows"][6:10] == data["clean"][6:10]
    monkeypatch.setattr(
        r,
        "PAIRS",
        {"element": r.PAIRS["element"], "book": (("Emma", "Jane"), ("Carrie", "Stephen"))},
    )
    r.main(True)
    book = json.loads((tmp_path / "premise-natural-book.json").read_text())
    assert book["prompts"][0] == "The book Carrie was written by"
    assert book["typed"]["active"] == [True] * 4
    assert book["clean"] == book["rollback"]
    element = json.loads((tmp_path / "premise-natural-element.json").read_text())
    assert element["prompts"][0] == "The atomic number of Oxygen is "


def test_saved():
    """Recount direct and joint hits and control stability from the raw results."""
    for kind, direct, joint, typed in (
        ("book", 5, 0, 0),
        ("company", 20, 0, 0),
        ("element", 14, 2, 4),
        ("country", 24, 21, 21),
    ):
        data = json.loads((r.p.ROOT / f"premise-relations-{kind}.json").read_text())
        assert data["clean"] == data["rollback"]
        for name, wins in (("frozen", joint), ("typed", typed)):
            rows = data[name]["rows"]
            starts = [i for i in range(0, len(rows), 2) if i % 10 < 6]
            assert sum(rows[i]["hit"] and rows[i + 1]["hit"] for i in starts) == wins
            if name == "frozen":
                assert sum(rows[i]["hit"] for i in starts) == direct
            for i, row in enumerate(rows):
                if i % 10 >= 6:
                    assert row["top"] == data["clean"][i]["top"]
