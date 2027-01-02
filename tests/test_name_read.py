"""Check multi-token supervision, scoring and mixed routing."""

import json

import pytest
import torch

from scripts.knowledge import name_eval as e
from scripts.knowledge import name_read as n
from tests.test_premise import Words, tiny


def test_split():
    """Each training entity appears with all forms and no test names."""
    for kind, pairs in n.TRAIN.items():
        rows = [row for i in range(6) for row in n.examples(kind, i)]
        assert len({(x[3], x[-1][0][0]) for x in rows}) == 24
        assert all(x[2] != x[3] and x[-1][0][1] == dict(pairs)[x[3]] for x in rows)
        assert set(dict(pairs)).isdisjoint(dict(n.r.PAIRS[kind]))
        assert set(dict(pairs).values()).isdisjoint(y for names in e.NAMES[kind] for y in names)


def test_match(monkeypatch):
    """A given name or a longer surname cannot satisfy a complete name."""
    tok = Words()
    texts = [" Jane Austen.", " Jane", " Jane Austens", "By Jane Austen", " William E. Boeing,"]
    monkeypatch.setattr(tok, "decode", lambda seq: texts[seq[1]])
    ids = [[1, i] for i in range(4)] + [[3, 4]]
    scores = e.measure(tok, ids, [("Jane Austen",)] * 4 + [e.NAMES["company"][5]])
    assert [x["hit"] for x in scores] == [True, False, False, False, True]
    assert scores[1]["first"] and not scores[1]["hit"]


def test_prefix():
    """Apply the learned gains on every answer position and never on padding."""
    coeff = n.weights(
        [[1, 2, 3, 4], [1, 2]], torch.eye(2), torch.full((2, 1, 1, 2), 3.0), torch.tensor([1, 1])
    )
    assert coeff[0, 0, :, 0].tolist() == [1, 3, 3, 3]
    assert coeff[0, 1, :, 1].tolist() == [0, 3, 0, 0]


def test_bad_gradient(monkeypatch):
    """Stop when a gradient is invalid."""
    monkeypatch.setattr(n, "objective", lambda *args: (args[-1].sum() * torch.nan, 0))
    with pytest.raises(ValueError, match="Nonfinite name gradient"):
        n.fit(tiny(), Words(), torch.eye(2), "book", 1)


def test_mixed(tmp_path, monkeypatch):
    """Run a small training step for each matrix and generate on four subjects."""
    model, tok = tiny(), Words()
    monkeypatch.setattr(n.r.p, "ROOT", tmp_path)
    monkeypatch.setattr(n.r.p, "load", lambda *_: (model, tok))
    n.r.p.write("heads-search", dict(selected=[[0, 1]]))
    n.r.p.write("relation-dev", dict(rule=dict(layer=0, cutoff=-3)))
    for key in ("atomic", "varied"):
        n.r.p.write(key + "-fit", dict(gains=[[0, 2], [0, 0]]))
    fit = n.fit
    monkeypatch.setattr(n, "fit", lambda *args: fit(*args, steps=1))
    n.main()
    for kind in n.TRAIN:
        data = json.loads((tmp_path / f"premise-name-{kind}.json").read_text())
        assert len(data["trace"]) == 1
        assert data["gains"] == [[0, 3], [0, 0]]
    monkeypatch.setattr(n.r, "PEOPLE", n.r.PEOPLE[:4])
    monkeypatch.setattr(n.r, "PAIRS", {k: v[:4] for k, v in n.r.PAIRS.items()})
    e.main()
    results = json.loads((tmp_path / "premise-name-eval.json").read_text())
    assert len(results) == 4
    for result in results:
        assert result["clean"] == result["rollback"]
        assert result["shared"] == result["separate"]
        assert result["prior"][:20] == result["separate"]["rows"][:20]
        assert not any(result["separate"]["active"][38:])
        for k, answer in zip((21, 23, 25, 31, 33, 35), result["separate"]["names"], strict=True):
            assert len(answer["ids"]) == 8
            assert answer["ids"][0] == result["separate"]["rows"][k]["top"]


def test_archive():
    """Check joint results, exact prior scores and protected winners from raw generations."""
    results = json.loads((n.r.p.ROOT / "premise-name-eval.json").read_text())
    counts = [0] * 4
    tok = Words()
    for record in results:
        output = record["separate"]
        rows = output["rows"]
        assert rows[:20] == record["prior"][:20]
        assert record["clean"] == record["rollback"]
        for i, row in enumerate(rows):
            if i % 10 >= 6:
                assert not output["active"][i]
                assert row["top"] == record["clean"][i]["top"]
        # Score the saved text again so a stale hit flag cannot inflate the result.
        for i in range(4):
            for j in range(3):
                pos = 10 * i + 2 * j
                if i < 2:
                    correct = rows[pos + 1]["hit"]
                else:
                    k = (i - 2) * 3 + j
                    item = output["names"][k]
                    tok.decode = lambda ids, text=item["text"]: text
                    score = e.measure(tok, [item["ids"]], [record["answers"][k]])[0]
                    correct = score["hit"]
                    assert correct == item["hit"]
                counts[i] += rows[pos]["hit"] and correct
    assert counts == [21, 24, 0, 9]
