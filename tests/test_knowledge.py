"""Guard the distinction between fitted recall and transfer."""

from collections import Counter

import pytest
import torch

from scripts.knowledge.baseline import interval, logits
from scripts.knowledge.benchmark import audit, manifest


def test_balanced_knowledge():
    """Every cohort supplies all four colours. Probe subjects split by cohort."""
    data = manifest()
    fit = [r for r in data if r["kind"] == "train"]
    assert len(fit) == 100
    assert set(Counter(r["group"] for r in fit).values()) == {20}
    for i in range(25):
        assert len({r["answer"] for r in fit if r["cohort"] == i}) == 4
    dev, final = ({r["subject"] for r in data if r["split"] == s} for s in ("dev", "final"))
    assert len(dev) == 20 and len(final) == 80 and not dev & final


def test_contamination():
    """Detect both a copied string and a changed target under a new phrasing."""
    rows = manifest()
    rows[2]["prompt"] = rows[0]["prompt"].upper()
    with pytest.raises(ValueError, match="Repeated"):
        audit(rows)
    rows = manifest()
    rows[3]["prompt"] = "Say the stored colour again, using another phrase."
    with pytest.raises(ValueError, match="semantic"):
        audit(rows)
    rows = manifest()
    rows[2]["split"] = "fit"
    with pytest.raises(ValueError, match="Held-out"):
        audit(rows)


def test_scoring():
    """The candidate projection must match the dense head."""
    z = torch.tensor([[1.0, -1.0], [2.0, 3.0]])
    d = dict(
        scale=torch.ones(2), bias=torch.zeros(2), w=torch.eye(2), ids=torch.tensor([[0, 1], [1, 0]])
    )
    dense = torch.nn.functional.layer_norm(z, (2,))
    torch.testing.assert_close(logits(d, z), dense.gather(1, d["ids"]))
    stats = interval(torch.tensor([True, False]))
    assert stats["right"] == 1 and stats["low"] < 0.5 < stats["high"]


def test_composition():
    """Both independent facts are necessary, and the prefix cannot see future keys."""
    from scripts.knowledge.compose import latent, write

    # Orthogonal embeddings make the active position unambiguous.
    basis = torch.eye(8)
    p = dict(
        k=basis[1:6],
        mask=torch.ones(8),
        filters=basis[:1, None],
        cues=basis[6:7],
        stop=basis[7:],
        first=basis[:1, :4],
        link=torch.eye(4).roll(1, 1),
        w=basis,
    )
    x = basis[[0, 6, 1, 7, 3]][None]
    a, b = latent(p, x)
    delta = write(p, a, b)
    assert not delta[:, :2].any()
    assert torch.equal(delta[0, 2], basis[5])
    assert torch.equal(delta[0, 3], basis[5])
    assert torch.equal(delta[0, 4], basis[6])
    for key in ("first", "link"):
        cut = dict(p, **{key: torch.zeros_like(p[key])})
        assert not write(cut, a, b)[0, 2].any()
    assert not write(p, *latent(p, x[:, 1:])).any()


def test_sealed_replay():
    """All saved model choices match independent inference after reload."""
    import json
    from pathlib import Path

    folder = Path(__file__).resolve().parents[1] / "scripts/knowledge/run"
    records = [json.loads(line) for line in (folder / "replay.jsonl").read_text().splitlines()]
    assert len({r["seed"] for r in records}) == 6
    for r in records:
        data = json.loads((folder / (r["name"] + ".json")).read_text())
        row = next(t for t in data if t["seed"] == r["seed"])
        assert r["restored"] and r["choices"] == row["tests"]["choices"]
        assert row["original"]["control_activations"] == 0
        if r["name"] == "strict":
            assert row["original"]["chain"][2] == 0
            assert row["tests"]["necessary_both"]
