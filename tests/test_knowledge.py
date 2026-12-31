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
