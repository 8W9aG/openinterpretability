"""Test the paired wording and query-position experiment."""

import json

import pytest
import torch

from scripts.knowledge import wording as w
from tests.test_premise import Words, tiny


def test_positions():
    """Partition real positions per row without touching padding or closed requests."""
    inputs = [[1, 2], [1, 2, 3], [1, 2, 3]]
    mask = torch.tensor([[1, 0], [0, 1]])
    flags = torch.tensor([True, True, False])
    last, early, full, none = [
        w.switches(inputs, flags, mask, key) for key in ("last", "early", "all", "none")
    ]
    assert torch.equal(last + early, full)
    assert not none.any() and not full[:, 2].any()
    assert not full[:, 0, 2].any()
    assert torch.equal(last[:, 0, 1], mask) and torch.equal(last[:, 1, 2], mask)
    assert not (last * early).any()


def test_expansion():
    """Expand only matching accepted requests without changing answer keys."""
    own, away = w.fresh()[:2]
    changed, other = w.expand([own, away], torch.tensor([1, 0, 1, 1, 1, 1, 0, 0]))
    assert other == away
    assert changed[-1][0] == (w.FULL[0], *own[-1][0][1:])
    assert changed[-1][1:] == own[-1][1:]
    for style, suffix in ((0, 0), (1, 3)):
        orig = w.g.fresh(style + 1)
        for row, previous in zip(w.prompts(style, suffix), orig, strict=True):
            assert row[-1] == previous[-1][:2]


def test_pipeline(tmp_path, monkeypatch):
    """Run native attention and compare all closed rows to the unedited arm."""
    model, tok = tiny(), Words()
    monkeypatch.setattr(w.p, "ROOT", tmp_path)
    monkeypatch.setattr(w.p, "load", lambda *_: (model, tok))
    monkeypatch.setattr(w.p, "PAIRS", "\n".join(w.p.PAIRS.strip().splitlines()[:2]))
    monkeypatch.setattr(w.g, "CITIES", w.g.CITIES[:4])
    monkeypatch.setattr(w, "CITIES", w.CITIES[:4])
    w.p.write("heads-search", dict(selected=[[0, 1]]))
    w.p.write("relation-dev", dict(rule=dict(layer=0, cutoff=-3)))
    # Transformers can install hidden-state capture hooks on the first feature read.
    before = w.g.features(model, [[1, 2]])
    hooks = [(dict(x._forward_hooks), dict(x._forward_pre_hooks)) for x in model.modules()]
    w.main()
    data = json.loads((tmp_path / "premise-wording-fresh.json").read_text())
    assert data["changed"] == [True, True, False, False, False, False, False, False] * 4
    assert data["active"] == ([True] * 6 + [False] * 2) * 4
    assert data["original"]["none"][6:8] == data["original"]["all"][6:8]
    assert set(data["expanded"]["all"][4]) == {"top", "token"}
    trial = json.loads((tmp_path / "premise-wording-1-3.json").read_text())["trials"]
    assert set(trial) == {"none", "early", "last", "all"}
    assert all(x["shortfall"] >= 0 for x in trial["all"])
    assert hooks == [(dict(x._forward_hooks), dict(x._forward_pre_hooks)) for x in model.modules()]
    assert torch.equal(before, w.g.features(model, [[1, 2]]))


def test_bad_logits():
    """Reject a nonfinite logit even on an ungraded answer."""
    with pytest.raises(ValueError, match="Nonfinite"):
        w.winners(Words(), torch.tensor([[torch.nan]]), [(None, None)])


def test_reference_records():
    """Reproduce both endpoints in the prior six-task batches."""
    for style, ending in ((0, 0), (1, 3)):
        old = json.loads((w.p.ROOT / f"premise-relation-new-{style + 1}.json").read_text())
        new = json.loads((w.p.ROOT / f"premise-wording-{style}-{ending}.json").read_text())
        for key, method in (("none", "clean"), ("all", "neural")):
            rows = old["runs"][old["methods"][method]]
            keep = [x for i, x in enumerate(rows) if i % 6 < 2]
            for x, y in zip(new["trials"][key], keep, strict=True):
                assert (x["top"], x["gap"]) == (y["top"], y["gap"])


def test_fresh_controls():
    """All protected prompts keep their original winners under both switches."""
    d = json.loads((w.p.ROOT / "premise-wording-fresh.json").read_text())
    assert d["active"] == d["changed"] == ([True] * 2 + [False] * 6) * 24
    clean = d["original"]["none"]
    for name in ("original", "expanded"):
        for rows in d[name].values():
            for i, (x, y) in enumerate(zip(clean, rows, strict=True)):
                if i % 8 >= 2:
                    assert x["top"] == y["top"]
