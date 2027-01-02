"""Exercise the objective order and the complete selection and replay loop."""

import json
from types import SimpleNamespace as NS

import pytest
import torch

from openinterpretability.capability.definitions import Question
from scripts.arc_anneal import priority as p
from scripts.arc_anneal import priority_eval as e


def test_order():
    """One loss outweighs every gain, and a fit gain outweighs wording gains."""

    def key(loss, fit, word, banks=1, shift=0):
        scores = dict(
            target=dict(lost=0, right=fit),
            near=dict(lost=loss),
            language=dict(lost=0),
            devword=dict(right=word),
        )
        return p.rank(dict(seeds=[0] * banks, shift=shift, scores=scores))

    assert key(0, 0, 0) < key(1, 2376, 500)
    assert key(0, 1, 0) < key(0, 0, 500)
    assert key(0, 1, 1, 3) < key(0, 1, 0)
    assert key(0, 1, 1) < key(0, 1, 1, 3)
    assert key(0, 1, 1) < key(0, 1, 1, shift=-0.2)


def test_average():
    """All three banks contribute a third of their JumpReLU output."""
    seeds = p.FULL["seeds"]
    patch = p.branch(seeds, 0.2)
    assert patch["act"] == "jumprelu"
    assert len(patch["w"]) == 2124
    for i, seed in enumerate(seeds):
        old = p.candidate(seed)
        segment = slice(708 * i, 708 * (i + 1))
        for k, value in (("w", old["w"] / 6), ("k", old["k"]), ("b", old["b"] + 0.2)):
            assert torch.equal(patch[k][segment], value)


def test_selection_and_replay(monkeypatch, tmp_path):
    """Use tiny panels with a duplicate Challenge stem and a known edit."""
    q = Question("Which?", (" a", " b"), 1)
    rows = [q] * 524

    def parts():
        return iter([("target", rows), ("word", rows)])

    for module in (p, e):
        monkeypatch.setattr(module, "partitions", parts)
        monkeypatch.setattr(module, "groups", lambda: dict(gate=[q], lambada=[q] * 1001))
    monkeypatch.setattr(
        e, "questions", lambda s, *path: [q, Question("Other", ())] if path else [q]
    )
    panels = dict(e.holdout("path"))
    assert len(panels["challenge"]) == len(panels["remaining"]) == 1
    assert len(panels["paraphrase"]) == len(panels["word"]) == 24
    assert "photosynthesis" in panels["paraphrase"][0].context
    assert len(dict(p.panels())["language"]) == 1000
    linear = NS(weight=torch.ones(1, 1), bias=torch.zeros(1))
    layer = NS(mlp=NS(original="base", read=linear, write=linear, act="jumprelu"))
    model = NS(device="cpu", gpt_neox=NS(layers=[layer]))
    runner = NS(model=model, tokenizer=None)
    data = dict(
        events=torch.tensor([[0, 0], [0, 1], [0, 0], [0, 1], [0, 0]]),
        right=torch.tensor([1]),
        values=torch.tensor([0.0, 0.0]),
        base=torch.tensor([0]),
        standard=torch.tensor([0]),
    )
    monkeypatch.setattr(p, "examples", lambda *args: ([], data.copy()))
    monkeypatch.setattr(p, "read", lambda *args: (torch.zeros(1, 1), torch.zeros(1, 1)))
    monkeypatch.setattr(p, "base", lambda *args: None)
    monkeypatch.setattr(p, "branch", lambda seeds, shift: shift)
    monkeypatch.setattr(p, "evaluate", lambda *a: dict(right=1, lost=1))
    assert not p.select(runner, tmp_path)["seeds"]
    with pytest.raises(ValueError, match="No edit selected"):
        e.validate(runner, tmp_path)
    monkeypatch.setattr(p, "evaluate", lambda *a: dict(right=1, lost=0))
    exports = []
    monkeypatch.setattr(p, "export", lambda *a: exports.append(a))
    monkeypatch.setattr(p, "constrain", lambda *args: None)
    assert p.select(runner, tmp_path, project=True)["seeds"] == [162630]
    assert exports[0][2] == 0
    monkeypatch.setattr(e, "reload_export", lambda *a: (model, None))
    monkeypatch.setattr(e, "apply_patch", lambda *a: (torch.ones(1, 1), None))
    monkeypatch.setattr(e, "read_events", lambda *a: (slice(None), torch.tensor([0.0, 1.0])))
    result = e.validate(runner, tmp_path)
    assert result == json.loads((tmp_path / "validation.json").read_text())
    assert result["rollback"] and layer.mlp == "base"
    assert result["target"]["gained"] == result["target"]["changed"] == 1
    assert result["target"]["before"] == "0" and result["target"]["after"] == "1"
    assert result["export"]["original_reversed"] == 1
    assert "standard" not in result["remaining"]


def test_close_only_nearby_openings():
    """Preserve an active training direction and an inactive detector."""
    patch = dict(k=torch.tensor([[1.0, 2.0], [1.0, -1.0]]), b=torch.zeros(2))
    target, near = torch.eye(2).split(1)
    p.constrain(patch, target, near)
    torch.testing.assert_close(patch["k"], torch.tensor([[1.0, -0.05], [1.0, -1.0]]))
    old = patch["k"].clone()
    p.constrain(patch, target, near)
    assert torch.equal(old, patch["k"])
