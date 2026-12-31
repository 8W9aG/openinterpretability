"""Test stable selection, ties and suppression on a toy panel."""

import json

import torch

from scripts.knowledge import select_gate as sg


def test_frontier():
    """Keep the first tied row and points with a real trade-off."""
    r = dict(wrong=0, other=0, outside=0, direct=16, transfer=8, coefficients=2048, kl=0)
    risky = dict(r, wrong=1, transfer=9)
    assert sg.frontier([]) == []
    assert sg.frontier([r]) == [r]
    assert sg.frontier([r, dict(r, w=1), risky, dict(r, direct=15)]) == [r, risky]


def test_sweep(tmp_path, monkeypatch):
    """The zero gate at a positive threshold should preserve every control."""
    data = dict(
        query=torch.zeros(192, 8),
        gallery=torch.zeros(16, 8),
        x=torch.zeros(384, 8),
        other=torch.zeros(96, 8),
    )
    outcomes = (
        None,
        torch.zeros(128, dtype=torch.bool),
        torch.ones(128, dtype=torch.bool),
        torch.ones(192, dtype=torch.bool),
        torch.ones(192),
    )
    monkeypatch.setattr(sg, "dataset", lambda *_a: data)
    monkeypatch.setattr(sg, "panel", lambda *_a: outcomes)
    path = tmp_path / "counts"
    sg.run(None, None, None, path)
    result = json.loads(path.read_text())
    assert result["n"] == 704
    assert result["selected"]["threshold"] == 0.05
    assert result["selected"]["coefficients"] == 24
    assert result["frontier"][1]["transfer"] == 16
    assert result["frontier"][1]["wrong"] == 96
