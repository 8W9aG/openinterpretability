"""Check that the copy bonus cannot read the target or padding."""

import torch

from scripts import copy_bonus


def test_seen():
    ids = torch.tensor([[2, 2, 3, 0], [4, 0, 2, 4]])
    rows = torch.tensor([0, 0, 1])
    cols = torch.tensor([1, 2, 1])
    mask = copy_bonus.seen(ids, rows, cols, torch.zeros(3, 5))
    assert mask.tolist() == [[0, 0, 1, 0, 0], [0, 0, 1, 1, 0], [1, 0, 0, 0, 1]]


def test_step(monkeypatch):
    from types import SimpleNamespace

    model = SimpleNamespace(device="cpu")
    tok = SimpleNamespace(encode=lambda text, add_special_tokens: list(map(int, text)))
    monkeypatch.setattr(
        copy_bonus.repairs, "logits", lambda m, ids, rows, cols: torch.zeros(len(rows), 4)
    )
    group = [{"prompt": "11", "token": "1"}, {"prompt": "12", "token": "2"}]
    bonus, fitted = copy_bonus.fit(model, tok, group)
    assert bonus == (0.75 + 0.5) / 2
    assert fitted == 1
    scores = copy_bonus.corrected(bonus)(
        model, torch.tensor([[1, 1, 3]]), torch.tensor([0]), torch.tensor([1])
    )
    assert scores.tolist() == [[0, bonus, 0, 0]]
