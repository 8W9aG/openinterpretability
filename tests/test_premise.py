"""Check premise transfer on a tiny causal transformer."""

import json

import pytest
from transformers import LlamaConfig, LlamaForCausalLM

from scripts.knowledge import premise as p


class Words:
    """Encode words with stable IDs."""

    def __init__(self):
        self.words = ["pad"]

    def __call__(self, texts, add_special_tokens):
        """Split on whitespace."""
        ids = []
        for text in texts:
            seq = []
            for word in text.split():
                if word not in self.words:
                    self.words.append(word)
                seq.append(self.words.index(word))
            ids.append(seq)
        return {"input_ids": ids}

    def decode(self, ids):
        """Represent unused tokens too."""
        return str(ids)


def tiny():
    """Make a two-block transformer."""
    return LlamaForCausalLM(
        LlamaConfig(
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            hidden_size=16,
            intermediate_size=32,
            vocab_size=512,
        )
    ).eval()


def test_protocol(tmp_path, monkeypatch):
    """Check last-block null, replication and cleanup."""
    model = tiny()
    monkeypatch.setattr(p, "ROOT", tmp_path)
    monkeypatch.setattr(p, "load", lambda *_: (model, Words()))
    p.main()
    curve = json.loads((tmp_path / "premise-curve.json").read_text())
    assert curve[-1]["gain"] == 0
    assert curve[-1]["cost"] == 0
    a, b = [
        json.loads((tmp_path / f"premise-{n.split('/')[-1]}.json").read_text()) for n in (p.L, p.Q)
    ]
    assert a["block"] == b["block"]
    for result in b["validation"]:
        assert result["bare"] == result["rollback"]
    assert all(not layer._forward_hooks for layer in model.base_model.layers)


def test_boundaries(monkeypatch):
    """Reject merged prefixes and invalid logits."""
    model = tiny()
    model.lm_head.weight.data.fill_(float("nan"))
    with pytest.raises(ValueError, match="Nonfinite"):
        p.scores(model, Words(), [[1]], [("a", "b")])
    monkeypatch.setattr(p, "tokenize", lambda _, texts: [[1]] * len(texts))
    with pytest.raises(ValueError, match="boundary"):
        p.prepare(Words(), p.panel(0), "bare", 0)


def test_swap():
    """Check direction, disjoint subjects and margin sign."""
    assert not {r[0] for r in p.panel(0)} & {r[0] for r in p.panel(1)}
    for split in (0, 1):
        rows = p.panel(split)
        for a, b in zip(rows[::2], rows[1::2], strict=True):
            assert a[1:3] == b[3:]
            assert b[1:3] == a[3:]
    x = dict(a=5, b=2, old=True)
    y = dict(a=2, b=3, old=False)
    assert p.residual((x,)) is x
    assert p.paired([[x, x, x]] * 2, [[x, y, x]] * 2) == (4, 4, 4)
    assert p.losses([[x, x, x]], [[x, y, x]]) == 1
