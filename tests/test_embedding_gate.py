"""Check the pooled routing experiment with a tiny local model."""

import json
from types import SimpleNamespace

import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from scripts.knowledge import gate


def test_query_order():
    """Moving requests must only permute their decisions."""
    x = torch.randn(430, 16, generator=torch.Generator().manual_seed(16342))
    before = gate.neural(x)
    x[416:] = x[416:].flip(0)
    after = gate.neural(x)
    for left, right in zip(before, after, strict=True):
        torch.testing.assert_close(left, right.flip(0))


def test_gate(tmp_path, monkeypatch):
    """Run all controls and the CLI on a synthetic gallery."""
    model = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            hidden_size=16,
            intermediate_size=20,
            num_hidden_layers=1,
            num_attention_heads=2,
            vocab_size=9,
        )
    )
    tok = SimpleNamespace(encode=lambda _s, **_kw: [1])
    monkeypatch.setattr(gate.AutoTokenizer, "from_pretrained", lambda *_a, **_kw: tok)
    monkeypatch.setattr(gate.AutoModelForCausalLM, "from_pretrained", lambda *_a, **_kw: model)
    # Repeated token inputs make neural identification impossible.
    cases = [(i, f"User{i}", 2, 3) for i in range(96)]
    path = tmp_path / "cache"
    torch.save(dict(cases=cases, hidden=torch.zeros(2, 800, 16), seqs=[[1]] * 800), path)
    output = tmp_path / "scores"
    gate.run(path, output)
    rows = json.loads(output.read_text())
    assert rows["base"]["writes"] == 0
    assert rows["exact"]["native"]["writes"] == 32
    assert rows["suffix"]["native"]["writes"] == 192
    assert rows["name"]["native"]["false_writes"] == 288
    assert rows["neural"]["native"]["identity"] == 12
    assert rows["neural"]["matched"]["writes"] == 32
    assert sum(map(sum, rows["confusion"])) == 384
