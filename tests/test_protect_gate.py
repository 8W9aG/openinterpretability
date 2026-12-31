"""Check the four protection arms and control denominators."""

import json
from types import SimpleNamespace

import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from scripts.knowledge import protect


def test_threshold():
    """An edit on every row changes 160 controls in this fixture."""
    effects = (
        torch.ones(192),
        torch.zeros(128, dtype=torch.bool),
        torch.ones(128, dtype=torch.bool),
        torch.ones(192, dtype=torch.bool),
        torch.full((192,), 3.0),
    )
    assert protect.measure(effects, 1) == dict(
        direct=16, transfer=16, wrong=96, other=32, outside=32, kl=3.0
    )
    assert not any(protect.measure(effects, 2).values())


def test_arms(tmp_path):
    """Identical training embeddings collapse all four linear detectors."""
    model = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            hidden_size=16,
            intermediate_size=20,
            num_hidden_layers=1,
            num_attention_heads=2,
            vocab_size=9,
        )
    ).eval()
    tok = SimpleNamespace(encode=lambda _s, **_kw: [1])
    cases = [(i, f"Person{i}", 2, 3) for i in range(96)]
    cache = dict(cases=cases, hidden=torch.zeros(2, 800, 16), seqs=[[1]] * 800)
    path = tmp_path / "result"
    protect.run(model, tok, cache, path)
    rows = json.loads(path.read_text())
    assert set(rows) == {"0-0", "0-1", "1-0", "1-1"}
    assert all(r["wrong"] == r["other"] == r["outside"] == r["kl"] == 0 for r in rows.values())
