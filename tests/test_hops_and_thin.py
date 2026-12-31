"""Check one-edit eligibility and native sparse refits."""

import hashlib
import json
from types import SimpleNamespace

import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from scripts.knowledge import hops, thin


def setup_inputs():
    """Return compatible frozen model, prompt encoder and cache."""
    m = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            hidden_size=16,
            intermediate_size=20,
            num_hidden_layers=1,
            num_attention_heads=2,
            vocab_size=9,
        )
    ).eval()
    tok = SimpleNamespace(encode=lambda s: [1] if s == " A" else [2])
    c = dict(cases=[(i, "Unknown", 1, 2) for i in range(96)], seqs=[[1]] * 800)
    return m, tok, c


def test_hops(tmp_path, monkeypatch):
    """Only supported cases enter the denominator."""
    m, tok, c = setup_inputs()
    rewrite = dict(question="Q", subject="Foo", relation_id="P19", target_new={"str": "A"})
    source = dict(
        case_id=1,
        questions=["final"],
        new_answer="B",
        requested_rewrite=[rewrite],
        new_single_hops=[dict(question="Q", answer="A"), dict(question="Y", answer="B")],
    )
    path = tmp_path / "mq"
    path.write_text(
        json.dumps(
            [
                source,
                dict(source, requested_rewrite=[]),
                dict(source, requested_rewrite=[dict(rewrite, relation_id="other")]),
            ]
        )
    )
    monkeypatch.setattr(hops, "DIGEST", hashlib.sha256(path.read_bytes()).hexdigest())
    hops.run(m, tok, c, path, path)
    result = json.loads(path.read_text())
    assert result["total"] == 3
    assert [r["kind"] for r in result["rows"]] == ["final", "edited", "other"]
    assert all(r["length"] == 2 for r in result["rows"])


def test_sparse(tmp_path, monkeypatch):
    """Check support, dense rollback and removal counts."""
    m, tok, c = setup_inputs()
    rows = [(i, f"Person{i}", i, [1], [2], ["a", "b", "c"], ["d"]) for i in range(4)]
    monkeypatch.setattr(thin, "panels", lambda *_a: [rows])
    monkeypatch.setattr(thin, "SIZES", (1, 8))
    x = torch.eye(3)
    change = thin.refit(x, x, [1])
    assert change[:, 1].norm() > 0 and not change[:, [0, 2]].any()
    old = thin.projection(m).weight.detach().clone()
    path = tmp_path / "out"
    thin.run(m, tok, c, None, None, path)
    results = json.loads(path.read_text())
    assert results["reload"]["rollback"]
    assert len(results["removed"]) == 8
    assert len(results["results"]) == 4
    assert all(
        r["neurons"] <= r["n"] and r["value_bytes"] == 4 * r["scalars"] for r in results["results"]
    )
    assert torch.equal(old, thin.projection(m).weight)
