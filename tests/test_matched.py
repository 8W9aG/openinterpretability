"""Exercise balanced counterfactuals and shared base restoration."""

import json
from types import SimpleNamespace

import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from scripts.knowledge import deductions as d
from scripts.knowledge import matched as a


def fixture():
    """Use a six-block model with distinct badge and country IDs."""
    model = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            hidden_size=16,
            intermediate_size=20,
            num_hidden_layers=6,
            num_attention_heads=2,
            vocab_size=12,
        )
    ).eval()
    vocab = {" Spain": 2, " Italy": 3, " red": 4, " blue": 5, " cat": 6, " dog": 7}
    tok = SimpleNamespace(encode=lambda s: [vocab.get(s, 1)])
    cache = dict(seqs=[[1] * 8] * 800, cases=[(i, "X", 1, 2) for i in range(96)])
    return model, tok, cache


def test_rules(tmp_path, monkeypatch):
    """All eight rule settings keep or remove the mapping as requested."""
    model, tok, c = fixture()
    row = dict(requested_rewrite=dict(subject="P", relation_id="P27"))
    monkeypatch.setattr(
        d,
        "read",
        lambda *_a: (
            [row] * 12000
            + [dict(requested_rewrite=dict(subject="Q", relation_id="P27"))]
            + [row] * 5000
        ),
    )
    path = tmp_path / "out"
    d.run(model, tok, c, None, path)
    data = json.loads(path.read_text())
    assert data["names"] == ["Q"]
    assert len(data["trials"]) == 8
    assert "Spain get a blue" in d.queries(["Q"], d.RULES[0], True, True)[0]
    assert "Spain" not in d.queries(["Q"], d.RULES[0], True, False)[0]
    with pytest.raises(ValueError, match="Need four disjoint"):
        d.score(model, tok, c, ["Q"], d.COUNTRIES, False, True)


def test_restore(tmp_path, monkeypatch):
    """Compare all four paths with a bounded solver and verify model rollback."""
    model, tok, c = fixture()
    row = dict(
        case_id=1,
        requested_rewrite=[dict(subject="X", question="Q", target_new={"str": "Spain"})],
        questions=["q"] * 3,
        new_answer="Italy",
    )
    monkeypatch.setattr(a, "read", lambda *_a: [dict(case_id=0), row])
    # Stub only the costly target search. Check solver choices and installation.
    calls = []

    def edit(_m, _t, _ctx, _fact, layers, _chols, lam, change, cap):
        calls.append((layers, lam, cap))
        change[a.memit.param_name(3)].fill_(0.001)

    monkeypatch.setattr(a.memit, "edit_fact", edit)
    old = {k: v.clone() for k, v in model.named_parameters()}
    path = tmp_path / "scores"
    a.run(model, tok, c, None, path)
    assert calls == [([3], 0, "output"), ([1, 2, 3], 100, "hidden")]
    assert json.loads(path.read_text())["ft"]["hops"][1] == 3
    assert all(torch.equal(old[k], v) for k, v in model.named_parameters())
