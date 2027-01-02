"""Validate the relation study on small deterministic fixtures."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from scripts.knowledge import probe_relations as probe
from scripts.knowledge import relation as rel


def fixture_rows():
    """Include a repeated subject, an identical target and a quota overflow."""
    rows = []
    for i in range(228):
        rows.append(
            dict(
                case_id=i,
                requested_rewrite=dict(
                    subject=f"User{i}",
                    relation_id=rel.RELATIONS[i % 4],
                    target_new={"str": "A"},
                    target_true={"str": "B"},
                ),
            )
        )
    rows[126]["requested_rewrite"]["subject"] = "User0"
    rows[127]["requested_rewrite"]["target_true"]["str"] = "A"
    return rows


def test_selection():
    """Exclude known subjects and all unsuitable or excess rows."""
    rows = fixture_rows()
    cases = rel.subjects(rows, lambda s: [s])
    assert [i for i, *_ in cases] == list(range(128, 224))
    prompts = rel.prompts(cases)
    assert len(set(prompts)) == 800
    assert prompts[384] == "User176 has a place of birth in"
    assert prompts[448] == "The city where User192 was born is"
    assert prompts[704] == "The person named User128"
    assert rel.subjects([], lambda s: [s]) == []


def test_compare():
    """A perfect relation channel alone cannot retrieve an unseen identity."""
    hidden = torch.eye(4).repeat(200, 1)
    result = probe.compare(dict(hidden=hidden[None], seqs=[[i % 4] for i in range(800)], cases=[]))
    assert result["test"]["relation"] == result["lexical"]["relation"] == 256
    assert result["layer"] == result["test"]["subject"] == 0
    assert result["test"]["joint"] == 0
    assert result["shuffled"]["relation"] < 256


def test_cache(tmp_path, monkeypatch):
    """Check source and sample guards and the model replay path."""
    path = tmp_path / "data"
    dest = tmp_path / "cache"
    path.write_text("[]")
    with pytest.raises(ValueError, match="Unexpected CounterFact snapshot"):
        rel.extract(path, dest)
    # Keep the model real and replace only the two remote loaders.
    model = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            hidden_size=16,
            intermediate_size=20,
            num_hidden_layers=1,
            num_attention_heads=2,
            vocab_size=9,
        )
    )
    tok = SimpleNamespace(encode=lambda s, **_kw: [1] if s == " A" else [2])
    monkeypatch.setattr(rel.AutoTokenizer, "from_pretrained", lambda *_a, **_kw: tok)
    monkeypatch.setattr(rel.AutoModelForCausalLM, "from_pretrained", lambda *_a, **_kw: model)
    monkeypatch.setattr(rel, "DIGEST", hashlib.sha256(path.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match="Need 96 subjects"):
        rel.extract(path, dest)
    path.write_text(json.dumps(fixture_rows()))
    monkeypatch.setattr(rel, "DIGEST", hashlib.sha256(path.read_bytes()).hexdigest())
    rel.extract(path, dest)
    assert not model.base_model.final_layer_norm._forward_pre_hooks
    probe.report(dest, path)
    result = json.loads(path.read_text())
    assert len(result["development"]) == 2
    assert result["test"]["n"] == 256
    assert result["cases"] == list(range(128, 224))
