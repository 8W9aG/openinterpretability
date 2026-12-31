"""Exercise held-out splits, greedy continuation and native rollback."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from scripts.knowledge import evaluate_gate as ev
from scripts.knowledge import external as e


def record(i):
    """Construct one source in interleaved order."""
    s = f"Person{i}"
    return dict(
        case_id=i,
        requested_rewrite=dict(
            subject=s,
            relation_id=e.RELATIONS[i % 4],
            prompt="Origin of {} is",
            target_new={"str": "A"},
            target_true={"str": "B"},
        ),
        paraphrase_prompts=[s + " first", s + " second"],
    )


def source(i):
    """Return a natural question in a separate gallery."""
    name = f"User{i}"
    rel = ["birthplace", "nationality", "native language", "occupation"][i % 4]
    return dict(
        subject=name,
        src=f"What is the {rel} of {name}?",
        rephrase="Question",
        answers=["B"],
        alt="A",
        loc="nq question: where",
    )


def test_screen(tmp_path):
    """Test guards, aliases, unrelated templates and duplicate subjects."""
    f = tmp_path / "file"
    f.write_text("[]")
    with pytest.raises(ValueError, match="Unexpected benchmark snapshot"):
        e.read(f, "bad")
    with pytest.raises(ValueError, match="Insufficient distinct subjects"):
        e.balance([], set(), 8)
    tok = SimpleNamespace(encode=lambda _s: [1])
    skip = [record(i) for i in range(2)]
    skip[0]["requested_rewrite"]["relation_id"] = "UNKNOWN"
    assert not list(e.cf_rows([{}] * 126 + skip + [{}] * 5000, tok))
    assert not list(e.zs_rows([dict(source(0), src="Question")], tok))
    assert e.form("The birthplace of Ada is!", "Ada") == e.form(e.FORMS[0][0], "{}")


def test_greedy(monkeypatch):
    """A prefix failure must stop later evaluation."""
    monkeypatch.setattr(ev, "forward", lambda *_a: torch.eye(3)[[2]])
    assert ev.greedy(None, [[0]], [1], [[1, 2]]).tolist() == [True]
    assert ev.greedy(None, [[0]], [1], [[2, 2]]).tolist() == [False]


def test_joint(tmp_path, monkeypatch):
    """Reload the native weights and verify exact restoration on a tiny model."""
    cf, zs, path = [tmp_path / n for n in ("cf", "zs", "result")]
    rows = [record(i) for i in range(32)]
    known = record(100)
    known["requested_rewrite"]["prompt"] = e.FORMS[0][0]
    cf.write_text(json.dumps([record(900)] * 126 + [known, *rows] + [record(901)] * 5000))
    zs.write_text(json.dumps([source(1), *[source(i) for i in range(32)]]))
    monkeypatch.setattr(e, "DIGEST", hashlib.sha256(cf.read_bytes()).hexdigest())
    monkeypatch.setattr(e, "ZSRE", hashlib.sha256(zs.read_bytes()).hexdigest())
    # Keep the transformer small but use real final-layer activations.
    model = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            hidden_size=16,
            intermediate_size=20,
            num_hidden_layers=1,
            num_attention_heads=2,
            vocab_size=9,
        )
    ).eval()
    tok = SimpleNamespace(encode=lambda s: [1] if s == " A" else [2])
    cache = dict(cases=[(i, "Unknown", 1, 2) for i in range(96)], seqs=[[1]] * 800)
    original = ev.projection(model).weight.detach().clone()
    ev.run(model, tok, cache, cf, zs, path)
    report = json.loads(path.read_text())
    assert report["cf_ids"] == list(range(32))
    assert report["zs_counts"] == [8] * 4
    assert report["native"]["rollback"]
    assert report["base"]["changes"][0] == 0
    assert report["zsre"]["multi"] == 0
    assert torch.equal(original, ev.projection(model).weight)
