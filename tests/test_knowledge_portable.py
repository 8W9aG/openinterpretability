"""Portable scoring, numerical guards and cumulative stream retention."""

import json

import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, LlamaConfig, LlamaForCausalLM

from scripts.knowledge import portable as p
from scripts.knowledge import stream as s


def tokenize(texts, **kwargs):
    """Provide deterministic nonempty ragged inputs."""
    return {"input_ids": [[len(t) % 8, 2] if "Multi" in t else [len(t) % 8] for t in texts]}


def model():
    """Return a small CPU checkpoint."""
    return GPTNeoXForCausalLM(
        GPTNeoXConfig(
            hidden_size=16,
            intermediate_size=20,
            num_hidden_layers=1,
            num_attention_heads=2,
            vocab_size=9,
        )
    ).eval()


def test_portable(tmp_path, monkeypatch):
    """Run both reports and verify the two-order counts."""
    m = model()
    row = dict(
        requested_rewrite=dict(subject="A", prompt="{} is", target_new={"str": "X"}),
        paraphrase_prompts=["B", "C"],
    )
    source = [row] * 22000
    monkeypatch.setattr(p.AutoTokenizer, "from_pretrained", lambda *_a, **_kw: tokenize)
    monkeypatch.setattr(p.AutoModelForCausalLM, "from_pretrained", lambda *_a, **_kw: m)
    monkeypatch.setattr(p, "read", lambda *_a: source)
    monkeypatch.setattr(s, "read", lambda *_a: source)
    monkeypatch.setattr(s, "SIZES", (2, 4))
    path = tmp_path / "result"
    p.run(next(iter(p.MODELS)), "cpu", None, path)
    result = json.loads(path.read_text())
    assert result["edit"][1][1] == 64
    assert result["gallery_bytes"] == 32 * 16 * 4
    s.run(None, path, "cpu")
    data = json.loads(path.read_text())
    assert [r["n"] for r in data] == [2, 4, 2, 4]
    assert data[1]["prior"] == data[0]["direct"]
    assert all(r["retained"] <= r["prior"] for r in data)
    with pytest.raises(ValueError, match="single-token"):
        s.synthetic(lambda *_a, **_kw: {"input_ids": [[0, 1]]}, 1)


@torch.inference_mode()
def test_nonfinite():
    """Never count NaN argmax as an answer."""
    m = model()
    m.get_output_embeddings().weight.fill_(float("nan"))
    with pytest.raises(ValueError, match="Nonfinite logits"):
        p.top(m, [[1]], torch.tensor([1]), torch.tensor([True]), 1)
    m.get_input_embeddings().weight.fill_(float("nan"))
    with pytest.raises(ValueError, match="Nonfinite residual"):
        p.residual(m, m.base_model.final_layer_norm, [[1]])


@torch.inference_mode()
def test_rms():
    """Check greedy extension, early stop and the RMSNorm adapter."""
    m = LlamaForCausalLM(
        LlamaConfig(
            hidden_size=16,
            num_key_value_heads=2,
            intermediate_size=20,
            num_hidden_layers=1,
            num_attention_heads=2,
            vocab_size=9,
        )
    ).eval()
    m.get_output_embeddings().weight.zero_()
    assert p.complete(m, [[1]], torch.tensor([1]), [[1, 0]]).item()
    assert not p.complete(m, [[1]], torch.tensor([0]), [[1, 0]]).item()
