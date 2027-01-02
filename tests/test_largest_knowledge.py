"""Run the cross-benchmark readout on a tiny Llama model."""

import json
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from scripts.knowledge import largest as b


class Tokenizer:
    """Send one token per word to exercise multi-token scoring."""

    def __call__(self, texts, **_kw):
        return {"input_ids": [self.encode(s) for s in texts]}

    def encode(self, text, **_kw):
        """Generate test IDs."""
        return [1] * len(text.split())


def tiny():
    """Make a small causal transformer with RMS normalization."""
    return LlamaForCausalLM(
        LlamaConfig(
            hidden_size=16,
            num_key_value_heads=2,
            intermediate_size=20,
            num_hidden_layers=1,
            num_attention_heads=2,
            vocab_size=9,
        )
    ).eval()


def item():
    """Return one multiple-choice control."""
    return SimpleNamespace(context="question", options=[" first", " second word"], right=0)


def test_report(tmp_path, monkeypatch):
    """Test every panel with fixed identities and one active ARC prompt."""
    model = tiny()
    cf = dict(
        requested_rewrite=dict(subject="Name", prompt="{} is", target_new=dict(str="new")),
        paraphrase_prompts=["one", "two"],
    )
    z = dict(subject="Name", src="question", rephrase="source", loc="other", alt="new")
    r = dict(subject="Name", relation_id="P27", question="q", target_new=dict(str="new"))
    mq = dict(
        case_id=1,
        requested_rewrite=[r],
        new_single_hops=[dict(question="q", answer="new")],
        questions=["other"],
        new_answer="alt",
    )
    data = {"cf": [cf] * 22000, "z": [z] * 20000, "m": [mq]}
    monkeypatch.setattr(b, "load", lambda *_a: (model, Tokenizer()))
    monkeypatch.setattr(b.external, "read", lambda path, _hash: data[path])
    monkeypatch.setattr(b, "read_items", lambda _bench: [item()])
    # Make the ARC test take the nontrivial scoring path.
    with torch.no_grad():
        masks = b.arc_gate(
            model, Tokenizer(), (torch.zeros(16), torch.zeros(16, 4)), data["cf"], [item()]
        )
    assert not masks[0].any()
    monkeypatch.setattr(b, "arc_gate", lambda *_a: (torch.tensor([True]), torch.tensor([2])))
    path = tmp_path / "output"
    b.run("cf", "z", "m", path)
    result = json.loads(path.read_text())
    assert result["restored"] == 8
    assert result["arc"]["n"] == len(result["arc"]["opened"]) == 1
    assert result["zsre"]["edit"][0][1] == 32
    assert len(result["mquake"]) == 2
    assert not model.base_model.norm._forward_pre_hooks


@torch.inference_mode()
def test_bad_scores():
    """Reject nonfinite option distributions."""
    model = tiny()
    model.get_output_embeddings().weight.fill_(float("nan"))
    with pytest.raises(ValueError, match="Nonfinite option"):
        b.option_scores(model, Tokenizer(), item(), 2)
