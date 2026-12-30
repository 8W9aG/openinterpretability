"""Check the full-set width limit, sharing, stable assignments and portable export."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts.arc_anneal.full_data import indices, reword
from scripts.arc_anneal.full_export import ExtraWidth
from scripts.arc_anneal.full_fit import positions, prune
from scripts.arc_anneal.full_keys import anchors, partition
from scripts.arc_anneal.full_repair import exchange
from scripts.arc_anneal.full_score import checks
from scripts.arc_anneal.scale_data import SCALE


def test_order_and_wording():
    """Preserve every item once and keep the earlier sample at the front."""
    order = indices()
    assert sorted(order) == list(range(2376))
    assert order[:500] == SCALE["test"]
    assert reword(0, None) == SCALE["wordings"][0]
    assert reword(501, SimpleNamespace(context="Question: Which one?\nAnswer:")) == "What one?"
    assert reword(502, SimpleNamespace(context="Question: Name it.\nAnswer:")).endswith("Name it.")


def test_shared_context():
    """Two identical contexts can require one detector to repair two verdicts."""
    events = torch.tensor([[0] * 4, [0, 1, 0, 1], [0, 0, 1, 1], [0, 1, 0, 1], [0] * 4])
    d = dict(
        events=events,
        base=torch.zeros(2),
        right=torch.ones(2, dtype=torch.long),
        greedy=False,
        values=torch.tensor([0.0, -1.0, 0.0, -1.0]),
    )
    ix = positions(d)
    assert ix.tolist() == [0]
    assert anchors(d, ix).tolist() == [True]
    assert prune(d, ix, torch.tensor([-1.0, 0.0, -1.0, 0.0])) == [0]
    assert prune(dict(d, right=torch.zeros(2, dtype=torch.long)), ix, d["values"]) == []


def test_partition_exchange():
    """Check deterministic pairing and preserve anchors after a swap."""
    single = torch.tensor([True] * 6 + [False] * 2)
    features = torch.eye(8)
    g = partition(single, features, 3, 1)
    assert torch.equal(g, partition(single, features, 3, 1))
    new, _ = exchange(g, single, torch.tensor([0]), 1)
    assert not torch.equal(g, new)
    assert new.sum(1).tolist() == [1] * 8
    assert new[single].sum(0).tolist() == [2] * 3
    with pytest.raises(ValueError, match="anchor"):
        partition(single, features, 4, 1)


def test_strict_limit():
    """708 units barely fit the growth limit. Net gains cannot offset nearby losses."""
    text = dict(kl=0.001, n=32768, opened=32, leak=0)
    scores = dict(
        target=dict(right=2376),
        lambada=dict(lost=1, base=1171, right=1171),
        near=dict(lost=5, base=524),
        fresh=dict(lost=0, base=510),
    )
    audit = [dict(lost=[0, 1])] * 708
    assert all(checks(scores, text, 708, audit).values())
    assert not checks(scores, text, 709, audit)["scale"]
    assert not checks(scores, dict(text, opened=33), 708, audit)["passthrough"]
    assert not checks(scores, text, 708, audit[:-1])["sharing"]
    scores["near"].update(lost=6, gained=8)
    assert not checks(scores, text, 708, audit)["neighbour"]


@pytest.mark.parametrize(("act", "expected"), [("relu", 4.0), ("jumprelu", 5.0)])
def test_parallel_width(act, expected):
    """The original layer remains active and the new branch adds zero below threshold.

    Args:
        act: Activation in the additional branch.
        expected: Positive output including the original branch.
    """
    layer = ExtraWidth(nn.Identity(), 1, 1, act)
    with torch.no_grad():
        layer.read.weight.fill_(1)
        layer.read.bias.zero_()
        layer.write.weight.fill_(1)
    assert layer(torch.tensor([[-1.0], [0.0], [2.0]])).flatten().tolist() == [-1, 0, expected]
    with pytest.raises(ValueError, match="activation"):
        ExtraWidth(nn.Identity(), 1, 1, "unknown")


def test_local_export_roundtrip(tmp_path):
    """Check the complete model after reloading without the original checkpoint.

    Args:
        tmp_path: Temporary checkpoint directory.
    """
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, PreTrainedTokenizerFast

    from scripts.arc_anneal.full_export import export, reload_export

    config = GPTNeoXConfig(
        vocab_size=8,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        max_position_embeddings=16,
    )
    base = GPTNeoXForCausalLM(config).eval()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel({"x": 0, "[UNK]": 1}, unk_token="[UNK]"))
    )
    # A nonconstant residual change must survive normalisation and reach the logits.
    p = dict(k=torch.zeros(1, 16), b=torch.ones(1), w=torch.arange(16).float()[None, :], act="relu")
    tokens = torch.tensor([[0, 0]])
    before = base(tokens).logits
    export(base, tokenizer, p, tmp_path)
    after, tok = reload_export(tmp_path, "cpu")
    assert tok.encode("x") == [0]
    assert torch.equal(before, base(tokens).logits)
    assert not torch.allclose(before, after(tokens).logits)
    assert torch.equal(after.gpt_neox.layers[-1].mlp.write.weight, p["w"].T)


def test_development_rollback():
    """Restore only the unit that starts opening on a development input."""
    from scripts.arc_anneal.text_guard import rollback

    old = dict(k=torch.eye(2), b=torch.tensor([-2.0, 0.0]), act="relu")
    p = dict(k=2 * torch.eye(2), b=torch.ones(2), act="relu")
    assert rollback(p, old, torch.ones(1, 2)) == 1
    torch.testing.assert_close(p["k"], torch.diag(torch.tensor([1.0, 2.0])))
    torch.testing.assert_close(p["b"], torch.tensor([-2.0, 1.0]))


def test_complete_replay_records():
    """Match every fresh benchmark score and require distinct deletion losses."""
    import json

    from scripts.arc_anneal.data import ROOT

    scores = {
        (row["arm"], row["seed"]): row
        for row in map(json.loads, (ROOT / "full-results.jsonl").read_text().splitlines())
        if row["arm"] in {"selected", "guard-relu", "guard-jumprelu"}
    }
    replay = list(map(json.loads, (ROOT / "full-replay.jsonl").read_text().splitlines()))
    assert len(scores) == 9
    assert len(replay) == len({(r["trial"], r["seed"], r["score"]) for r in replay}) == 18
    # The independent scorer stores one bit per question in source order.
    for record in replay:
        row = scores[record["trial"], record["seed"]]
        field = {"arc-easy-stop": "right", "arc-easy": "standard"}[record["score"]]
        assert len(record["answers"]) == 2376
        assert record["answers"].count("1") == record["right"] == row["scores"]["target"][field]
        assert row["scores"]["target"]["right"] == 2376
        assert row["passed"] == (row["arm"] != "selected")
        assert len(row["audit"]) == 708
        assert all(len(set(a["lost"])) >= 2 for a in row["audit"])
