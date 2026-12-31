"""Check prompt isolation, overlapping subjects and scoring on a tiny model."""

import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from scripts.knowledge import counterfact as cf


def example(i):
    """Construct a rewrite with two distinct one-token targets."""
    return dict(
        case_id=i,
        requested_rewrite=dict(
            subject=f"Name{i}",
            relation_id="P19",
            prompt="{} was born in",
            target_new={"str": "new"},
            target_true={"str": "old"},
        ),
        paraphrase_prompts=[f"Name{i} came from", f"Birth of Name{i}"],
        neighborhood_prompts=["Nobody was born in"],
    )


def encode(s, add_special_tokens=False):
    """Use different lengths to exercise padding."""
    assert not add_special_tokens
    return {" new": [1], " old": [2]}.get(s, [3] * len(s.split()))


def test_split():
    """Prohibit template leakage and require whole subject boundaries."""
    assert cf.split([], encode) == ([], {}, [])
    rows = [example(i) for i in range(101)]
    rows[100]["paraphrase_prompts"].append("Other")
    keys, templates, tests = cf.split([rows[0], *rows], encode)
    assert len(keys) == 100
    assert len(tests) == 800
    assert templates == {"P19": {"{} came from", "Birth of {}"}}
    assert cf.route("Name100 was born in", keys, templates) == [-1] * 3
    assert cf.route("Name10 was born in", keys, templates) == [10] * 3
    assert cf.route("Name10 came from", keys, templates) == [-1, 10, 10]
    assert cf.route("The surname of Name10 is", keys, templates) == [-1, 10, -1]
    assert cf.split([example(1)], encode)[1] == {}


def test_command(monkeypatch, tmp_path):
    """Reject stale data, exercise scoring, and ensure hooks are removed."""
    src = tmp_path / "input"
    dst = tmp_path / "output"
    src.write_text(json.dumps([example(1)]))
    monkeypatch.setattr(sys, "argv", ["pilot", str(src), str(dst)])
    with pytest.raises(ValueError, match="Unexpected CounterFact snapshot"):
        runpy.run_path(cf.__file__, run_name="__main__")
    monkeypatch.setattr(cf, "DIGEST", cf.hashlib.sha256(src.read_bytes()).hexdigest())
    model = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            hidden_size=32,
            intermediate_size=48,
            num_hidden_layers=1,
            num_attention_heads=4,
            vocab_size=8,
        )
    )
    monkeypatch.setattr(cf.AutoModelForCausalLM, "from_pretrained", lambda *_a, **_kw: model)
    monkeypatch.setattr(
        cf.AutoTokenizer, "from_pretrained", lambda *_a, **_kw: SimpleNamespace(encode=encode)
    )
    monkeypatch.setattr(torch, "set_num_threads", lambda _n: None)
    cf.main()
    records = json.loads(dst.read_text())["records"]
    assert len(records) == 8
    assert records[0]["routes"] == [0] * 3
    assert records[0]["top"][1:] == [1] * 3
    assert records[0]["new_wins"][1:] == [True] * 3
    assert len(set(records[3]["top"])) == 1
    assert records[-1]["kind"] == "wrong_relation"
    assert not model.base_model.final_layer_norm._forward_pre_hooks


def test_published_counts():
    """Check all published arms and manual overlap decisions against raw outputs."""
    data = json.loads((Path(cf.__file__).parent / "run/counterfact.json").read_text())
    assert (data["hash"], data["revision"]) == (cf.DIGEST, cf.REVISION)
    rows = data["records"]
    assert len(rows) == 1700
    assert len({r["case"] for r in rows}) == 100
    for kind, expected in [
        ("direct", [0, 100, 100, 100]),
        ("paraphrase", [0, 0, 200, 200]),
        ("neighbor", [0, 1, 5, 5]),
        ("unrelated", [0, 0, 200, 38]),
        ("wrong_relation", [0, 0, 200, 76]),
    ]:
        group = [r for r in rows if r["kind"] == kind]
        assert [sum(r["top"][i] != r["top"][0] for r in group) for i in range(4)] == expected
    for kind, total in [("direct", 100), ("paraphrase", 200)]:
        group = [r for r in rows if r["kind"] == kind]
        assert len(group) == total
        assert all(r["top"][3] == r["new"] and r["new_wins"][3] for r in group)
    neighbors = [r for r in rows if r["kind"] == "neighbor"]
    assert len(neighbors) == 1000
    assert sum(r["new_wins"][0] for r in neighbors) == 253
    assert sum(r["new_wins"][3] for r in neighbors) == 255
    assert sum(len(set(r["top"])) == 1 for r in neighbors) == 995
