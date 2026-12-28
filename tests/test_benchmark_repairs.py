"""Check proxy-only repairs with a small six-layer causal model."""

import json
import random
from types import SimpleNamespace

import pytest
import torch
from click.testing import CliRunner
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from openinterpretability.capability.definitions import ARC_EASY, LAMBADA, Question
from openinterpretability.capability.run import score_items
from openinterpretability.fix.benchmark import repairs as rp


@pytest.fixture
def tiny():
    torch.manual_seed(12)
    model = GPTNeoXForCausalLM(
        GPTNeoXConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=6,
            num_attention_heads=2,
            rotary_pct=0.5,
        )
    ).eval()
    tok = SimpleNamespace(encode=lambda text, add_special_tokens: [ord(c) % 32 for c in text])
    return SimpleNamespace(model=model, tokenizer=tok)


def test_same_rules(tiny):
    for bench, items in [
        (
            ARC_EASY,
            [
                Question("a", ("bc", "bc"), 1),
                Question("abc", ("d", "ded")),
                Question("abc", ("e", "a"), 1),
            ],
        ),
        (LAMBADA, [Question("xyz", ("yz",)), Question("x", ("a",))]),
    ]:
        model, tok = tiny.model, tiny.tokenizer
        expected = score_items(model, tok, bench, items)
        assert rp.score(model, items, list(rp.prepare(tok, items))) == expected
        if bench == ARC_EASY:
            assert expected[0] == "0"


def test_groups(tmp_path, monkeypatch, tiny):
    path = tmp_path / "input"
    out = tmp_path / "marks"
    args = ["--proxies", str(path), "--out", str(out)]
    invoke = CliRunner().invoke
    meta = dict(table="metadata", model=rp.family.MODEL, benchmark=LAMBADA.name)
    rows = [meta]

    def save():
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    save()
    questions = [Question("test" + str(i), ("z",)) for i in range(10)]
    monkeypatch.setattr(
        rp, "read_items", lambda b: questions if b == LAMBADA else [Question("arc", ("b", "d"))]
    )
    assert "Need at least 16" in invoke(rp.run, args).output
    for arm in ("surface", "mechanism"):
        rows.extend(
            dict(table="proxy", arm=arm, prompt="abc" + str(i), token="x", matched=i < 16)
            for i in range(20)
        )
    save()
    tests, groups = rp.datasets(path)
    assert tests == {
        "lambada-openai": [q for i, q in enumerate(questions) if i not in rp.diagnosis_part(10)],
        "arc-easy": [Question("arc", ("b", "d"))],
    }
    assert groups == dict(
        matched=rows[21:37],
        missed=rows[21:],
        surface=rows[1:21],
        random=random.Random(15498).sample(rows[21:], 16),
    )
    monkeypatch.setattr(rp, "_load_runner", lambda *args: tiny)
    monkeypatch.setattr(rp.keep, "sample_windows", lambda tok, n: [torch.tensor([[1, 2, 3]])])
    monkeypatch.setattr(rp.keep, "verified_records", lambda *args: list(range(24)))
    monkeypatch.setattr(rp.keep, "readings", lambda runner, r: dict(passes=r % 2 == 0))
    result = invoke(rp.run, args, catch_exceptions=False)
    assert result.exit_code == 0
    data = list(map(json.loads, out.read_text().splitlines()))
    assert len(data) == 12
    assert data[0]["kl"] == 0
    assert [r["arm"] for r in data] == [
        "base",
        "B",
        "B",
        "C",
        "C",
        "depth",
        "depth",
        "width",
        "width",
        "depth",
        "depth",
        "depth",
    ]
    assert [r["anneal"] for r in data] == [False] + [False, True] * 4 + [False] * 3
    assert [r["group"] for r in data[1:]] == ["matched"] * 8 + ["random", "missed", "surface"]
    assert [r["parameters"] for r in data[1:]] == [144] * 2 + [288] * 2 + [2128] * 7
    for r in data[1:]:
        assert r["kl"] > 0
        assert r["registry"].count("1") == 12
        assert len(r[LAMBADA.name]) == 8 and len(r[ARC_EASY.name]) == 1
        assert r["train"] == len(groups[r["group"]])
        assert 0 <= r["fitted"] <= r["train"]
    assert "Output already exists" in invoke(rp.run, args).output
    rows[1].update(prompt="ar", token="c")
    save()
    with pytest.raises(ValueError, match="arc-easy"):
        rp.datasets(path)
    for invalid in ([], [dict(meta, model="other")], [dict(meta, benchmark="other")]):
        rows = invalid
        save()
        assert "Expected LAMBADA" in invoke(rp.run, args[:-1] + [str(tmp_path / "new")]).output
