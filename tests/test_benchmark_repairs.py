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


def test_batches(tiny):
    items = [Question("abc", ("xy",))] + [Question("x", ("b",))] * 63 + [Question("abcd", ("z",))]
    first, second = list(rp.prepare(tiny.tokenizer, items))
    ids, rows, cols, targets, owners = first
    assert ids.shape == (64, 4)
    assert ids[0].tolist() == [24, 0, 0, 0]
    assert ids[-1].tolist() == [1, 2, 3, 24]
    assert owners == [*range(1, 64), 0, 0]
    assert rows.tolist() == [*range(64), 63]
    assert cols.tolist() == [0] * 63 + [2, 3]
    assert targets.tolist() == [2] * 63 + [24, 25]
    assert second[-1] == [64]


def test_width(tiny):
    model = tiny.model
    mlp = model.gpt_neox.layers[-1].mlp
    x = torch.ones(1, 2, 16)
    base = mlp(x)
    with rp.change(model, "width") as extra:
        assert torch.equal(mlp(x), base)
        with torch.no_grad():
            extra.w2.fill_(1)
            extra.b1.fill_(1)
        delta = torch.nn.functional.gelu(x @ extra.w1.T + 1).sum(-1, keepdim=True)
        torch.testing.assert_close(mlp(x), base + delta)
    assert torch.equal(mlp(x), base)
    assert rp.change(model.to("meta"), "depth").w1.device.type == "meta"


def test_rank_and_seed(tiny):
    first, second = (rp.change(tiny.model, "B") for _ in range(2))
    a = first.parameters()[0]
    assert a.shape == (1, 32)
    assert torch.equal(a, second.parameters()[0])


def test_projection(tiny, monkeypatch):
    model = tiny.model
    ids = torch.tensor([[1, 2], [2, 3]])
    rows, cols = torch.arange(2), torch.tensor([1, 0])
    expected = model(ids).logits[rows, cols]
    original = model.gpt_neox.forward

    def check(**kwargs):
        assert kwargs["use_cache"] is False
        return original(**kwargs)

    monkeypatch.setattr(model.gpt_neox, "forward", check)
    torch.testing.assert_close(rp.logits(model, ids, rows, cols), expected)


@pytest.mark.parametrize("anneal", [False, True])
def test_fit_batches_and_rates(monkeypatch, tiny, anneal):
    weights = torch.zeros(1, 32, requires_grad=True)
    adapter = SimpleNamespace(parameters=lambda: [weights])
    rows = [dict(prompt=chr(65 + i), token="x") for i in range(20)]
    batches = []
    rates = []
    original_step = torch.optim.Adam.step

    def observe(opt):
        rates.append(opt.param_groups[0]["lr"])
        original_step(opt)

    def read(model, ids, index, last):
        assert index.tolist() == list(range(len(ids)))
        batches.append(ids[:, 0].tolist())
        return weights.expand(len(ids), -1)

    monkeypatch.setattr(torch.optim.Adam, "step", observe)
    monkeypatch.setattr(rp, "logits", read)
    # An implicit device would put the labels on meta instead of the model device.
    with torch.device("meta"):
        assert rp.fit(tiny.model, tiny.tokenizer, rows, adapter, anneal) == 20
    assert batches[0] == random.Random(15498).sample(range(1, 21), 16)
    assert batches[-1] == list(range(1, 21))
    factors = [i / 10 for i in range(1, 11)] + [1] * 10 + [i / 20 for i in range(20, 0, -1)]
    assert rates == pytest.approx([0.003 * f for f in factors] if anneal else [0.003] * 40)
