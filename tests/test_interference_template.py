"""A corpus sample inside a chat template, and the template-or-tuning script (#5126)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.interference import keep, template
from tests.conftest import FakeTokenizer, ToyModel


class Render(FakeTokenizer):
    """A template with a system turn around the user's text."""

    def __init__(self, system: str = "<s>"):
        self.system = system

    def apply_chat_template(self, turns, tokenize, add_generation_prompt):
        return self.system + turns[-1]["content"] + "</u>"


def _runner(seed=0):
    torch.manual_seed(seed)
    return NeuronHookRunner(ToyModel().eval(), FakeTokenizer())


def test_chat_sample_marks_the_documents_own_tokens(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in ("abc", "  ", "defg")))
    sample = template.chat_sample(Render(), FakeTokenizer(), corpus, tokens=5)
    assert len(sample) == 2  # the blank document is skipped, and 3 + 4 tokens reach 5
    first = sample[0]
    assert first["ids"].shape == (1, len("<s>abc</u>"))
    assert first["text"].tolist() == [False] * 3 + [True] * 3 + [False] * 4


def test_chat_sample_refuses_a_corpus_with_no_text(tmp_path):
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps({"text": " "}) + "\n")
    with pytest.raises(ValueError, match="no document tokens"):
        template.chat_sample(Render(), FakeTokenizer(), corpus)


def test_chat_columns_split_text_and_template_tokens(tmp_path):
    runner = _runner()
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps({"text": "abcd"}) + "\n")
    sample = template.chat_sample(Render(), FakeTokenizer(), corpus, tokens=4)
    cols = template.chat_columns(runner, sample, {1: [2, 0]})
    assert cols[1]["text"].shape == (4, 2) and cols[1]["template"].shape == (7, 2)
    full = runner.layer_activations({"input_ids": sample[0]["ids"]}, [1])[1][0]
    assert torch.allclose(cols[1]["text"][:, 1], full[3:7, 0])


def test_the_chat_reading_can_use_another_models_template():
    runner = _runner()
    unit = SimpleNamespace(strengths=lambda r, text: [torch.arange(len(text), dtype=torch.float)])
    own = keep.chat_strength(runner, unit, "ab", Render("<s>"))
    other = keep.chat_strength(runner, unit, "ab", Render("<longer>"))
    assert own == 4.0 and other == 9.0  # the text's last token, after each system prompt


def _script():
    path = Path(__file__).resolve().parents[1] / "scripts" / "template_tuning.py"
    spec = importlib.util.spec_from_file_location("template_tuning", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _read(passes, spec=1.0, sens=1.0):
    return {"passes": passes, "specificity": spec, "sensitivity": sens}


def test_compare_counts_each_change_with_paired_tests():
    script = _script()
    rows = [
        {"base_plain": _read(True), "base_chat": _read(True, sens=0.8),
         "instruct_plain": _read(True), "instruct_chat": _read(False, sens=0.5),
         "base_chat_tset": _read(True), "instruct_chat_tset": _read(True)},
        {"base_plain": _read(True), "base_chat": _read(False, sens=0.5),
         "instruct_plain": _read(False, spec=0.7), "instruct_chat": _read(False, sens=0.5),
         "base_chat_tset": _read(False, sens=0.5), "instruct_chat_tset": _read(True)},
        {"base_plain": _read(False), "base_chat": _read(True),
         "instruct_plain": _read(True), "instruct_chat": _read(True),
         "base_chat_tset": _read(True), "instruct_chat_tset": _read(True)},  # left out
    ]  # fmt: skip
    changes = {c["change"]: c for c in script.compare(rows)}
    assert changes["template"]["lost"] == 1 and changes["template"]["poles"] == 2
    assert changes["tuning_plain"]["specificity"] == {"mean_change": -0.15, "down": 1, "up": 0,
                                                      "p_sign": 1.0}  # fmt: skip
    assert changes["tuning_chat"]["lost"] == 1 and changes["tuning_chat"]["gained"] == 0
    assert changes["template_tset"]["lost"] == 1 and changes["template_tset"]["keep_after"] == 1
    assert changes["tuning_chat_tset"]["gained"] == 1 and changes["tuning_chat_tset"]["lost"] == 0
    head = script.summary(rows, "M")
    assert head["reproduced"] == 2 and head["keeps"]["instruct_chat"] == 0
    assert head["keeps"]["instruct_chat_tset"] == 2


def test_binomial_p_is_two_sided_and_capped():
    script = _script()
    assert script.binomial_p(0, 0) == 1.0
    assert script.binomial_p(5, 10) == 1.0
    assert script.binomial_p(0, 5) == pytest.approx(2 / 32)


def test_chat_stats_reads_each_pole_on_text_and_template(tmp_path):
    script = _script()
    base, instruct = _runner(0), _runner(1)
    corpus = tmp_path / "corpus.jsonl"
    corpus.write_text(json.dumps({"text": "abcdefgh"}) + "\n")
    sample = template.chat_sample(Render(), FakeTokenizer(), corpus, tokens=8)
    ident = lambda n, pole: SimpleNamespace(layer=1, neuron_idx=n, pole=pole,  # noqa: E731
                                            slug=f"M/L1/N{n}-{pole}")  # fmt: skip
    records = [SimpleNamespace(submission=SimpleNamespace(identifier=ident(2, p)))
               for p in ("positive", "negative")]  # fmt: skip
    stats = script.chat_stats(base, instruct, sample, records)
    pos, neg = stats["M/L1/N2-positive"], stats["M/L1/N2-negative"]
    assert pos["pearson_chat"] == neg["pearson_chat"]  # one neuron, one correlation
    assert pos["template_base"] >= 0 and neg["template_base"] >= 0


def test_window_sample_wraps_each_plain_window_as_one_turn():
    batches = [torch.tensor([[1, 2, 3], [4, 5, 6]]), torch.tensor([[7, 8, 9]])]
    sample = template.window_sample(Render(), FakeTokenizer(), batches)
    assert len(sample) == 3  # every window of every batch
    assert sample[1]["ids"].shape == (1, len("<s>def</u>"))
    assert sample[1]["text"].tolist() == [False] * 3 + [True] * 3 + [False] * 4
    assert sample[2]["ids"][0, 3:6].tolist() == FakeTokenizer().encode("ghi")


def test_window_sample_skips_a_window_with_no_text():
    class Blank(FakeTokenizer):
        def decode(self, ids):
            return "  " if ids[0] == 1 else "ab"

    sample = template.window_sample(Render(), Blank(), [torch.tensor([[1, 1], [2, 2]])])
    assert len(sample) == 1 and int(sample[0]["text"].sum()) == 2


def _records(*poles, neuron=2):
    ident = lambda pole: SimpleNamespace(layer=1, neuron_idx=neuron, pole=pole,  # noqa: E731
                                         slug=f"M/L1/N{neuron}-{pole}")  # fmt: skip
    return [SimpleNamespace(submission=SimpleNamespace(identifier=ident(p))) for p in poles]


def test_matched_stats_scale_each_model_by_the_base_models_plain_maximum():
    script = _script()
    base, instruct = _runner(0), _runner(1)
    batches = [torch.tensor([[1, 2, 3, 4, 5, 6]])]
    sample = template.window_sample(Render(), FakeTokenizer(), batches)
    stats = script.matched_stats(base, instruct, batches, sample, _records("positive", "negative"))
    plain = keep.layer_columns(base, batches, 1, [2])[:, 0]
    cols = {name: template.chat_columns(r, sample, {1: [2]})[1]["text"][:, 0]
            for name, r in (("base", base), ("instruct", instruct))}  # fmt: skip
    for pole in ("positive", "negative"):
        got, top = stats[f"M/L1/N2-{pole}"], keep.pole_max(plain, pole)
        assert got["pearson_matched"] == keep.pearson(cols["base"], cols["instruct"])
        for name in ("base", "instruct"):
            want = keep.pole_max(cols[name], pole) / top if top > 0 else None
            assert got[f"tset_{name}"] == pytest.approx(want)


def test_matched_stats_give_no_scale_when_the_plain_maximum_is_zero(monkeypatch):
    script = _script()
    base, instruct = _runner(0), _runner(1)
    monkeypatch.setattr(script, "layer_columns", lambda r, b, layer, n: torch.zeros(4, len(n)))
    batches = [torch.tensor([[1, 2, 3, 4]])]
    sample = template.window_sample(Render(), FakeTokenizer(), batches)
    got = script.matched_stats(base, instruct, batches, sample, _records("positive"))
    assert got["M/L1/N2-positive"]["tset_base"] is None
    assert got["M/L1/N2-positive"]["tset_instruct"] is None


def test_only_keeps_the_poles_of_an_earlier_results_file(tmp_path):
    script = _script()
    records = _records("positive", "negative")
    earlier = tmp_path / "results.jsonl"
    earlier.write_text(
        json.dumps({"table": "summary", "slug": "M/L1/N2-negative"})
        + "\n\n"
        + json.dumps({"table": "pole", "slug": "M/L1/N2-positive"})
        + "\n"
    )
    assert script.only(records, None) == records
    assert script.only(records, earlier) == records[:1]


def test_pole_row_reads_each_condition_at_its_own_scale(monkeypatch):
    script = _script()
    calls = []

    def fake(runner, record, scale_factor=1.0, chat=False, template=None):
        calls.append((runner, scale_factor, chat, template))
        return len(calls)

    monkeypatch.setattr(script, "readings", fake)
    record = _records("positive")[0]
    stats = {"ratio": 0.5, "pearson": 0.9, "pearson_matched": 0.8, "tset_base": 0.25,
             "tset_instruct": None, "pearson_chat": 0.7}  # fmt: skip
    row = script.pole_row("B", "I", "R", record, stats)
    assert calls == [
        ("B", 1.0, False, None), ("B", 1.0, True, "R"), ("I", 0.5, False, None),
        ("I", 0.5, True, "R"), ("B", 0.25, True, "R"), ("I", 1.0, True, "R"),
    ]  # fmt: skip
    assert [row[c] for c in script.CONDITIONS] == [1, 2, 3, 4, 5, 6]
    assert row["ratio"] == 0.5 and row["pearson_plain"] == 0.9 and "pearson" not in row
    assert row["pearson_matched"] == 0.8 and row["tset_instruct"] is None
    assert row["slug"] == "M/L1/N2-positive" and row["layer"] == 1 and row["table"] == "pole"
    calls.clear()
    script.pole_row("B", "I", "R", record, {**stats, "ratio": None, "tset_base": 0.0})
    assert calls[2][1] == 1.0 and calls[4][1] == 1.0  # no scale reads at the base scale
