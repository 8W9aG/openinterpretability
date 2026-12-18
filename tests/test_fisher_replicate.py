"""The replication of the input-Fisher relation, scripts/fisher_replicate.py (#6139)."""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.interference import fisher
from tests.conftest import FakeTokenizer

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.fixture
def script(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))  # the script imports fisher_keep
    path = SCRIPTS / "fisher_replicate.py"
    spec = importlib.util.spec_from_file_location("fisher_replicate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "stratified_null",
                        lambda *a, **k: fisher.stratified_null(*a, n=20, **k))  # fmt: skip
    return module


@pytest.fixture
def qwen_runner():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=16, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2)  # fmt: skip
    return NeuronHookRunner(Qwen2ForCausalLM(config).eval(), FakeTokenizer())


def test_sample_neurons_draws_distinct_sorted_neurons_in_each_layer(script):
    sample = script.sample_neurons(3, 20, 5)
    assert sorted(sample) == [0, 1, 2]
    for index in sample.values():
        assert index == sorted(set(index)) and len(index) == 5 and 0 <= index[0] < index[-1] < 20
    assert sample != script.sample_neurons(3, 20, 5, seed=1)
    assert script.sample_neurons(1, 4) == {0: [0, 1, 2, 3]}  # fewer neurons than PER_LAYER


def test_sampled_columns_match_the_down_projections_input(script, qwen_runner):
    batches = [torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]]), torch.tensor([[9, 10, 11, 12]])]
    neurons = {0: [3, 7], 1: [0, 47]}
    cols = script.sampled_columns(qwen_runner, batches, neurons)
    assert set(cols) == {0, 1} and tuple(cols[1].shape) == (9, 2)  # 3 windows x 3 tokens
    seen = []
    handle = qwen_runner.down_proj(1).register_forward_pre_hook(
        lambda _m, args: seen.append(args[0][:, 1:, [0, 47]].reshape(-1, 2))
    )
    try:
        for batch in batches:
            qwen_runner.model(batch)
    finally:
        handle.remove()
    assert torch.allclose(cols[1], torch.cat(seen))
    assert not qwen_runner.down_proj(1)._forward_pre_hooks  # the script removed its hooks


def test_neuron_units_leave_out_a_constant_neuron(script):
    base = {0: torch.tensor([[1.0, 2.0], [2.0, 2.0], [3.0, 2.0]])}
    instruct = {0: torch.tensor([[1.0, 5.0], [3.0, 6.0], [2.0, 7.0]])}
    assert script.neuron_units({0: [4, 9]}, base, instruct) == [
        {"layer": 0, "neuron": 4, "pearson": 0.5}
    ]  # neuron 9 is constant in the base model


def _units(n=24, keeps=False):
    out = []
    for i in range(n):
        unit = {"layer": i % 2, "neuron": i // 2, "pearson": 1 - (i % 5) / 10}
        if keeps:
            unit["keeps"] = i % 3 != 0
        out.append(unit)
    return out


def _measures(layers=2, width=12):
    g = torch.Generator().manual_seed(0)
    side = lambda: torch.rand(layers, width, generator=g)  # noqa: E731
    return ({label: {s: side() for s in fisher.SIDES} for label in fisher.LABELS},
            torch.rand(layers, width, generator=g))  # fmt: skip


def test_tests_give_each_fisher_rows_and_mark_the_primary(script):
    units = _units()
    script.add_fisher(units, *_measures())
    rows = script.tests(units, "s")
    kinds = {(r["outcome"], r["statistic"], r["fisher"], r["weights"]) for r in rows}
    assert ("one_minus_r", "spearman", "rms", "activation") in kinds
    assert ("one_minus_r", "partial_spearman", "data", "output") in kinds
    assert not any(f == "rms" and s == "partial_spearman" for _, s, f, _ in kinds)
    assert not any(o == "keeps" for o, *_ in kinds)  # random units have no keep outcome
    marked = [r for r in rows if "verdict" in r]
    assert [(r["outcome"], r["statistic"], r["fisher"], r["weights"]) for r in marked] == [
        script.PRIMARY
    ]
    assert marked[0]["verdict"] == script.verdict(marked[0])
    assert all(r["null_95"][0] <= r["null_mean"] <= r["null_95"][1] for r in rows)
    assert all(r["set"] == "s" and r["n"] == 24 and 0 < r["p"] <= 1
               and not math.isnan(r["observed"]) for r in rows)  # fmt: skip


def test_tests_add_the_keep_auc_when_units_have_an_outcome(script):
    units = _units(keeps=True)
    units[0]["keeps"] = None  # a unit with no outcome is left out of that test only
    script.add_fisher(units, *_measures())
    rows = script.tests(units, "s")
    auc = [r for r in rows if r["outcome"] == "keeps"]
    assert {r["statistic"] for r in auc} == {"auc"} and len(auc) == len(script.PAIRS)
    assert {r["n"] for r in auc} == {23}
    assert {r["n"] for r in rows if r["outcome"] == "one_minus_r"} == {24}


def test_verdict_reads_the_side_and_the_level(script):
    assert script.verdict({"observed": 0.1, "null_mean": 0.2, "p": 0.049}) == "contradicts"
    assert script.verdict({"observed": 0.3, "null_mean": 0.2, "p": 0.0499}) == "replicates"
    assert script.verdict({"observed": 0.9, "null_mean": 0.2, "p": 0.5}) == "does not replicate"


def _record(*probes):
    results = [SimpleNamespace(kind=kind, prompt=text) for kind, text in probes]
    return SimpleNamespace(verdict=SimpleNamespace(adversarial_test_results=results))


def test_probe_rows_keep_the_review_probes_of_two_tokens_or_more(script):
    record = _record(("hard_negative", "abc"), ("positive_holdout", "de"),
                     ("positive_holdout", "f"), ("top_activation", "ghij"))  # fmt: skip
    rows = script.probe_rows(FakeTokenizer(), record)
    assert [len(r) for r in rows] == [3, 2]
    assert rows[0].tolist() == FakeTokenizer()("abc")["input_ids"]


def _pole_files(tmp_path):
    def pole(n, layer, keeps):
        base = {"specificity": 0.9, "sensitivity": 0.7, "passes": n != 3}
        return {"table": "pole", "slug": f"M/L{layer}/N{n}-positive", "layer": layer,
                "pole": "positive", "depth": layer, "keeps": keeps, "base": base,
                "pearson": 0.9 - n / 100, "ratio": 1.0}  # fmt: skip

    plain = [pole(n, n % 2, n % 2 == 0) for n in range(6)]
    (tmp_path / "p.jsonl").write_text("".join(json.dumps(r) + "\n" for r in plain))
    (tmp_path / "c.jsonl").write_text("")
    return tmp_path / "p.jsonl", tmp_path / "c.jsonl"


def test_probe_units_measure_each_pole_once_and_read_the_cache(script, tmp_path, monkeypatch,
                                                               qwen_runner):  # fmt: skip
    import openinterpretability.cli as cli
    from openinterpretability.interference import keep

    plain, chat = _pole_files(tmp_path)
    monkeypatch.setattr(script, "PLAIN", plain)
    monkeypatch.setattr(script, "CHAT", chat)
    records = [
        SimpleNamespace(
            submission=SimpleNamespace(
                identifier=SimpleNamespace(slug=f"M/L{n % 2}/N{n}-positive")
            ),
            **vars(_record(("hard_negative", "abcd"))),
        )
        for n in (0, 1, 2, 4)
    ]  # N5 no longer stands VERIFIED; N3 doesn't reproduce
    monkeypatch.setattr(keep, "verified_records", lambda wiki, model: records)
    loads = []
    monkeypatch.setattr(cli, "_load_runner", lambda *a: loads.append(a) or qwen_runner)
    cache = tmp_path / "c.pt"
    first = script.probe_units("M", "cpu", tmp_path, cache)
    assert [p["neuron"] for p in first] == [0, 1, 2, 4] and len(loads) == 1
    assert all(p["probes"] == 1 and 0 <= p["percentile"]["model"]["input"] <= 1 for p in first)
    again = script.probe_units("M", "cpu", tmp_path, cache)
    assert len(loads) == 1 and [p["fisher"] for p in again] == [p["fisher"] for p in first]


def test_random_units_measure_both_models_and_read_the_cache(script, tmp_path, monkeypatch,
                                                             qwen_runner):  # fmt: skip
    import openinterpretability.cli as cli
    from openinterpretability.interference import keep

    monkeypatch.setattr(script, "PER_LAYER", 5)
    monkeypatch.setattr(
        script, "sample_neurons", lambda n, w, per_layer=5: {layer: [0, 5, 9] for layer in range(n)}
    )
    batches = [torch.arange(1, 13).remainder(15).add(1).view(1, 12)] * 2
    monkeypatch.setattr(keep, "sample_windows", lambda tokenizer, corpus: batches)
    cut = fisher.fisher_windows
    monkeypatch.setattr(fisher, "fisher_windows", lambda b: cut(b, 6))
    monkeypatch.setattr(script, "FISHER_CHUNK", 3)  # 4 windows: chunks of 3 and 1
    calls = []
    measure = fisher.diagonal_fisher
    monkeypatch.setattr(
        fisher,
        "diagonal_fisher",
        lambda r, rows, seed: calls.append(seed) or measure(r, rows, seed),
    )
    loads = []

    def load(name, *_args):
        loads.append(name)
        if name.endswith("-Instruct") and len(loads) == 2:
            raise RuntimeError("stopped")  # the first run stops before the instruct model
        return qwen_runner

    monkeypatch.setattr(cli, "_load_runner", load)
    cache = tmp_path / "c.pt"
    with pytest.raises(RuntimeError, match="stopped"):
        script.random_units("M", "cpu", "corpus.jsonl", cache)
    assert calls == [fisher.SEED, fisher.SEED + 1]
    assert {"fisher_parts", "rms", "base_cols"} <= set(torch.load(cache))
    units = script.random_units("M", "cpu", "corpus.jsonl", cache)
    assert calls == [fisher.SEED, fisher.SEED + 1]  # the second run reads every chunk back
    assert loads == ["M", "M-Instruct", "M", "M-Instruct"]
    saved = torch.load(cache)
    assert not {"fisher_parts", "base_cols"} & set(saved) and saved["rows"] == 4
    whole = measure(qwen_runner, cut(batches, 6))  # the data labels don't depend on the seed
    assert torch.allclose(saved["fisher"]["data"]["input"], whole["data"]["input"])
    assert [(u["layer"], u["neuron"]) for u in units] == [(0, 0), (0, 5), (0, 9), (1, 0),
                                                          (1, 5), (1, 9)]  # fmt: skip
    assert all(u["pearson"] == pytest.approx(1.0, abs=1e-4) for u in units)  # one model twice
    again = script.random_units("M", "cpu", "corpus.jsonl", cache)
    assert len(loads) == 4 and [u["fisher"] for u in again] == [u["fisher"] for u in units]


def test_main_replaces_only_its_own_sets_rows(script, tmp_path, monkeypatch):
    def units(*_args):
        out = _units(keeps=True)
        script.add_fisher(out, *_measures())
        return out

    monkeypatch.setattr(script, "random_units", units)
    monkeypatch.setattr(script, "probe_units", units)
    out = tmp_path / "r.jsonl"
    for name in ("0.5b-random", "0.5b-probes", "0.5b-random"):
        script.main.main(["--set", name, "--out", str(out)], standalone_mode=False)
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    summaries = [r for r in rows if r["table"] == "summary"]
    assert [s["set"] for s in summaries] == ["0.5b-probes", "0.5b-random"]
    assert summaries[0]["per_layer"] is None and summaries[1]["per_layer"] == script.PER_LAYER
    assert all(s["units"] == 24 and s["verdict"] for s in summaries)
    assert sum(r["table"] == "unit" for r in rows) == 48
