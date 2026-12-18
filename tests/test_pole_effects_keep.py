"""The pole-effects keep test of scripts/pole_effects_keep.py (#6128)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import torch

from openinterpretability.harness.hooks import NeuronHookRunner
from openinterpretability.interference import fisher
from tests.conftest import FakeTokenizer

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def _script():
    sys.path.insert(0, str(SCRIPTS))
    spec = importlib.util.spec_from_file_location("pole_effects_keep", SCRIPTS / "pole_effects_keep.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def script(monkeypatch):
    module = _script()
    monkeypatch.setattr(module, "stratified_null",
                        lambda *a, **k: fisher.stratified_null(*a, n=20, **k))  # fmt: skip
    return module


def _pole(n, layer, keeps, sign="positive", passes=True):
    base = {"specificity": 0.8 + n / 100, "sensitivity": 0.7, "passes": passes}
    return {"table": "pole", "slug": f"M/L{layer}/N{n}-{sign}", "layer": layer, "pole": sign,
            "depth": layer, "keeps": keeps, "base": base, "pearson": 0.9 + n / 100,
            "ratio": 1 + n / 10}  # fmt: skip


def _files(tmp_path):
    plain = [_pole(n, n % 2, n > 1, "negative" if n == 3 else "positive") for n in range(4)]
    chat = [_pole(n, n % 2, n > 1) for n in range(3)]
    (tmp_path / "p.jsonl").write_text("".join(json.dumps(r) + "\n" for r in plain))
    (tmp_path / "c.jsonl").write_text("".join(json.dumps(r) + "\n" for r in chat))
    return tmp_path / "p.jsonl", tmp_path / "c.jsonl"


EFFECTS = {  # [layers 0-1] x [positive, negative] x 4 neurons
    (0, "positive"): torch.tensor([0.3, -0.5, 0.1, 0.2]),
    (0, "negative"): torch.tensor([9.0, 1.0, 0.5, 0.6]),
    (1, "positive"): torch.tensor([0.0, 0.4, -0.1, 0.2]),
    (1, "negative"): torch.tensor([0.1, 0.2, 0.3, -0.9]),
}
RMS = torch.tensor([[4.0, 3.0, 2.0, 1.0], [1.0, 2.0, 3.0, 5.0]])


def test_add_effects_reads_the_poles_own_sign_within_its_layer(script, tmp_path):
    poles = script.load_poles(*_files(tmp_path))
    script.add_effects(poles, EFFECTS, RMS)
    # N0 of layer 0, positive: 0.3 is above the other three of that sign.
    assert poles[0]["effect"] == pytest.approx(0.3) and poles[0]["percentile"]["effect"] == 1.0
    # N3 of layer 1 is a negative pole: -0.9 is the lowest negative of layer 1, the largest |.|.
    assert poles[3]["effect"] == pytest.approx(-0.9)
    assert poles[3]["percentile"] == {"effect": 0.0, "abs_effect": 1.0, "rms": 1.0}
    assert poles[2]["percentile"]["effect"] == pytest.approx(1 / 3)
    assert poles[2]["percentile"]["abs_effect"] == 0.0
    assert poles[0]["rms"] == 4.0


def test_check_table_counts_overlap_and_rank_agreement(script):
    stored = [{"layer": 0, "neuron": 0, "pole": "negative", "effect": 2.0},
              {"layer": 1, "neuron": 1, "pole": "positive", "effect": 1.0}]  # fmt: skip
    check = script.check_table(EFFECTS, stored)
    # The top two of EFFECTS are layer 0's negatives, so only the first stored pole is in it.
    assert check == {"poles": 2, "overlap": 0.5, "spearman": 1.0}
    flat = {k: torch.zeros(4) for k in EFFECTS}  # a constant estimate has no Spearman
    assert script.check_table(flat, stored)["spearman"] == 0.0


def test_tests_cover_each_outcome_predictor_and_control(script, tmp_path):
    poles = script.load_poles(*_files(tmp_path))
    script.add_effects(poles, EFFECTS, RMS)
    rows = script.tests(poles)
    assert {r["outcome"] for r in rows} == set(script.OUTCOMES)
    assert {r["predictor"] for r in rows} == set(script.PREDICTORS)
    primary = [r for r in rows if "null" in r]
    assert [(r["outcome"], r["predictor"], r["statistic"]) for r in primary] == [
        ("keeps", "effect", "auc")
    ]
    assert len(primary[0]["null"]) == 20
    assert all(0 < r["p"] <= 1 and not math.isnan(r["observed"]) for r in rows)
    kinds = {(r["outcome"], r["predictor"], r["statistic"]) for r in rows}
    assert ("keeps", "effect", "partial_spearman_margin") in kinds
    assert ("keeps_chat", "abs_effect", "partial_spearman_margin") in kinds
    assert ("margin", "effect", "partial_spearman") in kinds
    assert not any(p == "rms" and s.startswith("partial") for _, p, s in kinds)
    assert not any(o not in ("keeps", "keeps_chat") and s == "partial_spearman_margin"
                   for o, _, s in kinds)  # fmt: skip
    assert next(r for r in rows if r["outcome"] == "keeps_chat")["n"] == 3


def test_main_writes_rows_and_reads_its_cache(script, tmp_path, monkeypatch):
    plain, chat = _files(tmp_path)
    table = tmp_path / "table.json"
    stored = [{"layer": 0, "neuron": 0, "pole": "negative", "effect": 2.0}]
    table.write_text(json.dumps({"windows": 2, "window_tokens": 8, "seed": 0, "poles": stored}))
    monkeypatch.setattr(script, "PLAIN", plain)
    monkeypatch.setattr(script, "CHAT", chat)
    monkeypatch.setattr(script, "TABLE", table)
    calls = []

    def measure(device, corpus, settings, batch):
        calls.append((device, corpus, settings["windows"], batch))
        return EFFECTS, RMS

    monkeypatch.setattr(script, "measure", measure)
    out, cache = tmp_path / "out.jsonl", tmp_path / "cache.pt"
    args = ["--out", str(out), "--cache", str(cache), "--batch", "2"]
    script.main.main(args, standalone_mode=False)
    script.main.main(args, standalone_mode=False)  # the second run reads the cache
    assert calls == [("cpu", "corpus.jsonl", 2, 2)]
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    summary = rows[0]
    assert summary["table"] == "summary" and summary["poles"] == 4 and summary["keeps"] == 2
    assert summary["estimate"] == {"windows": 2, "window_tokens": 8, "seed": 0}
    assert summary["check"] == {"poles": 1, "overlap": 1.0, "spearman": 0.0}
    assert sum(r["table"] == "pole" for r in rows) == 4
    script.main.main(["--out", str(out)], standalone_mode=False)  # no cache: measures again
    assert len(calls) == 2


def test_measure_estimates_every_pole_and_reads_the_rms(script, tmp_path, monkeypatch):
    from transformers import Qwen2Config, Qwen2ForCausalLM

    import openinterpretability.cli as cli

    torch.manual_seed(0)
    config = Qwen2Config(vocab_size=16, hidden_size=32, intermediate_size=48, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2)  # fmt: skip
    runner = NeuronHookRunner(Qwen2ForCausalLM(config).eval(), FakeTokenizer())
    seen = []
    monkeypatch.setattr(cli, "_load_runner", lambda *a: seen.append(a) or runner)
    corpus = tmp_path / "corpus.jsonl"
    texts = [f"text number {i} " * 40 for i in range(4)]
    corpus.write_text("".join(json.dumps({"text": t}) + "\n" for t in texts))
    settings = {"windows": 2, "window_tokens": 8, "seed": 0}
    effects, rms = script.measure("cpu", str(corpus), settings, 2)
    assert seen == [(script.BASE, "cpu", "float32", None)]
    assert set(effects) == {(layer, p) for layer in (0, 1) for p in ("positive", "negative")}
    assert all(v.shape == (48,) for v in effects.values())
    assert rms.shape == (2, 48) and bool((rms > 0).all())
