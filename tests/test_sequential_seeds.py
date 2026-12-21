"""The seeds, control, reverse and recovery runs of the sequential-tuning paper (#6367)."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from click.testing import CliRunner

from openinterpretability.harness.hooks import NeuronHookRunner
from tests.conftest import FakeTokenizer, ToyModel

SCRIPTS = str(Path(__file__).resolve().parents[1] / "scripts")


@pytest.fixture
def seeds(monkeypatch):
    monkeypatch.syspath_prepend(SCRIPTS)
    return importlib.import_module("sequential_seeds")


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(SCRIPTS)
    return importlib.import_module("sequential_seeds_report")


def _runner():
    torch.manual_seed(0)
    return NeuronHookRunner(ToyModel().eval(), FakeTokenizer())


def _ident(neuron, pole="positive", layer=1):
    return SimpleNamespace(layer=layer, neuron_idx=neuron, pole=pole,
                           slug=f"M/L{layer}/N{neuron}-{pole}")  # fmt: skip


def _record(neuron, pole="positive"):
    return SimpleNamespace(submission=SimpleNamespace(identifier=_ident(neuron, pole)))


# -- the data of each stage ------------------------------------------------------------------


def test_text_pairs_leave_out_the_keep_tests_sample(seeds, monkeypatch):
    monkeypatch.setattr(seeds, "SCANNED", 2)
    monkeypatch.setattr(seeds.seq, "HELDOUT", 3)
    rows = [{"text": "scanned"}, {"text": "scanned"}, {"text": "  "}]
    rows += [{"text": f"t{i} " + "x" * 5_000} for i in range(20)]
    got = seeds.text_pairs(rows, 5, 1)
    train, held = ([t for _, t in got[k]] for k in ("train", "heldout"))
    assert len(train) == 5 and [t[:2] for t in held] == ["t0", "t1", "t2"]
    assert not set(train) & set(held) and "scanned" not in train + held
    assert {len(t) for t in train} == {seeds.TEXT_CHARS} and got["train"][0][0] == ""
    assert got["train"] != seeds.text_pairs(rows, 5, 2)["train"]
    assert got["heldout"] == seeds.text_pairs(rows, 5, 2)["heldout"]


def test_cell_data_recovers_on_pairs_that_the_first_stage_did_not_draw(seeds, monkeypatch):
    def rows(task, split):
        n = 40
        if task.name == "text":
            return [{"text": f"doc {i}"} for i in range(800)]
        fields = {"sst2": ("sentence", "label"), "xsum": ("document", "summary"),
                  "gsm8k": ("question", "answer")}[task.name]  # fmt: skip
        last = (lambda i: i % 2) if task.name == "sst2" else str
        return [dict(zip(fields, (f"{split} {i}.", last(i)), strict=True)) for i in range(n)]

    monkeypatch.setattr(seeds, "load_rows", rows)
    monkeypatch.setattr(seeds.seq, "load_rows", rows)
    data = seeds.cell_data(10, 1)
    assert set(data) == {"sst2", "xsum", "gsm8k", "text", "bare", "again", "again_text"}
    first, again = ({p for p, _ in data[k]["train"]} for k in ("sst2", "again"))
    assert len(first) == 10 and len(again) == 5 and not first & again
    assert data["again"]["heldout"] == data["sst2"]["heldout"]
    assert data["again_text"]["train"] == data["text"]["train"][:5]
    # The bare stage has the first stage's own sentences, without the template.
    assert all(any(b in p for p in first) for b, _ in data["bare"]["train"])
    assert all("###" not in b for b, _ in data["bare"]["train"])
    other = seeds.cell_data(10, 2)
    assert other["sst2"]["train"] != data["sst2"]["train"]
    assert other["sst2"]["heldout"] == data["sst2"]["heldout"]


# -- the shared reader -------------------------------------------------------------------------


def test_memo_runner_gives_the_runners_own_values_once(seeds, monkeypatch):
    monkeypatch.setattr(seeds, "PASS_ROWS", 2)
    runner = _runner()
    memo = seeds.MemoRunner(runner, {0: [_ident(3, layer=0)], 1: [_ident(5), _ident(2)]})
    ids = torch.tensor([[1, 2], [3, 4], [5, 6], [7, 8], [9, 1]])
    for layer, neuron in ((0, 3), (1, 5), (1, 2)):
        for pole in (None, "positive", "negative"):
            for inputs in ("abc", ids, {"input_ids": ids}):
                want = runner.neuron_activations(inputs, layer, neuron, pole)
                got = memo.neuron_activations(inputs, layer, neuron, pole)
                torch.testing.assert_close(got, want.float().cpu())
    assert memo.tokenizer is runner.tokenizer
    calls = []
    monkeypatch.setattr(runner, "layer_activations", lambda *a: calls.append(a))
    memo.neuron_activations("abc", 1, 2)
    memo.neuron_activations(ids, 1, 5)
    assert not calls  # every input above is kept


# -- the cells -----------------------------------------------------------------------------------


def test_weights_restore_and_weight_change(seeds):
    model = ToyModel()
    start = seeds.weights(model)
    assert seeds.weight_change(model, start) == 0.0
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(1.5)
    assert seeds.weight_change(model, start) == pytest.approx(0.5)
    seeds.restore(model, start)
    assert seeds.weight_change(model, start) == 0.0


def test_every_cell_has_stages_and_a_name_of_its_own(seeds):
    assert len({c.name for c in seeds.CELLS}) == len(seeds.CELLS)
    assert {c.arm for c in seeds.CELLS} == set(seeds.STAGES)
    assert list(seeds.stage_plan(seeds.Cell("start", "base", 0))) == []


@pytest.fixture
def measured(seeds, monkeypatch):
    """Replace the training and the measures, and note each stage's weights and seed."""
    log = []

    def tune(runner, pairs, name, order_seed, device, started):
        weight = next(runner.model.parameters())
        log.append((name.split()[-1], order_seed, round(float(weight.detach().flatten()[0]), 4)))
        with torch.no_grad():
            weight.add_(1.0)
        return {"kl": 0.1, "steps": 1}

    monkeypatch.setattr(seeds.seq, "tune", tune)
    monkeypatch.setattr(seeds.seq, "measure_stage", lambda *a: {"arc_accuracy": 0.5})
    monkeypatch.setattr(seeds.seq, "columns", lambda *a: {})
    monkeypatch.setattr(seeds.seq, "pole_rows", lambda *a: [
        {"pearson": r, "keeps": k, "specificity": 0.8571428, "sensitivity": 1.0}
        for r, k in ((0.9, True), (None, False))])  # fmt: skip
    return log


def _run(seeds):
    names = ("sst2", "xsum", "gsm8k", "text", "bare", "again", "again_text")
    return {"device": "cpu", "started": 0.0, "arc": [], "batches": [], "layers": {},
            "records": [], "base": {}, "data": dict.fromkeys(names, {})}  # fmt: skip


def test_run_cell_starts_both_recoveries_from_the_last_stages_weights(seeds, measured):
    runner = _runner()
    with torch.no_grad():
        next(runner.model.parameters()).zero_()
    rows = seeds.run_cell(seeds.Cell("forward", "base", 2), runner, _run(seeds))
    assert measured == [("sst2", 2001, 0.0), ("xsum", 2002, 1.0), ("gsm8k", 2003, 2.0),
                        ("again", 2004, 3.0), ("again_text", 2004, 3.0)]  # fmt: skip
    assert [(r["stage"], r["task"]) for r in rows] == [
        (1, "sst2"), (2, "xsum"), (3, "gsm8k"), (4, "again"), (4, "again_text")]  # fmt: skip
    assert rows[0]["keeps"] == "10" and rows[0]["specificity"] == [0.857, 0.857]
    assert rows[0]["median_pearson"] == 0.9 and rows[0]["seed"] == 2
    assert 0 < rows[0]["weight_change"] < rows[2]["weight_change"] < rows[3]["weight_change"]
    assert rows[3]["weight_change"] == rows[4]["weight_change"]


def test_run_cell_only_measures_a_start_cell(seeds, measured):
    rows = seeds.run_cell(seeds.Cell("start", "base", 0), _runner(), _run(seeds))
    assert measured == [] and [(r["stage"], r["task"]) for r in rows] == [(0, None)]


def test_compact_has_no_median_when_no_pole_has_a_pearson(seeds):
    pole = {"pearson": None, "keeps": True, "specificity": 1.0, "sensitivity": 1.0}
    row = seeds.compact(seeds.Cell("text", "base", 0), 1, "text", {}, [pole])
    assert row["median_pearson"] is None and row["keeps"] == "1"


def test_main_runs_the_cells_that_have_no_file(seeds, measured, monkeypatch, tmp_path):
    results = tmp_path / "paper" / "results.jsonl"
    results.parent.mkdir()
    poles = [_record(2), _record(4, "negative"), _record(6)]
    stored = [{"table": "pole", "arm": a, "stage": s, "slug": p.submission.identifier.slug}
              for a, s in (("base", 0), ("base", 1)) for p in poles[:2]]  # fmt: skip
    results.write_text("".join(json.dumps(r) + "\n" for r in stored))
    loaded = []

    def load(name, *rest):
        loaded.append(name)
        return _runner()

    monkeypatch.setattr("openinterpretability.cli._load_runner", load)
    monkeypatch.setattr(seeds, "PAPER", results.parent)
    monkeypatch.setattr(seeds, "verified_records", lambda wiki, base: [poles[2], poles[0]])
    monkeypatch.setattr(seeds, "load_rows", lambda task, split: [])
    monkeypatch.setattr(seeds, "sample_windows", lambda tokenizer, corpus: [])
    monkeypatch.setattr(seeds, "cell_data", lambda count, seed: _run(seeds)["data"])
    cells = tmp_path / "cells"
    args = ["--cells", str(cells), "--device", "cpu", "--only", "text-base-1",
            "--only", "text-instruct-0"]  # fmt: skip
    got = CliRunner().invoke(seeds.main, args, catch_exceptions=False)
    assert got.exit_code == 0
    assert sorted(p.name for p in cells.iterdir()) == [
        "poles.json", "text-base-1.jsonl", "text-instruct-0.jsonl"]  # fmt: skip
    # Only the first run's poles that still stand, in its order.
    assert json.loads((cells / "poles.json").read_text())["slugs"] == ["M/L1/N2-positive"]
    assert loaded == [seeds.seq.BASE, seeds.seq.BASE, f"{seeds.seq.BASE}-Instruct"]
    CliRunner().invoke(seeds.main, args, catch_exceptions=False)
    assert loaded[3:] == [seeds.seq.BASE]  # both cells are done


# -- the comparisons -------------------------------------------------------------------------------


SLUGS = list("abcdef")


def _cell(arm, model, seed, stage, task, keeps):
    gates = [0.857 if k == "1" else 0.5 for k in keeps]
    return {"table": "run", "arm": arm, "model": model, "seed": seed, "stage": stage,
            "task": task, "keeps": keeps, "specificity": [1.0] * len(keeps),
            "sensitivity": gates}  # fmt: skip


def _cells():
    """Pole f fails on the unchanged base model, so no comparison counts it."""
    return [
        {"table": "poles", "slugs": SLUGS},
        _cell("start", "base", 0, 0, None, "111110"),
        _cell("start", "instruct", 0, 0, None, "011110"),
        _cell("forward", "base", 0, 1, "sst2", "001110"),
        _cell("forward", "base", 0, 2, "xsum", "101110"),
        _cell("forward", "base", 0, 3, "gsm8k", "001010"),
        _cell("forward", "base", 0, 4, "again", "011010"),
        _cell("forward", "base", 0, 4, "again_text", "001011"),
        _cell("forward", "base", 1, 1, "sst2", "010110"),
        _cell("text", "base", 0, 1, "text", "111010"),
        _cell("reverse", "base", 0, 3, "sst2", "110000"),
        _cell("forward", "instruct", 1, 1, "sst2", "011110"),
    ]


def _results():
    """The first run. Pole e's record changed since."""
    rows = [{"table": "stage", "arm": a, "stage": s, "task": t}
            for a in ("base", "instruct") for s, t in ((0, None), (1, "sst2"))]  # fmt: skip
    stages = {("base", 0): "111110", ("base", 1): "101110",
              ("instruct", 0): "011110", ("instruct", 1): "111000"}  # fmt: skip
    for (arm, stage), keeps in stages.items():
        for slug, k in zip(SLUGS, keeps, strict=True):
            sens = 0.8571428 if k == "1" else 0.5
            rows.append({"table": "pole", "arm": arm, "stage": stage, "slug": slug,
                         "keeps": k == "1", "specificity": 1.0,
                         "sensitivity": 0.7 if slug == "e" else sens})  # fmt: skip
    return rows


def _pairs(rows, kind):
    return {(tuple(r["a"]), tuple(r["b"])): r for r in rows
            if r["table"] == "pair" and r["kind"] == kind}  # fmt: skip


def test_report_counts_the_poles_that_keep_now(report):
    rows = report.report(_cells(), _results())
    assert rows[0] == {"table": "summary", "poles": 6, "reproduced": 5, "unchanged": 4}
    spread = {(r["arm"], r["model"], r["stage"], r["task"]): r for r in rows
              if r["table"] == "spread"}  # fmt: skip
    first = spread[("forward", "base", 1, "sst2")]
    assert first["keeps"] == [3, 3] and first["seeds"] == 2
    assert first["fail_all"] == 1 and first["fail_any"] == 3  # a fails twice, b and c once


def test_report_pairs_the_seeds_and_the_first_run(report):
    rows = report.report(_cells(), _results())
    (again,) = _pairs(rows, "again").values()
    assert again["b"] == ["forward", "base", "paper", 1, "sst2"]
    assert again["poles"] == 4  # e reads differently now
    assert (again["a_only"], again["b_only"], again["both_fail"]) == (0, 1, 1)
    seed = _pairs(rows, "seed")
    base = [r for r in seed.values() if r["a"][1] == "base"]
    assert len(base) == 1 and base[0]["poles"] == 5 and base[0]["differ"] == 2
    # The instruct model has seed 1 only, and the first run is no second seed.
    assert len(seed) == 1


def test_report_counts_returns_against_another_seed(report):
    got = {(r["model"], r["seed"], r["stage"]): r for r in report.report(_cells(), _results())
           if r["table"] == "return"}  # fmt: skip
    # Stage 1 fails a and b: a keeps at stage 2, and b keeps in seed 1. The recoveries after
    # stage 3 are no next stage, and the first run is no other seed.
    assert set(got) == {("base", 0, 1), ("base", 0, 2)}
    first = got[("base", 0, 1)]
    assert (first["failed"], first["next"], first["other"], first["other_of"]) == (2, 1, 1, 2)
    assert got[("base", 0, 2)]["other_of"] == 0


def test_report_pairs_each_control(report):
    rows = report.report(_cells(), _results())
    (text,) = _pairs(rows, "text").values()
    assert (text["a_keeps"], text["b_keeps"], text["a_only"], text["b_only"]) == (3, 4, 1, 2)
    assert text["p"] == 1.0 and text["both_fail"] == 0 and text["expected_both"] == 0.4
    (order,) = _pairs(rows, "order").values()
    assert order["a_keeps"] == 2 and order["b_keeps"] == 2 and order["differ"] == 4
    assert len(_pairs(rows, "tune")) == 3  # two SST-2 seeds and the text stage
    (recovery,) = _pairs(rows, "recovery").values()
    assert recovery["poles"] == 2 and (recovery["a_only"], recovery["b_only"]) == (1, 0)
    assert len(_pairs(rows, "recovery_all")) == 1


def test_report_pairs_the_models_and_each_recovery_with_its_start(report):
    cells = [*_cells(), _cell("text", "instruct", 0, 1, "text", "011010")]
    rows = report.report(cells, _results())
    models = _pairs(rows, "model")
    # Only the runs that both models have. Instruct's SST-2 stage is seed 1, as is one of base's.
    assert {(a[0], a[2], a[3]) for a, _ in models} == {("start", 0, 0), ("text", 0, 1),
                                                       ("forward", 1, 1)}  # fmt: skip
    text = models[("text", "base", 0, 1, "text"), ("text", "instruct", 0, 1, "text")]
    assert (text["a_keeps"], text["b_keeps"], text["a_only"], text["b_only"]) == (4, 3, 1, 0)
    after = _pairs(rows, "after")
    last = ("forward", "base", 0, 3, "gsm8k")
    assert {(a, b[4]) for a, b in after} == {(last, "again"), (last, "again_text")}
    again = after[last, ("forward", "base", 0, 4, "again")]
    assert (again["a_only"], again["b_only"]) == (0, 1)  # b keeps after the recovery only


def test_paired_gives_the_exact_tests(report):
    kept = {"x": dict(zip("abcdefgh", [False] * 6 + [True] * 2, strict=True)),
            "y": dict.fromkeys("abcdefgh", True)}  # fmt: skip
    row = report.paired("k", "x", "y", kept, set("abcdefgh"))
    assert row["b_only"] == 6 and row["p"] == pytest.approx(2 / 2**6, rel=1e-2)
    assert row["p_overlap"] == 1.0


def test_main_joins_the_cells_and_remakes_the_rows(report, tmp_path):
    cells, results, out = tmp_path / "cells", tmp_path / "results.jsonl", tmp_path / "out.jsonl"
    cells.mkdir()
    lines = [json.dumps(r) + "\n" for r in _cells()]
    (cells / "poles.json").write_text(lines[0])
    (cells / "a.jsonl").write_text("".join(lines[1:6]))
    (cells / "b.jsonl").write_text("".join(lines[6:]))
    results.write_text("".join(json.dumps(r) + "\n" for r in _results()))
    args = ["--results", str(results), "--out", str(out)]
    got = CliRunner().invoke(report.main, ["--cells", str(cells), *args], catch_exceptions=False)
    assert json.loads(got.output)["reproduced"] == 5
    first = out.read_text()
    assert first.splitlines()[0] == got.output.strip()
    CliRunner().invoke(report.main, args, catch_exceptions=False)
    assert out.read_text() == first
