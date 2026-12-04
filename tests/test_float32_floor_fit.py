"""The fit of the float32 floor to the attention scores (scripts/float32_floor_fit.py, #8595)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).parents[1] / "scripts" / "float32_floor_fit.py"
_SPEC = importlib.util.spec_from_file_location("float32_floor_fit", _SCRIPT)
ff = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ff)


def _row(model: str, layer: int, f64: float, threads: float, scale: float = 0.0) -> dict:
    return {
        "record": f"wiki/experiments/x/L{layer}/N1-positive/r.json",
        "model": model,
        "float32_vs_float64": f64,
        "one_vs_default_threads": threads,
        "remeasured_vs_recorded": 99.0,  # not a float32 move: never used
        "scale": scale,
    }


def test_record_moves_take_the_largest_float32_column_per_layer():
    rows = [_row("m", 0, 0.1, 0.3), _row("m", 0, 0.2, 0.0), _row("m", 1, 0.0, 0.05)]
    assert ff.record_moves(rows) == {
        ("m", 0): {"move": 0.3, "excess": 0.3},
        ("m", 1): {"move": 0.05, "excess": 0.05},
    }


def test_record_moves_take_off_the_part_that_the_scale_allows():
    atol = ff.DEFAULT_TOLERANCE.atol
    # 0.5 of scale 100 is allowed 100 × atol; 0.3 of scale 1000 is all allowed.
    rows = [_row("m", 0, 0.5, 0.0, scale=100.0), _row("m", 0, 0.3, 0.0, scale=1000.0)]
    got = ff.record_moves(rows)[("m", 0)]
    assert got == {"move": 0.5, "excess": pytest.approx(max(0.0, 0.5 - 100 * atol))}
    assert ff.record_moves([_row("m", 0, 0.3, 0.0, scale=1000.0)])[("m", 0)]["excess"] == 0.0


def test_scores_seen_reads_the_scores_rows_only():
    rows = [
        {"model": "m", "kind": "scores", "mlp_sees": [0.0, 4.0]},
        {"model": "m", "kind": "move", "mlp": [1.0]},
    ]
    assert ff.scores_seen(rows) == {"m": [0.0, 4.0]}


def test_fit_divides_the_move_by_the_score_rounding():
    seen = {"m": [0.0, 2.0**24]}
    moves = {
        ("m", 0): {"move": 0.5, "excess": 0.1},
        ("m", 1): {"move": 3.0, "excess": 2.0},
        ("other", 0): {"move": 1.0, "excess": 1.0},
    }
    rows = ff.fit(seen, moves)
    assert [(r["layer"], r["unit"], r["ratio"], r["excess_ratio"]) for r in rows] == [
        (0, 0.0, None, None),  # layer 0 of a parallel block sees no attention
        (1, pytest.approx(1.0), pytest.approx(3.0), pytest.approx(2.0)),
    ]
    assert ff.summary(rows) == [
        {
            "model": "m",
            "layers": 2,
            "max_ratio": 3.0,
            "max_excess_ratio": 2.0,
            "max_move": 3.0,
            "max_excess": 2.0,
            "max_unit": 1.0,
            "uncovered": 0,
        }
    ]
    assert rows[1]["floor"] is None and rows[1]["covered"] is None


def test_fit_says_whether_the_floor_covers_the_excess():
    seen = {"m": [1.0, 1.0]}
    moves = {("m", 0): {"move": 0.5, "excess": 0.1}, ("m", 1): {"move": 0.5, "excess": 0.3}}
    rows = ff.fit(seen, moves, {"m": [0.2, 0.2]})
    assert [(r["floor"], r["covered"]) for r in rows] == [(0.2, True), (0.2, False)]
    assert ff.summary(rows)[0]["uncovered"] == 1


def test_main_prints_the_fit_then_the_summary(tmp_path, monkeypatch, capsys):
    scores = tmp_path / "s.jsonl"
    scores.write_text(json.dumps({"model": "m", "kind": "scores", "mlp_sees": [2.0**24]}) + "\n")
    records = tmp_path / "r.jsonl"
    records.write_text(json.dumps(_row("m", 0, 2.0, 1.0)) + "\n\n")
    argv = ["fit", "--scores", str(scores), "--records", str(records)]
    monkeypatch.setattr(sys, "argv", argv)
    ff.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r.get("ratio", r.get("max_ratio")) for r in rows] == [2.0, 2.0]
    floors = tmp_path / "f.jsonl"
    floors.write_text(json.dumps({"model": "m", "floors": [5.0]}) + "\n")
    monkeypatch.setattr(sys, "argv", [*argv, "--floors", str(floors)])
    ff.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert rows[0]["covered"] is True


def test_main_probes_each_model_or_needs_inputs(monkeypatch, capsys):
    monkeypatch.setattr(ff, "probe_floors", lambda name: {"model": name, "floors": [0.0]})
    monkeypatch.setattr(sys, "argv", ["fit", "--probe", "a/b", "--probe", "c/d"])
    ff.main()
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [r["model"] for r in rows] == ["a/b", "c/d"]
    monkeypatch.setattr(sys, "argv", ["fit", "--scores", "x.jsonl"])
    with pytest.raises(SystemExit):
        ff.main()


def test_probe_floors_load_the_model_on_the_cpu_in_float32(monkeypatch, toy_runner):
    import openinterpretability.cli as cli

    loads = []
    monkeypatch.setattr(cli, "_load_runner", lambda *a: loads.append(a) or toy_runner)
    row = ff.probe_floors("toy/model")
    assert loads == [("toy/model", "cpu", "float32", None, None)]
    assert row == {"model": "toy/model", "floors": [0.0] * len(toy_runner.layers)}
