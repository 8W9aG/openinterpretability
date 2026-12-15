"""``scripts/sva_circuit.py --explained`` scores the VERIFIED top neurons together (#6029)."""

import importlib.util
import json
from pathlib import Path

from click.testing import CliRunner

import openinterpretability.cli

_SPEC = importlib.util.spec_from_file_location(
    "sva_circuit", Path(__file__).parents[1] / "scripts" / "sva_circuit.py"
)
sva = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(sva)


def _neuron(rank, layer, idx, poles):
    return {"table": "neuron", "rank": rank, "layer": layer, "neuron_idx": idx,
            "attribution": 1.0 / rank, "experiments": len(poles), "verified_poles": poles,
            "mentions_number": False, "slugs": []}  # fmt: skip


def _neurons():
    """22 ranked neurons, out of order. Ranks 1, 3 and 21 are VERIFIED."""
    rows = [_neuron(r, r % 2, r, []) for r in range(22, 0, -1)]
    for row in rows:
        if row["rank"] in (1, 3, 21):
            row["verified_poles"] = ["positive"]
    return rows


def test_explained_sets_take_the_verified_units_of_the_audited_top_only():
    sets = sva.explained_sets(_neurons(), 20)

    assert sets["explained"] == [(1, 1), (1, 3)]  # rank 21 is past the audited top 20
    assert sets["top"] == [(1, 1), (0, 2)]
    assert len(sets["unexplained"]) == 18 and (1, 1) not in sets["unexplained"]
    assert sets["unexplained"][0] == (0, 2) and sets["unexplained"][-1] == (0, 20)


def test_explained_sets_widen_with_the_cut():
    sets = sva.explained_sets(_neurons(), 21)

    assert sets["explained"] == [(1, 1), (1, 3), (1, 21)]
    assert sets["top"] == [(1, 1), (0, 2), (1, 3)]
    assert len(sets["unexplained"]) == 18


def test_matched_random_keeps_the_count_per_layer_and_avoids_the_chosen_neurons():
    chosen = [(0, 0), (0, 1), (2, 5)]
    width = {0: 4, 1: 50, 2: 6}

    picks = [sva.matched_random(chosen, width, seed) for seed in range(20)]

    for pick in picks:
        assert sorted(layer for layer, _ in pick) == [0, 0, 2]
        assert not set(pick) & set(chosen)
        assert len(set(pick)) == 3
    assert all(sorted(pick[:2]) == [(0, 2), (0, 3)] for pick in picks)  # the only two left
    assert {pick[2] for pick in picks} == {(2, i) for i in range(5)}  # every other neuron
    assert picks[0] == sva.matched_random(chosen, width, 0)  # the seed fixes the draw


class _Runner:
    n_layers = 2

    def mlp_width(self, layer):
        return 30


def test_explained_rows_score_each_set_and_summarise_the_matched_random_sets(monkeypatch):
    monkeypatch.setattr(sva, "mean_activations", lambda runner, tasks: ["means"])
    calls = []

    def scores(runner, tasks, means, neurons):
        calls.append(sorted(neurons))
        value = 0.1 * len(calls)
        return {"faithfulness": value, "completeness": 1 - value}

    monkeypatch.setattr(sva, "scores", scores)
    monkeypatch.setattr(sva, "MATCHED_SEEDS", 3)
    monkeypatch.setattr(sva, "AUDITED", (20,))

    rows = sva.explained_rows(_Runner(), ["train"], ["test"], _neurons())

    assert [r["basis"] for r in rows] == ["explained", "top", "unexplained", "matched_random"]
    assert all(r["audited"] == 20 for r in rows)
    explained = rows[0]
    assert explained["size"] == 2 and explained["neurons"] == [[1, 1], [1, 3]]
    assert explained["faithfulness"] == 0.1 and explained["table"] == "explained"
    assert rows[2]["size"] == 18
    rand = rows[3]
    assert len(calls) == 6 and rand["seeds"] == 3 and rand["size"] == 2
    assert all(layer == 1 for call in calls[3:] for layer, _ in call)
    assert abs(rand["faithfulness"] - 0.5) < 1e-9
    assert (rand["faithfulness_min"], rand["faithfulness_max"]) == (0.4, 0.6000000000000001)
    assert abs(rand["completeness"] - 0.5) < 1e-9
    assert abs(rand["completeness_min"] - 0.4) < 1e-9 and abs(rand["completeness_max"] - 0.6) < 1e-9


def test_explained_rows_score_every_cut_in_order(monkeypatch):
    monkeypatch.setattr(sva, "mean_activations", lambda runner, tasks: ["means"])
    monkeypatch.setattr(sva, "scores", lambda *a: {"faithfulness": 0.5, "completeness": 0.5})
    monkeypatch.setattr(sva, "MATCHED_SEEDS", 2)
    monkeypatch.setattr(sva, "AUDITED", (20, 22))

    rows = sva.explained_rows(_Runner(), ["train"], ["test"], _neurons())

    assert [r["audited"] for r in rows] == [20] * 4 + [22] * 4
    assert [r["size"] for r in rows if r["basis"] == "explained"] == [2, 3]
    assert [r["size"] for r in rows if r["basis"] == "unexplained"] == [18, 19]


def test_the_audited_cuts_end_at_the_audited_top_100():
    assert sva.AUDITED == (20, 50, 100)


def test_explained_mode_replaces_the_explained_rows_and_keeps_the_others(tmp_path, monkeypatch):
    curve = {"table": "curve", "basis": "attribution", "size": 10, "faithfulness": 0.1}
    old = {"table": "explained", "basis": "explained", "size": 1}
    neurons = _neurons()
    out = tmp_path / "sva.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in [curve, old, *neurons]))
    seen = {}

    def explained_rows(runner, train_tasks, test_tasks, rows):
        seen["rows"] = rows
        return [{"table": "explained", "basis": "new"}]

    monkeypatch.setattr(openinterpretability.cli, "_load_runner", lambda *a: _Runner())
    monkeypatch.setattr(sva, "build_tasks", lambda runner, train, held, seed: ([], []))
    monkeypatch.setattr(sva, "explained_rows", explained_rows)

    result = CliRunner().invoke(
        sva.main, ["--site-dir", str(tmp_path), "--out", str(out), "--explained"]
    )

    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows == [curve, *neurons, {"table": "explained", "basis": "new"}]
    assert seen["rows"] == neurons


def test_refresh_keeps_the_explained_rows(tmp_path, monkeypatch):
    kept = {"table": "explained", "basis": "explained", "size": 2}
    out = tmp_path / "sva.jsonl"
    out.write_text("".join(json.dumps(r) + "\n" for r in [kept, _neuron(1, 0, 9, [])]))
    monkeypatch.setattr(sva, "registry_rows", lambda site_dir, model: {})

    result = CliRunner().invoke(
        sva.main, ["--site-dir", str(tmp_path), "--out", str(out), "--refresh"]
    )

    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[-1] == kept and rows[0]["table"] == "neuron"


def test_build_tasks_splits_each_template_into_training_and_held_out_pairs(monkeypatch):
    made = []

    class Task:
        def __init__(self, runner, rows):
            made.append(len(rows))

    monkeypatch.setattr(sva, "Task", Task)

    train, test = sva.build_tasks(None, 5, 2, 0)

    assert len(train) == len(test) == len(sva.TEMPLATES)
    assert made == [5, 2] * len(sva.TEMPLATES)
