"""The gain search, the edits and the tables behind docs/analyses/injection-recovery-planted.md."""

import json
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import injection_planted as ip  # noqa: E402


def test_choose_gain_keeps_full_gain_inside_the_tolerance():
    assert ip.choose_gain(lambda a: 0.001 * a, tolerance=0.005) == 1.0


def test_choose_gain_bisects_to_the_largest_gain_under_the_tolerance():
    gain = ip.choose_gain(lambda a: 0.01 * a, tolerance=0.005, steps=12)
    assert 0.49 < gain < 0.5


def test_choose_gain_is_zero_when_no_gain_fits():
    assert ip.choose_gain(lambda a: 1.0) == 0.0


class Run:
    """A runner with one layer, laid out as GPT-2's Conv1D is: weight [in, out]."""

    def __init__(self):
        fc, proj = nn.Module(), nn.Module()
        fc.weight, fc.bias = nn.Parameter(torch.zeros(3, 4)), nn.Parameter(torch.zeros(4))
        proj.weight = nn.Parameter(torch.ones(4, 3))
        self.fc, self.proj = fc, proj

    def mlp(self, layer):
        return type("M", (), {"c_fc": self.fc})()

    def down_proj(self, layer):
        return self.proj


def test_install_edits_writes_the_column_the_bias_and_scales_the_row():
    run = Run()
    plant = {"layer": 0, "neuron": 2, "rule": "r", "gain": 0.25}
    weights = {"r": (torch.tensor([1.0, 2.0, 3.0]), torch.tensor(5.0))}
    ip.install_edits(run, [plant], weights)
    assert run.fc.weight[:, 2].tolist() == [1.0, 2.0, 3.0]
    assert run.fc.bias.tolist() == [0.0, 0.0, 5.0, 0.0]
    assert run.proj.weight[2].tolist() == [0.25] * 3
    assert run.proj.weight[1].tolist() == [1.0] * 3  # other rows are untouched


def test_edit_loss_change_restores_the_model(monkeypatch):
    run = Run()
    monkeypatch.setattr(
        ip, "mean_loss", lambda r, docs: 2.0 - 0.5 * float(r.proj.weight[1].detach().sum())
    )
    plant = {"layer": 0, "neuron": 1, "rule": "r", "gain": 0.5}
    weights = {"r": (torch.ones(3), torch.tensor(1.0))}
    change = ip.edit_loss_change(run, [], 0.5, plant, weights)
    assert change == pytest.approx(abs(2.0 - 0.5 * 1.5 - 0.5))
    assert run.proj.weight[1].tolist() == [1.0] * 3
    assert run.fc.weight[:, 1].tolist() == [0.0] * 3
    assert run.fc.bias[1] == 0


def test_failed_gates_and_description():
    assert ip.failed_gates({"a": True, "b": False}) == ["b"]
    assert ip.description_of("months") == "the name of a month (January to December)"


def test_causal_row_reads_scores_and_tolerates_none():
    class V:
        causal_metrics = None

    assert ip.causal_row(V()) == {"sufficiency": None, "necessity": None}
    V.causal_metrics = type("C", (), {"sufficiency_score": 0.7, "necessity_score": 0.9})()
    assert ip.causal_row(V()) == {"sufficiency": 0.7, "necessity": 0.9}


def make_plan(tmp_path):
    units = []
    for i, name in enumerate(["months", "weekdays", "real_0"]):
        d = tmp_path / f"u{i:02d}"
        d.mkdir()
        units.append({"name": f"u{i:02d}", "dir": str(d), "rule": name, "layer": i, "neuron": i})
    plants = [
        {"rule": "months", "layer": 0, "neuron": 0, "gain": 1.0, "loss_change": 0.001},
        {"rule": "weekdays", "layer": 1, "neuron": 1, "gain": 0.5, "loss_change": 0.004},
        {"rule": "animals", "layer": 4, "neuron": 4, "gain": 1.0, "loss_change": 0.002},
        {"rule": "real_0", "layer": 2, "neuron": 2, "real": True, "passed": True},
    ]
    return {"joint_loss_change": 0.01, "plants": plants, "units": units}, units


def test_unit_rows_and_tables(tmp_path):
    plan, units = make_plan(tmp_path)
    (Path(units[0]["dir"]) / "result.json").write_text(
        json.dumps({"outcome": "VERIFIED", "failed_gates": [], "gates": {"g": True, "h": True}})
    )
    (Path(units[0]["dir"]) / "judgement.json").write_text(json.dumps({"rating": "match"}))
    (Path(units[0]["dir"]) / "submission.json").write_text(
        json.dumps({"natural_language_explanation": "months"})
    )
    (Path(units[1]["dir"]) / "result.json").write_text(
        json.dumps(
            {
                "outcome": "NEEDS_REVISION",
                "failed_gates": ["h"],
                "gates": {"g": True, "h": False},
                "sufficiency": 0.6,
                "necessity": 0.4,
            }
        )
    )
    (Path(units[2]["dir"]) / "outcome.json").write_text(json.dumps({"outcome": "dead"}))
    rows = ip.unit_rows(plan)
    assert [r["kind"] for r in rows] == ["plant", "plant", "real"]
    assert rows[0]["explanation"] == "months" and rows[0]["rating"] == "match"
    table = ip.tables(plan, rows)
    assert table["planted"] == 3
    assert table["passed_gate"] == 2
    assert table["verified"] == 1 and table["verified_match"] == 1
    assert table["max_loss_change"] == 0.004
    assert table["passed_by_gate"] == {"g": 2, "h": 1}
    assert table["failed_gates"] == {"u01": ["h"]}
    assert table["causal"]["u01"] == {"sufficiency": 0.6, "necessity": 0.4}
    assert table["real_draws"] == {"dead": 1}


def test_unit_without_files_is_unmeasured(tmp_path):
    plan, _ = make_plan(tmp_path)
    assert {r["outcome"] for r in ip.unit_rows(plan)} == {"UNMEASURED"}
