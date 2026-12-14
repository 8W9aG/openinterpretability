"""The reviewer method A/B (scripts/reviewer_method_ab.py, #8812)."""

import importlib.util
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from click.testing import CliRunner

from openinterpretability.agents.reviewer_method import REVIEWER_METHOD

ROOT = Path(__file__).parents[1]
_SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location(
    "reviewer_method_ab", _SCRIPTS / "reviewer_method_ab.py"
)
ab = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ab)

# Two stored records, without the fields that these tests don't read. They are fixtures,
# because mutation testing doesn't copy wiki/experiments (mutation_skip). The sources are
# wiki/experiments/EleutherAI--pythia-70m/L2/N664-positive/20261118T051915Z.json and
# wiki/experiments/Qwen--Qwen2.5-1.5B/L13/H7/20261122T144232Z.json.
NEURON = ROOT / "tests" / "fixtures" / "pythia-70m-L2-N664-record.json"
HEAD = ROOT / "tests" / "fixtures" / "qwen2.5-1.5b-L13-H7-record.json"


class _Id(SimpleNamespace):
    def __str__(self):
        return self.unit


def _record(model, unit, protocol="0.10", selection="random"):
    sub = SimpleNamespace(
        identifier=_Id(model_name=model, unit=unit),
        provenance=SimpleNamespace(selection=selection),
    )
    verdict = SimpleNamespace(policy=SimpleNamespace(protocol_version=protocol))
    return SimpleNamespace(submission=sub, verdict=verdict)


def test_sample_draws_distinct_eligible_units_of_each_model():
    records = [
        ("p1", _record("m1", "u1")),
        ("p1b", _record("m1", "u1")),  # the same unit again: its first record stays
        ("p2", _record("m1", "u2")),
        ("p3", _record("m1", "u3", protocol="0.8")),  # an old protocol
        ("p4", _record("m1", "u4", selection="hand")),  # not a random unit
        ("p5", _record("m2", "u5")),
        ("p6", _record("other", "u6")),  # a model outside the sample
    ]
    drawn = ab.sample(records, {"m1": 2, "m2": 1}, seed=1)
    assert sorted(path for path, _ in drawn) == ["p1", "p2", "p5"]
    assert drawn == ab.sample(records, {"m1": 2, "m2": 1}, seed=1)  # the seed fixes the draw


def test_sample_refuses_more_units_than_a_model_has():
    with pytest.raises(ValueError, match="larger than population"):
        ab.sample([("p", _record("m1", "u1"))], {"m1": 2}, seed=1)


def test_records_keeps_only_neuron_poles(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    shutil.copy(NEURON, tmp_path / "a" / "n.json")
    shutil.copy(HEAD, tmp_path / "b" / "h.json")
    found = list(ab.records(tmp_path))
    assert [path.name for path, _ in found] == ["n.json"]
    assert found[0][1].submission.identifier.kind == "mlp_neuron_pole"


def test_split_units_shares_the_remainder_from_the_first_model():
    assert ab.split_units(16) == dict(zip(ab.MODELS, (6, 5, 5), strict=True))
    assert ab.split_units(3, ("x", "y")) == {"x": 2, "y": 1}


def test_arm_prompts_drop_the_method_from_the_skill_arm():
    arms = ab.arm_prompts("head" + REVIEWER_METHOD + "tail")
    assert arms == {"skill": "headtail", "method": "head" + REVIEWER_METHOD + "tail"}


def test_arm_prompts_refuse_a_prompt_without_the_method():
    with pytest.raises(ab.click.ClickException, match="no reviewer method"):
        ab.arm_prompts("a prompt")


def _result(ba, outcome, spec=0.8, sens=0.7):
    return {"balanced_accuracy": ba, "outcome": outcome, "specificity": spec, "sensitivity": sens}


def _unit(work, name, order, results):
    unit = work / name
    for folder in order:
        (unit / folder).mkdir(parents=True)
    (unit / "arms.json").write_text(json.dumps(order))
    for folder, result in results.items():
        (unit / folder / "result.json").write_text(json.dumps(result))


def test_load_pairs_each_arm_by_the_unit_order(tmp_path):
    _unit(tmp_path, "u00", {"a": "method", "b": "skill"},
          {"a": _result(0.9, "VERIFIED"), "b": _result(0.7, "REJECTED")})  # fmt: skip
    _unit(tmp_path, "u01", {"a": "skill", "b": "method"}, {"a": _result(0.5, "REJECTED")})
    rows = ab.load(tmp_path)
    assert [r["unit"] for r in rows] == ["u00"]  # u01 lacks an arm
    assert rows[0]["method"]["balanced_accuracy"] == 0.9
    assert rows[0]["skill"]["outcome"] == "REJECTED"


def _row(skill_ba, method_ba, skill_out="VERIFIED", method_out="VERIFIED"):
    return {"unit": "u", "skill": _result(skill_ba, skill_out, sens=0.6),
            "method": _result(method_ba, method_out, spec=0.9)}  # fmt: skip


def test_summary_gives_the_paired_interval_and_counts():
    rows = [_row(0.7, 0.72), _row(0.8, 0.8, "NEEDS_REVISION"), _row(0.6, 0.64, "REJECTED")]
    s = ab.summary(rows)
    assert s["units"] == 3
    assert s["mean_delta_balanced_accuracy"] == pytest.approx(0.02)
    assert s["sd_delta"] == pytest.approx(0.02)
    half = 4.303 * 0.02 / 3**0.5  # df 2
    assert s["ci95"] == pytest.approx([0.02 - half, 0.02 + half])
    assert s["within_margin"] is True
    assert s["same_verdict"] == 1
    assert s["verdicts"]["skill"] == {"VERIFIED": 1, "NEEDS_REVISION": 1, "REJECTED": 1}
    assert s["verdicts"]["method"] == {"VERIFIED": 3, "NEEDS_REVISION": 0, "REJECTED": 0}
    assert s["mean_specificity"] == {"skill": pytest.approx(0.8), "method": pytest.approx(0.9)}
    assert s["mean_sensitivity"] == {"skill": pytest.approx(0.6), "method": pytest.approx(0.7)}
    assert set(s["rows"][0]["skill"]) == {
        "outcome",
        "balanced_accuracy",
        "specificity",
        "sensitivity",
    }


@pytest.mark.parametrize(
    ("deltas", "within"),
    [((0.0, 0.01, -0.01), True), ((0.12, 0.13, 0.11), False), ((-0.12, -0.13, -0.11), False)],
)
def test_summary_passes_only_inside_the_margin(deltas, within):
    s = ab.summary([_row(0.5, 0.5 + d) for d in deltas])
    assert s["within_margin"] is within


def test_summary_has_a_t_value_for_every_possible_unit_count():
    assert set(ab.T_975) == set(range(1, ab.UNITS))


def test_report_writes_the_summary(tmp_path, monkeypatch):
    work = tmp_path / "work"
    for i, d in enumerate((0.0, 0.02)):
        _unit(work, f"u{i:02d}", {"a": "skill", "b": "method"},
              {"a": _result(0.6, "VERIFIED"), "b": _result(0.6 + d, "VERIFIED")})  # fmt: skip
    monkeypatch.setattr(ab, "WORK", work)
    monkeypatch.setattr(ab.load, "__defaults__", (work,))
    out = tmp_path / "report.json"
    result = CliRunner().invoke(ab.cli, ["report", "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())["units"] == 2
    assert '"rows"' not in result.output  # the rows go to the file only


def test_prepare_writes_both_arms_of_each_unit(tmp_path, monkeypatch):
    from openinterpretability.core.schemas import AuditRecord

    record = AuditRecord.model_validate_json(NEURON.read_text())
    monkeypatch.setattr(ab, "WORK", tmp_path)
    monkeypatch.setattr(ab, "records", lambda _wiki: iter([(NEURON, record)]))
    monkeypatch.setattr(
        ab, "split_units", lambda _total: {record.submission.identifier.model_name: 1}
    )
    result = CliRunner().invoke(ab.cli, ["prepare"])
    assert result.exit_code == 0, result.output
    unit = tmp_path / "u00"
    order = json.loads((unit / "arms.json").read_text())
    assert sorted(order.values()) == sorted(ab.ARMS)
    assert (unit / "record.txt").read_text() == str(NEURON)
    for folder, arm in order.items():
        prompt = (unit / folder / "review.prompt.md").read_text()
        assert (REVIEWER_METHOD in prompt) is (arm == "method")
        assert str(unit / folder / "review.probes.json") in prompt
    assert f"{record.submission.identifier}" in result.output


def test_measure_skips_done_unanswered_and_invalid_sets(tmp_path, monkeypatch):
    import null_calibration

    import openinterpretability.cli as oi_cli

    for name in ("u00", "u01"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "record.txt").write_text(str(NEURON))
    (tmp_path / "u00" / "a").mkdir()  # not answered yet
    (tmp_path / "u00" / "b").mkdir()  # measured already
    (tmp_path / "u00" / "b" / "review.probes.json").write_text("{}")
    (tmp_path / "u00" / "b" / "result.json").write_text("{}")
    (tmp_path / "u01" / "a").mkdir()  # invalid: no probes
    (tmp_path / "u01" / "a" / "review.probes.json").write_text('{"probes": []}')
    (tmp_path / "u01" / "b").mkdir()
    probes = {"text": "x", "expected_active": False, "kind": "hard_negative", "rationale": "r"}
    (tmp_path / "u01" / "b" / "review.probes.json").write_text(
        json.dumps({"probes": [probes] * 10})
    )
    loads = []
    monkeypatch.setattr(ab, "WORK", tmp_path)
    monkeypatch.setattr(oi_cli, "_load_runner", lambda m, *_: loads.append(m) or "runner")
    monkeypatch.setattr(
        null_calibration, "review_probes",
        lambda sub, runner, probes, model: {"outcome": "VERIFIED", "n": len(probes)},
    )  # fmt: skip
    result = CliRunner().invoke(ab.cli, ["measure", "--agent-model", "m"])
    assert result.exit_code == 0, result.output
    assert "u01/a: invalid probes, skipped" in result.output
    assert "u01/b: VERIFIED" in result.output
    assert not (tmp_path / "u00" / "a" / "result.json").exists()
    assert json.loads((tmp_path / "u00" / "b" / "result.json").read_text()) == {}
    assert json.loads((tmp_path / "u01" / "b" / "result.json").read_text()) == {
        "outcome": "VERIFIED",
        "n": 10,
        "reviewer": "m",
    }
    assert loads == ["EleutherAI/pythia-70m"]
