"""Run F's audit verdicts, read from the registry into the sample file (#6048)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from click.testing import CliRunner

SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
_SPEC = importlib.util.spec_from_file_location("spd_split_audits", SCRIPTS / "spd_split_audits.py")
audits = sys.modules["spd_split_audits"] = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(audits)


def write_record(folder: Path, stamp: str, status: str, failed: list[str]) -> Path:
    """Write a minimal record with one verdict and its gates."""
    folder.mkdir(parents=True, exist_ok=True)
    gates = {"specificity": True, "sensitivity": True} | {g: False for g in failed}
    record = {
        "submission": {"submitting_agent_model": "external/proposer"},
        "verdict": {"status": status, "reviewer_agent_model": "external/reviewer",
                    "metrics": {"gates": gates}},
    }  # fmt: skip
    path = folder / f"{stamp}.json"
    path.write_text(json.dumps(record))
    return path


def unit_folder(wiki: Path, layer: int, feature: int) -> Path:
    return wiki / f"L{layer}" / audits.PRESET / f"F{feature}"


def test_records_are_the_units_json_files_oldest_first(tmp_path):
    folder = unit_folder(tmp_path, 2, 7)
    late = write_record(folder, "20261204T150000Z", "VERIFIED", [])
    early = write_record(folder, "20261204T140000Z", "REJECTED", ["specificity"])
    (folder / "20261204T140000Z.md").write_text("page")
    assert audits.records(tmp_path, {"layer": 2, "feature": 7}) == [early, late]


def test_verdict_of_reads_status_models_and_failed_gates(tmp_path):
    path = write_record(tmp_path, "s", "NEEDS_REVISION", ["sensitivity", "counterfactual"])
    assert audits.verdict_of(path) == {
        "status": "NEEDS_REVISION", "record": path.as_posix(),
        "proposer": "external/proposer", "reviewer": "external/reviewer",
        "failed_gates": ["counterfactual", "sensitivity"],
    }  # fmt: skip


def test_verdict_of_reads_a_record_with_no_metrics(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(json.dumps({"submission": {"submitting_agent_model": "p"},
                                "verdict": {"status": "REJECTED", "reviewer_agent_model": "r",
                                            "metrics": None}}))  # fmt: skip
    assert audits.verdict_of(path)["failed_gates"] == []


def test_arms_keep_each_arm_apart_in_sample_order():
    units = [
        {"arm": "split", "audit": {"status": "VERIFIED", "failed_gates": []}},
        {"arm": "random", "audit": {"status": "REJECTED", "failed_gates": ["a", "b"]}},
        {"arm": "split", "audit": {"status": "NEEDS_REVISION", "failed_gates": ["a"]}},
    ]
    result = audits.arms(units)
    assert list(result) == ["split", "random"]
    assert result["split"]["verified"] == 1 and result["split"]["units"] == 2
    assert result["split"]["verdicts"] == {"NEEDS_REVISION": 1, "VERIFIED": 1}
    assert result["random"]["failed_gates"] == {"a": 1, "b": 1}
    assert result["random"]["share_verified"] == 0.0


def test_main_keeps_each_units_first_record_and_writes_the_arms(tmp_path):
    wiki = tmp_path / "wiki"
    write_record(unit_folder(wiki, 0, 1), "20261204T100000Z", "REJECTED", ["specificity"])
    write_record(unit_folder(wiki, 0, 1), "20261204T110000Z", "VERIFIED", [])  # a retry
    write_record(unit_folder(wiki, 3, 5), "20261204T100000Z", "VERIFIED", [])
    sample = tmp_path / "sample.json"
    units = [
        {"layer": 0, "feature": 1, "arm": "split"},
        {"layer": 3, "feature": 5, "arm": "random"},
    ]
    sample.write_text(json.dumps({"units": units}))
    out = CliRunner().invoke(audits.main, ["--sample", str(sample), "--wiki", str(wiki)])
    assert out.exit_code == 0, out.output
    data = json.loads(sample.read_text())
    first = data["units"][0]["audit"]
    assert first["status"] == "REJECTED" and first["records"] == 2
    assert data["arms"]["split"]["verified"] == 0
    assert data["arms"]["random"]["verified"] == 1
    assert "split: 0/1 VERIFIED" in out.output


def test_main_fails_on_a_unit_with_no_record(tmp_path):
    sample = tmp_path / "sample.json"
    sample.write_text(json.dumps({"units": [{"layer": 4, "feature": 9, "arm": "split"}]}))
    out = CliRunner().invoke(audits.main, ["--sample", str(sample), "--wiki", str(tmp_path)])
    assert out.exit_code != 0
    assert "No record for L4 F9" in out.output


def test_records_and_filters_for_parent_neuron_units(tmp_path):
    wiki = tmp_path / "wiki"
    pole_folder = wiki / "L2" / "N15-positive"
    old = write_record(pole_folder, "20261120T100000Z", "REJECTED", ["specificity"])
    new = pole_folder / "20261207T100000Z.json"
    new.write_text(
        json.dumps(
            {
                "submission": {"submitting_agent_model": "deepseek/deepseek-flash"},
                "verdict": {
                    "status": "VERIFIED",
                    "reviewer_agent_model": "external/muse-spark-1.3",
                    "metrics": {"gates": {"specificity": True}},
                },
            }
        )
    )
    unit = {"layer": 2, "parent": 15, "pole": "positive", "unit": "neuron", "arm": "parent"}
    assert audits.records(wiki, unit) == [old, new]
    sample = tmp_path / "sample.json"
    sample.write_text(json.dumps({"units": [unit]}))
    out = CliRunner().invoke(
        audits.main,
        [
            "--sample",
            str(sample),
            "--wiki",
            str(wiki),
            "--proposer",
            "deepseek/deepseek-flash",
            "--reviewer",
            "external/muse-spark-1.3",
        ],
    )
    assert out.exit_code == 0, out.output
    data = json.loads(sample.read_text())
    assert data["units"][0]["audit"]["status"] == "VERIFIED"
    assert data["units"][0]["audit"]["records"] == 1
    miss = CliRunner().invoke(
        audits.main,
        ["--sample", str(sample), "--wiki", str(wiki), "--reviewer", "other/model"],
    )
    assert miss.exit_code != 0
    assert "No record for L2 N15-positive" in miss.output


def test_main_reads_protocol_stops_when_stops_dir_given(tmp_path):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    stops = tmp_path / "stops"
    for sub, text in [
        ("L1/N10-negative/20261208T000000Z.md", "unit is default-on: 72%"),
        (f"L10/{audits.PRESET}/F5/20261208T000000Z.md", "dead stop: never activates"),
    ]:
        p = stops / sub
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    units = [
        {"layer": 1, "parent": 10, "pole": "negative", "unit": "neuron", "arm": "parent"},
        {"layer": 10, "feature": 5, "arm": "random"},
    ]
    sample = tmp_path / "sample.json"
    sample.write_text(json.dumps({"units": units}))
    out = CliRunner().invoke(
        audits.main,
        ["--sample", str(sample), "--wiki", str(wiki), "--stops", str(stops)],
    )
    assert out.exit_code == 0, out.output
    data = json.loads(sample.read_text())
    assert data["units"][0]["audit"]["status"] == "STOPPED"
    assert data["units"][0]["audit"]["stop_reason"] == "default-on"
    assert data["units"][1]["audit"]["stop_reason"] == "dead"
    assert data["arms"]["parent"]["verified"] == 0
