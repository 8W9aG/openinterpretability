"""The results of the explanations-across-models paper, from its re-measured rows (#3817)."""

import importlib.util
import json
from pathlib import Path

import click
import pytest
from click.testing import CliRunner

from openinterpretability.crossmodel.sisters import SisterMatch, SisterRow


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parents[1] / "scripts" / f"{name}.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


et = _load("explanation_transfer")
SOURCE = "openai-community--gpt2/L3/N7-positive"
QWEN = "Qwen/Qwen2.5-0.5B"


def _row(slug=SOURCE, other=QWEN, matches=((1, 1, 0.6), (2, 2, 0.3)), rotated=0.1):
    """A sister search row whose first match is mutual, so it is the sister above ``rotated``."""
    found = [SisterMatch(layer=layer, neuron_idx=n, pole="positive", pearson=r,
                         back_slug=slug if i == 0 else "other", back_pearson=r)
             for i, (layer, n, r) in enumerate(matches)]  # fmt: skip
    return SisterRow(slug=slug, other=other, model_revision=None, other_revision=None,
                     corpus="c", corpus_sha256="0", tokens=10, coverage=1.0, matches=found,
                     rotated=rotated)  # fmt: skip


def _measured(pole, experiment, status="NEEDS_REVISION", accuracy=0.7, source=SOURCE,
              model=QWEN, record=None):  # fmt: skip
    return {"source": source, "pole": pole, "experiment": experiment, "model": model,
            "record": record or f"wiki/experiments/{pole}/{experiment}.json",
            "protocol_after": "0.12", "verdict_after": status,
            "balanced_accuracy_after": accuracy}  # fmt: skip


def _record(root, pole, experiment, status="REJECTED", accuracy=0.4, model=QWEN):
    path = root / "wiki" / "experiments" / pole / f"{experiment}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "submission": {"identifier": {"model_name": model}},
        "verdict": {"status": status, "policy": {"protocol_version": "0.12"},
                    "metrics": {"balanced_accuracy": accuracy}},
    }))  # fmt: skip
    return path


def test_names_and_rounding():
    assert et.model_of("Qwen--Qwen2.5-1.5B/L2/N3-negative") == "Qwen/Qwen2.5-1.5B"
    assert et.tokenizer_pair("Qwen--Qwen2.5-0.5B/L1/N1-positive", "Qwen/Qwen2.5-1.5B") == "same"
    assert et.tokenizer_pair(SOURCE, QWEN) == "cross"
    assert et.tokenizer_pair(SOURCE, "openai-community/gpt2") == "same"
    assert et.significant(None) is None
    assert et.significant(0.000123456) == 0.000123


def test_classify_finds_the_sister_another_match_or_a_random_pole():
    rows = {(SOURCE, QWEN): _row()}
    q = "Qwen--Qwen2.5-0.5B"
    assert et.classify(rows, SOURCE, QWEN, f"{q}/L1/N1-positive") == ("sister", 0.6)
    assert et.classify(rows, SOURCE, QWEN, f"{q}/L2/N2-positive") == ("match", 0.3)
    assert et.classify(rows, SOURCE, QWEN, f"{q}/L9/N9-positive") == ("random", None)
    assert et.classify(rows, "other", QWEN, f"{q}/L1/N1-positive") == ("random", None)
    # Below the rotated reference, the mutual first match is only a match.
    weak = {(SOURCE, QWEN): _row(rotated=0.9)}
    assert et.classify(weak, SOURCE, QWEN, f"{q}/L1/N1-positive") == ("match", 0.6)


def test_a_stored_row_reads_the_record_verdict(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _record(tmp_path, "Qwen--Qwen2.5-0.5B/L4/N5-negative", "20261212T000000Z")
    row = et.stored_row("wiki/experiments/Qwen--Qwen2.5-0.5B/L4/N5-negative/20261212T000000Z.json",
                        f"{SOURCE}/20261101T000000Z")  # fmt: skip
    assert row == {
        "source": SOURCE, "pole": "Qwen--Qwen2.5-0.5B/L4/N5-negative",
        "experiment": "20261212T000000Z", "model": QWEN,
        "record": "wiki/experiments/Qwen--Qwen2.5-0.5B/L4/N5-negative/20261212T000000Z.json",
        "protocol_after": "0.12", "verdict_after": "REJECTED", "balanced_accuracy_after": 0.4,
    }  # fmt: skip


def test_studies_keep_the_first_study_of_each_pole_of_the_papers_models():
    q = "Qwen--Qwen2.5-0.5B/L1/N1-positive"
    measured = [
        _measured(q, "20261202T000000Z", status="VERIFIED"),
        _measured(q, "20261201T000000Z", status="REJECTED"),
        _measured("EleutherAI--pythia-70m/L0/N1-positive", "20261201T000000Z",
                  model="EleutherAI/pythia-70m"),
        _measured("Qwen--Qwen2.5-0.5B/L3/N3-positive", "20261201T000000Z",
                  source="EleutherAI--pythia-70m/L0/N2-positive"),
    ]  # fmt: skip
    found = et.studies({(SOURCE, QWEN): _row()}, measured)
    assert [(s["pole"], s["status"], s["class"], s["pearson"]) for s in found] == [
        (q, "REJECTED", "sister", 0.6)
    ]
    assert found[0]["tokenizer"] == "cross" and "scope" not in found[0]


def test_summary_of_an_empty_class_has_no_interval_or_median():
    row = et.summary([], "random", "same", "control")
    assert row["studies"] == 0 and row["verified_ci95"] is None
    assert row["median_balanced_accuracy"] is None and row["scope"] == "control"


def test_control_reads_linked_rows_and_stored_verdicts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rows = {(SOURCE, QWEN): _row()}
    linked = _measured("Qwen--Qwen2.5-0.5B/L1/N1-positive", "20261212T000000Z",
                       status="VERIFIED", accuracy=0.9)  # fmt: skip
    path = _record(tmp_path, "Qwen--Qwen2.5-0.5B/L8/N8-negative", "20261212T010000Z")
    unlinked = str(path.relative_to(tmp_path))
    listed = [
        {"kind": "study", "batch": 1, "class": "sister", "source": f"{SOURCE}/20261101T000000Z",
         "record": linked["record"], "pr": 1},
        {"kind": "study", "batch": 1, "class": "random", "source": f"{SOURCE}/20261101T000000Z",
         "record": unlinked, "pr": 2},
    ]  # fmt: skip
    found = et.control(rows, listed, {linked["record"]: linked})
    assert [(s["class"], s["search_class"], s["status"], s["pr"]) for s in found] == [
        ("sister", "sister", "VERIFIED", 1),
        ("random", "random", "REJECTED", 2),
    ]
    assert all(s["scope"] == "control" and s["batch"] == 1 for s in found)
    # The listed class wins over the search, and the search's class is kept beside it.
    other = et.control(rows, [{**listed[0], "class": "random"}], {linked["record"]: linked})
    assert (other[0]["class"], other[0]["search_class"]) == ("random", "sister")


def _pair(source, sister, random, model="Qwen--Qwen2.5-0.5B"):
    return [
        {"source": source, "class": "sister", "balanced_accuracy": sister, "status": "VERIFIED",
         "pole": f"{model}/L1/N1-positive", "search_class": "sister"},
        {"source": source, "class": "random", "balanced_accuracy": random, "status": "REJECTED",
         "pole": f"{model}/L2/N2-negative", "search_class": "match"},
    ]  # fmt: skip


def test_paired_tests_count_pairs_draws_and_stops():
    found = [*_pair("a", 0.9, 0.4), *_pair("b", 0.8, 0.3),
             *_pair("c", 0.3, 0.5, "openai-community--gpt2")]  # fmt: skip
    stops = [{"record": "wiki/draws/openai-community--gpt2/L1/N1-negative/x.json"}] * 2
    result = et.paired(found, stops)
    assert (result["pairs"], result["sister_higher"], result["random_higher"]) == (3, 2, 1)
    assert result["median_difference"] == 0.5
    assert result["sign_test_p"] == 1.0
    assert result["search_agrees"] == 3
    assert result["stopped_by_model"] == {"openai-community/gpt2": 2}
    assert result["random_draws_by_model"] == {
        "openai-community/gpt2": 3,
        "Qwen/Qwen2.5-0.5B": 2,
        "Qwen/Qwen2.5-1.5B": 0,
    }


def test_paired_tests_need_both_studies_of_each_source():
    with pytest.raises(click.ClickException, match="one closest match and one random pole"):
        et.paired(_pair("a", 0.9, 0.4)[:1], [])


def test_the_command_writes_summaries_tests_and_every_study(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    q = "Qwen--Qwen2.5-0.5B"
    sisters = tmp_path / "sisters.jsonl"
    sisters.write_text(_row().model_dump_json() + "\n" + _row(
        slug="Qwen--Qwen2.5-1.5B/L5/N5-positive", matches=((3, 3, 0.5), (4, 4, 0.2))
    ).model_dump_json() + "\n")  # fmt: skip
    other = "Qwen--Qwen2.5-1.5B/L5/N5-positive"
    measured = [
        _measured(f"{q}/L1/N1-positive", "20261201T000000Z", status="VERIFIED", accuracy=0.9),
        _measured(f"{q}/L2/N2-positive", "20261201T000001Z", accuracy=0.6),
        _measured(f"{q}/L3/N3-positive", "20261201T000002Z", source=other, accuracy=0.8),
        _measured(f"{q}/L4/N4-positive", "20261201T000003Z", source=other,
                  status="VERIFIED", accuracy=0.7),
    ]  # fmt: skip
    reevaluated = tmp_path / "reev.jsonl"
    reevaluated.write_text("".join(json.dumps(m) + "\n" for m in measured))
    path = _record(tmp_path, f"{q}/L9/N9-negative", "20261212T000000Z", accuracy=0.3)
    listed = [
        {"kind": "study", "batch": 1, "class": "sister", "source": f"{SOURCE}/20261101T000000Z",
         "record": measured[0]["record"], "pr": 1},
        {"kind": "study", "batch": 1, "class": "random", "source": f"{SOURCE}/20261101T000000Z",
         "record": str(path.relative_to(tmp_path)), "pr": 2},
        {"kind": "stop", "batch": 1, "class": "random", "source": f"{SOURCE}/20261101T000000Z",
         "record": "wiki/draws/Qwen--Qwen2.5-0.5B/L7/N7-negative/x.json", "pr": 3},
    ]  # fmt: skip
    control = tmp_path / "control.jsonl"
    control.write_text("".join(json.dumps(c) + "\n" for c in listed))
    monkeypatch.setattr(et, "ROWS", sisters)
    monkeypatch.setattr(et, "REEVALUATED", reevaluated)
    monkeypatch.setattr(et, "CONTROL", control)
    out = tmp_path / "out" / "results.jsonl"
    result = CliRunner().invoke(et.main, ["--out", str(out)])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    kinds = [r["kind"] for r in rows]
    assert kinds == ["class"] * 9 + ["tests"] + ["class"] * 6 + ["tests"] + ["study"] * 7
    assert len(result.output.splitlines()) == 17
    sister = rows[0]
    assert (sister["class"], sister["studies"], sister["verified"]) == ("sister", 2, 1)
    assert rows[9]["median_r_sister"] == 0.55 and rows[9]["median_r_match"] == 0.25
    paired = rows[16]
    assert (paired["pairs"], paired["sister_higher"]) == (1, 1)
    assert paired["random_draws_by_model"]["Qwen/Qwen2.5-0.5B"] == 2
    study = [r for r in rows if r["kind"] == "study"]
    assert [r.get("scope") for r in study] == [None] * 5 + ["control"] * 2
    assert study[4]["pole"] == f"{q}/L9/N9-negative" and study[4]["class"] == "random"
