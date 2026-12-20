"""The causes and tables behind docs/analyses/score-chance.md."""

import gzip
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import score_chance  # noqa: E402
from score_chance import (  # noqa: E402
    analyse,
    at_chance,
    cause,
    counts,
    depth,
    expected_from_noise,
    repeat,
    score_rows,
    split,
    uniform_by_judge,
)

# (answer, label): 3 of 4 active windows found, 1 of 4 inactive ones called active.
GOOD = [(True, True)] * 3 + [(False, True)] + [(True, False)] + [(False, False)] * 3
# Recall 0.25, false-positive rate 0.5: below chance.
BAD = [(True, True)] + [(False, True)] * 3 + [(True, False)] * 2 + [(False, False)] * 2


def row(chance, why="mixed", answer="both", **extra):
    base = {
        "record": "wiki/r.json",
        "kind": "detection",
        "at_chance": chance,
        "cause": why,
        "answer": answer,
        "active": 4,
        "inactive": 4,
        "recall": 0.75,
        "false_positive_rate": 0.25,
        "judge": "j",
        "protocol": "0.12",
        "model": "m",
        "depth": "early",
        "pole": "positive",
        "status": "VERIFIED",
        "month": "2026-12",
    }
    return base | extra


def test_counts_and_at_chance():
    assert counts(GOOD) == (3, 4, 1, 4)
    assert at_chance(GOOD) is False
    assert at_chance(BAD) is True
    assert at_chance([(True, True), (True, False)]) is True  # recall equals the FPR
    assert at_chance([(True, True)]) is None  # no inactive window
    assert at_chance([(False, False)]) is None  # no active window


def test_cause_puts_uniform_answers_first_then_the_sample_size():
    all_yes = [(True, True), (True, False)]
    assert cause(all_yes, full=25) == "uniform"
    assert cause([(False, True), (False, False)], full=25) == "uniform"
    assert cause(BAD, full=4) == "mixed"
    assert cause(BAD, full=5) == "few_active"


def test_depth():
    assert depth(0, 6) == "early"
    assert depth(3, 6) == "middle"
    assert depth(5, 6) == "late"
    assert depth(1, None) is None
    assert depth(0, 1) is None


def test_split_pools_small_groups_and_counts_causes():
    rows = [row(True, judge="big")] * 20 + [row(False, judge="a"), row(True, "uniform", judge="b")]
    table = split(rows, "judge")
    assert list(table) == ["big", "other"]
    assert table["big"] == {
        "scores": 20,
        "at_chance": 20,
        "share": 1.0,
        "causes": {"uniform": 0, "few_active": 0, "mixed": 20},
    }
    assert table["other"]["share"] == 0.5
    assert table["other"]["causes"]["uniform"] == 1


def test_split_keeps_one_small_group_by_name():
    assert list(split([row(False, judge="a")], "judge")) == ["a"]


def test_uniform_by_judge():
    rows = [row(True, "uniform", "yes"), row(True, "uniform", "no"), row(False)]
    assert uniform_by_judge(rows) == {"j": {"scores": 3, "all_yes": 1, "all_no": 1}}


def test_noise_expects_no_chance_from_a_perfect_judge_and_some_from_a_coin():
    perfect = [row(False, recall=1.0, false_positive_rate=0.0)] * 3
    result = expected_from_noise(perfect, random.Random(0))
    assert result == {
        "scores": 3,
        "observed_at_chance": 0,
        "observed_share": 0.0,
        "expected_share": 0.0,
    }
    coin = [row(True, recall=0.5, false_positive_rate=0.5)] * 2
    result = expected_from_noise(coin, random.Random(0))
    assert result["observed_share"] == 1.0
    assert 0.4 < result["expected_share"] < 0.8
    assert expected_from_noise([row(True, "uniform")], random.Random(0))["scores"] == 0


def test_repeat_matches_the_pilot_to_stored_scores(tmp_path):
    pilot = tmp_path / "pilot.jsonl"
    lines = [
        {"record": "wiki/a.json", "seed": 0, "detection": 0.5, "fuzzing": None},
        {"record": "wiki/a.json", "seed": 1, "detection": 0.45, "fuzzing": None},
        {"record": "wiki/b.json", "seed": 1, "detection": 0.4, "fuzzing": 0.45},
        {"record": "wiki/b.json", "seed": 0, "detection": 0.5000000001, "fuzzing": 0.6},
        {"record": "wiki/c.json", "seed": 0, "detection": 0.4},
    ]
    pilot.write_text("".join(json.dumps(x) + "\n" for x in lines))
    rows = [
        row(True, "uniform", record="wiki/a.json"),
        row(False, record="wiki/b.json"),
        row(False, kind="fuzzing", record="wiki/b.json"),
    ]
    out = repeat(rows, pilot)
    det = out["detection"]
    assert det["records"] == 2  # c has one seed only
    # b: seed 0 (listed second) rounds to 0.5, so both of b's seeds are at chance.
    assert (det["seed_0_at_chance"], det["seed_1_also"], det["seed_1_at_chance"]) == (2, 2, 2)
    assert det["stored_at_chance"]["uniform"] == {
        "records": 1,
        "both_seeds_at_chance": 1,
        "one_seed_at_chance": 0,
    }
    assert det["stored_at_chance"]["mixed"]["records"] == 0
    assert det["stored_above_chance"] == {
        "records": 1,
        "both_seeds_at_chance": 1,
        "one_seed_at_chance": 0,
    }
    assert out["fuzzing"]["records"] == 1
    assert out["fuzzing"]["stored_above_chance"] == {
        "records": 1,
        "both_seeds_at_chance": 0,
        "one_seed_at_chance": 1,
    }


def test_analyse_has_every_table():
    rows = [row(True), row(False, kind="fuzzing")]
    result = analyse(rows, None)
    assert "repeat" not in result
    assert result["detection"]["all"]["at_chance"] == 1
    assert result["fuzzing"]["all"]["at_chance"] == 0
    assert {"judge", "cause", "answer", "uniform_by_judge", "noise"} <= set(result["detection"])


FIXTURE = Path(__file__).parent / "fixtures/pythia-70m-L2-N664-record.json"


def window(judged, label):
    return {"text": "a", "tokens": ["a"], "activations": [0.0], "label": label, "judged": judged}


def write_record(wiki, name, detection_windows, fuzzing_windows, explanation="e", detection=True):
    record = json.loads(FIXTURE.read_text())
    record["submission"]["top_examples"] = []  # no evidence reference to fetch
    record["verdict"]["explanation_scores"] = {
        "slug": "x",
        "explanation": explanation,
        "threshold": 1.0,
        "window_tokens": 8,
        "quantiles": 5,
        "quantile_edges": [],
        "seed": 0,
        "corpus": "c",
        "candidate_windows": 4,
        "active_windows": 2,
        "judge_model": "external/x",
        "detection": {
            "balanced_accuracy": 0.5,
            "true_positive_rate": None,
            "false_positive_rate": None,
            "recall_by_quantile": [],
        }
        if detection
        else None,
        "detection_windows": detection_windows,
        "fuzzing_windows": fuzzing_windows,
    }
    path = wiki / "experiments" / "m" / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record))


def test_score_rows_reads_each_scored_neuron_pole(tmp_path, monkeypatch):
    from openinterpretability.core.schemas import AuditRecord

    load = AuditRecord.model_validate_json

    def as_head(text):
        """Load the record, as an attention head when its explanation says so."""
        record = load(text)
        if record.verdict.explanation_scores.explanation == "head":
            ident = record.submission.identifier.model_copy(update={"kind": "attn_head"})
            sub = record.submission.model_copy(update={"identifier": ident})
            return record.model_copy(update={"submission": sub})
        return record

    monkeypatch.setattr(AuditRecord, "model_validate_json", as_head)
    wiki = tmp_path / "wiki"
    yes = [window(True, True), window(True, False)]
    mixed = [window(True, True), window(False, False), window(None, True)]
    write_record(wiki, "a", yes, mixed)
    write_record(wiki, "b", [window(True, True)], [])  # no inactive window: no row
    write_record(wiki, "c", yes, yes, explanation="head")
    write_record(wiki, "d", yes, yes, detection=False)
    rows = score_rows(wiki)
    assert [(r["record"], r["kind"]) for r in rows] == [
        ("wiki/experiments/m/a.json", "detection"),
        ("wiki/experiments/m/a.json", "fuzzing"),
    ]
    det, fuzz = rows
    assert det["at_chance"] and det["cause"] == "uniform" and det["answer"] == "yes"
    assert (det["recall"], det["false_positive_rate"]) == (1.0, 1.0)
    assert not fuzz["at_chance"] and fuzz["answer"] == "both" and fuzz["cause"] == "few_active"
    assert fuzz["active"] == 1  # the unjudged window is left out
    assert det["judge"] == "external/x" and det["protocol"] == "0.10"
    assert det["model"] == "EleutherAI/pythia-70m" and det["depth"] == "middle"
    assert det["pole"] == "positive" and det["month"] == "2026-11"


def test_main_writes_rows_and_tables(tmp_path, monkeypatch, capsys):
    wiki = tmp_path / "wiki"
    no = [window(False, True), window(False, False)]
    write_record(wiki, "a", no, no)
    out, rows = tmp_path / "out.json", tmp_path / "rows.jsonl.gz"
    argv = ["score_chance.py", "--wiki", str(wiki), "--out", str(out), "--rows", str(rows)]
    monkeypatch.setattr(sys, "argv", [*argv, "--pilot", str(tmp_path / "missing.jsonl")])
    score_chance.main()
    result = json.loads(out.read_text())
    assert result["records"] == 1 and "repeat" not in result
    pilot = tmp_path / "pilot.jsonl"
    pilot.write_text('{"record": "wiki/experiments/m/a.json", "detection": 0.5}\n')
    monkeypatch.setattr(sys, "argv", [*argv, "--pilot", str(pilot)])
    score_chance.main()
    result = json.loads(out.read_text())
    assert result["repeat"]["detection"]["records"] == 0  # one seed only
    assert result["detection"]["uniform_by_judge"]["external/x"]["all_no"] == 1
    assert len(gzip.decompress(rows.read_bytes()).splitlines()) == 2
    assert capsys.readouterr().out.startswith("detection ")
