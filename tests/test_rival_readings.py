"""Rival readings against rerun disagreement and probe failures (scripts/rival_readings.py)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location("rival_readings", _SCRIPTS / "rival_readings.py")
rr = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rr)


def _probe(prompt, expected=True, rivals=(False,), passed=True, kind="hard_negative"):
    return {
        "kind": kind,
        "prompt": prompt,
        "expected": expected,
        "rivals": list(rivals) if rivals is not None else None,
        "passed": passed,
    }


def _rivals(hyp=0.8, rival=0.6, survivor=0):
    return {
        "readings": [
            {"explanation": "h", "balanced_accuracy": hyp, "probes": 4, "disagreements": 0},
            {"explanation": "r", "balanced_accuracy": rival, "probes": 4, "disagreements": 2},
        ],
        "survivor": survivor,
    }


def _row(unit="u", t="1", status="VERIFIED", rivals=None, probes=None, explanation="h", **kw):
    return {
        "id": f"{unit}/{t}",
        "unit": unit,
        "kind": "mlp_neuron_pole",
        "model": "m",
        "selection": "random",
        "sister": False,
        "explanation": explanation,
        "timestamp": t,
        "status": status,
        "reviewer": "rev",
        "proposer": "prop",
        "rivals": rivals,
        "probes": probes if probes is not None else [_probe(f"{unit}{t}")],
        **kw,
    }


def _record(status="VERIFIED", rivals=None, measured=True):
    return {
        "submission": {
            "identifier": {"model_name": "m", "layer": 1, "kind": "mlp_neuron_pole"},
            "provenance": {"selection": "random"},
            "natural_language_explanation": "h",
            "submitting_agent_model": "external/deepseek-flash",
        },
        "verdict": {
            "status": status,
            "timestamp": "2026-11-20T00:00:00Z",
            "reviewer_agent_model": "external/muse-spark-1.3",
            "rivals": rivals,
            "adversarial_test_results": [
                {
                    "kind": "hard_negative",
                    "prompt": "a",
                    "expected_active": False,
                    "passed": True,
                    "rival_expected_active": [True],
                },  # fmt: skip
                {
                    "kind": "hard_negative",
                    "prompt": "b",
                    "expected_active": False,
                    "passed": False,
                    "measured": measured,
                },  # fmt: skip
            ],
        },
    }


def test_record_row_keeps_measured_probes_and_skips_records_without_a_verdict(tmp_path):
    path = tmp_path / "m" / "L1" / "N1-positive" / "t.json"
    row = rr.record_row(path, tmp_path, _record(measured=False))
    assert row["unit"] == "m/L1/N1-positive" and row["id"] == "m/L1/N1-positive/t"
    assert [p["prompt"] for p in row["probes"]] == ["a"]
    assert row["probes"][0]["rivals"] == [True]
    assert row["reviewer"] == "muse-spark-1.3" and row["proposer"] == "deepseek-flash"
    assert rr.record_row(path, tmp_path, {"submission": {}}) is None


def test_load_reads_records_oldest_first(tmp_path):
    for name, stamp in (("b", "2026-11-21"), ("a", "2026-11-22")):
        rec = _record()
        rec["verdict"]["timestamp"] = stamp
        path = tmp_path / "u" / f"{name}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(rec))
    (tmp_path / "u" / "c.json").write_text(json.dumps({"other": 1}))
    assert [r["id"] for r in rr.load(tmp_path)] == ["u/b", "u/a"]


def test_mark_reuse_follows_the_probe_set_on_one_unit():
    same = [_probe("x"), _probe("y", kind="positive_holdout")]
    rows = [
        _row(t="1", probes=same),
        _row(t="2", probes=list(reversed(same))),
        _row(unit="v", t="3", probes=same),
        _row(t="4", probes=[_probe("x", kind="activation")]),
        _row(t="5", probes=[_probe("z")]),
    ]
    rr.mark_reuse(rows)
    assert [r["reuses"] for r in rows] == [None, "u/1", None, None, None]


def test_margin_and_win():
    assert rr.margin(_rivals(0.8, 0.6)) == pytest.approx(0.2)
    assert rr.margin(None) is None
    assert rr.margin(_rivals(None, 0.6)) is None
    assert rr.margin(_rivals(0.8, None)) is None
    assert rr.rival_won(_rivals(survivor=1)) and not rr.rival_won(_rivals())


def test_separates():
    assert rr.separates(_probe("x", expected=True, rivals=(True, False))) is True
    assert rr.separates(_probe("x", expected=True, rivals=(True,))) is False
    assert rr.separates(_probe("x", rivals=None)) is None


def test_quality_counts_labels_and_separating_probes():
    enough = [_probe(str(i)) for i in range(3)]
    unlabelled = _rivals()
    unlabelled["readings"][1]["probes"] = 0
    rows = [
        _row(rivals=_rivals(), probes=enough),
        _row(t="2", rivals=unlabelled, probes=[_probe("x", rivals=None), _probe("y")]),
        _row(t="3"),
    ]
    q = rr.quality(rows)
    assert q["records"] == 3 and q["with_rivals"] == 2
    assert q["rivals_per_record"] == {1: 2}
    assert q["every_probe_labelled"] == 1 and q["a_rival_unlabelled"] == 1
    assert q["enough_separating"] == 1 and q["first"] == "1"
    assert rr.quality([])["first"] is None


def test_win_rates_by_group():
    rows = [
        _row(t="1", rivals=_rivals(survivor=1), status="REJECTED"),
        _row(t="2", rivals=_rivals(), status="VERIFIED"),
        _row(t="3", rivals=_rivals(), status="VERIFIED"),
        _row(t="4"),
    ]
    (overall,) = rr.win_rates(rows)
    assert overall["records"] == 3 and overall["rival_won"] == 1
    assert overall["share"] == pytest.approx(1 / 3, abs=1e-4)
    assert overall["verified_when_rival_won"] == 0 and overall["verified_when_hypothesis_won"] == 2
    assert overall["median_margin"] == pytest.approx(0.2)
    assert overall["p_verified_by_win"] == pytest.approx(1 / 3, abs=1e-4)
    by_status = {r["group"]: r for r in rr.win_rates(rows, "status")}
    assert by_status["VERIFIED"]["p_verified_by_win"] is None
    assert by_status["REJECTED"]["share"] == 1.0


def test_readings_drop_sisters_and_reused_probe_sets():
    rows = [
        _row(t="1", reuses=None),
        _row(t="2", reuses="u/1"),
        _row(t="3", reuses=None, sister=True),
        _row(t="4", reuses=None, explanation="other"),
    ]
    groups = rr.readings(rows)
    assert {k: [r["timestamp"] for r in v] for k, v in groups.items()} == {
        ("u", "h"): ["1"],
        ("u", "other"): ["4"],
    }


def test_reruns_compare_later_readings_with_the_first():
    groups = {
        # The rival won the first reading; the later reading disagrees on status only.
        "a": [
            _row(t="1", status="REJECTED", rivals=_rivals(0.5, 0.7, 1)),
            _row(t="2", status="NEEDS_REVISION"),
        ],  # fmt: skip
        # The hypothesis won; the later reading flips VERIFIED.
        "b": [
            _row(t="1", status="VERIFIED", rivals=_rivals(0.9, 0.6)),
            _row(t="2", status="REJECTED"),
        ],  # fmt: skip
        # The hypothesis won; the later reading agrees.
        "c": [
            _row(t="1", status="VERIFIED", rivals=_rivals(0.8, 0.7)),
            _row(t="2", status="VERIFIED"),
        ],  # fmt: skip
        "no_later": [_row(t="1", rivals=_rivals())],
        "no_rivals": [_row(t="1"), _row(t="2", status="REJECTED")],
    }
    out = rr.reruns(groups)
    assert out["hypotheses"] == 3
    assert out["status"]["rival_won"] == [1, 1] and out["status"]["hypothesis_won"] == [1, 2]
    assert out["verified"]["rival_won"] == [0, 1] and out["verified"]["hypothesis_won"] == [1, 2]
    assert out["status"]["p"] == pytest.approx(1.0)
    assert out["verified"]["margin_disagree"] == pytest.approx(0.3)
    assert out["verified"]["margin_agree"] == pytest.approx(-0.05)
    assert 0 < out["verified"]["p_margin"] <= 1
    assert out["later_verified_share"] == {
        "REJECTED": {"rival_won": [0.0, 1], "hypothesis_won": [None, 0]},
        "VERIFIED": {"rival_won": [None, 0], "hypothesis_won": [0.5, 2]},
    }
    empty = rr.reruns({})
    assert empty["hypotheses"] == 0 and empty["status"]["p"] is None
    assert empty["status"]["p_margin"] is None


def test_probe_failures_split_by_kind_and_paired_by_record():
    probes = [
        _probe("s1", expected=False, rivals=(True,), passed=False),
        _probe("s2", expected=False, rivals=(True,), passed=True),
        _probe("o1", expected=False, rivals=(False,), passed=True),
        _probe("h1", expected=True, rivals=(False,), passed=False, kind="positive_holdout"),
        _probe("n1", rivals=None, passed=False),
        _probe("act", rivals=(True,), passed=False, kind="activation"),
    ]
    rows = [_row(rivals=_rivals(), probes=probes), _row(t="2", probes=probes)]
    out = {k: rr.probe_failures(rows, k) for k in ("all", *rr.PROBE_KINDS)}
    assert out["all"]["separating"] == 3 and out["all"]["separating_failed"] == 2
    assert out["all"]["other"] == 1 and out["all"]["other_failed"] == 0
    assert out["all"]["paired"] == {"separating_worse": 1, "separating_better": 0, "p": 1.0}
    assert out["positive_holdout"]["other"] == 0 and out["positive_holdout"]["p"] is None
    assert out["positive_holdout"]["paired"]["p"] is None
    assert out["hard_negative"]["separating"] == 2


def test_two_proportion_and_sign_test():
    assert rr.two_proportion(50, 100, 50, 100) == pytest.approx(1.0)
    assert rr.two_proportion(90, 100, 10, 100) < 1e-6
    assert rr.two_proportion(0, 0, 1, 2) is None
    assert rr.two_proportion(0, 5, 0, 5) is None
    assert rr.sign_test(0, 0) is None
    assert rr.sign_test(5, 0) == pytest.approx(2 / 32)
    assert rr.sign_test(3, 3) == 1.0


def test_permutation_and_summaries():
    assert rr._permutation([], [1.0], 0) is None
    assert rr._permutation([0.0] * 6, [1.0] * 6, 0) < 0.01
    assert rr._stat(rr.median, [3.0, 1.0, 2.0, 4.0]) == 2.5 and rr._stat(rr.median, []) is None
    assert rr._stat(rr.mean, [1.0, 2.0]) == 1.5


def test_report_and_cli(tmp_path):
    root = tmp_path / "experiments"
    first = root / "m" / "L1" / "N1-positive"
    first.mkdir(parents=True)
    a = _record(rivals=_rivals())
    b = _record(status="REJECTED", rivals=_rivals())
    b["verdict"]["timestamp"] = "2026-11-21T00:00:00Z"
    b["verdict"]["adversarial_test_results"][0]["prompt"] = "new"
    follow = _record(rivals=_rivals())
    follow["submission"]["provenance"]["selection"] = "manual"
    follow["verdict"]["timestamp"] = "2026-11-22T00:00:00Z"
    follow["verdict"]["adversarial_test_results"][0]["prompt"] = "newer"
    for name, rec in (("a", a), ("b", b), ("c", follow)):
        (first / f"{name}.json").write_text(json.dumps(rec))
    out = tmp_path / "out.jsonl"
    result = CliRunner().invoke(rr.main, ["--root", str(root), "--out", str(out)])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    tables = {(r["table"], r.get("subset")) for r in rows}
    assert ("reruns", "random_neuron_poles") in tables and ("quality", None) in tables
    random_reruns = next(r for r in rows if r.get("subset") == "random_neuron_poles")
    assert random_reruns["hypotheses"] == 1 and random_reruns["later_readings"] == 2
