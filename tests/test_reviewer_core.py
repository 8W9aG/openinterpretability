"""The error tally and threshold votes behind docs/analyses/reviewer-hard-core.md."""

import json
import sys
from pathlib import Path

from click.testing import CliRunner

from openinterpretability.core.legacy_names import LEGACY

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import reviewer_core  # noqa: E402
from reviewer_core import error_kind, reviewer_passes, summarise, tally, vote  # noqa: E402

GATES = {
    "specificity": True,
    "sensitivity": True,
    "counterfactual_reproduction": False,
    "lookahead_consistent": False,
    "independent_review": False,
}


def test_reviewer_passes_ignores_the_gates_that_do_not_measure_the_reviewer():
    assert reviewer_passes(GATES)
    assert not reviewer_passes(GATES | {"sensitivity": False})


def test_error_kind():
    assert error_kind(True, True) is None
    assert error_kind(False, False) is None
    assert error_kind(False, True) == "fp"
    assert error_kind(True, False) == "fn"


def test_vote_rules():
    assert vote([False, False, True], "any")
    assert not vote([False, False, True], "majority")
    assert vote([True, False, True], "majority")
    assert not vote([True, False], "majority")  # a tie is not more than half
    assert not vote([True, False, True], "all")
    assert vote([True, True], "all")


def test_tally_names_each_error():
    rows = [
        {"unit": "a", "truth": True, "passed": False},
        {"unit": "b", "truth": False, "passed": True},
        {"unit": "c", "truth": True, "passed": True},
    ]
    assert tally(rows) == {"fp": ["b"], "fn": ["a"], "errors": 2, "units": 3}


def rows_of(table):
    """Rows from {reviewer: {unit: passed}}; units starting with "t" have true claims."""
    return [
        {"reviewer": r, "unit": u, "truth": u.startswith("t"), "passed": p}
        for r, units in table.items()
        for u, p in units.items()
    ]


def test_summarise_finds_the_shared_core_and_scores_the_votes():
    table = {
        "a": {"t1": False, "t2": True, "f1": False, "f2": True},
        "b": {"t1": False, "t2": False, "f1": False, "f2": False},
        "c": {"t1": False, "t2": True, "f1": False, "f2": False, "extra": True},
    }
    out = summarise(rows_of(table))
    assert out["units"] == 4  # "extra" was not reviewed by every reviewer
    assert out["true_claims"] == 2
    assert out["reviewers"]["a"] == {"fp": ["f2"], "fn": ["t1"], "errors": 2, "units": 4}
    assert out["core"] == ["t1"]
    assert out["erred_by"] == {"f2": 1, "t1": 3, "t2": 1}
    assert out["pairs"]["a & b"] == {"both": ["t1"], "jaccard": 1 / 3}
    assert out["votes"]["any"] == {"fp": ["f2"], "fn": ["t1"], "errors": 2, "units": 4}
    assert out["votes"]["majority"] == {"fp": [], "fn": ["t1"], "errors": 1, "units": 4}
    assert out["votes"]["all"] == {"fp": [], "fn": ["t1", "t2"], "errors": 2, "units": 4}
    assert out["best_alone"] == 1


def test_summarise_has_no_jaccard_when_neither_reviewer_errs():
    out = summarise(rows_of({"a": {"t1": True}, "b": {"t1": True}}))
    assert out["pairs"]["a & b"] == {"both": [], "jaccard": None}
    assert out["core"] == []


def unit_dir(root, name, probes=None, result=None):
    path = root / name
    path.mkdir(parents=True)
    (path / "submission.json").write_text("{}")
    (path / "review.prompt.md").write_text(f"Write to `{path}/review.probes.json`.")
    if result is not None:
        (path / "result.json").write_text(json.dumps(result))
    return path


def test_prepare_report_and_summary(tmp_path, monkeypatch):
    plants, swaps, work = tmp_path / "p", tmp_path / "s", tmp_path / "work"
    monkeypatch.setattr(
        reviewer_core, "SOURCES", {"p3201": (plants, "u*", True), "swap": (swaps, "s*", False)}
    )
    monkeypatch.setattr(reviewer_core, "WORK", work)
    monkeypatch.setattr(reviewer_core, "PARTNERS", tmp_path / "missing.jsonl")
    unit_dir(plants, "u00", result={"gates": GATES, "outcome": "VERIFIED"})
    unit_dir(swaps, "s00", result={"gates": GATES | {"specificity": False}})
    (swaps / "s01").mkdir(parents=True)  # no submission: not a unit
    cli = CliRunner()

    out = cli.invoke(reviewer_core.cli, ["prepare", "--reviewer", "m"])
    assert out.exit_code == 0, out.output
    prompt = (work / "m" / "p3201-u00" / "review.prompt.md").read_text()
    assert f"`{work}/m/p3201-u00/review.probes.json`" in prompt
    assert sorted(p.name for p in (work / "m").iterdir()) == ["p3201-u00", "swap-s00"]
    # A second prepare keeps what is there.
    (work / "m" / "p3201-u00" / "review.prompt.md").write_text("kept")
    cli.invoke(reviewer_core.cli, ["prepare", "--reviewer", "m"])
    assert (work / "m" / "p3201-u00" / "review.prompt.md").read_text() == "kept"

    # Reviewer m failed the plant and has no result for the swap yet.
    (work / "m" / "p3201-u00" / "result.json").write_text(
        json.dumps({"gates": GATES | {"sensitivity": False}})
    )
    out = cli.invoke(reviewer_core.cli, ["report"])
    rows = [json.loads(line) for line in out.output.splitlines()]
    assert [(r["unit"], r["reviewer"], r["error"]) for r in rows] == [
        ("p3201-u00", reviewer_core.RECORDED, None),
        ("p3201-u00", "m", "fn"),
        ("swap-s00", reviewer_core.RECORDED, None),
    ]
    rows_file = tmp_path / "rows.jsonl"
    rows_file.write_text(out.output)
    out = cli.invoke(reviewer_core.cli, ["summary", str(rows_file)])
    summary = json.loads(out.output)
    assert summary["units"] == 1
    assert summary["core"] == []
    assert summary["reviewers"]["m"]["fn"] == ["p3201-u00"]

    out = cli.invoke(reviewer_core.cli, ["summary", str(rows_file), "--reviewer", "m"])
    assert list(json.loads(out.output)["reviewers"]) == ["m"]
    out = cli.invoke(reviewer_core.cli, ["summary", str(rows_file), "--reviewer", "nobody"])
    assert out.exit_code != 0
    assert "No rows" in out.output


def test_measure_loads_one_runner_per_model_and_skips_done_units(tmp_path, monkeypatch):
    import ground_truth
    import untrained_null

    from openinterpretability import cli as oi_cli

    plants, swaps, work = tmp_path / "p", tmp_path / "s", tmp_path / "work"
    monkeypatch.setattr(
        reviewer_core, "SOURCES", {"p3201": (plants, "u*", True), "swap": (swaps, "s*", False)}
    )
    monkeypatch.setattr(reviewer_core, "WORK", work)
    for root, name in [(plants, "u00"), (swaps, "s00"), (swaps, "s01"), (swaps, "s02")]:
        unit_dir(root, name)
    cli = CliRunner()
    cli.invoke(reviewer_core.cli, ["prepare", "--reviewer", "m"])
    models = {"s00": "gpt2", "s01": "gpt2", "s02": "qwen"}
    for unit, model in models.items():
        out = work / "m" / f"swap-{unit}"
        out.joinpath("submission.json").write_text(
            json.dumps({"identifier": {"model_name": model}})
        )
        out.joinpath("review.probes.json").write_text("{}")
    (work / "m" / "p3201-u00" / "review.probes.json").write_text("{}")
    (work / "m" / "swap-s02" / "result.json").write_text("{}")  # done already

    loaded = []
    monkeypatch.setattr(oi_cli, "_load_runner", lambda m, d, t: loaded.append(m) or m)
    monkeypatch.setattr(ground_truth, "planted_runner", lambda plan: loaded.append("plant") or 1)
    measured = []
    monkeypatch.setattr(
        untrained_null, "measure_unit_dir", lambda out, r, rev: measured.append(out.name) or "OK"
    )

    out = cli.invoke(reviewer_core.cli, ["measure", "--reviewer", "m", "--source", "swap"])
    assert out.exit_code == 0, out.output
    assert measured == ["swap-s00", "swap-s01"]
    assert loaded == ["gpt2"]  # one load serves both GPT-2 swaps
    out = cli.invoke(reviewer_core.cli, ["measure", "--reviewer", "m"])
    assert out.exit_code == 0, out.output
    assert "p3201-u00: OK" in out.output
    assert loaded == ["gpt2", "plant", "gpt2"]


def test_result_of_reads_the_recorded_corrected_result_first(tmp_path):
    unit = unit_dir(tmp_path, "u00", result={"outcome": "NEEDS_REVISION"})
    recorded = reviewer_core.RECORDED
    assert reviewer_core.result_of(recorded, "p3201-u00", unit)["outcome"] == "NEEDS_REVISION"
    (unit / "result-corrected.json").write_text(json.dumps({"outcome": "VERIFIED"}))
    assert reviewer_core.result_of(recorded, "p3201-u00", unit)["outcome"] == "VERIFIED"
    assert reviewer_core.result_of(recorded, "p3201-u00", tmp_path / "none") is None


def test_plan_file_falls_back_to_the_old_cache_folder(tmp_path):
    cache = tmp_path / "openinterpretability"
    assert reviewer_core.plan_file(cache, "p1") == cache / "p1" / "plan.json"
    old = tmp_path / LEGACY / "p1" / "plan.json"
    old.parent.mkdir(parents=True)
    old.write_text("{}")
    assert reviewer_core.plan_file(cache, "p1") == old
    new = cache / "p1" / "plan.json"
    new.parent.mkdir(parents=True)
    new.write_text("{}")
    assert reviewer_core.plan_file(cache, "p1") == new


def test_partner_rows_read_each_arm_as_a_false_claim(tmp_path, monkeypatch):
    assert reviewer_core.partner_rows(tmp_path / "missing.jsonl") == []
    path = tmp_path / "loo.jsonl"
    arms = {"opus": {"gates": GATES}, "haiku": {"gates": GATES | {"specificity": False}}}
    path.write_text(json.dumps({"unit": "s07", "arms": arms}) + "\n")
    rows = reviewer_core.partner_rows(path)
    assert [(r["unit"], r["reviewer"], r["truth"], r["error"]) for r in rows] == [
        ("partner-s07", "claude-opus-5-6", False, "fp"),
        ("partner-s07", "claude-haiku-5-5", False, None),
    ]
    # report prints the partner rows after the fresh units' rows.
    monkeypatch.setattr(reviewer_core, "SOURCES", {})
    monkeypatch.setattr(reviewer_core, "PARTNERS", path)
    out = CliRunner().invoke(reviewer_core.cli, ["report"])
    assert [json.loads(line)["unit"] for line in out.output.splitlines()] == ["partner-s07"] * 2
