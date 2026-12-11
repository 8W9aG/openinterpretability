"""The results and figures of ``papers/verdict-reliability/`` (#3682)."""

import importlib.util
import json
import sys
from pathlib import Path

from click.testing import CliRunner

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
PAPER = Path(__file__).resolve().parents[1] / "papers" / "verdict-reliability"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


vr = _load("verdict_reliability_results")
fig = _load("figures_verdict_reliability")
GPT2, QWEN = "openai-community/gpt2", "Qwen/Qwen2.5-0.5B"


def _committed():
    return [json.loads(line) for line in (PAPER / "results.jsonl").read_text().splitlines()]


def test_build_gives_the_committed_results():
    assert vr.build() == _committed()


def test_main_writes_one_row_per_line(tmp_path):
    out = tmp_path / "deep" / "results.jsonl"
    result = CliRunner().invoke(vr.main, ["--out", str(out)])
    assert result.exit_code == 0, result.output
    assert [json.loads(line) for line in out.read_text().splitlines()] == _committed()


def test_weighted_rate_skips_a_cell_with_no_record_but_keeps_its_weight():
    # Only GPT-2's VERIFIED cell has records, and all of them changed: its weight is 50 of
    # the 424 first readings.
    assert vr.weighted_rate([(GPT2, True, True)]) == 50 / 424
    assert vr.weighted_rate([]) == 0


def test_code_changes_counts_a_default_on_pole_as_a_change_only_if_it_was_verified():
    sample = [
        {"record": "a", "model": GPT2, "stored": "VERIFIED"},
        {"record": "b", "model": GPT2, "stored": "REJECTED"},
        {"record": "c", "model": QWEN, "stored": "VERIFIED"},
    ]
    code = [{"record": "c", "other_corpus": {"status": "VERIFIED"}}]
    assert vr.code_changes(code, sample) == [
        (GPT2, True, True),
        (GPT2, False, False),
        (QWEN, True, False),
    ]


def test_seed_changes_keeps_a_change_at_an_earlier_seed():
    rows = [
        {
            "record": r,
            "model": GPT2,
            "stored": "NEEDS_REVISION",
            "sample_seed": s,
            "other_corpus": {"status": status},
        }
        for r, s, status in (
            ("a", 1, "VERIFIED"),
            ("a", 2, "NEEDS_REVISION"),
            ("b", 1, "NEEDS_REVISION"),
            ("b", 2, "NEEDS_REVISION"),
        )
    ]
    assert vr.seed_changes(rows) == [(GPT2, False, True), (GPT2, False, False)]


def test_bootstrap_resamples_units_not_pairs():
    low, high = vr.bootstrap([[True, True, True], [False, False, False]], draws=200)
    assert (low, high) == (0.0, 1.0)


def test_reading_sources_reads_the_two_replication_arms_and_the_fresh_units():
    registry = [
        {"table": "replications", "arm": "same_reviewer", "pairs": 10, "verified_agree": 8},
        {"table": "replications", "arm": "all", "pairs": 30, "verified_agree": 20},
        {"table": "status", "arm": "other_reviewer"},
        {"table": "replications", "arm": "other_reviewer", "pairs": 20, "verified_agree": 15},
    ]
    fresh = [
        {"pile": {"outcome": "VERIFIED"}, "fineweb": {"outcome": "NEEDS_REVISION"}},
        {"pile": {"outcome": "REJECTED"}, "fineweb": {"outcome": "NEEDS_REVISION"}},
    ]
    rows = vr.reading_sources(registry, fresh)
    assert [(r["key"], r["changed"], r["n"], r["unit"]) for r in rows] == [
        ("later_same_reviewer", 2, 10, "pairs"),
        ("later_other_reviewer", 5, 20, "pairs"),
        ("fresh_two_corpora", 1, 2, "units"),
    ]


def test_review_sources_counts_pairs_from_the_reports():
    models = {
        "submissions": 2,
        **{r: {"flip_rate": 0.5, "flip_rate_ci": [0.1, 0.9]} for r in vr.REVIEWERS},
    }
    thirty = {"submissions": 4, "verified_pairwise": 0.75}
    crossover = [
        {
            "arms": {
                "sonnet": {"outcome": "VERIFIED"},
                "opus": {"outcome": "REJECTED"},
                "haiku": {"outcome": "REJECTED"},
            }
        }
    ]
    rows = {r["key"]: r for r in vr.review_sources(models, thirty, crossover)}
    assert (rows["rerun_opus"]["changed"], rows["rerun_opus"]["n"]) == (3, 6)
    assert rows["rerun_opus"]["interval"] == "bootstrap"
    assert (rows["rerun_30"]["changed"], rows["rerun_30"]["interval"]) == (1, "wilson")
    assert (rows["other_reviewer"]["changed"], rows["other_reviewer"]["n"]) == (2, 3)


def test_detail_rows_count_the_gates_of_lost_records_only():
    report = {
        "variance": {"shares": {"submission": 1.0}},
        "verified_pairwise": 0.8,
        "gate_flip_rate": {"specificity": 0.2, "lookahead": 0.0},
    }
    models = {
        r: {"flip_rate": 0, "flip_rate_ci": [0, 0], "noise_share": 0, "noise_share_ci": [0, 0]}
        for r in vr.REVIEWERS
    }
    code = [
        {
            "stored": "VERIFIED",
            "other_corpus": {"status": "NEEDS_REVISION", "failed_gates": ["specificity"]},
        },
        {"stored": "VERIFIED", "other_corpus": {"status": "VERIFIED", "failed_gates": []}},
        {
            "stored": "NEEDS_REVISION",
            "other_corpus": {"status": "NEEDS_REVISION", "failed_gates": ["sensitivity"]},
        },
    ]
    rows = vr.detail_rows(report, report, models, code, [])
    assert {"table": "code_gates", "lost": 1, "gates": {"specificity": 1}} in rows
    probes = [r for r in rows if r["table"] == "probes"]
    assert probes[0]["gate_flip_rate"] == {"specificity": 0.2}


def test_the_committed_figures_match_the_results():
    figures = fig.build(_committed())
    assert set(figures) == {"ladder.svg", "scales.svg"}
    for name, figure in figures.items():
        assert figure.render() == (PAPER / "media" / name).read_text()


def test_the_ladder_labels_every_source_and_animates_each_group():
    svg = fig.ladder(_committed()).render()
    assert "2.5% (1/40)" in svg and "31.2% (5/16)" in svg
    for group in range(len(fig.GROUPS)):
        assert f"g{group}" in svg
