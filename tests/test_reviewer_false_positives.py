"""The false-positive rates by reviewer (scripts/reviewer_false_positives.py, issue #3200)."""

import importlib.util
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

_SPEC = importlib.util.spec_from_file_location(
    "reviewer_false_positives",
    Path(__file__).parents[1] / "scripts" / "reviewer_false_positives.py",
)
rfp = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(rfp)

GATES = {g: True for g in rfp.PROBE_GATES}


def _record(tmp_path: Path, name: str, reviewer: str, proposer: str) -> str:
    """Write a minimal record and return its path relative to ``tmp_path``."""
    probes = [
        {"kind": "hard_negative"},  # no ``measured`` field: the schema's default, True
        {"kind": "positive_holdout", "measured": True},
        {"kind": "positive_holdout", "measured": False},
        {"kind": "counterfactual", "measured": True},
    ]
    record = {
        "submission": {"submitting_agent_model": proposer},
        "verdict": {"reviewer_agent_model": reviewer, "adversarial_test_results": probes},
    }
    (tmp_path / name).write_text(json.dumps(record))
    return name


def _shuffle(record, status, verified, probe_verified, permutations=100):
    return {"record": record, "status": status, "permutations": permutations,
            "verified": verified, "probe_verified": probe_verified}  # fmt: skip


def _swap(record, outcome="REJECTED", probe_verified=False, failed=(), balanced=0.5):
    gates = GATES | {g: False for g in failed}
    return {"record": record, "outcome": outcome, "probe_verified": probe_verified,
            "gates": gates, "balanced_accuracy": balanced, "active_probes": 1,
            "measured_probes": 4}  # fmt: skip


def test_agents_are_normalised_and_only_measured_probes_count(tmp_path):
    name = _record(
        tmp_path, "r.json", "external/deepseek-flash[1m]", "external/muse-spark-1-3-contributor"
    )
    assert rfp.agents(tmp_path / name) == {
        "reviewer": "deepseek-flash",
        "proposer": "muse-spark-1.3",
        "probes": 2,
    }


def test_small_groups_are_pooled_into_other(monkeypatch):
    monkeypatch.setattr(rfp, "MIN_ROWS", 2)
    rows = [{"reviewer": "a"}, {"reviewer": "a"}, {"reviewer": "b"}, {"reviewer": "c"}]
    groups = rfp.grouped(rows, lambda r: r["reviewer"])
    assert sorted(groups) == ["a", rfp.OTHER]
    assert len(groups[rfp.OTHER]) == 2


def test_shuffle_summary_averages_per_record_shares():
    rows = [
        _shuffle("x", "VERIFIED", 10, 20) | {"probes": 16},
        _shuffle("y", "REJECTED", 0, 0, permutations=200) | {"probes": 20},
    ]
    s = rfp.shuffle_summary(rows)
    assert s["share_verified"] == pytest.approx(0.05)
    assert s["share_probe_verified"] == pytest.approx(0.10)
    assert s["share_verified_on_verified"] == pytest.approx(0.10)
    assert (s["records"], s["verified_records"], s["median_probes"]) == (2, 1, 18)


def test_shuffle_summary_without_verified_records_has_no_share():
    s = rfp.shuffle_summary([_shuffle("y", "REJECTED", 1, 1) | {"probes": 16}])
    assert s["share_verified_on_verified"] is None
    assert "| — |" in rfp.shuffle_table([{"null": "shuffle", "reviewer": "r", "proposer": "p"} | s])


def test_swap_summary_counts_passes_and_skips_unreviewed_swaps():
    rows = [
        _swap("x", probe_verified=True, balanced=0.9),
        _swap("y", failed=("sensitivity", "beats_confound_baseline"), balanced=0.5),
        {"record": "z", "outcome": "default_on"},  # stopped at the scan: no gates
    ]
    s = rfp.swap_summary(rows)
    assert (s["swaps"], s["reviewed"], s["false_positives"], s["probe_passes"]) == (3, 2, 0, 1)
    assert s["failed"] == {"specificity": 0, "sensitivity": 1, "beats_confound_baseline": 1}
    assert s["median_balanced_accuracy"] == pytest.approx(0.7)
    assert s["median_active_share"] == pytest.approx(0.25)
    assert s["probe_passes_ci"][0] > 0


def test_swap_summary_with_no_reviewed_swap_has_no_medians():
    s = rfp.swap_summary([{"record": "z", "outcome": "dead"}])
    assert s["median_balanced_accuracy"] is None and s["median_active_share"] is None
    row = {"null": "swap", "reviewer": "r", "proposer": "p"} | s
    assert rfp.swap_table([row]).splitlines()[-1].endswith("| 0/0 | 0/0 | 0/0 | — |")


def test_summaries_give_overall_reviewer_and_pair_rows(monkeypatch):
    monkeypatch.setattr(rfp, "MIN_ROWS", 2)
    base = {"status": "VERIFIED", "permutations": 10, "verified": 1, "probe_verified": 1,
            "probes": 16}  # fmt: skip
    shuffle = [
        base | {"reviewer": "a", "proposer": "a"},
        base | {"reviewer": "a", "proposer": "a"},
        base | {"reviewer": "b", "proposer": "a"},
    ]
    swap = [_swap("x") | {"reviewer": "a", "proposer": "a"}]
    out = rfp.summaries(shuffle, swap)
    keys = [(r["reviewer"], r["proposer"]) for r in out]
    assert keys == [
        (rfp.ALL, rfp.ALL),
        ("a", rfp.ALL),
        (rfp.OTHER, rfp.ALL),
        ("a", "a"),
        (rfp.OTHER, rfp.OTHER),
        (rfp.ALL, rfp.ALL),  # the swap null: one row, so no group reaches MIN_ROWS
        (rfp.OTHER, rfp.ALL),
        (rfp.OTHER, rfp.OTHER),
    ]


def test_main_writes_rows_and_prints_both_tables(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(rfp, "MIN_ROWS", 1)
    rec = _record(tmp_path, "r.json", "external/claude-sonnet-5-5", "external/claude-opus-5-5")
    (tmp_path / "shuffle.jsonl").write_text(json.dumps(_shuffle(rec, "VERIFIED", 2, 3)) + "\n")
    (tmp_path / "swap.jsonl").write_text(json.dumps(_swap(rec)) + "\n\n")
    out = tmp_path / "out.jsonl"
    result = CliRunner().invoke(
        rfp.main, ["--shuffle", "shuffle.jsonl", "--swap", "swap.jsonl", "--out", str(out)]
    )
    assert result.exit_code == 0, result.output
    assert "## shuffle" in result.output and "## swap" in result.output
    assert "| claude-opus-5-5 | claude-sonnet-5-5 | 1 | 0/1 (0.0% [0.0, 79.3])" in result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert {r["null"] for r in rows} == {"shuffle", "swap"}
    assert rows[0]["share_verified"] == pytest.approx(0.02)


def test_main_without_out_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rec = _record(tmp_path, "r.json", "a", "b")
    (tmp_path / "s.jsonl").write_text(json.dumps(_shuffle(rec, "REJECTED", 0, 0)) + "\n")
    (tmp_path / "w.jsonl").write_text(json.dumps(_swap(rec)) + "\n")
    result = CliRunner().invoke(rfp.main, ["--shuffle", "s.jsonl", "--swap", "w.jsonl"])
    assert result.exit_code == 0, result.output
    assert sorted(p.name for p in tmp_path.iterdir()) == ["r.json", "s.jsonl", "w.jsonl"]
