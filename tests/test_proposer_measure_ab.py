"""The proposer measure A/B reader (scripts/proposer_measure_ab.py, #9159)."""

import importlib.util
import json
from pathlib import Path

from click.testing import CliRunner

ROOT = Path(__file__).parents[1]
_SPEC = importlib.util.spec_from_file_location(
    "proposer_measure_ab", ROOT / "scripts" / "proposer_measure_ab.py"
)
ab = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ab)

SLUG = "EleutherAI--pythia-70m"


def _record(status, spec, sens, share, failed, claim="a claim", hard=()):
    """A record with only the fields that the reader uses."""
    tests = [{"kind": "hard_negative", "passed": ok, "activation": a} for ok, a in hard]
    tests.append({"kind": "positive_holdout", "passed": False, "activation": 0.1})
    gates = {g: False for g in failed} | {"enough_holdouts": True}
    metrics = {"specificity": spec, "sensitivity": sens, "active_share": share, "gates": gates}
    return {
        "submission": {
            "natural_language_explanation": claim,
            "max_activation": 2.0,
            "submitting_agent_model": "external/claude-haiku-5-5",
        },
        "verdict": {
            "status": status,
            "metrics": metrics,
            "adversarial_test_results": tests,
            "reviewer_agent_model": "external/claude-haiku-5-5",
        },
    }


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def _transcript(path: Path) -> None:
    """A session with one measure call that worked, one that failed and one other call."""
    uses = [
        {
            "type": "tool_use",
            "id": "a",
            "input": {"command": "uv run open-interpretability measure ev.json"},
        },
        {
            "type": "tool_use",
            "id": "b",
            "input": {"command": "uv run open-interpretability measure x"},
        },
        {"type": "tool_use", "id": "c", "input": {"command": "ls"}},
    ]
    results = [
        {
            "type": "tool_result",
            "tool_use_id": "a",
            "content": "head\n0.640  active      ' {'@7  'if (x) {'\n3 of 5 measured texts active.",
        },
        {"type": "tool_result", "tool_use_id": "b", "content": [{"type": "text", "text": "Error"}]},
        {"type": "tool_result", "tool_use_id": "c", "content": "4 of 4 measured texts active."},
    ]
    lines = [
        {"message": {"content": uses}},
        {"message": {"content": results}},
        {"message": {"content": "text"}},
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(x) for x in lines))


def _root(tmp_path: Path) -> Path:
    """Three units: a pair that both verify, a pair that only the new arm verifies, a stop."""
    units = [
        {"layer": 1, "neuron": 2, "pole": "positive"},
        {"layer": 3, "neuron": 4, "pole": "positive"},
        {"layer": 5, "neuron": 6, "pole": "negative"},
    ]
    _write(tmp_path / "units.json", {"units": units})
    exp = Path("wiki/experiments") / SLUG
    both_old = _record("VERIFIED", 0.8, 0.9, 0.04, [], claim="weakly active on prose")
    both_new = _record("VERIFIED", 0.9, 1.0, 0.04, [])
    _write(tmp_path / "old" / exp / "L1/N2-positive/20261204T000000Z.json", both_old)
    _write(
        tmp_path / "old" / exp / "L1/N2-positive/20261204T999999Z.json",
        _record("REJECTED", 0, 0, 0, []),
    )
    _write(tmp_path / "new" / exp / "L1/N2-positive/20261204T000001Z.json", both_new)
    old = _record(
        "NEEDS_REVISION",
        0.6,
        0.8,
        0.01,
        ["specificity"],
        hard=[(False, 0.6), (False, 1.0), (True, 0.1)],
    )
    new = _record("VERIFIED", 0.85, 0.7, 0.01, [], hard=[(False, "x")])
    _write(tmp_path / "old" / exp / "L3/N4-positive/20261204T000000Z.json", old)
    _write(tmp_path / "new" / exp / "L3/N4-positive/20261204T000000Z.json", new)
    for arm in ("old", "new"):
        stop = {"outcome": "default_on", "active_share": 0.7}
        _write(tmp_path / arm / "wiki/stops" / SLUG / "L5/N6-negative/20261204T000000Z.json", stop)
        _write(
            tmp_path / arm / "logs/ab9159-L1-N2-positive.json",
            {"total_cost_usd": "0.25", "session_id": "s1"},
        )
    return tmp_path


def test_the_reader_pairs_each_unit_and_summarises_the_arms(tmp_path):
    root = _root(tmp_path)
    _transcript(tmp_path / "transcripts" / "s1" / "subagents" / "agent-x.jsonl")
    out = tmp_path / "ab.json"
    args = ["--root", str(root), "--transcripts", str(tmp_path / "transcripts"), "--out", str(out)]
    result = CliRunner().invoke(ab.main, args)
    assert result.exit_code == 0, result.output
    data = json.loads(out.read_text())
    summary, pairs = data["summary"], data["pairs"]
    assert summary["pairs"] == 2 and summary["units"] == 3 and summary["default_on_stops"] == 1
    assert summary["verified"] == {"old": 1, "new": 2}
    assert (summary["discordant_new_only"], summary["discordant_old_only"]) == (1, 0)
    assert summary["mcnemar_p"] == 1.0
    assert summary["specificity_passes"] == {"old": 1, "new": 2}
    assert summary["specificity_diff_new_minus_old"][0] == 0.175
    assert summary["failed_gates"] == {"old": {"specificity": 1}, "new": {}}
    assert summary["failed_hard_negatives"] == {"old": 2, "new": 0}
    assert summary["failed_hard_negatives_below_0_4_max"] == {"old": 1, "new": 0}
    assert summary["cost_usd"] == {"old": 0.25, "new": 0.25}
    first = pairs[0]
    assert first["old"]["status"] == "VERIFIED"  # the earliest record, not the later one
    assert first["old"]["broad"] and first["old"]["weak_claim"] and not first["new"]["weak_claim"]
    measured = [{"active": 3, "texts": 5, "rows": [[0.64, True, "' {'@7  'if (x) {'"]]}]
    assert first["new_measure_calls"] == measured + [{"active": None, "texts": None, "rows": []}]
    assert pairs[1]["old"]["failed_hard_negatives"] == [0.3, 0.5] and not pairs[1]["old"]["broad"]
    assert pairs[1]["new_measure_calls"] == []  # no session result, so no transcript
    assert pairs[2]["new"] is None and pairs[2]["new_stop"] == {
        "outcome": "default_on",
        "active_share": 0.7,
    }
    assert pairs[0]["new_stop"] is None


def test_without_transcripts_no_measure_calls_are_read(tmp_path):
    out = tmp_path / "ab.json"
    result = CliRunner().invoke(ab.main, ["--root", str(_root(tmp_path)), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert json.loads(out.read_text())["pairs"][0]["new_measure_calls"] == []


def test_the_registry_count_reads_draws_and_first_records(tmp_path):
    wiki = tmp_path / "wiki"
    draw = {"outcome": "default_on", "identifier": {"pole": "negative"}}
    _write(wiki / "draws" / SLUG / "L1/N1-negative/a.json", draw)
    _write(
        wiki / "draws" / SLUG / "L1/N2-positive/a.json", draw | {"identifier": {"pole": "positive"}}
    )
    _write(
        wiki / "draws" / SLUG / "L1/N3-negative/a.json",
        {"outcome": "dead", "identifier": {"pole": "negative"}},
    )
    random_first = {"submission": {"provenance": {"selection": "random"}}}
    _write(wiki / "experiments" / SLUG / "L2/N1-negative/1.json", random_first)
    _write(
        wiki / "experiments" / SLUG / "L2/N2-negative/1.json",
        {"submission": {"provenance": {"selection": "manual"}}},
    )
    _write(wiki / "experiments" / SLUG / "L2/N2-negative/2.json", random_first)
    _write(wiki / "experiments" / SLUG / "L2/N3-positive/1.json", random_first)
    (wiki / "experiments" / SLUG / "L2/N4-negative").mkdir(parents=True)
    assert ab.negative_draws(wiki) == {"default_on_stops": 1, "experiments": 1}
    assert ab.negative_draws(None) == {}


def test_a_missing_folder_has_no_record_or_stop(tmp_path):
    assert ab.first_json(tmp_path / "none") is None
    assert ab.stop_row(tmp_path / "none") is None


def test_the_bootstrap_interval_brackets_the_mean():
    mean, low, high = ab.bootstrap_mean_ci([0.1, -0.2, 0.3, 0.0])
    assert mean == 0.05 and low <= mean <= high and low < high
