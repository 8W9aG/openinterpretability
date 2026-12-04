"""The results and the registry rows of ``papers/native-neurons-clean/`` (#3670)."""

import importlib.util
import json
import sys
from pathlib import Path

from click.testing import CliRunner

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ncr = _load("native_clean_results")
rs = _load("registry_stats")
DAY = 86_400


def _proposer(model, proposer, units, verified):
    return {"table": "proposer", "model": model, "proposer": proposer, "units": units,
            "first_verified": verified}  # fmt: skip


def test_draw_adjusted_pools_the_poles_and_skips_a_model_with_no_draws():
    stops = [
        {"table": "scan_stops", "model": "a", "drawn": 40, "verified": 3},
        {"table": "scan_stops", "model": "a", "drawn": 60, "verified": 7},
        {"table": "scan_stops", "model": "b", "drawn": 0, "verified": 0},
    ]
    rows = ncr.draw_adjusted(stops)
    assert [(r["model"], r["drawn"], r["verified"], r["share"]) for r in rows] == [
        ("a", 100, 10, 0.1)
    ]
    low, high = rows[0]["ci"]
    assert low < 0.1 < high


def test_standardised_weights_each_proposer_by_its_pooled_share():
    rows = [
        _proposer("a", "claude-opus-5-5", 10, 10),
        _proposer("a", "deepseek-flash", 10, 0),
        _proposer("a", "muse-spark-1.3", 10, 0),
        _proposer("b", "claude-opus-5-5", 10, 0),
        _proposer("b", "deepseek-flash", 30, 30),
        _proposer("b", "muse-spark-1.3", 10, 0),
        _proposer("b", "glm-5.3-flash", 50, 50),  # not one of the three: no weight
        _proposer("c", "deepseek-flash", 5, 5),  # lacks two of the three: no row
    ]
    out = {r["model"]: r for r in ncr.standardised(rows)}
    assert set(out) == {"a", "b"}
    # The pooled units of the three are 20, 45 and 20 of 85.
    assert out["a"]["weights"] == {"claude-opus-5-5": 0.2353, "deepseek-flash": 0.5294,
                                   "muse-spark-1.3": 0.2353}  # fmt: skip
    assert out["a"]["share"] == 0.2353
    assert out["b"]["share"] == 0.5294


def test_kappa_is_zero_at_chance_and_one_when_every_reading_agrees_on_one_value():
    pairs = ("VERIFIED->VERIFIED", "VERIFIED->REJECTED", "REJECTED->VERIFIED", "REJECTED->REJECTED")
    chance = {"arm": "x", "transitions": dict.fromkeys(pairs, 2)}
    assert ncr.kappa(chance) == {"table": "replication_kappa", "arm": "x", "kappa": 0.0}
    same = {"arm": "y", "transitions": {"VERIFIED->VERIFIED": 4}}
    assert ncr.kappa(same)["kappa"] == 1.0
    # NEEDS_REVISION and REJECTED both count as not VERIFIED.
    mixed = {"arm": "z", "transitions": {"VERIFIED->VERIFIED": 3, "NEEDS_REVISION->REJECTED": 3}}
    assert ncr.kappa(mixed)["kappa"] == 1.0


def test_results_keep_the_paper_tables_and_add_the_derived_rows():
    rows = [
        {"table": "all", "units": 10},
        {"table": "proposer_corpus"},
        {"table": "scan_stops", "model": "a", "drawn": 10, "verified": 1},
        {"table": "replications", "arm": "all", "pairs": 0, "transitions": {}},
        {"table": "replications", "arm": "same", "pairs": 2,
         "transitions": {"VERIFIED->VERIFIED": 1, "REJECTED->REJECTED": 1}},
    ]  # fmt: skip
    tables = [r["table"] for r in ncr.results(rows)]
    assert tables == ["all", "scan_stops", "replications", "replications", "draw_adjusted",
                      "replication_kappa"]  # fmt: skip


def test_main_writes_one_json_row_per_result(tmp_path):
    source, out = tmp_path / "stats.jsonl", tmp_path / "paper" / "results.jsonl"
    source.write_text(json.dumps({"table": "all", "units": 3}) + "\n\n")
    result = CliRunner().invoke(ncr.main, ["--source", str(source), "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert [json.loads(line) for line in out.read_text().splitlines()] == [
        {"table": "all", "units": 3}
    ]


def test_growth_ends_a_week_every_seven_days_and_at_the_last_unit():
    units = [
        {"model_name": "m", "reviewed_at": 0, "status": "VERIFIED"},
        {"model_name": "n", "reviewed_at": 8 * DAY, "status": "REJECTED"},
        {"model_name": "m", "reviewed_at": 14 * DAY, "status": "NEEDS_REVISION"},
    ]
    rows = rs.growth(units)
    assert [(r["week_end"], r["model"], r["units"], r["first_verified"]) for r in rows] == [
        ("1970-01-08", "all", 1, 1),
        ("1970-01-08", "m", 1, 1),
        ("1970-01-15", "all", 3, 1),
        ("1970-01-15", "m", 2, 1),
        ("1970-01-15", "n", 1, 0),
    ]
    assert all(r["table"] == "growth" for r in rows)


def test_growth_of_units_on_one_day_has_one_week():
    units = [{"model_name": "m", "reviewed_at": 5, "status": "VERIFIED"}]
    rows = rs.growth(units)
    assert [(r["model"], r["units"], r["first_verified"]) for r in rows] == [
        ("all", 1, 1),
        ("m", 1, 1),
    ]


def test_scan_stops_count_the_verified_audited_units_since_the_first_draw():
    draws = [{"kind": "mlp_neuron_pole", "model_name": "m", "pole": "negative",
              "drawn_at": 100, "outcome": "default_on"}]  # fmt: skip
    units = [
        {"model_name": "m", "pole": "negative", "reviewed_at": 50, "status": "VERIFIED"},
        {"model_name": "m", "pole": "negative", "reviewed_at": 150, "status": "VERIFIED"},
        {"model_name": "m", "pole": "negative", "reviewed_at": 200, "status": "REJECTED"},
    ]
    (row,) = rs.scan_stops(units, draws)
    assert (row["drawn"], row["audited"], row["verified"], row["default_on"]) == (3, 2, 1, 1)
