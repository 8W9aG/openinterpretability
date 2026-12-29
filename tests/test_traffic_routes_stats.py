"""The statistics of scripts/traffic_routes_stats.py (#6963)."""

import json
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import figures_traffic_size  # noqa: E402
import traffic_routes_stats as rs  # noqa: E402
import traffic_stats as ts  # noqa: E402

SITES = 6


def _map_rows():
    """Six neuron sites of one layer. The paper's test flips i poles at site i."""
    rows = []
    for i in range(SITES):
        rows.append({"table": "site", "kind": "mlp", "layer": 1, "index": i, "traffic": float(i),
                     "count": 9 - i, "loss_fisher": 1.0 + i, "weight_norm": 0.5})  # fmt: skip
        rows.append({"table": "test", "kind": "mlp", "site_layer": 1, "index": i,
                     "draw": "decile", "flips": i, "mean_drift": i / 100})  # fmt: skip
    return rows


def _scores():
    routes = [{"table": "route", "coverage": 1.0}, {"table": "route", "coverage": 0.9}]
    return routes + [{"table": "route_site", "kind": "mlp", "layer": 1, "index": i,
                      "route": 2.0 * i, "route_unweighted": 3.0 * i}
                     for i in range(SITES)]  # fmt: skip


def _tests(size="absolute", draws=1):
    extra = {"flips": 7, "mean_drift": 0.5} if size == "relative" else {}
    return [{"table": "route_test", "size": size, "noise_draw": d, "kind": "mlp", "layer": 1,
             "index": i, "draw": "decile", "coverage": [1.0 - 0.05 * i * (d + 1), 0.9], **extra}
            for d in range(draws) for i in range(SITES)]  # fmt: skip


def test_the_absolute_rows_take_the_flips_of_the_papers_test():
    got = rs.joined(_map_rows(), _scores(), _tests())
    assert [s["flips"] for s in got] == list(range(SITES))
    assert [s["route"] for s in got] == [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]  # norm 1: no scaling
    # Coverage 1 − 0.05i passes the 0.8 target up to i = 4, where it is exactly 0.8.
    assert [s["route_drops"] for s in got] == [0, 0, 0, 0, 0, 1]
    assert got[4]["route_drift"] == pytest.approx(0.1)


def test_the_relative_rows_scale_the_scores_and_average_the_draws():
    got = rs.joined(_map_rows(), _scores(), _tests("relative", draws=2))
    assert got[2]["draws"] == 2 and got[2]["traffic"] == 1.0 and got[2]["route"] == 2.0
    assert got[2]["loss_fisher"] == pytest.approx(3.0 * 0.25)  # a square: the norm squared
    assert got[2]["route_drift"] == pytest.approx((0.05 + 0.10) / 2)
    assert got[2]["flips"] == 7  # the run's own keep test, not the paper's


def test_repeatability_is_one_when_the_draws_rank_the_sites_alike():
    got = rs.joined(_map_rows(), _scores(), _tests("relative", draws=3))
    assert rs.repeatability(got, "route_drift") == 1.0
    assert rs.repeatability(got, "flips") is None  # the same value at every site


def test_the_rho_within_a_kind_does_not_credit_the_gap_between_the_kinds():
    """Pooled, the norm predicts the drift. Within each kind the order is the reverse."""
    sites = [{"draw": draw, **dict.fromkeys(rs.SCORES, base - i),
              **dict.fromkeys(rs.MEASURES, base + i)}
             for draw, base in (("decile", 0), ("head", 100)) for i in range(4)]  # fmt: skip
    pooled = ts.spearman([s["weight_norm"] for s in sites], [s["mean_drift"] for s in sites])
    assert pooled > 0.5
    got = rs.within_kind(sites)
    assert {(r["draw"], r["sites"]) for r in got} == {("decile", 4), ("head", 4)}
    assert {r["rho"] for r in got} == {-1.0}


def test_the_within_layer_lead_gives_depth_no_credit(monkeypatch):
    """Traffic ranks each layer rightly and the Fisher wrongly, so the lead is the most: 2."""
    monkeypatch.setattr(ts, "BOOTSTRAPS", 50)
    sites = [{"kind": "mlp", "layer": layer, "traffic": i, "loss_fisher": 100 * layer - i,
              "flips": 10 * layer + i} for layer in (1, 2) for i in range(5)]  # fmt: skip
    got = rs.within_layer_lead(sites, "traffic", "loss_fisher", "flips")
    assert got["difference"] == 2.0 and got["ci95"] == [2.0, 2.0]
    flat = [{**s, "loss_fisher": 1} for s in sites]
    none = rs.within_layer_lead(flat, "traffic", "loss_fisher", "flips")
    assert none["difference"] is None and none["ci95"] == []


def test_the_command_prints_each_table(tmp_path, monkeypatch):
    monkeypatch.setattr(ts, "SHUFFLES", 20)
    monkeypatch.setattr(ts, "BOOTSTRAPS", 20)
    files = {"results": _map_rows(), "results.routes": _scores(), "results.absolute": _tests(),
             "results.relative": _tests("relative", 2)}  # fmt: skip
    for name, rows in files.items():
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for size in ("absolute", "relative"):
        got = CliRunner().invoke(rs.main, [str(tmp_path), "--size", size], catch_exceptions=False)
        rows = [json.loads(line) for line in got.output.splitlines()]
        assert {r["size"] for r in rows} == {size}
        tables = {
            "kind",
            "within_kind",
            "correlation",
            "within_layer",
            "difference",
            "within_layer_lead",
        }
        assert {r["table"] for r in rows} == tables | (
            {"repeatability"} if size == "relative" else set()
        )
        best = next(r for r in rows if r["table"] == "correlation" and r["predictor"] == "route"
                    and r["measure"] == "route_drift")  # fmt: skip
        assert best["rho"] == 1.0
        assert any(r.get("of") == "route_unweighted" for r in rows)


def test_the_size_figure_states_each_kinds_mean_flips():
    heads = [{**r, "kind": "head", "draw": "head"} for r in _tests("relative")]
    maps = _map_rows() + [{**r, "kind": "head", "draw": "head"} for r in _map_rows()]
    scores = _scores() + [{**r, "kind": "head"} for r in _scores() if r["table"] == "route_site"]
    absolute = _tests() + [{**r, "kind": "head", "draw": "head"} for r in _tests()]
    relative = [{**r, "flips": 1} for r in _tests("relative")] + heads
    fig = figures_traffic_size.sizes(maps, scores, {"absolute": absolute, "relative": relative})
    assert "With norm 1, heads flip 2.5 on average and evenly drawn neurons 2.5" in fig.alt
    assert "With each site's own norm, heads flip 7.0 and neurons 1.0" in fig.alt
    assert fig.render().count("<svg") == 1
