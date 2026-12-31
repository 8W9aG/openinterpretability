from openinterpretability.builder.figures.dashboard import (
    DAILY_BINS,
    VERDICTS,
    dashboard,
    layer_columns,
    timeline,
)
from openinterpretability.builder.registry.tree import ModelNode

MODELS = [ModelNode("a", "a", 4, "a/index.html"), ModelNode("b", "b", 2, "b/index.html")]


def row(day, model, layer, status, n):
    return {"day": day, "model_name": model, "layer": layer, "status": status, "n": n}


ROWS = [
    row("2026-10-01", "a", 0, "VERIFIED", 2),
    row("2026-10-01", "a", 1, "REJECTED", 1),
    row("2026-10-03", "b", 1, "NEEDS_REVISION", 1),
]


def test_verdicts_in_status_order():
    assert VERDICTS == ("VERIFIED", "NEEDS_REVISION", "REJECTED")


def test_empty_registry_has_no_dashboard():
    assert dashboard([], MODELS) is None


def test_timeline_keeps_empty_days_and_cumulative_share():
    tl = timeline(ROWS)
    assert [c["date"] for c in tl["columns"]] == ["2026-10-01", "2026-10-02", "2026-10-03"]
    assert [c["n"] for c in tl["columns"]] == [3, 0, 1]
    assert [c["to_date"] for c in tl["columns"]] == [2 / 3, 2 / 3, 0.5]
    assert tl["unit"] == "day" and tl["share"] == 0.5
    first = tl["columns"][0]["segments"]
    assert first[0]["status"] == "VERIFIED"  # VERIFIED sits on the baseline
    assert first[0]["y"] + first[0]["h"] == tl["count_base"]


def test_long_timeline_bins_by_week():
    rows = [row("2026-01-01", "a", 0, "VERIFIED", 1), row("2026-12-31", "a", 0, "REJECTED", 1)]
    tl = timeline(rows)
    assert tl["unit"] == "week" and len(tl["columns"]) < DAILY_BINS
    assert sum(c["n"] for c in tl["columns"]) == 2


def test_layer_columns_give_every_layer_a_slot():
    charts = layer_columns(ROWS, MODELS)
    assert [c["name"] for c in charts] == ["a", "b"]
    assert [c["n"] for c in charts[0]["columns"]] == [2, 1, 0, 0]
    assert charts[1]["columns"][1]["label"] == "b L1 · 1 experiment: 1 NEEDS REVISION (0% VERIFIED)"


def test_the_dashboard_charts_draw_at_their_natural_size():
    # #5660: each chart draws at its own width and never scales, so its text stays at
    # CHART_TEXT_PX. The widths fit the page's content (1,120 px) and a layer chart fits a phone.
    from pathlib import Path

    from openinterpretability.builder.figures.dashboard import (
        CHART_WIDTH,
        LAYER_CHART_WIDTH,
        MODEL_BARS_WIDTH,
    )

    template = Path(__file__).parents[1] / "openinterpretability/builder/templates/_dashboard.html"
    text = template.read_text()
    assert text.count("{% call chart(") == 3 and "<svg viewBox" not in text
    assert CHART_WIDTH <= 1120 and MODEL_BARS_WIDTH <= 1120
    assert LAYER_CHART_WIDTH <= 390 - 2 * 16  # a phone, less the page's padding


def test_no_layer_chart_is_alone_on_a_row():
    from openinterpretability.builder.figures.dashboard import layer_grid_columns

    for count in (2, 3, 4, 6, 8, 9):
        assert count % layer_grid_columns(count) == 0
    assert layer_grid_columns(6) == 2 and layer_grid_columns(9) == 3


def test_a_day_before_any_experiment_has_no_share_to_date():
    rows = [row("2026-10-01", "a", 0, "VERIFIED", 0), row("2026-10-02", "a", 0, "VERIFIED", 1)]
    first, second = timeline(rows)["columns"]
    assert first["to_date"] is None
    assert first["label"] == "2026-10-01 · 0 experiments"
    assert second["to_date"] == 1.0 and "VERIFIED to date: 100% (1 of 1)" in second["label"]


def test_dashboard_geometry_exact_coordinates_and_totals():
    from collections import Counter

    from openinterpretability.builder.figures.dashboard import _column, _stack, model_bars

    seg = _stack(Counter({"VERIFIED": 1}), x=10.0, w=8.0, y0=100.0, scale=10.0 / 3)
    assert seg == [{"status": "VERIFIED", "x": 10.0, "y": 96.67, "w": 8.0, "h": 3.33}]

    col = _column(Counter({"VERIFIED": 1}), i=0, pitch=10.0, left=40.0, base=126.0, scale=10.0)
    assert col["segments"][0]["x"] == 41.0

    tl = timeline(ROWS)
    assert tl["count_ticks"] == [(126.0, "0"), (86.0, "1"), (46.0, "2"), (6.0, "3")]
    assert [f"{y}" for y, _ in tl["count_ticks"]] == ["126.0", "86.0", "46.0", "6.0"]
    assert tl["last_point"] == (775.0, 187.0)
    assert tl["x_labels"] == [(187.0, "Oct 1"), (481.0, "Oct 2"), (775.0, "Oct 3")]

    span = [row("2026-10-01", "a", 0, "VERIFIED", 1), row("2026-10-08", "a", 0, "VERIFIED", 1)]
    assert timeline(span)["x_labels"] == [
        (95.12, "Oct 1"),
        (315.62, "Oct 3"),
        (536.12, "Oct 5"),
        (756.62, "Oct 7"),
    ]

    bars = model_bars(ROWS, MODELS, width=640)
    assert bars["bar"] == 16
    assert bars["rows"][0]["n"] == 3 and bars["rows"][0]["end_x"] == 598.0
    assert bars["rows"][0]["segments"] == [
        {"status": "VERIFIED", "x": 168.0, "y": 4, "w": 282.67, "h": 16},
        {"status": "REJECTED", "x": 450.67, "y": 4, "w": 141.33, "h": 16},
    ]
    assert bars["rows"][1]["end_x"] == 315.33

    repeated = [*ROWS, row("2026-10-02", "a", 0, "VERIFIED", 3)]
    charts = layer_columns(repeated, MODELS, width=340)
    assert charts[0]["columns"][0]["n"] == 5
    assert charts[0]["pitch"] == 76.0
    assert len(layer_columns(ROWS, [])[0]["columns"]) == 2
