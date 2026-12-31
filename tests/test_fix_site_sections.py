"""Fixes on the site: the fix page, the home page and each model's page (#13526, #13527).

The fix page explains its settings, and its chart has a log axis.
"""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

from openinterpretability.builder.environment import _environment
from openinterpretability.builder.pages.fix_pages import (
    FixView,
    by_model,
    frontier_chart,
    log_axis,
    place_labels,
    tick_label,
)
from openinterpretability.builder.pages.sections import stats_for_pages
from openinterpretability.fix.settings import RUNGS, SUFFIXES, describe, rung_of, rungs_in
from tests.test_builder_fix_pages import _record


def test_every_rung_of_the_ladder_has_words():
    from openinterpretability.fix.family import Layout
    from openinterpretability.fix.plan import ladder

    names = {r.name for r in ladder(Layout(), layers=6, heads=8)}
    assert names <= set(RUNGS)


def test_each_kind_of_setting_name_finds_its_rung():
    names = ["E", "F-full", "F-r1", "F-alpha-full", "B-r4-gated", "layer3-mu1", "I-gated",
             "heads-all-r1-mu1", "mlp-early-r4-gated", "G", "H", "J-mu1", "P-r1-mu1"]  # fmt: skip
    want = ["E", "F", "F", "F-alpha", "B", "layer", "I", "heads-all", "mlp-early", "G", "H",
            "J", "P"]  # fmt: skip
    assert [rung_of(n) for n in names] == want


def test_a_stack_describes_both_parts_in_order():
    text = describe("F-full+heads-early-r1-mu1")
    assert text.index(RUNGS["F"]) < text.index(RUNGS["heads-early"])
    assert text.startswith("A stack. First: ")


def test_the_glossary_lists_only_the_rungs_a_plan_uses():
    assert rungs_in(["F-full+H", "x"]) == [("F", RUNGS["F"]), ("H", RUNGS["H"])]
    assert any(part == "-mu1" for part, _ in SUFFIXES)


def test_the_log_axis_spreads_small_values_and_keeps_zero():
    assert log_axis([0.0, 0.003, 0.05]) == (0.001, 0.1)
    assert tick_label(0.001) == "0.001" and tick_label(1.0) == "1"


def test_a_tick_too_near_zero_is_left_out():
    rec = _record(datetime(2026, 12, 1, tzinfo=UTC))
    tiny = rec.plan.model_copy(update={"points": [
        rec.plan.points[0].model_copy(update={"interference": 0.0}),
        rec.plan.points[1].model_copy(update={"interference": 0.0001}),
        rec.plan.points[2].model_copy(update={"interference": 4.0}),
    ]})  # fmt: skip
    chart = frontier_chart(rec.model_copy(update={"plan": tiny}))
    labels = [label for _, label in chart["x_ticks"]]
    assert labels[0] == "0" and "0.0001" not in labels and labels[-1] == "10"
    xs = [x for x, _ in chart["x_ticks"]]
    assert all(b - a >= 30 for a, b in zip(xs, xs[1:], strict=False))


def test_each_point_carries_its_words_its_role_its_row_and_its_draw_rank():
    chart = frontier_chart(_record(datetime(2026, 12, 1, tzinfo=UTC)))
    by_name = {p["name"]: p for p in chart["points"]}
    assert by_name["B"]["about"] == RUNGS["B"]
    assert by_name["B"]["role"] == "chosen, frontier" and by_name["B"]["rank"] == 3
    assert by_name["E"]["rank"] == 2 and by_name["P"]["rank"] == 0
    assert [p["row"] for p in chart["points"]] == [1, 2, 3]


def test_the_higher_of_chosen_and_knee_is_labelled_above():
    points = [{"y": 10, "chosen": True, "knee": False}, {"y": 90, "chosen": False, "knee": True},
              {"y": 50, "chosen": False, "knee": False}]  # fmt: skip
    place_labels(points)
    assert [p.get("label_dy") for p in points] == [-8, 16, None]


def test_the_home_page_counts_the_fixes():
    render = SimpleNamespace(common={})
    stats = stats_for_pages(render, {"totals": {}, "baseline": []}, [], ["a", "b"])
    assert stats["totals"]["fixes"] == 2
    assert stats_for_pages(render, {"totals": {}, "baseline": []}, [])["totals"]["fixes"] == 0


def test_the_fix_table_links_each_fix_from_any_page():
    view = FixView(_record(datetime(2026, 12, 1, tzinfo=UTC)), "wiki/fixes/x.json")
    macro = _environment().get_template("_macros.html").module.fix_rows
    html = str(macro([view], "../"))
    assert f'href="../{view.href}"' in html and ">draft<" in html


def _home(fixes: int) -> str:
    """The home page's stats grid, as the template draws it."""
    source = _environment().loader.get_source(_environment(), "index.html")[0]
    start = source.index("{% set explained")
    grid = source[start : source.index("</dl>", start)]
    template = _environment().from_string(grid)
    totals = {"experiments": 1, "neurons": 1, "heads": 1, "models": 1, "verified": 1,
              "explanations": 0, "fixes": fixes, "conclusive_nulls": 0}  # fmt: skip
    return template.render(t=SimpleNamespace(**totals), root="")


def test_the_home_page_has_a_fixes_tile_that_links_only_when_there_is_a_fix():
    assert 'href="fixes/index.html">Fixes</a>' in _home(1)
    assert "Fixes" in _home(0) and 'href="fixes/index.html"' not in _home(0)


def test_a_models_fixes_are_grouped_for_its_page():
    view = FixView(_record(datetime(2026, 12, 1, tzinfo=UTC)), "s")
    assert by_model([view]) == {view.record.problem.model_name: [view]}


def test_rung_of_an_unknown_setting_is_none():
    from openinterpretability.fix.settings import rung_of

    assert rung_of("Z-r1") is None
    assert rung_of("B-r1") == "B"


def test_role_of_a_plain_point_is_an_em_dash():
    from openinterpretability.builder.pages.fix_pages import role

    plain = {"chosen": False, "knee": False, "frontier": False, "control": False}
    assert role(plain) == "—"


def test_describe_splits_a_stack_at_its_first_plus():
    from openinterpretability.fix.settings import RUNGS, describe

    words = describe("A-r1+B-r1+C-r1")
    assert words.startswith(f"A stack. First: {RUNGS['A']} Then, on what that leaves: A stack.")


def test_describe_an_unknown_setting():
    from openinterpretability.fix.settings import describe

    assert describe("Z-r1") == "A setting that this page does not describe."
