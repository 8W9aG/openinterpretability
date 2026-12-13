"""Tests of the fix plan's frontier and knee (#13180)."""

from __future__ import annotations

import json

import pytest
from click.testing import CliRunner

from openinterpretability.cli import cli
from openinterpretability.fix.frontier import (
    FLOOR,
    Point,
    choose,
    dominates,
    knee,
    pareto,
    pick,
    points,
    read_rows,
)


def test_dominates_needs_better_on_one_axis():
    """Equal points do not dominate. Better on one axis, equal on the other, does."""
    a = Point("a", 0.8, 0.1)
    assert not dominates(a, Point("b", 0.8, 0.1))
    assert dominates(a, Point("b", 0.8, 0.2))
    assert dominates(a, Point("b", 0.7, 0.1))
    assert not dominates(a, Point("b", 0.9, 0.2))
    assert not dominates(a, Point("b", 0.7, 0.05))


def test_pareto_drops_dominated_and_controls_and_sorts():
    """Controls never join the frontier, even when they would beat every point."""
    ps = [Point("c", 0.95, 0.30), Point("a", 0.50, 0.01), Point("x", 0.40, 0.02),
          Point("b", 0.90, 0.05), Point("p", 1.0, 0.0, control=True)]  # fmt: skip
    assert [p.name for p in pareto(ps)] == ["a", "b", "c"]


def test_pareto_keeps_equal_points_in_name_order():
    """Two equal points both stay, in name order."""
    ps = [Point("z", 0.9, 0.1), Point("y", 0.9, 0.1)]
    assert [p.name for p in pareto(ps)] == ["y", "z"]


def test_pareto_orders_equal_interference_by_generality():
    """At equal interference the more general point comes first."""
    ps = [Point("a", 0.5, 0.1), Point("b", 0.9, 0.1)]
    assert [p.name for p in pareto(ps)] == ["b"]


def test_knee_is_farthest_from_the_chord():
    """The point with the biggest scaled distance from the line between the ends wins."""
    front = [Point("a", 0.80, 0.00), Point("b", 0.95, 0.02), Point("c", 0.97, 0.08),
             Point("d", 0.98, 0.20)]  # fmt: skip
    assert knee(front).name == "b"


def test_knee_scales_each_axis():
    """Scaling makes the choice the same in any units of interference."""
    front = [Point("a", 0.80, 0.00), Point("b", 0.95, 0.02), Point("c", 0.97, 0.08),
             Point("d", 0.98, 0.20)]  # fmt: skip
    scaled = [Point(p.name, p.generality, p.interference * 1000) for p in front]
    assert knee(scaled).name == knee(front).name == "b"


def test_knee_late_bend():
    """A bend near the high-interference end is found.

    The point below the line, b, is farther from the line, but it is not a knee.
    """
    front = [Point("a", 0.10, 0.0), Point("b", 0.20, 0.8), Point("c", 1.00, 0.9),
             Point("d", 1.01, 1.0)]  # fmt: skip
    assert knee(front).name == "c"


def test_knee_no_point_above_the_line_is_the_gentlest():
    """When every inner point is below the line, the end with less interference wins."""
    front = [Point("a", 0.10, 0.0), Point("b", 0.20, 0.8), Point("c", 1.00, 1.0)]
    assert knee(front).name == "a"


def test_knee_one_and_two_points_choose_lowest_interference():
    """With one or two points every distance is zero, so the gentlest fix wins."""
    assert knee([Point("a", 0.9, 0.1)]).name == "a"
    assert knee([Point("a", 0.5, 0.0), Point("b", 1.0, 1.0)]).name == "a"


def test_knee_flat_axes():
    """Equal ends on an axis do not divide by zero."""
    front = [Point("a", 0.5, 0.1), Point("b", 0.5, 0.1)]
    assert knee(front).name == "a"


def test_knee_empty():
    """No frontier has no knee."""
    assert knee([]) is None


def test_points_average_folds_and_keep_control():
    """The rows of one setting average to one point. Control comes from the rows."""
    rows = [{"setting": "A", "fold": 0, "generality": 0.6, "interference": 0.10, "control": True},
            {"setting": "A", "fold": 1, "generality": 0.8, "interference": 0.20, "control": True},
            {"setting": "B", "fold": 0, "generality": 0.9, "interference": 0.05}]  # fmt: skip
    assert points(rows) == [
        Point("A", pytest.approx(0.7), pytest.approx(0.15), True),
        Point("B", 0.9, 0.05, False),
    ]


def test_points_reject_mixed_control():
    """A setting cannot be a control in one fold only."""
    rows = [
        {"setting": "A", "generality": 0.6, "interference": 0.1, "control": True},
        {"setting": "A", "generality": 0.8, "interference": 0.2},
    ]
    with pytest.raises(ValueError, match="disagree on control"):
        points(rows)


def test_choose_summary():
    """The summary names the frontier in order and the knee, and lists every point."""
    rows = [
        {"setting": "a", "generality": 0.5, "interference": 0.0},
        {"setting": "b", "generality": 0.9, "interference": 0.1},
        {"setting": "c", "generality": 1.0, "interference": 1.0},
        {"setting": "p", "generality": 1.0, "interference": 0.0, "control": True},
    ]
    s = choose(rows)
    assert s["frontier"] == ["a", "b", "c"] and s["knee"] == "b"
    assert {p["name"] for p in s["points"]} == {"a", "b", "c", "p"}


def test_choose_only_controls_has_no_knee():
    """A plan of controls alone has an empty frontier and no knee."""
    s = choose([{"setting": "p", "generality": 1.0, "interference": 0.0, "control": True}])
    assert s["frontier"] == [] and s["knee"] is None


def test_read_rows_skips_rows_without_setting(tmp_path):
    """Metadata rows and blank lines are skipped."""
    f = tmp_path / "plan.jsonl"
    f.write_text('{"table": "metadata"}\n\n{"setting": "a", "generality": 1, "interference": 0}\n')
    assert read_rows(f) == [{"setting": "a", "generality": 1, "interference": 0}]


def test_cli_frontier_prints_marks_and_writes_summary(tmp_path):
    """The command marks the knee, the frontier and the controls, and writes the summary."""
    rows = [
        {"table": "metadata"},
        {"setting": "a", "generality": 0.5, "interference": 0.0},
        {"setting": "b", "generality": 0.9, "interference": 0.1},
        {"setting": "c", "generality": 1.0, "interference": 1.0},
        {"setting": "d", "generality": 0.4, "interference": 0.5},
        {"setting": "p", "generality": 0.2, "interference": 0.3, "control": True},
    ]
    plan, out = tmp_path / "plan.jsonl", tmp_path / "summary.json"
    plan.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = CliRunner().invoke(cli, ["fix", "frontier", str(plan), "--out", str(out)])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0].startswith("c ") and lines[0].endswith("frontier")
    assert lines[1].startswith("b ") and lines[1].endswith("CHOSEN")
    assert lines[2].startswith("a ") and lines[2].endswith("frontier")
    assert lines[3].startswith("d ") and lines[3].endswith("interference 0.5000")
    assert lines[4].startswith("p ") and lines[4].endswith("control")
    assert "generality 0.900  interference 0.1000" in lines[1]
    assert lines[-2:] == ["knee: b", "chosen: b (floor 0.8)"]
    summary = json.loads(out.read_text())
    assert (summary["knee"], summary["chosen"], summary["floor"]) == ("b", "b", 0.8)


def test_cli_frontier_floor_moves_the_choice_off_the_knee(tmp_path):
    """Above the knee's generality, the floor chooses the gentlest point that reaches it."""
    rows = [{"setting": "a", "generality": 0.5, "interference": 0.0},
            {"setting": "b", "generality": 0.9, "interference": 0.1},
            {"setting": "c", "generality": 1.0, "interference": 1.0}]  # fmt: skip
    plan = tmp_path / "plan.jsonl"
    plan.write_text("".join(json.dumps(r) + "\n" for r in rows))
    result = CliRunner().invoke(cli, ["fix", "frontier", str(plan), "--floor", "0.95"])
    lines = result.output.splitlines()
    assert lines[0].startswith("c ") and lines[0].endswith("CHOSEN")
    assert lines[1].startswith("b ") and lines[1].endswith("knee")
    assert lines[-2:] == ["knee: b", "chosen: c (floor 0.95)"]


def test_cli_frontier_without_out_writes_nothing(tmp_path):
    """Without --out the command only prints."""
    plan = tmp_path / "plan.jsonl"
    plan.write_text('{"setting": "a", "generality": 0.5, "interference": 0.0}\n')
    result = CliRunner().invoke(cli, ["fix", "frontier", str(plan)])
    assert result.exit_code == 0 and result.output.splitlines()[-1] == "chosen: a (floor 0.8)"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["plan.jsonl"]


def test_cli_frontier_empty_plan_fails(tmp_path):
    """A plan with no settings is an error."""
    plan = tmp_path / "plan.jsonl"
    plan.write_text('{"table": "metadata"}\n')
    result = CliRunner().invoke(cli, ["fix", "frontier", str(plan)])
    assert result.exit_code != 0 and "has no row with a setting" in result.output


def test_knee_offset_ends():
    """Ends away from zero on both axes give the same knee as the same shape at zero."""
    shape = [(0.0, 0.0), (0.6, 0.1), (0.8, 0.5), (1.0, 1.0)]
    at_zero = [Point(str(k), g, i) for k, (g, i) in enumerate(shape)]
    moved = [Point(str(k), 0.3 + 0.5 * g, 0.05 + 0.2 * i) for k, (g, i) in enumerate(shape)]
    assert knee(at_zero).name == knee(moved).name == "1"


def test_knee_offset_ends_second_bend():
    """With offset ends the knee can be a late point: offsets must not move it."""
    shape = [(0.0, 0.0), (0.2, 0.5), (0.9, 0.6), (1.0, 1.0)]
    moved = [Point(str(k), 0.4 + 0.5 * g, 0.1 + 0.3 * i) for k, (g, i) in enumerate(shape)]
    assert knee(moved).name == "2"


def test_points_missing_control_is_not_a_control():
    """A row with no control key is not a control."""
    assert points([{"setting": "a", "generality": 1, "interference": 0}])[0].control is False


def test_read_rows_reads_utf8(tmp_path):
    """Setting names outside ASCII are read as UTF-8."""
    f = tmp_path / "plan.jsonl"
    f.write_bytes('{"setting": "μ3", "generality": 1, "interference": 0}\n'.encode())
    assert read_rows(f)[0]["setting"] == "μ3"


def test_knee_two_ends_tie_exactly():
    """Two ends tie with no rounding error, so the gentler end wins.

    Measured from zero, these values give the second end a height higher by one rounding
    error, and it would win.
    """
    front = [Point("a", 0.28, 0.251), Point("b", 0.76, 0.618)]
    assert knee(front).name == "a"


def test_knee_two_ends_tie_exactly_offset_interference():
    """Interference is measured from the first end too, so these ends also tie exactly."""
    front = [Point("a", 0.22, 0.029), Point("b", 0.42, 0.222)]
    assert knee(front).name == "a"


def test_pick_takes_the_gentlest_point_at_or_above_the_floor():
    """Of the points that reach the floor, the lowest interference wins; the floor counts."""
    front = [Point("f", 0.37, 0.001), Point("c", 0.8, 0.028), Point("m", 0.92, 0.033)]
    assert pick(front).name == "c"
    assert pick(front, floor=0.81).name == "m"


def test_pick_below_the_floor_falls_back_to_the_knee():
    """When no point reaches the floor, the choice is the knee."""
    front = [Point("a", 0.5, 0.0), Point("b", 0.7, 0.1), Point("c", 0.75, 1.0)]
    assert pick(front).name == knee(front).name == "b"
    assert pick([]) is None


def test_choose_records_the_floor_and_the_first_plan_choice():
    """The first full plan's frontier: the knee is F-full, the floor chooses C-r1-mu1."""
    rows = [{"setting": n, "generality": g, "interference": i} for n, g, i in [
        ("F-r1", 0.072, 0.0003), ("F-r4", 0.229, 0.0007), ("F-full", 0.374, 0.0014),
        ("C-r1-mu1", 0.908, 0.0285), ("mlp-early-r4-gated", 0.923, 0.0331),
        ("B-r4-gated", 0.878, 0.0425)]]  # fmt: skip
    s = choose(rows)
    assert (s["knee"], s["chosen"], s["floor"]) == ("F-full", "C-r1-mu1", FLOOR)
