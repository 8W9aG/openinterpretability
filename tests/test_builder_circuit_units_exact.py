"""Exact outputs of builder/registry/circuit_units.py, so that no mutant survives (#6491)."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

from openinterpretability.builder.registry.circuit_units import (
    CONTESTED,
    CircuitData,
    ExperimentView,
    LineageStep,
    MemberView,
    _location,
    _member,
    _sort_key,
    circuit_views,
    family,
    label,
    lineage_of,
    load_circuit_data,
    task_standing,
    tasks_of,
)
from openinterpretability.core.records.circuit_records import CircuitRecord
from openinterpretability.crossmodel.hubs import NormRow

REAL = Path(__file__).parents[1] / "wiki/circuits/openai-community--gpt2/C4/20261116T232532Z.json"
WHEN = datetime(2026, 11, 16, 12, tzinfo=UTC)
M = "models/m"


def _record(status="VERIFIED", *, minutes=0, reviewer="r", members=(), task="t"):
    real = CircuitRecord.model_validate_json(REAL.read_text())
    task_ = real.hypothesis.task.model_copy(update={"name": task, "description": "A task."})
    hyp = real.hypothesis.model_copy(update={
        "task": task_, "submitting_agent_model": "p", "cluster_members": list(members),
        "supersedes": None})  # fmt: skip
    verdict = real.verdict.model_copy(update={
        "status": status, "reviewer_agent_model": reviewer,
        "timestamp": WHEN + timedelta(minutes=minutes)})  # fmt: skip
    return real.model_copy(update={"hypothesis": hyp, "verdict": verdict})


def _view(status, name):
    return ExperimentView(_record(status), f"wiki/circuits/m/C1/{name}.json")


def test_load_circuit_data_reads_lineage_and_norms_by_model(tmp_path):
    circuits, hubs = tmp_path / "circuits", tmp_path / "hubs"
    circuits.mkdir()
    hubs.mkdir()
    (circuits / "m.jsonl").write_text('{"id": "C1", "note": "é"}\n\n{"id": "C2"}\n')
    row = NormRow(hub="h1", date="d", norm=2.0, layer_median=1.0, percentile=0.9)
    (hubs / "n.jsonl").write_text(row.model_dump_json() + "\n")
    data = load_circuit_data(tmp_path / "wiki", circuits, hubs)
    assert sorted(data) == ["m", "n"]
    assert data["m"].lineage == [{"id": "C1", "note": "é"}, {"id": "C2"}]
    assert data["m"].norms == {} and data["n"].lineage == []
    assert data["n"].norms == {"h1": row}


def test_location_divides_by_the_layer_span_and_the_mlp_width():
    two = SimpleNamespace(n_layers=2, mlp_width=10)
    assert _location(two, [f"{M}/L1/N4.html"]) == (1.0, 0.4)
    model = SimpleNamespace(n_layers=5, mlp_width=10)
    members = [f"{M}/L1/N2.html", f"{M}/L3/N6.html", f"{M}/L2/H1.html"]
    assert _location(model, members) == (0.5, 0.4)
    assert _location(model, [f"{M}/L4/H0.html"]) == (1.0, None)
    assert _location(SimpleNamespace(n_layers=5), [f"{M}/L4/N1.html"]) == (1.0, None)
    assert _location(SimpleNamespace(n_layers=5, mlp_width=None), [f"{M}/L4/N1.html"]) == (
        1.0,
        None,
    )


def test_member_has_a_page_and_status_only_when_it_is_a_unit():
    href = f"{M}/L3/N7.html"
    unit = SimpleNamespace(standings={"positive": SimpleNamespace(status="VERIFIED")})
    assert _member(href, {href: unit}) == MemberView("L3/N7", href, "VERIFIED")
    bare = SimpleNamespace(standings={})
    assert _member(href, {href: bare}) == MemberView("L3/N7", href, None)
    assert _member(href, {}) == MemberView("L3/N7", None, None)


def test_sort_key_puts_heads_before_neurons_and_other_names_first():
    assert _sort_key("L3/H1") == (3, False, 1)
    assert _sort_key("L3/N7") == (3, True, 7)
    assert _sort_key("index") == (0, True, 0)


def test_label_keeps_a_name_without_a_member():
    assert label(f"{M}/index.html") == f"{M}/index.html"
    assert label(f"{M}/L5/H1.html") == "L5/H1"


def test_family_skips_events_that_are_not_merges():
    events = [
        {"event": "merge", "id": "C1"},
        {"event": "merge", "id": "C2"},
        {"event": "new", "id": "C1", "from": ["C8"]},
        {"event": "split", "id": "C5", "from": ["C1"]},
        {"event": "merge", "id": "C1", "from": ["C3", "C1"]},
        {"event": "merge", "id": "C6", "from": ["C1"]},
    ]
    assert family("C1", events) == (["C3"], ["C6"])


def test_lineage_lists_joins_and_leaves_only_at_grow_events():
    a, b, c = f"{M}/L1/N0.html", f"{M}/L1/N1.html", f"{M}/L2/N2.html"
    events = [
        {"date": "d0", "event": "new", "id": "C2", "members": [c]},
        {"date": "d1", "event": "new", "id": "C1", "members": [a, b]},
        {"date": "d2", "event": "grow", "id": "C1", "members": [a, c]},
        {"date": "d3", "event": "split", "id": "C1", "members": [a], "into": ["C3"]},
        {"date": "d4", "event": "merge", "id": "C1", "from": ["C4"]},
    ]
    steps, stability = lineage_of("C1", events)
    assert steps == [
        LineageStep("d1", "new", [], [], []),
        LineageStep("d2", "grow", ["L2/N2"], ["L1/N1"], []),
        LineageStep("d3", "split", [], [], ["C3"]),
        LineageStep("d4", "merge", [], [], ["C4"]),
    ]
    assert stability == 0.5
    assert lineage_of("C9", events) == ([], None)


def test_a_majority_wins_over_a_smaller_count():
    views = [_view("VERIFIED", "1"), _view("VERIFIED", "2"), _view("REJECTED", "3")]
    assert task_standing(views) == "VERIFIED"
    assert task_standing(views[1:]) == CONTESTED


def test_tasks_keep_their_names_and_no_record_of_members_means_no_joins():
    now = frozenset([f"{M}/L1/N0.html"])
    records = [("wiki/a.json", _record(task="copy")), ("wiki/b.json", _record(task="move"))]
    tasks = tasks_of(records, now)
    assert [t.name for t in tasks] == ["copy", "move"]
    (exp,) = tasks[0].experiments
    assert exp.joined == [] and exp.left == [] and not exp.stale


def test_a_record_that_names_nothing_supersedes_nothing():
    (task,) = tasks_of([("wiki/a.json", _record())], frozenset())
    assert task.experiments[0].supersedes is None


def test_circuit_views_order_members_by_layer_and_kind_with_their_lineage():
    model = SimpleNamespace(slug="m", n_layers=11, mlp_width=10, layers=[SimpleNamespace(units=[])])
    hrefs = [f"{M}/L10/N0.html", f"{M}/L2/N5.html", f"{M}/L2/H1.html"]
    lineage = [
        {"date": "d1", "event": "new", "id": "C1", "members": hrefs},
        {"date": "d2", "event": "merge", "id": "C1"},
    ]
    (view,) = circuit_views(model, CircuitData(lineage, [], {}), [])
    assert [m.label for m in view.members] == ["L2/H1", "L2/N5", "L10/N0"]
    assert [s.date for s in view.lineage] == ["d1", "d2"]
    assert view.stability == 1.0 and view.wiring is None
