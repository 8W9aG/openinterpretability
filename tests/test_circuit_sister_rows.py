"""A circuit's sister-circuit rows on its page (builder/registry/circuit_units.py, #8561)."""

from openinterpretability.builder.compiler import compile_site
from openinterpretability.builder.registry.circuit_units import (
    CircuitData,
    SisterPair,
    load_circuit_data,
    sister_views,
)
from openinterpretability.crossmodel.circuit_sisters import SisterCircuitRow
from tests.test_circuit_units import _href, _hub_site
from tests.test_circuits import MODEL

OTHER = "EleutherAI/pythia-70m"
OTHER_SLUG = "EleutherAI--pythia-70m"


def _set(necessity, null=0.1, members=()):
    return {"members": list(members), "necessity": necessity, "faithfulness": 0.0,
            "null": null, "overlap": 0}  # fmt: skip


def _row(source=f"{MODEL}/C1", other=OTHER, circuits=None, mapped=None, task=0.9):
    return SisterCircuitRow(
        source=source, experiment="20261116T232532Z", status="VERIFIED", task="names",
        other=other, other_revision=None, pairs=90, pairs_kept=88, clean_metric=14.6613,
        positive_share=0.9886, task_members=_set(task), mapped=mapped or {},
        sister_mapped=_set(0.211, 0.4105), circuits=circuits or {},
    )  # fmt: skip


def test_load_circuit_data_puts_each_row_in_its_source_model(tmp_path):
    path = tmp_path / "sister-circuits.jsonl"
    rows = [_row(), _row(source="org--other/C3")]
    path.write_text("\n".join(r.model_dump_json() for r in rows) + "\n")
    out = load_circuit_data(tmp_path / "wiki", tmp_path / "c", tmp_path / "h", sisters_path=path)
    assert out[MODEL].sisters == [rows[0]] and out["org--other"].sisters == [rows[1]]
    assert load_circuit_data(tmp_path / "wiki", tmp_path / "c", tmp_path / "h") == {}


def test_a_view_links_only_the_pages_the_build_writes_and_the_passing_circuit():
    mapped = {"L5/H1": "L3/H1", "L1/N5": "L2/N7", "odd": "L0/N1"}
    circuits = {"C1": _set(0.9), "C2": _set(0.95), "C3": _set(0.99, null=1.0),
                "C4": _set(0.01, null=0.0)}  # fmt: skip
    studied = {f"models/{MODEL}/L5/H1.html", f"models/{OTHER_SLUG}/L2/N7.html"}
    (view,) = sister_views([_row(circuits=circuits, mapped=mapped), _row(source="x/C1")],
                           f"{MODEL}/C1", studied, {OTHER_SLUG: frozenset({"C2"})})  # fmt: skip
    assert view.other_slug == OTHER_SLUG and view.task_passes
    assert view.pairs == [
        SisterPair("odd", None, "L0/N1", None),  # not a unit's name: no page
        SisterPair("L1/N5", None, "L2/N7", f"models/{OTHER_SLUG}/L2/N7.html"),
        SisterPair("L5/H1", f"models/{MODEL}/L5/H1.html", "L3/H1", None),
    ]
    # C3 is over the floor but under its null, and C4 under the floor: C2 is the best that passes.
    assert view.sister == "C2" and view.sister_href == f"models/{OTHER_SLUG}/circuits/C2.html"
    (unlinked,) = sister_views([_row(circuits={"C1": _set(0.9)})], f"{MODEL}/C1", set(), {})
    assert unlinked.sister == "C1" and unlinked.sister_href is None  # no page for it
    (none,) = sister_views([_row(task=0.05)], f"{MODEL}/C1", set(), {})
    assert none.sister is None and none.sister_href is None and not none.task_passes


def test_a_circuit_page_shows_its_rows_and_a_page_with_none_shows_no_section(tmp_path, record):
    a, b = _href(1, 5), _href(3, 117)
    lineage = [
        {"date": "d", "event": "new", "id": "C1", "members": [a]},
        {"date": "d", "event": "new", "id": "C2", "members": [b]},
    ]
    rows = [
        _row(mapped={"L1/N5": "L2/N7"}, circuits={"C9": _set(0.8)}),
        _row(other="Qwen/Qwen2.5-1.5B"),
        _row(other=MODEL.replace("--", "/"), circuits={"C2": _set(0.7)}),  # its own model
    ]
    other = [{"date": "d", "event": "new", "id": "C9", "members": ["x"]}]
    circuits = {MODEL: CircuitData(lineage, [], {}, rows), OTHER_SLUG: CircuitData(other)}
    compile_site(_hub_site(record), tmp_path, circuits=circuits)
    site = tmp_path / "models" / MODEL / "circuits"
    page = (site / "C1.html").read_text()
    assert "In other models" in page and OTHER in page and "Qwen/Qwen2.5-1.5B" in page
    assert "88 of 90" in page and "14.66" in page and "99%" in page
    assert "0.900 <span" in page and "0.211 <span" in page and "vs 0.410" in page
    assert f'href="../../../models/{MODEL}/L1/N5.html">L1/N5</a> → L2/N7' in page
    # Pythia has no pages in this build, so its circuit is named with no link.
    assert "C9.html" not in page and "C9 <span" in page
    assert f'href="../../../models/{MODEL}/circuits/C2.html">C2</a>' in page
    assert "none passes" in page
    assert "In other models" not in (site / "C2.html").read_text()
