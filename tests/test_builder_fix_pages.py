"""Tests of the site's Fixes section (#13182, builder/pages/fix_pages.py)."""

from __future__ import annotations

from datetime import UTC, datetime

from openinterpretability.builder.compiler import compile_site
from openinterpretability.builder.pages.fix_pages import FixView, frontier_chart, load_fixes
from openinterpretability.core.records.fix_records import (
    ChosenFix,
    Failure,
    FixPlan,
    FixProblem,
    FixRecord,
    PatchedOutput,
    PlanPoint,
    PromptEvidence,
    record_path,
)

MODEL = "EleutherAI/pythia-70m"
PATCH = "a" * 64
EXPLAINED = f"{'0' * 12}/20261201T000000Z"


def _record(when, *, chosen="B", patch=PATCH, interference=None, family="0" * 64, outputs=(),
            answers=None):  # fmt: skip
    points = [PlanPoint(name="E", generality=0.3, interference=0.0),
              PlanPoint(name="B", generality=0.9, interference=0.05),
              PlanPoint(name="P", generality=0.1, interference=0.2, control=True)]  # fmt: skip
    plan = FixPlan(points=points, frontier=["E", "B"], knee="E", floor=0.8, chosen=chosen)
    fix = None if chosen is None else ChosenFix(setting=chosen, patch_id=patch,
                                                interference=interference,
                                                outputs=list(outputs))  # fmt: skip
    problem = FixProblem(model_name=MODEL, model_revision="abc123", family="data/family.jsonl",
                         family_sha256=family,
                         example=Failure(prompt="A spider has eight legs and a dog has",
                                         right=" four", copied=" legs"))  # fmt: skip
    evidence = [PromptEvidence(prompt="A spider has eight legs and a dog has",
                               explanation=EXPLAINED, coverage=0.42),
                PromptEvidence(prompt="A car has four wheels and a bike has")]  # fmt: skip
    for i, (target, before, after) in enumerate(answers or []):
        evidence[i] = evidence[i].model_copy(update={"target": target, "before": before,
                                                     "after": after})  # fmt: skip
    return FixRecord(problem=problem, plan=plan, chosen=fix, evidence=evidence,
                     package_version="0.7.1", written=when)  # fmt: skip


def _write(wiki, record):
    path = record_path(wiki, record)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(record.model_dump_json())
    return path


def test_load_fixes_keeps_the_newest_version_of_each_fix(tmp_path, capsys):
    wiki = tmp_path / "wiki"
    assert load_fixes(wiki) == []  # no fixes folder
    _write(wiki, _record(datetime(2026, 12, 1, tzinfo=UTC), chosen="E"))
    newest = _write(wiki, _record(datetime(2026, 12, 2, tzinfo=UTC)))
    other = _write(wiki, _record(datetime(2026, 12, 3, tzinfo=UTC), family="1" * 64))
    (newest.parent / "20261204T000000Z.json").write_text("{}")  # invalid: skipped
    views = load_fixes(wiki)
    assert "skipping an invalid fix record" in capsys.readouterr().err
    assert [v.source for v in views] == [
        other.relative_to(tmp_path).as_posix(),
        newest.relative_to(tmp_path).as_posix(),
    ]
    assert [v.versions for v in views] == [1, 2]
    assert views[1].record.plan.chosen == "B"


def test_frontier_chart_marks_each_role_and_scales_the_axes():
    chart = frontier_chart(_record(datetime(2026, 12, 1, tzinfo=UTC)))
    by_name = {p["name"]: p for p in chart["points"]}
    assert by_name["E"]["knee"] and not by_name["E"]["chosen"]
    assert by_name["B"]["chosen"] and by_name["B"]["frontier"]
    assert by_name["P"]["control"] and not by_name["P"]["frontier"]
    # A log axis from the decade of the smallest interference to the decade above the largest.
    assert (
        by_name["E"]["x"] == chart["left"] < by_name["B"]["x"] < by_name["P"]["x"] < chart["right"]
    )
    assert by_name["B"]["y"] == round(chart["top"] + (chart["axis_y"] - chart["top"]) * 0.1, 1)
    assert chart["line"] == f"{by_name['E']['x']},{by_name['E']['y']} " \
                            f"{by_name['B']['x']},{by_name['B']['y']}"  # fmt: skip
    assert [v for _, v in chart["y_ticks"]] == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert chart["x_ticks"][-1] == (chart["right"], "1") and chart["log"]


def test_frontier_chart_with_no_interference_still_has_an_axis():
    rec = _record(datetime(2026, 12, 1, tzinfo=UTC))
    flat = rec.plan.model_copy(update={"points": [p.model_copy(update={"interference": 0.0})
                                                  for p in rec.plan.points]})  # fmt: skip
    chart = frontier_chart(rec.model_copy(update={"plan": flat}))
    assert {p["x"] for p in chart["points"]} == {chart["left"]}
    assert chart["x_ticks"][-1] == (chart["right"], "1") and not chart["log"]


def test_the_site_has_a_fixes_index_and_a_page_for_each_fix(tmp_path, record):
    wiki = tmp_path / "wiki"
    summary = {"kl": 0.0123, "units": 3, "verdict": "ok", "nested_rows": [1, 2]}
    _write(wiki, _record(datetime(2026, 12, 2, tzinfo=UTC), interference=summary))
    _write(wiki, _record(datetime(2026, 12, 3, tzinfo=UTC), chosen=None, family="1" * 64))
    _write(wiki, _record(datetime(2026, 12, 4, tzinfo=UTC), chosen="E", patch=None,
                         family="2" * 64))  # fmt: skip
    views = load_fixes(wiki)
    site = tmp_path / "site"
    compile_site([record], site, fixes=views)
    index = (site / "fixes" / "index.html").read_text()
    assert MODEL in index and all(v.href in index for v in views)
    assert 'href="../fixes/index.html"' in (site / "research" / "index.html").read_text()

    patched, none, no_patch = (next(v for v in views if v.record.plan.chosen == c)
                               for c in ("B", None, "E"))  # fmt: skip
    page = (site / patched.href).read_text()
    assert "Before the fix, the model gives" in page and " legs" in page
    assert f"patch export {PATCH[:12]} --model {MODEL}" in page
    assert f"wiki/patches/EleutherAI--pythia-70m/{PATCH}.json" in page
    assert "0.0123" in page and ">3<" in page and "verdict" in page and "nested_rows" not in page
    assert "../../models/EleutherAI--pythia-70m/explanations/" + EXPLAINED + ".html" in page
    assert "B (chosen)" in page and "E (knee)" in page
    assert "The plan chose no setting" in (site / none.href).read_text()
    no_patch_page = (site / no_patch.href).read_text()
    assert "has no patch" in no_patch_page
    assert "No interference report is recorded" in no_patch_page


def test_a_build_with_no_fix_writes_no_fixes_section(tmp_path, record):
    site = tmp_path / "site"
    compile_site([record], site)
    assert not (site / "fixes").exists()
    assert "fixes/index.html" not in (site / "research" / "index.html").read_text()


def test_fix_view_lists_plain_interference_values_only():
    rec = _record(datetime(2026, 12, 1, tzinfo=UTC), interference={"b": True, "a": {"x": 1}})
    assert FixView(rec, "s").scalars == [("b", True)]


def test_frontier_chart_rounds_positions_to_one_decimal():
    rec = _record(datetime(2026, 12, 1, tzinfo=UTC))
    thirds = rec.plan.model_copy(
        update={
            "points": [
                rec.plan.points[0],
                rec.plan.points[1].model_copy(update={"interference": 0.1}),
                rec.plan.points[2].model_copy(update={"interference": 0.3, "generality": 0.31}),
            ]
        }
    )
    chart = frontier_chart(rec.model_copy(update={"plan": thirds}))
    by_name = {p["name"]: p for p in chart["points"]}
    assert by_name["B"]["x"] == 171.1  # 52 + 412 × log10(2) / log10(11): threshold 0.1, top 1
    assert by_name["P"]["y"] == 181.6  # 16 + 240 × 0.69


def test_fix_page_shows_before_and_after_outputs_and_keeps_older_pages(tmp_path, record):
    wiki = tmp_path / "wiki"
    outputs = [
        PatchedOutput(prompt="A spider has eight legs and a dog has", before=" legs",
                      after=" four", target=" four", heldout=False),
        PatchedOutput(prompt="A week has seven days and a year has", before=" days",
                      after=" twelve", target=" twelve", heldout=True),
    ]  # fmt: skip
    _write(wiki, _record(datetime(2026, 12, 2, tzinfo=UTC), outputs=outputs))
    _write(wiki, _record(datetime(2026, 12, 3, tzinfo=UTC), family="1" * 64))
    views = load_fixes(wiki)
    site = tmp_path / "site"
    compile_site([record], site, fixes=views)
    with_out = next(v for v in views if v.example_output is not None)
    older = next(v for v in views if v.example_output is None)
    assert [o.prompt for o in with_out.heldout_outputs] == [outputs[1].prompt]
    assert older.heldout_outputs == []

    page = (site / with_out.href).read_text()
    assert "After the fix, the model gives" in page
    assert "The record does not store" not in page
    assert "Held-out failures, before and after" in page
    assert "A week has seven days and a year has" in page and " twelve" in page

    old_page = (site / older.href).read_text()
    assert "After the fix, the model gives" not in old_page
    assert "Held-out failures, before and after" not in old_page
    assert "The record does not store the fixed model's answer to this prompt." in old_page


def test_fix_page_evidence_shows_each_train_answer_before_and_after(tmp_path, record):
    wiki = tmp_path / "wiki"
    answers = [(" four", " legs", " four"), (" two", " two", " wheels")]
    _write(wiki, _record(datetime(2026, 12, 2, tzinfo=UTC), answers=answers))
    _write(wiki, _record(datetime(2026, 12, 3, tzinfo=UTC), family="1" * 64))
    views = load_fixes(wiki)
    site = tmp_path / "site"
    compile_site([record], site, fixes=views)
    answered = next(v for v in views if v.record.right_shares is not None)
    page = (site / answered.href).read_text()
    assert '<th class="px-3 py-2">Before</th><th class="px-3 py-2">After</th>' in page
    assert "on 50% of them before the fix, and on 50% after it." in page
    row = page.split("A car has four wheels and a bike has", 1)[1].split("</tr>", 1)[0]
    assert row.count("text-brand-700") == 1 and row.count("text-rose-700") == 1
    assert "> two</td>" in row and "> wheels</td>" in row

    older = next(v for v in views if v.record.right_shares is None)
    old_page = (site / older.href).read_text()
    assert "before the fix, and on" not in old_page
    old_row = old_page.split("A car has four wheels and a bike has", 1)[1].split("</tr>", 1)[0]
    assert old_row.count(">—</td>") == 6 and "text-brand-700" not in old_row
    assert "A seeded sample of" not in old_page


def test_fix_page_evidence_shows_the_patched_explanations_of_the_sample(tmp_path, record):
    wiki = tmp_path / "wiki"
    fix = _record(datetime(2026, 12, 2, tzinfo=UTC))
    sampled = fix.evidence[0].model_copy(
        update={"coverage": 0.91, "patched_coverage": 0.62, "patched_units": ["L2/H5", "L0/N7+"]}
    )
    _write(wiki, fix.model_copy(update={"evidence": [sampled, fix.evidence[1]]}))
    view = load_fixes(wiki)[0]
    site = tmp_path / "site"
    compile_site([record], site, fixes=[view])
    page = (site / view.href).read_text()
    assert view.explained == (1, 0.8, 1.0, 0.0)
    assert "A seeded sample of 1 is also explained on the fixed model, with no LLM." in page
    assert "100% of the sample are explained to 80% coverage before the fix, and 0% after" in page
    assert '<th class="px-3 py-2 text-right">Coverage after</th>' in page
    row = page.split("A spider has eight legs and a dog has</td>", 1)[1].split("</tr>", 1)[0]
    assert ">91%</td>" in row and ">62%</td>" in row and ">L2/H5, L0/N7+</td>" in row
