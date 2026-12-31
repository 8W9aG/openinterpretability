"""The patch pages: lineage, changes, diagram and links (#15079, builder/pages/patch_pages.py)."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from openinterpretability.builder.compiler import compile_site
from openinterpretability.builder.figures import patch_diagram as pd
from openinterpretability.builder.hrefs import head_href, neuron_href
from openinterpretability.builder.pages.fix_pages import load_fixes
from openinterpretability.builder.pages.patch_changes import (
    ADDED,
    EDITED,
    GATE,
    HERE,
    REMOVED,
    UNKNOWN,
    UNRESOLVED,
    Change,
    Scope,
    describe,
    total_changes,
)
from openinterpretability.builder.pages.patch_pages import PatchSet
from openinterpretability.builder.pages.patch_views import PatchView, load_patches
from openinterpretability.core.analysis.patch_units import (
    ChangedUnit,
    OpUnits,
    PatchUnits,
    units_path,
)
from openinterpretability.patches.schema import Op, Patch
from openinterpretability.patches.store import PatchStore
from tests.test_builder_fix_pages import _record as fix_record
from tests.test_builder_fix_pages import _write as write_fix

MODEL = "EleutherAI/pythia-70m"
BASE = f"{MODEL}@main"
SLUG = "EleutherAI--pythia-70m"
RESID = "blocks.1.hook_resid_post"


def edit(op_id="edit", target="blocks.1.mlp.W_out", **extra):
    return Op(op_id=op_id, type="lowrank_add", targets=[target], params={"A": "a", "B": "b"},
              **extra)  # fmt: skip


def steer(op_id="steer", target=RESID, **extra):
    return Op(op_id=op_id, type="steer", targets=[target], params={"vector": "v"}, **extra)


def gate(op_id="when", target=RESID, kind="linear_probe", **function):
    return Op(op_id=op_id, type="gate",
              params={"function": {"kind": kind, "input": target, **function}})  # fmt: skip


def history(op_id, op_type, *targets, **params):
    return Op(op_id=op_id, type=op_type, targets=list(targets), params=params)


def patch(*ops, parents=(), **extra) -> Patch:
    return Patch(base=BASE, parents=[p.id for p in parents], ops=list(ops), **extra).sealed()


def units(p, ops, layers=2):
    """A summary of ``p``: for each op id, its unit kind, total and changed units."""
    entries = [OpUnits(op=ref, unit=unit, total=total, touched=total,
                       changed=[ChangedUnit(index=i, size=s) for i, s in changed])
               for ref, unit, total, changed in ops]  # fmt: skip
    return PatchUnits(patch=p.id, layers=layers, heads=8, neurons=2048, ops=entries)


def view(p, summary=None) -> PatchView:
    return PatchView(p, f"wiki/patches/{SLUG}/{p.id}.json", units=summary)


def site(tmp_path, record, *patches, summaries=(), fixes=()):
    """A built site with the patches. Returns what reads the page of a patch."""
    wiki = tmp_path / "wiki"
    for p in patches:
        path = PatchStore(wiki, BASE).path(p.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(p.model_dump_json())
    for summary in summaries:
        path = units_path(wiki, SLUG, summary.patch)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(summary.model_dump_json())
    for fix in fixes:
        write_fix(wiki, fix)
    out = tmp_path / "site"
    compile_site([record], out, patches=load_patches(wiki), fixes=load_fixes(wiki))
    return lambda p: (out / "patches" / SLUG / f"{p.id}.html").read_text()


# --- the pages --------------------------------------------------------------------------------


def test_a_root_page_says_what_it_is_and_that_it_builds_on_the_base_model(tmp_path, record):
    root = patch(
        steer(),
        message={"arm": "S-r1", "settings": {"rank": 1}, "train": ["a", "b"], "failure": "copies"},
        evidence={"verdict": "fixed", "decisions": ["https://example.org/1"],
                  "interference": {"footprint": 3, "rows": []}},
    )  # fmt: skip
    page = site(tmp_path, record, root)(root)
    assert "This patch records no parent. It builds on the base model directly." in page
    assert "No other patch on this site records it as a parent." in page
    assert "data-patch-parents" not in page and "data-built-from" not in page
    for text in ("S-r1", "training prompts", "copies", "<strong>fixed</strong>", root.id,
                 'href="https://example.org/1"', "Unsigned", "footprint counts the units",
                 f"patch export {root.id[:12]} --model {MODEL}"):  # fmt: skip
        assert text in page
    assert page.count("data-patch-diagram=") == 1 and "1 addition." in page
    index = (tmp_path / "site" / "patches" / "index.html").read_text()
    assert f'href="../patches/{SLUG}/{root.id}.html"' in index and "the base model" in index


def test_a_child_links_to_its_parent_and_shows_its_own_and_the_total_change(tmp_path, record):
    root = patch(steer(), message={"arm": "root"})
    child = patch(edit(), parents=[root], message={"arm": "child"})
    page = site(tmp_path, record, root, child)
    text = page(child)
    parents = text.split("data-patch-parents", 1)[1].split("</ul>", 1)[0]
    assert f"{root.id}.html" in parents and "This patch builds on one other patch:" in text
    own, total = text.split('id="own"', 1)[1].split('id="total"', 1)
    assert "1 edit." in own and "1 addition and 1 edit." in total
    assert "a steering vector" not in own and "a steering vector" in total
    children = page(root).split("data-patch-children", 1)[1].split("</ul>", 1)[0]
    assert f"{child.id}.html" in children


def test_a_merge_names_the_parent_of_each_change(tmp_path, record):
    a, b = patch(steer("left")), patch(steer("right", "blocks.0.hook_resid_post"))
    merge = patch(edit(), parents=[a, b])
    page = site(tmp_path, record, a, b, merge)(merge)
    assert "This patch merges 2 patches:" in page
    assert page.count("data-patch-diagram=") == 1 and ">From</th>" in page
    rows = page.split("<tbody", 1)[1].split("</tbody>", 1)[0].split("<tr ")[1:]
    named = {op: next(s for s in ("parent A", "parent B", "this merge") if s in row)
             for row in rows for op in ("left", "right", "edit") if f"· {op}<" in row}  # fmt: skip
    assert named == {"left": "parent A", "right": "parent B", "edit": "this merge"}
    assert "from parent A" in page and "from this merge" in page  # in the diagram too


def test_a_gated_layer_has_a_line_from_its_gate(tmp_path, record):
    layer = Op(op_id="extra", type="add_layer", targets=[RESID], params={"W1": "w", "W2": "w"},
               gate="when")  # fmt: skip
    gated = patch(gate(), layer)
    page = site(tmp_path, record, gated)(gated)
    assert "<title>gates extra</title>" in page and "gate: linear probe" in page
    assert "1 addition and 1 gate." in page
    row = page.split("· extra<", 1)[1].split("</tr>", 1)[0]
    assert "when</td>" in row


def test_a_low_rank_edit_lists_its_units_only_with_a_summary(tmp_path, record):
    known, unknown = patch(edit()), patch(edit(target="blocks.0.mlp.W_out"))
    changed = [(i, 10.0 - i) for i in range(9)]
    summary = units(known, [(f"{known.id}:edit", "neuron", 2048, changed)])
    page = site(tmp_path, record, known, unknown, summaries=[summary])
    text = page(known)
    assert "9 of 2,048 neurons; 2,048 changed at all" in text and "All 9 units" in text
    assert "units not resolved</td>" not in text and text.index("L1/N0 10") < text.index("L1/N8 2")
    text = page(unknown)
    assert "units not resolved</td>" in text and "± units not resolved" in text
    assert "neurons" not in text.split("data-patch-diagram", 1)[1].split("</table>", 1)[0]


def test_an_unknown_operation_is_labelled_and_never_left_out():
    odd = Op.model_construct(op_id="x", type="warp", targets=["blocks.0.mlp.W_out"], params={},
                             gate=None)  # fmt: skip
    change = describe("a:x", odd, Scope())
    assert (change.kind, change.what) == (UNKNOWN, "unknown operation “warp”")
    row = pd.drawing([change], 2)["rows"][2]
    assert row["lines"][0].startswith("? unknown operation") and row["kind"] == UNKNOWN


def test_a_history_that_cant_be_read_shows_the_patchs_own_operations(tmp_path, record):
    lost = patch(steer())
    child = patch(edit(), history("out", "drop", f"{lost.id}:steer"), parents=[lost])
    page = site(tmp_path, record, child)(child)
    assert "An earlier patch of this one" in page and "The operations of this patch" in page
    assert f"{lost.id[:12]}</span>, which is not on this site" in page
    assert "takes out an operation of an earlier patch" in page


def test_a_stack_with_no_parent_says_where_its_parts_come_from(tmp_path, record):
    part = patch(steer(), message={"arm": "A-r1"})
    stack = patch(steer(), edit(), message={"arm": "A+B", "stack": ["A-r1.json", "B-r1.json"]})
    twin = patch(steer(), edit(), message={"arm": "A+B again"})
    page = site(tmp_path, record, part, stack, twin)(stack)
    built = page.split("data-built-from", 1)[1].split("</ul>", 1)[0]
    first, second = built.split("<li>")[1:]
    assert "the same operations as" in first and f"{part.id}.html" in first
    assert "no patch of it alone is on this site" in second
    assert "The patch does not record them as parents." in page
    assert "also sealed as" in page and f"{twin.id}.html" in page
    child = patch(edit(), parents=[part], message=stack.message)  # it records its parent
    assert PatchSet([view(part), view(child)]).built_from(view(child)) == []


def test_an_invalid_patch_is_skipped_with_a_warning(tmp_path, capsys, monkeypatch):
    good = patch(
        steer(),
        message={"note": "mail jane.roe@gmail.com"},
        evidence={"note": "mail john.doe@gmail.com"},
        provenance={"note": "mail ann.lee@gmail.com"},
    )
    multi_at = Patch(base=f"{MODEL}@rev@2", ops=[steer()]).sealed()
    folder = PatchStore(tmp_path / "wiki", BASE).folder
    folder.mkdir(parents=True)
    signers_file = tmp_path / ".github" / "allowed_signers"
    signers_file.parent.mkdir(parents=True)
    signers_file.write_text("signer-key\n")
    seen_signers = []
    monkeypatch.setattr(
        "openinterpretability.builder.pages.patch_views.signature_of",
        lambda path, signers: seen_signers.append(signers) or "Signed",
    )
    (folder / f"{good.id}.json").write_text(good.model_dump_json())
    (folder / f"{multi_at.id}.json").write_text(multi_at.model_dump_json())
    local = Patch(base="/models/local@main", ops=[steer()]).sealed()
    (folder / f"{local.id}.json").write_text(local.model_dump_json())
    (folder / "0000_bad.json").write_text("{}")
    views = load_patches(tmp_path / "wiki")
    found = next(v for v in views if v.patch.id == good.id)
    assert len(views) == 2 and found.units is None and found.signature == "Signed"
    assert seen_signers == ["signer-key\n", "signer-key\n"]
    assert found.source == f"wiki/patches/{SLUG}/{good.id}.json"
    assert "jane.roe@gmail.com" not in str(found.patch.message)
    assert "john.doe@gmail.com" not in str(found.patch.evidence)
    assert found.patch.provenance and "ann.lee@gmail.com" not in str(found.patch.provenance)
    err = capsys.readouterr().err
    assert "skipping an invalid patch" in err
    assert "base model '/models/local' is not a valid model name" in err


def test_non_https_decision_is_rendered_as_plain_text(tmp_path, record):
    plain = Patch.model_construct(
        id="a" * 64,
        base=BASE,
        parents=[],
        registry_version=3,
        ops=[steer()],
        message={},
        evidence={"decisions": ["http://example.org/1"]},
        provenance={},
        rebased_from=None,
        kind="patch",
    )
    out = tmp_path / "site"
    compile_site([record], out, patches=[PatchView(plain, f"wiki/patches/{SLUG}/{plain.id}.json")])
    page = (out / "patches" / SLUG / f"{plain.id}.html").read_text()
    assert "http://example.org/1" in page
    assert 'href="http://example.org/1"' not in page


# --- the links with fixes, models and unit pages ----------------------------------------------


def test_a_fix_and_the_patch_that_it_chose_link_to_each_other(tmp_path, record):
    old, new, unused = patch(steer()), patch(edit()), patch(steer(), edit())
    fixes = [fix_record(datetime(2026, 12, day, tzinfo=UTC), patch=p.id)
             for day, p in ((1, old), (2, new))]  # fmt: skip
    page = site(tmp_path, record, old, new, unused, fixes=fixes)
    (fix,) = load_fixes(tmp_path / "wiki")
    assert [c.patch_id for c in fix.choices] == [new.id, old.id]
    uses = page(new).split("data-patch-fixes", 1)[1].split("</ul>", 1)[0]
    assert fix.href in uses and "the newest version of the fix" in uses
    uses = page(old).split("data-patch-fixes", 1)[1].split("</ul>", 1)[0]
    assert "an earlier version of the fix" in uses and "2026-12-01</time>" in uses
    fix_page = (tmp_path / "site" / fix.href).read_text()
    assert f'patches/{SLUG}/{new.id}.html"' in fix_page
    assert "No fix on this site chose this patch." not in page(new)
    assert "No fix on this site chose this patch." in page(unused)


def test_the_models_page_lists_its_patches(tmp_path, record):
    identifier = record.submission.identifier
    model = identifier.model_name
    own = Patch(base=f"{model}@main", ops=[steer()]).sealed()
    out = tmp_path / "site"
    compile_site([record], out, patches=[PatchView(own, "source")])
    slug = model.replace("/", "--")
    page = (out / "models" / slug / "index.html").read_text()
    assert f"patches/{slug}/{own.id}.html" in page
    assert f'models/{slug}/index.html"' in (out / "patches" / slug / f"{own.id}.html").read_text()


def test_a_unit_links_to_its_page_only_when_it_has_one():
    p = patch(edit(), edit("heads", "blocks.1.attn.W_O"))
    summary = units(p, [(f"{p.id}:edit", "neuron", 2048, [(5, 2.0), (6, 1.0)]),
                        (f"{p.id}:heads", "head", 8, [(3, 1.0)])])  # fmt: skip
    pages = {neuron_href(SLUG, 1, 5), head_href(SLUG, 1, 3)}
    shown = PatchSet([view(p, summary)], studied=pages).sections(view(p, summary))[0]
    assert [u.href for c in shown.changes for u in c.units] == [
        neuron_href(SLUG, 1, 5), None, head_href(SLUG, 1, 3)]  # fmt: skip


def test_the_layer_count_comes_from_the_summary_or_the_models_config():
    p = patch(steer(target="blocks.0.hook_resid_post"))
    labels = lambda s: [r["label"] for r in s.diagram["rows"] if r["shape"] == "layer"]  # noqa: E731
    (shown,) = PatchSet([view(p)], layers={MODEL: 3}).sections(view(p))
    assert labels(shown) == ["L0", "L1", "L2"]
    (shown,) = PatchSet([view(p)]).sections(view(p))
    assert labels(shown) == ["L0"]


# --- the changes ------------------------------------------------------------------------------


@pytest.mark.parametrize(("op", "kind", "what", "layer"), [
    (history("e", "scale", "blocks.1.mlp.W_out", factor=0.5), EDITED, "scales the weights", 1),
    (history("e", "replace", "blocks.1.mlp.W_out", value="v"), EDITED, "replaces the weights", 1),
    (history("e", "prune", "blocks.1", unit="head", index=3), REMOVED, "removes head 3", None),
    (history("e", "clamp", "blocks.0.mlp.hook_post", index=4, value=0), EDITED,
     "holds unit 4 at 0", 0),
    (history("e", "clamp", RESID, index=4, value=0), EDITED, "holds unit 4 at 0", 1),
    (history("e", "add_module", RESID, module={"kind": "mlp"}), ADDED, "a small mlp module", 1),
    (history("e", "table", RESID, keys="k", values="v", radius=1), ADDED, "a memory table", 1),
    (history("e", "datastore", "hook_logits", keys="k", values="v", k=1, temperature=1,
             input=RESID),
     ADDED, "a datastore of next tokens", None),
    (history("e", "reft", RESID, R="r", W="w", b="b"), EDITED, "edits the state in a subspace", 1),
    (history("e", "reroute", "blocks.1.attn.hook_pattern", keys=[0]), EDITED,
     "weakens attention edges", 1),
    (gate(kind="token_match", tokens=[1]), GATE, "gate: token match", 1),
])  # fmt: skip
def test_each_operation_has_a_kind_and_words(op, kind, what, layer):
    change = describe("a:e", op, Scope())
    assert (change.kind, change.what) == (kind, what)
    if layer is not None:
        assert change.layer == layer


def test_a_reroute_of_two_layers_names_both():
    targets = ["blocks.0.attn.hook_pattern", "blocks.1.attn.hook_pattern"]
    change = describe("a:e", history("e", "reroute", *targets, keys=[0]), Scope())
    assert change.where == "blocks.0.attn.hook_pattern, blocks.1.attn.hook_pattern"


def test_a_gate_that_reads_no_hook_point_is_at_its_target():
    function = {"kind": "token_match", "tokens": [1]}
    change = describe("a:g", history("g", "gate", RESID, function=function), Scope())
    assert (change.layer, change.part, change.where) == (1, "hook_resid_post", "")


def test_a_clamp_marks_a_neuron_only_in_an_mlp():
    inside = describe("a:e", history("e", "clamp", "blocks.0.mlp.hook_post", index=4, value=0),
                      Scope())  # fmt: skip
    outside = describe("a:e", history("e", "clamp", RESID, index=4, value=0), Scope())
    assert [u.label for u in inside.units] == ["L0/N4"] and inside.box == "mlp"
    assert outside.units == () and outside.box is None


def test_a_child_that_drops_and_retunes_says_what_it_changes():
    root = patch(steer(), edit(), steer("other"))
    ops = [history("out", "drop", f"{root.id}:edit"),
           history("tune", "set", f"{root.id}:steer", params={"scale": 2.0}),
           history("sort", "order", f"{root.id}:other", f"{root.id}:steer")]  # fmt: skip
    child = patch(*ops, parents=[root])
    own, total = PatchSet([view(root), view(child)]).sections(view(child))
    assert [(c.kind, c.what) for c in own.changes] == [
        (REMOVED, "takes out an edit (edits the weights)"),
        (EDITED, "changes the settings of a steering vector"),
        (EDITED, "sets the order of 2 operations"),
    ]
    assert sorted(c.op_id for c in total.changes) == ["other", "steer"]


def test_a_parents_gate_is_shown_with_the_new_operation_that_uses_it():
    root = patch(gate("a"), gate("b"),
                 history("both", "gate", function={"kind": "and",
                                                   "gates": ["a", "b"]}))  # fmt: skip
    child = patch(steer(gate=f"{root.id}:both"), parents=[root])
    own, _ = PatchSet([view(root), view(child)]).sections(view(child))
    assert {c.op_id for c in own.changes if c.inherited} == {"a", "b", "both"}
    assert own.tally == "1 addition"  # the parent's gates are not changes
    bars = [r for r in own.diagram["rows"] if r["shape"] == "bar"]
    assert sum("already in the parent" in r["lines"] for r in bars) == 3
    # Both gates lead to the composite gate, and it leads to the vector.
    assert sorted(link["title"] for link in own.diagram["links"]) == [
        "gates both", "gates both", "gates steer"]  # fmt: skip


def test_a_parents_gate_that_two_new_operations_share_is_shown_once():
    root = patch(gate())
    uses = {"gate": f"{root.id}:when"}
    child = patch(steer("one", **uses), steer("two", **uses), parents=[root])
    own, _ = PatchSet([view(root), view(child)]).sections(view(child))
    assert [c.op_id for c in own.changes if c.inherited] == ["when"]
    assert own.tally == "2 additions"


def test_a_merge_lists_what_it_takes_out():
    a, b = patch(steer("left")), patch(steer("right"))
    merge = patch(history("out", "drop", f"{a.id}:left"), parents=[a, b])
    table = {p.id: p for p in (a, b, merge)}
    changes = total_changes(merge, table.__getitem__, Scope())
    assert [(c.op_id, c.kind, c.sources) for c in changes] == [
        ("right", ADDED, (b.id,)), ("left", REMOVED, (HERE,))]  # fmt: skip


# --- the diagram ------------------------------------------------------------------------------


def change(ref="a:e", kind=EDITED, layer=0, part="mlp.W_out", **extra):
    return Change(ref, extra.pop("type", "lowrank_add"), kind, "w", layer=layer, part=part, **extra)


def links(n, unit="neuron"):
    return tuple(SimpleNamespace(index=i, href=None) for i in range(n))


def shapes(drawing):
    return [r.get("label") or r.get("text") or r["shape"] for r in drawing["rows"]]


def test_a_long_model_folds_its_unchanged_layers():
    drawing = pd.drawing([change(layer=5), change("a:f", layer=8)], 12)
    assert shapes(drawing) == ["input tokens", "layers 0 to 4: no change", "L5", "L6", "L7", "L8",
                               "layers 9 to 11: no change", "output"]  # fmt: skip
    assert "L3" in shapes(pd.drawing([change(layer=5)], 6))  # a short model shows each layer


def test_a_change_past_the_last_known_layer_is_still_drawn():
    assert "L4" in shapes(pd.drawing([change(layer=4)], 1))


def test_each_change_goes_to_its_place_around_the_layers():
    at = lambda part, layer=None: change(part, ADDED, layer, part)  # noqa: E731
    changes = [at("hook_resid_post", 0), at("hook_tokens"), at(""), at("hook_resid_pre", 0)]
    rows = pd.drawing(changes, 1)["rows"]
    order = [r["shape"] for r in rows]
    assert order == ["end", "bar", "bar", "layer", "bar", "bar", "end"]
    assert all(a["y"] < b["y"] for a, b in zip(rows, rows[1:], strict=False))


def test_a_gate_is_drawn_before_what_it_controls_and_its_line_ends_at_its_box():
    when = change("a:g", GATE, 1, "hook_resid_post")
    gated = [when, change("a:head", layer=1, part="attn.W_O", gate="a:g"),
             *(change(ref, layer=1, gate="a:g") for ref in ("a:mlp", "a:mlp2"))]  # fmt: skip
    drawing = pd.drawing(gated, 2)
    kinds = [r["shape"] for r in drawing["rows"]]
    assert kinds == ["end", "layer", "bar", "layer", "end"]
    layer = drawing["rows"][3]
    to_head, to_mlp = drawing["links"]
    assert to_head["path"].endswith(f"V{layer['y']:g}") and to_head["title"] == "gates head"
    assert to_mlp["path"].endswith(f"H{pd.RIGHT}") and to_mlp["title"] == "gates mlp, mlp2"


def test_each_gate_has_its_own_lane_and_an_arrow_at_each_end():
    # Rows: input 0, gate g 26, gate h 60, L0 94 (middle 114), output. A row's gap is 10 px.
    gates = [change("a:g", GATE, 0, "hook_resid_pre"), change("a:h", GATE, 0, "hook_resid_pre")]
    gated = [change("a:head", part="attn.W_O", gate="a:g"), change("a:mlp", gate="a:h")]
    drawing = pd.drawing([*gates, *gated], 1)
    g, h, layer = drawing["rows"][1:4]
    head, mlp = drawing["links"]
    top, middle = layer["y"], layer["middle"]
    assert head["path"] == f"M314,{g['middle']:g}H322V{top - 5:g}H101V{top:g}"
    assert head["tip"] == f"M97,{top - 4:g}L101,{top:g}L105,{top - 4:g}"
    assert mlp["path"] == f"M314,{h['middle']:g}H330V{middle:g}H314"
    assert mlp["tip"] == f"M318,{middle - 4:g}L314,{middle:g}L318,{middle + 4:g}"


def test_gates_that_name_each_other_do_not_stop_the_drawing():
    a = change("a:a", GATE, 0, "x", children=("a:b",))
    b = change("a:b", GATE, 0, "x", children=("a:a",))
    assert len([r for r in pd.drawing([a, b], 1)["rows"] if r["shape"] == "bar"]) == 2


def box_of(*changes, heads=8, part="mlp"):
    (layer,) = (r for r in pd.drawing(changes, 1, heads)["rows"] if r["shape"] == "layer")
    return next(b for b in layer["boxes"] if b["part"] == part)


def test_a_box_marks_the_changed_heads_and_neurons():
    head = change(part="attn.W_O", units=links(8)[3:4], unit="head", total=8)
    box = box_of(head, part="attn")
    assert [m["kind"] for m in box["marks"]] == [None] * 3 + [EDITED] + [None] * 4
    assert box["lines"] == ["± 1 of 8 heads"] and box["kind"] == EDITED
    assert box_of(head, heads=0, part="attn")["marks"] == []  # not known
    assert box_of(head, heads=64, part="attn")["marks"] == []  # too narrow to draw
    assert {m["width"] for m in box["marks"]} == {12}  # a wide cell is a square
    narrow = box_of(head, heads=16, part="attn")["marks"]
    assert (narrow[3]["x"], narrow[3]["width"], narrow[3]["label"]) == (30.9, 5.6, "head 3")
    neurons = change(units=links(3), unit="neuron", total=2048)
    box = box_of(neurons)
    assert [(m["x"], m["width"]) for m in box["marks"]] == [(8.0, 3.0), (8.1, 3.0), (8.1, 3.0)]
    assert len(box["marks"]) == 3 and box["lines"] == ["± 3 of 2,048 neurons"]
    space = pd.BOX - pd.INSET
    assert all(pd.INSET <= m["x"] <= space for m in box["marks"])
    many = change(units=links(1234), unit="neuron", total=65536)
    assert box_of(many)["lines"] == ["± 1,234 neurons"]  # the total does not fit


def test_a_box_says_what_is_removed_and_what_is_only_taken_out():
    prune = change(kind=REMOVED, type="prune", units=links(3)[2:], unit="neuron")
    box = box_of(prune)
    assert box["lines"] == ["× neuron 2"] and box["kind"] == REMOVED and box["marks"] == []
    dropped = change(kind=REMOVED)
    assert box_of(dropped)["lines"] == ["× edit taken out"]
    assert box_of(dropped, change("a:f", REMOVED))["lines"] == ["× 2 edits taken out"]
    mixed = box_of(dropped, change("a:f", unresolved=True))
    assert mixed["kind"] == EDITED and f"± {UNRESOLVED}" in mixed["lines"]
    assert box_of(change())["lines"] == ["± 1 change"]
    assert box_of(change(), change("a:f"))["lines"] == ["± 2 changes"]


def test_a_box_names_the_parent_of_a_merged_edit():
    edits = [change(sources=("p1",)), change("a:f", sources=(HERE,))]
    (layer,) = (r for r in pd.drawing(edits, 1, 8, {"p1": "parent A"})["rows"]
                if r["shape"] == "layer")  # fmt: skip
    lines = layer["boxes"][1]["lines"]
    assert lines == ["± 1 change", "from parent A", "± 1 change", "from this merge"]


def test_a_long_line_is_cut():
    bar = pd.drawing([change(kind=ADDED, part="x", where="t" * 90)], 1)["rows"][2]
    assert bar["lines"][1] == "t" * 40 + "…" and "t" * 90 in bar["title"]
