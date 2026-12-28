"""The MEMIT tables and the new figures of papers/rome-sequence (#15703)."""

import json
import sys
from pathlib import Path

from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import figures_memit_sequence as fm  # noqa: E402
import figures_rome_sequence as fr  # noqa: E402
import memit_stats as mst  # noqa: E402
from rome_sequence_stats import SPARSE  # noqa: E402

POLES = 12


def _run(editor, layer, order, lost, null_lost):
    """A run whose sequences lose ``lost(n)`` and ``null_lost(n)`` of 12 poles above."""
    first = max(layer - 2, 0)
    rows = [{"table": "base", "slug": f"p{i}", "readings": {"specificity": 0.8 + i / 100,
             "sensitivity": 1.0}} for i in range(POLES)]  # fmt: skip
    rows += [{"table": "fact", "index": i, "resid_norms": [1.0 + (i >= 80)] * 3,
              "layer_norms": [2.0] * 3} for i in reversed(range(100))]  # fmt: skip
    for kind, gone in ((editor, lost), ("random", null_lost)):
        for n in SPARSE:
            keeps = [i >= gone(n) for i in range(POLES)]
            extra = {"layers": list(range(first, layer + 1))} if editor == "memit" else {}
            rows.append({"table": "checkpoint", "condition": kind, "edits": n,
                         "edit_layer": layer, "order_seed": order, "keeps_above": sum(keeps),
                         "poles_above": POLES, "distance": n / 10, "loss": 3.0 + n,
                         "retention": 0.5, **extra})  # fmt: skip
            for i, keep in enumerate(keeps):
                rows.append({"table": "pole", "condition": kind, "edits": n, "layer": layer + 1,
                             "slug": f"p{i}", "base_passes": True, "keeps": keep,
                             "changed": {"specificity": 0.9 if keep else 0.5 - i / 100,
                                         "sensitivity": 1.0}})  # fmt: skip
            rows.append({"table": "pole", "condition": kind, "edits": n, "layer": layer,
                         "slug": "in", "base_passes": True, "keeps": n < 50,
                         "changed": {"specificity": 0.5, "sensitivity": 1.0}})  # fmt: skip
            rows.append({"table": "pole", "condition": kind, "edits": n, "layer": first,
                         "slug": "low", "base_passes": True, "keeps": True})  # fmt: skip
    return rows


def _none(n):
    return 0


def _runs():
    out = []
    for layer in (2, 3):
        for order in (1, 2, 3):
            out.append(_run("rome", layer, order, lambda n: 8 if n >= 5 else 0, _none))
            out.append(_run("memit", layer, order, lambda n: 11 if n >= 50 else 0,
                            lambda n: 7 if n >= 20 else 0))  # fmt: skip
    return out


def test_means_and_tests_compare_memit_with_rome_and_its_null():
    runs = _runs()
    memit, rome = mst.by_order(runs, "memit", 2), mst.by_order(runs, "rome", 2)
    assert sorted(memit) == sorted(rome) == [1, 2, 3]
    row = {r["edits"]: r for r in mst.means(memit, rome, 2)}
    assert (row[30]["memit_keeps"], row[30]["random_keeps"], row[30]["rome_keeps"]) == (12, 5, 4)
    assert row[30]["memit_loss"] == 33 and row[30]["rome_retention"] == 0.5
    got = {r["edits"]: r for r in mst.tests(memit, rome, 2)}
    assert 0 not in got and got[5]["more_than_rome"] == 3 and got[5]["more_than_random"] == 0
    assert got[20]["more_than_random"] == 3 and got[20]["orders"] == 3
    assert got[50]["fewer_than_rome"] == 0  # 3 discordant poles are too few for 0.05


def test_the_largest_drop_names_its_step():
    run = _run("memit", 2, 1, lambda n: {30: 2}.get(n, 9 if n >= 50 else 0), _none)
    got = mst.drop(run, "memit")
    assert (got["from"], got["to"], got["share"]) == (30, 50, round(7 / 12, 4))


def test_layers_and_within_read_the_edited_range():
    memit = mst.by_order(_runs(), "memit", 3)
    rows = mst.layer_growth(memit, 3)
    assert [r["layer"] for r in rows] == [1, 2, 3]
    assert (rows[0]["resid_norms_first"], rows[0]["resid_norms_last"]) == (1, 2)
    inside = {r["edits"]: r for r in mst.within(memit, 3)}
    assert (inside[30]["keeps"], inside[50]["keeps"], inside[50]["of"]) == (1, 0, 1)
    assert inside[100]["below_keeps"] == inside[100]["below_of"] == 1


def test_main_skips_a_range_with_no_memit(tmp_path):
    paths = []
    for i, run in enumerate(r for r in _runs() if r[-1]["layer"] == 0):  # last layer 2
        paths.append(tmp_path / f"{i}.jsonl")
        paths[-1].write_text("".join(json.dumps(r) + "\n" for r in run))
    got = CliRunner().invoke(mst.main, [str(p) for p in paths])
    assert got.exit_code == 0, got.output
    rows = [json.loads(line) for line in got.output.splitlines()]
    assert {r["table"] for r in rows} == {"mean", "tests", "rate", "drop", "layers", "within"}
    assert all(r.get("last_layer", 2) == 2 for r in rows)


def test_the_memit_figure_gives_each_editor_with_each_cap():
    runs = _runs()
    for run in runs:  # MEMIT's runs name its own cap
        for r in run:
            if "layers" in r:
                r["cap"] = "hidden"
    fig = fm.memit([*runs, _run("alphaedit", 2, 1, _none, _none)], ["Title"])
    assert "MEMIT, with its own cap, to layer 2: 12.0 of 12 at 13 edits" in fig.alt
    assert "ROME, with its own cap, to layer 3: 4.0 of 12 at 13 edits" in fig.alt
    assert "MEMIT's cap, to layer" not in fig.alt  # no run of that kind, so no curve
    assert "last edited layer 3" in fig.render()


def test_the_returns_figure_gives_each_group_a_row():
    runs = [_run("rome", 2, o, lambda n: 6 if n in (5, 13) else (3 if n >= 8 else 0), _none)
            for o in (1, 2)]  # fmt: skip
    svg = fm.back(runs)
    assert "ROME, layer 2" in svg.render() and "MEMIT" not in svg.render()
    assert svg.alt.startswith("Over 2 sequences")


def test_the_returns_figure_leaves_out_a_sequence_with_no_pair():
    paired = _run("rome", 2, 1, lambda n: 6 if n in (5, 13) else (3 if n >= 8 else 0), _none)
    unpaired = _run("rome", 2, 2, _none, _none)  # nothing fails, so nothing returns
    fig = fm.back([paired, unpaired])
    assert fig.alt.startswith("Over 1 sequences")


def test_the_growth_figure_gives_each_arms_growth():
    rows = [{"table": "growth", "arm": arm, "order_seed": o, "index": i, "clamped": True,
             "hit": True, "key_gain": 1.0, "resid_norm": v, "edit_norm": v, "out_norm": 1.0}
            for o in (1, 2) for arm in ("sequence", "alone", "fixed") for i in range(10)
            for v in [6.0 if arm == "sequence" and i >= 5 else 2.0]]  # fmt: skip
    fig = fm.grow(rows)
    assert "3.00 times for ROME's cap" in fig.alt and "1.00 times for each fact alone" in fig.alt


def test_the_rates_figure_leaves_memit_out(monkeypatch):
    seen = []
    across = fr.across
    monkeypatch.setattr(fr, "across", lambda rows: seen.extend(rows) or across(rows))
    assert "MEMIT" not in fr.rates(_runs()).render()
    assert seen and {r["editor"] for r in seen} == {"rome"}


def test_held_figure_splits_one_layer_from_three():
    runs = _runs()
    for scale, loss in ((1, 3), (0.5, 1)):
        for layers in ([2], [0, 1, 2]):
            run = _run("memit", 2, 1, lambda n, count=loss: count if n else 0, _none)
            for row in run:
                if row["table"] == "checkpoint":
                    row.update(layers=layers, hold_scale=scale)
            runs.append(run)
    fig = fm.held_caps(runs)
    assert "ROME, held: 9.0 after 100 edits" in fig.alt
    assert "MEMIT, half held: 11.0 after 100 edits" in fig.alt
    assert "moving" in fig.render()
