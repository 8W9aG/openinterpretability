"""The results and figures of papers/explanation-guided-fixes, from small made-up rows (#7007)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))

import figures_explanation_fixes as fx  # noqa: E402
import fix_paper_results as fr  # noqa: E402


def _summary() -> dict:
    """A plan summary with one chosen setting, one knee and one control."""
    points = [("C-r1-mu1", 0.9, 0.03, False), ("F-full", 0.37, 0.001, False),
              ("B-r4-gated", 0.88, 0.04, False), ("D-r1-mu1", 0.84, 0.04, True),
              ("E", 0.2, 0.04, False), ("F-alpha-r1", 0.0, 22.0, False)]  # fmt: skip
    return {"points": [{"name": n, "generality": g, "interference": i, "control": c}
                       for n, g, i, c in points],
            "frontier": ["F-full", "C-r1-mu1"], "knee": "F-full", "floor": 0.8,
            "chosen": "C-r1-mu1"}  # fmt: skip


def _report(changed: list[bool], random: list[bool]) -> list[dict]:
    """The rows of an interference report with one unit for each pair of flips."""
    rows = [{"table": "summary", "verdict": "interference", "routes": 7,
             "routes_broken": ["r1", "r2"], "footprint": 12, "poles_tested": len(changed),
             "token_kl": {"changed": 0.03, "floor:random": 0.04}}]  # fmt: skip
    for i, (c, r) in enumerate(zip(changed, random, strict=True)):
        rows.append(
            {
                "table": "unit",
                "slug": f"u{i}",
                "pearson": None if i == 0 else 0.9,
                "flips": {"changed": c, "floor:random": r},
                "counts": c and not r,
            }
        )
    rows += [
        {
            "table": "route",
            "prompt": "A week has seven days and a year has twelve",
            "flips": {"changed": True, "floor:random": False},
            "counts": True,
        },
        {"table": "route", "prompt": "The capital of France is", "flips": None, "counts": True},
        {"table": "route", "prompt": "The sun rises in the", "counts": False},
    ]
    return rows


def _rows() -> list[dict]:
    """The paper's results: settings, two reports and their traffic rows."""
    plan = [{"setting": p["name"], "generality": p["generality"],
             "interference": p["interference"]} for p in _summary()["points"]]  # fmt: skip
    rows = fr.setting_rows(_summary(), plan)
    for name, flips, random in (
        ("C-r1-f0-s0-mu1", [True, True, False], [True, True, True]),
        ("A-r1-f0-s0-mu1", [True, True, True], [False, True, False]),
    ):
        rep = fr.report_row(name, _report(flips, random))
        rows += [rep, {"table": "traffic", "draft": name, "predicted": 10.0 * len(rows),
                       "change_norm": 1.0, "flipped": rep["flipped"]}]  # fmt: skip
    return rows


def test_setting_rows_mark_the_frontier_the_knee_and_the_choice():
    rows = {r["setting"]: r for r in _rows() if r["table"] == "setting"}
    assert rows["C-r1-mu1"]["chosen"] and rows["C-r1-mu1"]["frontier"]
    assert rows["F-full"]["knee"] and not rows["F-full"]["chosen"]
    assert not rows["D-r1-mu1"]["frontier"] and rows["D-r1-mu1"]["control"]
    assert rows["E"]["fits"] == 1 and rows["E"]["low"] == rows["E"]["high"] == 0.2


def test_report_row_counts_flips_routes_and_skips_a_missing_reading():
    row = fr.report_row("C", _report([True, True, False], [True, False, False]))
    assert (row["flipped"], row["flipped_random"], row["counted"]) == (2, 1, 1)
    assert row["mean_drift"] == pytest.approx(0.1)  # the unit with no reading is left out
    assert (row["routes"], row["routes_broken"], row["routes_broken_names"]) == (7, 2, ["r1", "r2"])
    assert (row["answer_routes"], row["answer_routes_changed"],
            row["answer_routes_random"]) == (1, 1, 0)  # fmt: skip
    assert (row["token_kl"], row["token_kl_random"], row["poles"]) == (0.03, 0.04, 3)
    assert row["routes_broken_other"] == ["The capital of France is"]  # not the copy prompt


def test_predicted_sums_traffic_times_norm_over_heads_and_neurons():
    sites = fr.site_traffic([
        {"table": "site", "kind": "head", "layer": 1, "start": 0, "stop": 2, "traffic": 2.0},
        {"table": "site", "kind": "mlp", "layer": 0, "start": 0, "stop": 1, "traffic": 1.0},
        {"table": "metadata"},
    ])  # fmt: skip
    head = torch.zeros(3, 2)
    head[0, 0], head[0, 1] = 3.0, 4.0
    neuron = torch.ones(4, 1)
    score, size = fr.predicted([("blocks.1.attn.W_O", head), ("blocks.0.mlp.W_out", neuron)],
                               sites)  # fmt: skip
    assert (score, size) == (2.0 * 5.0 + 1.0 * 2.0, 7.0)


def test_predicted_refuses_a_target_with_no_traffic():
    with pytest.raises(ValueError, match="no traffic"):
        fr.predicted([("blocks.0.attn.W_Q", torch.zeros(1, 1))], {})


def test_correlations_rank_each_predictor_against_each_outcome():
    rows = fr.correlations([{"predicted": p, "change_norm": p, "token_kl": -p, "flipped": f,
                             "counted": 3} for p, f in ((1.0, 2), (2.0, 4), (3.0, 6))])  # fmt: skip
    rho = {(r["predictor"], r["outcome"]): r["rho"] for r in rows}
    assert rho[("predicted", "flipped")] == 1.0 and rho[("token_kl", "flipped")] == -1.0
    assert rho[("predicted", "counted")] is None  # a constant outcome has no rank order
    p = {(r["predictor"], r["outcome"]): r["p"] for r in rows}
    assert p[("predicted", "flipped")] == pytest.approx(1 / 3)
    assert p[("predicted", "counted")] is None
    assert {r["reports"] for r in rows} == {3}


def test_read_jsonl_skips_blank_lines(tmp_path):
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\n{"b": 2}\n')
    assert fr.read_jsonl(path) == [{"a": 1}, {"b": 2}]


@pytest.mark.parametrize(("setting", "group"), [
    ("E", "edit"), ("F-alpha-r1", "edit"), ("G", "edit"), ("H", "edit"),
    ("F-full+G", "stack"), ("A-r1-mu1", "guided"), ("B-r4-gated", "guided"),
    ("D-r1-mu1", "null"), ("P-r4-mu1", "null"), ("layer3-mu1", "free"),
    ("C-r1-mu1", "free"), ("I-gated", "free"), ("J-mu1", "free"),
    ("F-full+heads-all-r1-mu1", "stack"), ("heads-all-r1-f0-s0-mu1-on-F-full-stack", "stack"),
])  # fmt: skip
def test_group_sorts_each_setting_by_how_its_site_was_chosen(setting, group):
    assert fx.group(setting) == group


def test_label_names_the_site_and_rank():
    assert fx.label("C-r1-f0-s0-mu1") == "every MLP (C), rank 1"
    assert fx.label("F-rfull-f0-s0-mu1") == "closed-form edit (F)"
    assert fx.label("heads-all-r1-f0-s0-mu1-on-F-full-stack") == "MEMIT + random heads, rank 1"


def test_build_draws_three_figures_with_the_chosen_fix_and_the_counts():
    figs = {name: fig.render() for name, fig in fx.build(_rows()).items()}
    assert set(figs) == {"frontier.svg", "reports.svg", "traffic.svg"}
    assert "chosen: C-r1-mu1" in figs["frontier.svg"]
    assert "A fix at every MLP (C) beats every fix" in figs["frontier.svg"]
    assert "front" in figs["frontier.svg"]  # the frontier's reveal
    assert "1 of 2 fixes flip more" in figs["reports.svg"]  # A: 3 against 1; C: 2 against 3
    assert "sites, by 2 of them" in figs["reports.svg"]
    assert "every MLP (C), rank 1: predicted" in figs["traffic.svg"]


def test_traffic_titles_the_rank_correlation_or_its_absence():
    assert "a Spearman correlation of 1.00" in fx.traffic(_rows()).render()
    flat = [dict(r, predicted=1.0) if r["table"] == "traffic" else r for r in _rows()]
    assert "prediction against the fixes" in fx.traffic(flat).render()


@pytest.mark.parametrize(("flips", "by"), [
    ([([True], [False]), ([True, True, True], [False, False, False])], "by 1 to 3 of them"),
    ([([False], [True])], "by none"),
])  # fmt: skip
def test_reports_title_gives_the_range_of_the_excess(flips, by):
    rows = [
        fr.report_row(f"C-r1-f0-s{i}-mu1", _report([False, *c], [False, *r]))
        for i, (c, r) in enumerate(flips)
    ]  # the first unit has no reading
    assert by in fx.reports(rows).render()


def test_log_clips_to_the_axis():
    assert fx._log(0.0) == fx.LOG_LOW
    assert fx._log(1e6) == fx.LOG_HIGH
    assert fx._log(0.01) == pytest.approx(-2.0)


def test_frontier_titles_a_guided_fix_that_no_fix_beats():
    rows = [dict(r, interference=0.001) if r.get("setting") == "B-r4-gated" else r
            for r in _rows()]  # fmt: skip
    assert "No fix beats the best fix" in fx.frontier(rows).render()


def test_frontier_titles_a_stack_beater_when_chosen_trades_off_generality():
    rows = _rows()
    for r in rows:
        if r.get("setting") == "C-r1-mu1":
            r["chosen"] = False
            r["setting"] = "F-full+mlp-early-r1-mu1"
            r["interference"] = 0.012
    rows.append(
        {
            "table": "setting",
            "setting": "F-full+heads-all-r1-mu1",
            "generality": 0.84,
            "interference": 0.011,
            "control": False,
            "low": 0.84,
            "high": 0.84,
            "fits": 1,
            "frontier": True,
            "knee": False,
            "chosen": True,
        }
    )
    svg = fx.frontier(rows).render()
    assert "MEMIT + early MLPs beats every fix" in svg
    assert "chosen: F-full+heads-all-r1-mu1" in svg


def test_frontier_marks_stacks_as_diamonds_and_names_the_knee():
    rows = _rows()
    rows.append({"table": "setting", "setting": "F-full+H", "generality": 0.4,
                 "interference": 0.002, "control": False, "low": 0.4, "high": 0.4, "fits": 2,
                 "frontier": True, "knee": False, "chosen": False})  # fmt: skip
    svg = fx.frontier(rows).render()
    assert "two-arm stack: MEMIT (F-full) + a later arm" in svg
    assert "knee: F-full" in svg and svg.count("open sc2") == 2  # the stack and its legend mark


def _transfer(arms=("patch", "null")) -> list[dict]:
    """Transfer rows for each arm, group and side, with made-up shares."""
    return [{"table": "transfer", "arm": a, "group": g, "side": s, "share": share,
             "lo": share - 0.05, "hi": share + 0.05}
            for a in arms for g, _ in fx.TRANSFER_GROUPS
            for s, share in (("failure", 0.6 if a == "patch" else 0.01),
                             ("keep", 0.9))]  # fmt: skip


def test_build_adds_the_transfer_figure_only_with_transfer_rows():
    figs = {name: fig.render() for name, fig in fx.build(_rows() + _transfer()).items()}
    assert "transfer.svg" in figs
    svg = figs["transfer.svg"]
    assert "fixes 60% of new subjects with a family unit, and 60% with a new unit" in svg
    assert "the fixed patch" in svg and "matched random change" in svg
    assert "the widened refit" not in svg  # no refit rows, so no refit key
    rows = [
        r
        for r in _transfer(("patch", "null", "refit"))
        if not (r["arm"] == "refit" and r["group"] == "new_first")
    ]  # the refit fitted it
    refit = fx.transfer(rows).render()
    assert "the widened refit" in refit
    # A mark and an interval line on each of 6 rows, and a key.
    assert refit.count("<path") == svg.count("<path") + 2 * 6 + 1


def _addition() -> list[dict]:
    """Addition rows for each part and split, with made-up shares."""
    return [{"table": "addition", "part": p, "split": s, "share": 0.4 if s == "heldout" else 0.9,
             "lo": 0.3, "hi": 1.0, "n": 100}
            for p, _, _, _ in fx.ADDITION_PARTS for s in ("train", "heldout")]  # fmt: skip


def test_build_adds_the_addition_figure_only_with_addition_rows():
    assert "addition.svg" not in fx.build(_rows())
    svg = fx.build(_rows() + _addition())["addition.svg"].render()
    assert "the whole patch gets 40% right, because the read adapter reads 40%" in svg
    assert "16 train phrasings" in svg and "8 held-out phrasings" in svg
    for _, _, _, name in fx.ADDITION_PARTS:
        assert name in svg
    partial = [r for r in _addition() if not (r["part"] == "base" and r["split"] == "train")]
    # Without the base model's train row, its mark and its interval line are gone.
    assert fx.addition(partial).render().count("<path") == svg.count("<path") - 2
