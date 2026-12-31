"""``scripts/below_the_line.py``: VERIFIED explanations below the 0.25 × max line (#5135)."""

import importlib.util
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from openinterpretability.builder.archive.wiki import archive_record
from openinterpretability.core.analysis.explanation import ExplanationScores, ScoredWindow
from openinterpretability.core.schemas import NeuronIdentifier

_SPEC = importlib.util.spec_from_file_location(
    "below_the_line", Path(__file__).parents[1] / "scripts" / "below_the_line.py"
)
bl = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(bl)


def _window(peak, judged, label=False, similarity=None, first=0.0):
    # Position 0 holds ``first``, which the peak leaves out.
    return ScoredWindow(text="t", tokens=["a", "b", "c"], activations=[first, peak, 0.0],
                        label=label, judged=judged, similarity=similarity)  # fmt: skip


def _pole(record, neuron, windows, status="VERIFIED", top=10.0, model="Qwen/Qwen2.5-0.5B",
          judge="external/deepseek-v4"):  # fmt: skip
    ident = NeuronIdentifier(model_name=model, layer=3, neuron_idx=neuron, pole="positive")
    scores = ExplanationScores(
        slug=ident.slug, explanation="x", threshold=0.25 * top, window_tokens=32, quantiles=5,
        quantile_edges=[1.0, 2.0, 3.0, 4.0], seed=3, corpus="c", candidate_windows=100,
        active_windows=25, judge_model=judge, detection_windows=windows,
    )  # fmt: skip
    sub = record.submission.model_copy(update={"identifier": ident, "max_activation": top})
    verdict = record.verdict.model_copy(update={"status": status, "explanation_scores": scores})
    return record.model_copy(update={"submission": sub, "verdict": verdict})


def _row(windows):
    """A pole row from (band, judged) pairs, for the summaries."""
    fractions = {"null": 0.01, "weak": 0.1, "active": 0.5}
    return {
        "slug": "s", "model": "m", "judge": "j",
        "windows": [{"band": b, "fraction": fractions[b], "judged": j, "similarity": None}
                    for b, j in windows],
    }  # fmt: skip


def test_band_splits_inactive_windows_at_the_weak_edge():
    assert bl.band(0.49, 10.0, False) == "null"
    assert bl.band(0.5, 10.0, False) == "weak"  # 0.05 × max is weak
    assert bl.band(0.0, 10.0, True) == "active"  # the record's label decides active


@pytest.mark.parametrize(
    ("fraction", "index"),
    [
        (-0.1, 0),
        (0.0, 0),
        (0.024, 0),
        (0.025, 1),
        (0.05, 2),
        (0.249, 5),
        (0.25, 6),
        (0.9, 9),
        (3.0, 9),
    ],
)
def test_fine_bin_finds_the_bin_of_a_fraction(fraction, index):
    assert bl.fine_bin(fraction) == index


def test_lift_is_the_share_of_the_active_lift_that_holds():
    assert bl.lift(0.3, 0.2, 0.6) == pytest.approx(0.25)
    assert bl.lift(0.3, 0.2, 0.2) is None and bl.lift(0.3, 0.4, 0.2) is None


def test_auroc_counts_ties_as_one_half():
    assert bl.auroc([3.0, 2.0], [1.0, 0.0]) == 1.0
    assert bl.auroc([0.0], [1.0]) == 0.0
    assert bl.auroc([1.0, 1.0], [1.0]) == 0.5
    assert bl.auroc([1.0, 0.0], [0.0, 0.0]) == 0.75
    assert bl.auroc([], [1.0]) is None and bl.auroc([1.0], []) is None


def test_pole_row_puts_each_judged_window_in_a_band(record):
    windows = [
        _window(0.2, True, first=9.0),  # the peak skips position 0: null
        _window(1.0, False, similarity=0.4),
        _window(6.0, True, label=True),
        _window(1.0, None),  # not judged: left out
    ]
    row = bl.pole_row(_pole(record, 1, windows))
    assert row["slug"] == "Qwen--Qwen2.5-0.5B/L3/N1-positive" and row["judge"] == "deepseek"
    assert row["line"] == 0.25
    assert row["windows"] == [
        {"band": "null", "fraction": 0.02, "judged": True, "similarity": None},
        {"band": "weak", "fraction": 0.1, "judged": False, "similarity": 0.4},
        {"band": "active", "fraction": 0.6, "judged": True, "similarity": None},
    ]


def test_pole_row_needs_judged_windows_and_a_maximum(record):
    assert bl.pole_row(_pole(record, 1, [])) is None
    assert bl.pole_row(_pole(record, 1, [_window(1.0, None)])) is None
    flat = _pole(record, 1, [_window(1.0, True)])
    flat = flat.model_copy(
        update={"submission": flat.submission.model_copy(update={"max_activation": 0.0})}
    )
    assert bl.pole_row(flat) is None
    no_scores = record.model_copy(
        update={"verdict": record.verdict.model_copy(update={"explanation_scores": None})}
    )
    assert bl.pole_row(no_scores) is None


def test_paired_compares_bands_within_each_pole():
    rows = [
        # flags weak and active, not null
        _row([("null", False), ("weak", True), ("active", True)]),
        # flags all: no difference within the pole
        _row([("null", True), ("weak", True), ("active", True)]),
        # no null window: left out
        _row([("weak", True), ("active", True)]),
    ]
    got = bl.paired(rows, permutations=50)
    assert got["poles"] == 2 and got["difference"] == 0.5
    assert got["poles_all_bands"] == 2
    assert got["weak_minus_null"] == 0.5 and got["active_minus_null"] == 0.5 and got["lift"] == 1.0
    assert got["weak_interval"] == [0.0, 1.0] and got["active_interval"] == [0.0, 1.0]
    assert 0.0 <= got["null_mean"] <= got["null_975"] and 0 < got["p"] <= 1
    assert bl.paired([_row([("weak", True)])]) == {"poles": 0, "difference": None}


def test_paired_has_no_lift_without_active_windows():
    got = bl.paired([_row([("null", False), ("weak", True)])], permutations=10)
    assert got["poles"] == 1 and got["poles_all_bands"] == 0 and "lift" not in got


def test_the_permutation_null_finds_no_effect_in_answers_that_ignore_the_band():
    rows = [_row([("null", True), ("null", False), ("weak", True), ("weak", False)])] * 20
    got = bl.paired(rows, permutations=200)
    assert got["difference"] == 0.0 and got["p"] > 0.05
    strong = [_row([("null", False)] * 3 + [("weak", True)] * 3)] * 20
    assert bl.paired(strong, permutations=200)["p"] < 0.01


def test_curve_rows_give_each_bin_its_rate_over_the_pole_null():
    rows = [_row([("null", False), ("null", False), ("weak", True), ("active", True)]),
            _row([("weak", False)])]  # fmt: skip
    curve = {r["low"]: r for r in bl.curve_rows(rows)}
    assert set(curve) == {0.0, 0.1, 0.5}  # bins with no window have no row
    assert curve[0.0]["windows"] == 2 and curve[0.0]["pooled"] == 0.0
    assert curve[0.0]["over_null"] == 0.0
    weak = curve[0.1]
    assert weak["high"] == 0.15 and weak["poles"] == 2 and weak["pooled"] == 0.5
    assert weak["mean"] == 0.5 and weak["over_null"] == 1.0  # the second pole has no null
    assert curve[0.5]["high"] == 0.75


def test_the_last_curve_bin_is_open():
    row = _row([("active", True)])
    row["windows"][0]["fraction"] = 2.0
    (last,) = bl.curve_rows([row])
    assert last["low"] == 0.75 and last["high"] is None and last["over_null_interval"] is None


def test_compact_keeps_counts_in_place_of_windows():
    row = _row([("null", False), ("weak", True), ("weak", False), ("active", True)])
    got = bl.compact(row)
    assert "windows" not in got and got["slug"] == "s"
    assert got["null"] == [1, 0] and got["weak"] == [2, 1] and got["active"] == [1, 1]
    assert got["bins"] == [[0, 1, 0], [3, 2, 1], [8, 1, 1]]


def test_group_rows_give_band_rates_and_within_pole_aurocs():
    a = _row([("null", False), ("weak", True), ("active", True)])
    for w, s in zip(a["windows"], (0.1, 0.5, 0.9), strict=True):
        w["similarity"] = s
    b = _row([("weak", False), ("active", True)])  # no null: no AUROC
    got = bl.group_row([a, b], "all", "all")
    assert got["poles"] == 2
    assert got["null"] == {"windows": 1, "poles": 1, "pooled": 0.0, "mean": 0.0,
                           "interval": [0.0, 0.0]}  # fmt: skip
    assert got["weak"]["windows"] == 2 and got["weak"]["mean"] == 0.5
    assert got["auroc_judge_weak"]["poles"] == 1 and got["auroc_judge_weak"]["mean"] == 1.0
    assert got["auroc_embedding_active"]["mean"] == 1.0
    assert got["paired"]["poles"] == 1
    empty = bl.group_row([b], "all", "all")
    assert empty["null"]["interval"] is None and empty["auroc_judge_weak"]["interval"] is None


def test_summary_rows_group_by_model_and_judge():
    a, b = _row([("null", False), ("weak", True)]), _row([("weak", True)])
    b["model"], b["judge"] = "n", "k"
    summary = bl.summary_rows([a, b], others=3)
    assert summary[0] == {"table": "count", "poles": 2, "windows": 3, "other_units_left_out": 3,
                          "weak": 0.05}  # fmt: skip
    groups = [(r["by"], r["group"]) for r in summary if r["table"] == "bands"]
    assert groups == [("all", "all"), ("model", "m"), ("model", "n"), ("judge", "j"),
                      ("judge", "k")]  # fmt: skip


def test_main_reads_the_standing_verified_neuron_poles(record, tmp_path):
    wiki = tmp_path / "wiki"
    windows = [_window(0.1, False), _window(1.0, True), _window(6.0, True, label=True)]
    archive_record(_pole(record, 1, windows), wiki)
    archive_record(_pole(record, 2, windows, status="REJECTED"), wiki)
    archive_record(_pole(record, 3, []), wiki)  # VERIFIED, but no windows
    out = tmp_path / "below.jsonl"
    result = CliRunner().invoke(bl.main, ["--wiki-dir", str(wiki), "--out", str(out)])
    assert result.exit_code == 0, result.output
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows[0]["poles"] == 1 and rows[0]["windows"] == 3
    (pole,) = [r for r in rows if r["table"] == "pole"]
    assert pole["slug"].endswith("N1-positive") and pole["weak"] == [1, 1]
    assert "1 pole rows" in result.output


def test_main_exits_when_no_record_has_windows(record, tmp_path):
    wiki = tmp_path / "wiki"
    archive_record(_pole(record, 2, [], status="VERIFIED"), wiki)
    out = tmp_path / "o.jsonl"
    result = CliRunner().invoke(bl.main, ["--wiki-dir", str(wiki), "--out", str(out)])
    assert result.exit_code != 0 and not out.exists()
