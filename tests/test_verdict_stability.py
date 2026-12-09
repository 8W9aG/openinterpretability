"""Same-reviewer agreement and the variance split (scripts/verdict_stability.py)."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

_SCRIPTS = Path(__file__).parents[1] / "scripts"
sys.path.insert(0, str(_SCRIPTS))
_SPEC = importlib.util.spec_from_file_location(
    "verdict_stability", _SCRIPTS / "verdict_stability.py"
)
vs = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(vs)


def test_pairwise_and_fleiss():
    assert vs.pairwise([["a", "a", "a"], ["a", "b", "b"]]) == pytest.approx(4 / 6)
    assert vs.fleiss([["a", "a", "a"], ["b", "b", "b"]]) == pytest.approx(1.0)
    assert vs.fleiss([["a", "b"], ["b", "a"]]) == pytest.approx(-1.0)


def _arm(ba, outcome="VERIFIED", spec=True):
    return {"balanced_accuracy": ba, "outcome": outcome, "gates": {"specificity": spec, "x": True}}


def test_noisy_repeats_show_as_same_reviewer_noise():
    # Three submissions at 0.6, 0.8, 1.0. The Sonnet repeats scatter ±0.05; the other
    # reviewers agree with Sonnet's first review, so no reviewer or interaction effect.
    rows = []
    for base in (0.6, 0.8, 1.0):
        row = {
            "sonnet": _arm(base),
            "sonnet2": _arm(base + 0.05, spec=False),
            "sonnet3": _arm(base - 0.05),
        }
        row |= {"opus": _arm(base), "haiku": _arm(base)}
        rows.append(row)
    v = vs.variance(rows)
    assert v["same_reviewer_noise"] == pytest.approx(0.0025)
    assert v["reviewer"] == pytest.approx(0, abs=1e-12) and v["interaction"] == pytest.approx(
        0, abs=1e-12
    )
    assert v["submission"] == pytest.approx(0.04)
    a = vs.agreement(rows)
    assert a["verified_pairwise"] == 1.0 and a["gate_flip_rate"]["specificity"] == pytest.approx(
        2 / 3
    )
    assert a["gate_flip_rate"]["x"] == 0


def _review(ba, verified=True):
    # One stored review, with the fields that the per-model report reads.
    return _arm(ba, "VERIFIED" if verified else "REJECTED") | {"specificity": ba, "sensitivity": ba}


def _model_rows(offsets=(0.0, 0.05, -0.05), flip=True):
    # Six submissions. Each Opus and Haiku review is off its submission's value by its offset.
    rows = []
    for i in range(6):
        base = 0.5 + 0.05 * i
        row = {"sonnet": _review(base)}
        for arms in vs.MODEL_REPEATS.values():
            row |= {a: _review(base + o) for a, o in zip(arms, offsets, strict=True)}
        if flip and i < 3:
            row["opus3"] = _review(row["opus3"]["balanced_accuracy"], verified=False)
        rows.append(row)
    return rows


def test_model_report_gives_each_models_own_flips_and_noise(monkeypatch):
    monkeypatch.setattr(vs, "BOOTSTRAP", 400)
    rows = _model_rows()
    opus = vs.model_report(rows, vs.MODEL_REPEATS["opus"])
    # Three of six submissions have one review that differs: two of their three pairs flip.
    assert opus["flip_rate"] == pytest.approx(1 / 3)
    low, high = opus["flip_rate_ci"]
    assert 0 <= low < 1 / 3 < high <= 2 / 3
    assert opus["verified_by_review"] == [6, 6, 3]
    assert opus["noise"] == pytest.approx(0.0025)
    assert opus["noise_ci"] == pytest.approx([0.0025, 0.0025])
    assert opus["noise_share"] == pytest.approx(opus["variance"]["shares"]["same_reviewer_noise"])
    assert opus["first_minus_repeats"] == pytest.approx(0, abs=1e-12)
    # Between the two later reviews, one pair in two flips, and they are 0.1 apart.
    assert opus["repeats_only"]["flip_rate"] == pytest.approx(0.5)
    assert opus["repeats_only"]["noise"] == pytest.approx(0.005)
    haiku = vs.model_report(rows, vs.MODEL_REPEATS["haiku"])
    assert haiku["flip_rate"] == 0 and haiku["flip_rate_ci"] == [0, 0]


def test_first_review_p_is_small_only_when_the_first_review_stands_apart():
    repeats = vs.MODEL_REPEATS["opus"]
    # Only leaving out the first review gives noise 0, so a draw matches with chance 3^-6.
    assert vs.first_review_p(_model_rows((0.1, 0.0, 0.0)), repeats) < 0.01
    assert vs.first_review_p(_model_rows((0.0, 0.0, 0.0)), repeats) == 1.0


def test_interval_covers_the_middle_95_percent_and_repeats():
    values = [0.0, 1.0] * 50
    low, high = vs.interval(values, vs.mean)
    # The standard error is 0.05, so the interval is close to 0.5 ± 0.098.
    assert low == pytest.approx(0.4, abs=0.02) and high == pytest.approx(0.6, abs=0.02)
    assert vs.interval(values, vs.mean) == [low, high]


def test_chi_square_quantile_matches_the_exact_table():
    assert vs.chi_square_quantile(0.025, 60) == pytest.approx(40.4817, rel=1e-3)
    assert vs.chi_square_quantile(0.975, 60) == pytest.approx(83.2977, rel=1e-3)


def test_sonnet_report_rebuilds_the_flips_from_the_stored_counts():
    stored = {
        "submissions": 6,
        "verified_any": 4,
        "verified_all": 1,
        "variance": {"same_reviewer_noise": 0.004},
    }
    s = vs.sonnet_report(_model_rows(), stored)
    assert s["flip_rate"] == pytest.approx(1 / 3)  # three mixed submissions of six, 2/3 each
    assert s["noise"] == 0.004
    assert s["noise_ci"][0] < 0.004 < s["noise_ci"][1]
    assert s["noise_share_ci"][0] < s["noise_share"] < s["noise_share_ci"][1]


def test_join_rows_needs_the_same_submissions():
    first = [{"record": "a", "arms": {"opus": 1}}, {"record": "b", "arms": {"opus": 2}}]
    later = [{"record": "b", "arms": {"opus2": 4}}, {"record": "a", "arms": {"opus2": 3}}]
    assert vs.join_rows(first, later) == [{"opus": 1, "opus2": 3}, {"opus": 2, "opus2": 4}]
    with pytest.raises(vs.click.ClickException, match="different submissions"):
        vs.join_rows(first, later[:1])


def test_store_writes_one_row_per_submission_and_refuses_a_gap(tmp_path, monkeypatch):
    monkeypatch.setattr(vs, "WORK", tmp_path / "work")
    out = tmp_path / "rows.jsonl"
    for unit in ("c00", "c01"):
        for arm in ("opus2", "opus3"):
            folder = tmp_path / "work" / unit / arm
            folder.mkdir(parents=True)
            (folder / "result.json").write_text(json.dumps({"id": f"{unit}/{arm}"}))
        (tmp_path / "work" / unit / "record.txt").write_text(f"{unit}.json\n")
    args = ["store", "--out", str(out), "--arms", "opus2,opus3"]
    assert CliRunner().invoke(vs.cli, args).exit_code == 0
    assert vs.read_jsonl(out)[1] == {
        "record": "c01.json",
        "arms": {"opus2": {"id": "c01/opus2"}, "opus3": {"id": "c01/opus3"}},
    }
    (tmp_path / "work" / "c01" / "opus3" / "result.json").unlink()
    result = CliRunner().invoke(vs.cli, args)
    assert result.exit_code == 1 and "1 of 2 submissions" in result.output
    monkeypatch.setattr(vs, "WORK", tmp_path / "gone")
    result = CliRunner().invoke(vs.cli, args)
    assert result.exit_code == 1 and "0 of 0 submissions" in result.output


def test_models_gives_the_stored_report_again(tmp_path, monkeypatch):
    # The report in docs/analyses must follow from the rows beside it.
    monkeypatch.chdir(_SCRIPTS.parent)
    out = tmp_path / "models.json"
    assert CliRunner().invoke(vs.cli, ["models", "--out", str(out)]).exit_code == 0
    stored = json.loads((vs.ANALYSES / "verdict-stability-models.json").read_text())
    again = json.loads(out.read_text())
    assert again.keys() == stored.keys() == {"submissions", "sonnet", "opus", "haiku"}
    for model in ("sonnet", "opus", "haiku"):
        for key in ("flip_rate", "flip_rate_ci", "noise_share", "noise_share_ci"):
            assert again[model][key] == pytest.approx(stored[model][key])
