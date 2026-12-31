"""The positive predictive value of a VERIFIED verdict (scripts/verified_ppv.py, #3580)."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
import verified_ppv as vp  # noqa: E402

COUNTS = {
    "sensitivity": {"match": [14, 16]},
    "fpr": {"protocol 0.8": [2, 20], "bound": [0, 20]},
    "rates": {"low": [1, 20], "high": [9, 20]},
}


def test_ppv_is_bayes_rule():
    # 0.8·0.2 / (0.8·0.2 + 0.1·0.8) = 0.16 / 0.24
    assert vp.ppv(0.8, 0.1, 0.2) == pytest.approx(2 / 3)
    assert vp.ppv(0.8, 0.1, 0.0) == 0.0
    assert vp.ppv(0.8, 0.0, 0.01) == 1.0


def test_implied_prevalence_solves_the_verified_rate():
    prev = vp.implied_prevalence(0.3, 0.9, 0.1)
    assert float(prev) == pytest.approx(0.25)
    assert 0.9 * prev + 0.1 * (1 - prev) == pytest.approx(0.3)


def test_implied_prevalence_clips_to_the_unit_interval():
    assert float(vp.implied_prevalence(0.05, 0.9, 0.1)) == 0.0
    assert float(vp.implied_prevalence(0.95, 0.9, 0.1)) == 1.0


def test_implied_prevalence_is_undefined_when_the_test_tells_nothing():
    prev = vp.implied_prevalence(0.3, np.array([0.1, 0.05, 0.9]), np.array([0.1, 0.2, 0.1]))
    assert math.isnan(prev[0]) and math.isnan(prev[1])
    assert prev[2] == pytest.approx(0.25)


def test_beta_draws_follow_the_jeffreys_posterior():
    draws = vp.beta_draws(2, 20, np.random.default_rng(0), 200_000)
    assert draws.mean() == pytest.approx(2.5 / 21, abs=2e-3)
    assert ((draws > 0) & (draws < 1)).all()


def test_interval_gives_the_median_and_the_95_percent_range():
    out = vp.interval(np.arange(1001, dtype=float) / 1000)
    assert out == {"median": 0.5, "low": 0.025, "high": 0.975}


def test_interval_leaves_out_nan_and_is_empty_when_every_draw_is_nan():
    assert vp.interval(np.array([np.nan, 0.5, 0.5])) == {"median": 0.5, "low": 0.5, "high": 0.5}
    assert vp.interval(np.array([np.nan])) == {"median": None, "low": None, "high": None}


def test_analyse_crosses_each_sensitivity_with_each_fpr():
    result = vp.analyse(COUNTS, draws=20_000)
    assert set(result["results"]) == {"match, FPR protocol 0.8", "match, FPR bound"}
    curve = result["results"]["match, FPR protocol 0.8"]["curve"]
    assert list(curve) == [str(p) for p in vp.PREVALENCES]
    medians = [curve[str(p)]["median"] for p in vp.PREVALENCES]
    assert medians == sorted(medians)  # the PPV rises with the prevalence


def test_analyse_gives_each_observed_rate_its_prevalence_and_ppv():
    observed = vp.analyse(COUNTS, draws=20_000)["results"]["match, FPR protocol 0.8"]["observed"]
    low, high = observed["low"], observed["high"]
    assert low["rate"] == 0.05 and high["rate"] == 0.45
    # A rate under the FPR implies no feature in most draws, and so a PPV of 0 there.
    assert low["share_prevalence_zero"] > 0.5
    assert low["prevalence"]["median"] == 0.0 and low["ppv"]["median"] == 0.0
    assert high["share_prevalence_zero"] < 0.01
    assert 0.3 < high["prevalence"]["median"] < 0.6
    assert high["ppv"]["low"] < high["ppv"]["median"] < high["ppv"]["high"]


def test_a_lower_fpr_gives_a_higher_ppv():
    results = vp.analyse(COUNTS, draws=20_000)["results"]
    for p in ("0.05", "0.2"):
        bound = results["match, FPR bound"]["curve"][p]["median"]
        assert bound > results["match, FPR protocol 0.8"]["curve"][p]["median"]


def test_analyse_is_seeded():
    assert vp.analyse(COUNTS, draws=1000) == vp.analyse(COUNTS, draws=1000)


def test_p1_reads_the_issue_prediction():
    p1 = vp.analyse(COUNTS, draws=100)["p1"]
    assert p1 == {"max_ppv": pytest.approx(2 / 3, abs=1e-4), "holds": True}


@pytest.fixture
def analyses(tmp_path):
    (tmp_path / "injection-recovery.json").write_text(
        json.dumps({"all": {"units": 16, "verified": 15, "verified_match": 14}}))  # fmt: skip
    (tmp_path / "untrained-null.json").write_text(json.dumps({
        "trained": {"units": 20, "verified": 9},
        "untrained": {"units": 20, "verified": 2},
    }))  # fmt: skip
    return tmp_path


LEDGER = {"explore_entries": 100, "explore_verified": 15, "explore_finished": 60}


def test_inputs_reads_the_counts(analyses):
    assert vp.inputs(analyses, LEDGER) == {
        "sensitivity": {"match": [14, 16], "verified": [15, 16]},
        "fpr": {"protocol 0.8": [2, 20], "bound": [0, 20]},
        "rates": {
            "random draws, all": [15, 100],
            "random draws, finished": [15, 60],
            "untrained null, trained arm": [9, 20],
        },
    }


def test_main_prints_the_analysis_as_json(analyses, monkeypatch):
    monkeypatch.setattr(vp, "ledger_summary", lambda wiki_dir: LEDGER)
    monkeypatch.setattr(vp, "DRAWS", 500)
    result = CliRunner().invoke(vp.main, ["--analyses", str(analyses)])
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    assert out["draws"] == 500
    assert out["inputs"]["rates"]["random draws, all"] == [15, 100]


def test_ledger_summary_counts_the_finished_explore_draws(monkeypatch):
    import openinterpretability.cli.archive.cli_registry as registry
    import openinterpretability.core.records.ledger as ledger

    class Entry:
        def __init__(self, kind):
            self.kind = kind

    entries = [Entry("explore"), Entry("explore"), Entry("revise")]
    outcomes = iter([("record", "VERIFIED"), ("stopped", None), ("record", "VERIFIED")])
    monkeypatch.setattr(registry, "_ledger_rows", lambda wiki_dir: ([], []))
    monkeypatch.setattr(ledger, "load_ledger", lambda wiki_dir: entries)
    monkeypatch.setattr(ledger, "resolve", lambda e, records, stopped: next(outcomes))
    monkeypatch.setattr(ledger, "summary", lambda resolved: {"explore_entries": 2})
    assert vp.ledger_summary(Path("wiki")) == {"explore_entries": 2, "explore_finished": 1}
